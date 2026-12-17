//! Embedded canonical `cozy.package.interface/1` manifests for Cozy's built-in Strassen and LLM
//! packages.
//!
//! Because the `cozy` binary does not link `cozy-runtime` or `strassen`, these manifests live in
//! `api` and are shared by `calcifer`, `engine`, and `cozy-runtime` (which enforces 1:1 parity
//! with `cozy_runtime::ModelFamily` in its unit tests and falls back to these manifests when
//! running built-in packages offline).

use serde_json::Value;

use crate::{
    calcifer::{
        node,
        tool::{self, Tool},
    },
    interface::Interface,
    names::{ROOT, shown},
    target::Published,
};

/// Which native runtime executes a built-in package.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinRuntime {
    /// Native Strassen diffusion / video DiT / vision worker (`cozy-runtime`).
    Strassen,
    /// Native libllama language / vision-language worker (`cozy-llama`).
    Llm,
}

impl BuiltinRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strassen => "strassen",
            Self::Llm => "llm",
        }
    }
}

/// One built-in package shipped natively with Cozy.
#[derive(Clone, Copy, Debug)]
pub struct BuiltinPackage {
    /// Canonical Hub package name (`_/flux-2`).
    pub package: &'static str,
    /// Additional accepted package names / legacy spellings (`_/flux-3-klein`, `_/upscale-dat2`).
    pub aliases: &'static [&'static str],
    /// Canonical release version of the embedded `cozy.package.interface/1` manifest.
    pub release: &'static str,
    /// Monotonic card revision within `release` used to break ties against equal-version Hub cards.
    pub revision: u64,
    /// RFC 3339 UTC timestamp when this embedded manifest was last updated (tie-breaker after `revision`).
    pub updated_at: &'static str,
    /// Application entrypoint (`module:app`) passed in `executor_api::Start.application`.
    pub application: &'static str,
    /// Human-readable one-line summary (also drives `tool::title`).
    pub summary: &'static str,
    /// Native runtime that executes this package.
    pub runtime: BuiltinRuntime,
    /// Matching `cozy_runtime::ModelFamily` kebab-case name, when backed by a Strassen family.
    pub model_family: Option<&'static str>,
    /// Embedded canonical `cozy.package.interface/1` JSON document.
    pub interface_json: &'static str,
}

impl BuiltinPackage {
    /// Display name without the official `_/` prefix (`flux-2`).
    pub fn shown(&self) -> String {
        shown(self.package)
    }

    /// Human-readable package title (`FLUX.2 Klein`, `MiniMax H3`, `Qwen Image 2.1`).
    pub fn title(&self) -> String {
        if self.package == "_/flux-2" {
            return "FLUX.2 Klein".to_owned();
        }
        tool::title(&self.shown(), self.summary)
    }

    /// Parse the embedded `cozy.package.interface/1` JSON into a `serde_json::Value`.
    pub fn interface_value(&self) -> Value {
        serde_json::from_str(self.interface_json)
            .expect("embedded built-in package interface is valid JSON")
    }

    /// Parse the embedded `cozy.package.interface/1` JSON into a typed [`Interface`].
    pub fn interface(&self) -> Interface {
        let value = self.interface_value();
        Interface::parse(&value)
            .expect("embedded built-in package interface parses cleanly")
    }

    /// All canvas tools (`@app.tool` entrypoints producing media or text) declared by this package.
    pub fn tools(&self) -> Vec<Tool> {
        let interface = self.interface();
        let mut tools = tool::tools_of(self.package, self.release, &interface, self.summary);
        let title = self.title();
        for t in &mut tools {
            t.package_title = title.clone();
        }
        tools
    }
}

/// All built-in Strassen and native LLM packages bundled with Cozy.
pub const BUILTINS: &[BuiltinPackage] = &[
    BuiltinPackage {
        package: "_/anima",
        aliases: &[],
        release: "0.13.1",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "anima:app",
        summary: "Anima anime images for Cozy: text, pictures and control maps",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("anima"),
        interface_json: include_str!("../builtins/anima.json"),
    },
    BuiltinPackage {
        package: "_/birefnet",
        aliases: &[],
        release: "0.10.1",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "birefnet:app",
        summary: "BiRefNet background removal for supplied character references",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("bi-ref-net"),
        interface_json: include_str!("../builtins/birefnet.json"),
    },
    BuiltinPackage {
        package: "_/face-identity",
        aliases: &[
            "_/face-detailer",
            "_/face-swap",
            "_/refine-faces",
            "_/swap-face",
        ],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "face_identity:app",
        summary: "Multi-face detailer refinement and identity lock for images",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("face-identity"),
        interface_json: include_str!("../builtins/face-identity.json"),
    },
    BuiltinPackage {
        package: "_/fibo-2",
        aliases: &[],
        release: "0.12.2",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "fibo_2:app",
        summary: "Cozy text-to-image and image editing with Bria Fibo 2.0, Dev and Edit Turbo",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("fibo-2"),
        interface_json: include_str!("../builtins/fibo-2.json"),
    },
    BuiltinPackage {
        package: "_/flux-2",
        aliases: &["_/flux2", "_/flux-2-klein", "_/flux.2-klein"],
        release: "0.13.2",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "flux_2:app",
        summary: "Cozy text-to-image and reference editing with FLUX.2 Klein (9B default, 4B selectable)",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("flux2"),
        interface_json: include_str!("../builtins/flux-2.json"),
    },
    BuiltinPackage {
        package: "_/flux.3-klein",
        aliases: &["_/flux-3-klein", "_/flux3-klein"],
        release: "0.13.2",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "flux_3_klein:app",
        summary: "Cozy text-to-image and reference editing with FLUX.3 Klein, distilled and base",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("flux3-klein"),
        interface_json: include_str!("../builtins/flux.3-klein.json"),
    },
    BuiltinPackage {
        package: "_/hidream-o1",
        aliases: &["_/hidream_o1"],
        release: "0.4.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "hidream_o1:app",
        summary: "Cozy text-to-image and reference editing with HiDream-O1-Image, full and Dev",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("hidream-o1"),
        interface_json: include_str!("../builtins/hidream-o1.json"),
    },
    BuiltinPackage {
        package: "_/hunyuan-image-3",
        aliases: &["_/hunyuan-image3"],
        release: "0.13.2",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "hunyuan_image_3:app",
        summary: "Tencent HunyuanImage 3.0 Instruct & Distil: 83B MoE think-and-paint text-to-image and multi-picture editing",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("hunyuan-image-3"),
        interface_json: include_str!("../builtins/hunyuan-image-3.json"),
    },
    BuiltinPackage {
        package: "_/hy-nomas",
        aliases: &["_/hynomas"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "hy_nomas:app",
        summary: "Hy-Nomas 8.5B interactive multi-turn world model (720p 24fps, SE(3) camera control, Apache/MIT DC-AE-V default + opt-in PixelUMM)",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("hy-nomas"),
        interface_json: include_str!("../builtins/hy-nomas.json"),
    },
    BuiltinPackage {
        package: "_/ideogram-4-6",
        aliases: &["_/ideogram-4.6", "_/ideogram46"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "ideogram_4_6:app",
        summary: "Cozy text-to-image and multi-reference editing with Ideogram 4.6 dev (12-step CFG-free + Snapback)",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("ideogram-4-6"),
        interface_json: include_str!("../builtins/ideogram-4-6.json"),
    },
    BuiltinPackage {
        package: "_/kandinsky-6",
        aliases: &["_/kandinsky6", "_/kandinsky-6.0"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "kandinsky_6:app",
        summary: "Kandinsky 6.0 native 44.1 kHz audio and video generation, image-to-video, and lip-sync (Lite 3B and Pro 29B)",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("kandinsky-6"),
        interface_json: include_str!("../builtins/kandinsky-6.json"),
    },
    BuiltinPackage {
        package: "_/krea-2",
        aliases: &["_/krea2"],
        release: "0.12.2",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "krea_2:app",
        summary: "Cozy Krea 2: Raw and Turbo, text to image, and through its community adapters edits, image-to-image and control maps",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("krea2"),
        interface_json: include_str!("../builtins/krea-2.json"),
    },
    BuiltinPackage {
        package: "_/ltx-2.5",
        aliases: &["_/ltx-2-5", "_/ltx25"],
        release: "0.4.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "ltx_2_5:app",
        summary: "LTX-2.5 synchronized video and audio from text or a first frame, a take continued, and a range of a take redone",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("ltx25"),
        interface_json: include_str!("../builtins/ltx-2.5.json"),
    },
    BuiltinPackage {
        package: "_/minimax-h3",
        aliases: &["_/minimax_h3", "_/minimaxh3"],
        release: "0.17.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "h3:app",
        summary: "MiniMax H3 video with sound: a shot of any length, an edit of a plate, and its upscale",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("minimax-h3"),
        interface_json: include_str!("../builtins/minimax-h3.json"),
    },
    BuiltinPackage {
        package: "_/minimax-h3-image",
        aliases: &[],
        release: "0.3.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "minimax_h3_image:app",
        summary: "MiniMax-H3-Image, MiniMax's image model: text to image, or an edit of up to 16 pictures, at 4 MP (up to 20 MP) in 6 steps",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("minimax-h3-image"),
        interface_json: include_str!("../builtins/minimax-h3-image.json"),
    },
    BuiltinPackage {
        package: "_/moss-image",
        aliases: &[],
        release: "0.14.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "moss_image:app",
        summary: "Cozy text-to-image with MOSS-Image (OpenMOSS): layout boxes for objects and rendered text",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("moss-image"),
        interface_json: include_str!("../builtins/moss-image.json"),
    },
    BuiltinPackage {
        package: "_/orbit",
        aliases: &[],
        release: "0.6.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "orbit:app",
        summary: "Orbit: a picture's subject seen from all the way round, one clockwise camera turn by MiniMax H3 and ORB360",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("minimax-h3"),
        interface_json: include_str!("../builtins/orbit.json"),
    },
    BuiltinPackage {
        package: "_/p-h3-image",
        aliases: &["_/ph3-image"],
        release: "0.6.1",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "p_h3_image:app",
        summary: "P-H3-Image, Pruna AI's image model: text to image, or an edit of up to 8 pictures, at 8 MP in 8 steps",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("p-h3-image"),
        interface_json: include_str!("../builtins/p-h3-image.json"),
    },
    BuiltinPackage {
        package: "_/qwen-image-2",
        aliases: &["_/qwen-image2"],
        release: "0.17.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "qwen_image_2:app",
        summary: "Cozy image generation and reference editing with Qwen Image 2.1",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("qwen-image-2"),
        interface_json: include_str!("../builtins/qwen-image-2.json"),
    },
    BuiltinPackage {
        package: "_/relayvsr",
        aliases: &["_/relay-vsr"],
        release: "0.4.1",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "relayvsr:app",
        summary: "RelayVSR streaming 4x video upscaling",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("relay-vsr"),
        interface_json: include_str!("../builtins/relayvsr.json"),
    },
    BuiltinPackage {
        package: "_/rmbg-3",
        aliases: &["_/rmbg3", "_/rmbg-3.0", "_/fibo-edit-rmbg"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "rmbg_3:app",
        summary: "Bria RMBG 3.0 generative soft alpha matting on Fibo 2.0 + FLUX.2 VAE",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("fibo-2"),
        interface_json: include_str!("../builtins/rmbg-3.json"),
    },
    BuiltinPackage {
        package: "_/sdxl",
        aliases: &["_/stable-diffusion-xl"],
        release: "0.16.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "sdxl:app",
        summary: "Stable Diffusion XL text-to-image",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("sdxl"),
        interface_json: include_str!("../builtins/sdxl.json"),
    },
    BuiltinPackage {
        package: "_/upscale-models",
        aliases: &["_/upscale-dat2"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "upscale_models:app",
        summary: "Dedicated upscale networks (spandrel's architectures) for pictures",
        runtime: BuiltinRuntime::Strassen,
        model_family: Some("upscale-dat2"),
        interface_json: include_str!("../builtins/upscale-models.json"),
    },
    BuiltinPackage {
        package: "_/qwen3",
        aliases: &[],
        release: "0.3.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "qwen3:app",
        summary: "Qwen3: single-turn questions about text, images and videos, on any Qwen3.5, 3.6 or 3.8 checkpoint",
        runtime: BuiltinRuntime::Llm,
        model_family: None,
        interface_json: include_str!("../builtins/qwen3.json"),
    },
    BuiltinPackage {
        package: "_/qwen3.5",
        aliases: &[],
        release: "0.9.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "qwen3_5:app",
        summary: "Qwen3.5: single-turn questions about text, images and videos",
        runtime: BuiltinRuntime::Llm,
        model_family: None,
        interface_json: include_str!("../builtins/qwen3.5.json"),
    },
    BuiltinPackage {
        package: "_/qwen3.6",
        aliases: &[],
        release: "0.8.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "qwen3_6:app",
        summary: "Qwen3.6: single-turn questions about text, images and videos",
        runtime: BuiltinRuntime::Llm,
        model_family: None,
        interface_json: include_str!("../builtins/qwen3.6.json"),
    },
    BuiltinPackage {
        package: "_/qwen4",
        aliases: &["_/qwen-4"],
        release: "0.1.0",
        revision: 1,
        updated_at: "2026-12-17T00:00:00Z",
        application: "qwen4:app",
        summary: "Qwen4: single-turn questions about text, images and videos with Qwen4-35B-A3B",
        runtime: BuiltinRuntime::Llm,
        model_family: None,
        interface_json: include_str!("../builtins/qwen4.json"),
    },
];

/// Every built-in Strassen and LLM package shipped with Cozy.
pub fn all() -> &'static [BuiltinPackage] {
    BUILTINS
}

/// Normalize a package identifier (`flux-2`, `_/flux-2`, `_/flux-2@0.13.2`) into canonical lowercase `org/name`.
fn normalize_package(raw: &str) -> String {
    let trimmed = raw.trim().split('@').next().unwrap_or_default().trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains('/') {
        lower
    } else if lower.is_empty() {
        String::new()
    } else {
        format!("{ROOT}/{lower}")
    }
}

/// Look up a built-in package by canonical name (`_/flux-2`), short name (`flux-2`), or alias (`flux-3-klein`).
pub fn find(package: &str) -> Option<&'static BuiltinPackage> {
    let needle = normalize_package(package);
    if needle.is_empty() {
        return None;
    }
    BUILTINS.iter().find(|builtin| {
        builtin.package.eq_ignore_ascii_case(&needle)
            || builtin
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(&needle))
    })
}

/// Look up a built-in package by its `executor_api::Start.application` entrypoint (`flux_2:app`,
/// `h3:app`, `orbit:app`). Only matches `module:attribute` strings so synthetic test labels do not
/// accidentally override explicit schema defaults.
pub fn find_by_application(application: &str) -> Option<&'static BuiltinPackage> {
    let trimmed = application.trim();
    if !trimmed.contains(':') {
        return None;
    }
    BUILTINS
        .iter()
        .find(|builtin| builtin.application.eq_ignore_ascii_case(trimmed))
}

/// Whether `package` names one of Cozy's built-in Strassen/LLM packages.
pub fn is_builtin(package: &str) -> bool {
    find(package).is_some()
}

/// All canvas tools across every built-in Strassen and LLM package.
pub fn tools() -> Vec<Tool> {
    BUILTINS.iter().flat_map(BuiltinPackage::tools).collect()
}

/// Look up a single built-in tool by its tool id (`flux-2/image`, `_/flux-2/image`, `orbit/orbit`,
/// or a single-function package name like `orbit`).
pub fn tool_of(tool_id: &str) -> Option<Tool> {
    let plain = node::plain(tool_id.trim());
    let parsed = Published::parse(plain).ok()?;
    let builtin = find(&parsed.package)?;
    let tools = builtin.tools();
    match parsed.function.as_deref() {
        Some(function) => tools.into_iter().find(|tool| tool.function == function),
        None if tools.len() == 1 => tools.into_iter().next(),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_builtin_manifests_parse_and_produce_tools() {
        assert_eq!(BUILTINS.len(), 27);
        let mut packages = HashSet::new();
        let mut apps = HashSet::new();
        for builtin in BUILTINS {
            assert!(
                packages.insert(builtin.package),
                "duplicate built-in package {}",
                builtin.package
            );
            assert!(
                apps.insert(builtin.application),
                "duplicate built-in application {}",
                builtin.application
            );
            assert!(
                builtin
                    .release
                    .trim_start_matches('v')
                    .parse::<pep440_rs::Version>()
                    .is_ok(),
                "{} must declare a valid release version: {:?}",
                builtin.package,
                builtin.release
            );
            assert!(
                builtin.revision >= 1,
                "{} must declare revision >= 1",
                builtin.package
            );
            assert!(
                builtin.updated_at.parse::<jiff::Timestamp>().is_ok(),
                "{} must declare a valid RFC 3339 updated_at timestamp: {:?}",
                builtin.package,
                builtin.updated_at
            );
            let value = builtin.interface_value();
            assert_eq!(
                crate::interface::format(&value),
                "cozy.package.interface/1",
                "{} must declare cozy.package.interface/1",
                builtin.package
            );
            assert_eq!(
                crate::interface::application(&value),
                Some(builtin.application),
                "{} application mismatch",
                builtin.package
            );
            let interface = builtin.interface();
            assert!(
                !interface.callables.is_empty(),
                "{} must expose callables",
                builtin.package
            );
            let tools = builtin.tools();
            assert!(
                !tools.is_empty(),
                "{} must expose at least one canvas tool",
                builtin.package
            );
            for tool in &tools {
                assert!(!tool.id.is_empty());
                assert!(!tool.makes.is_empty());
                assert!(!tool.label.is_empty());
            }
        }
    }

    #[test]
    fn lookup_by_package_alias_and_application() {
        assert_eq!(find("flux-2").map(|b| b.package), Some("_/flux-2"));
        assert_eq!(find("ideogram-4-6").map(|b| b.package), Some("_/ideogram-4-6"));
        assert_eq!(find("ideogram-4.6").map(|b| b.package), Some("_/ideogram-4-6"));
        assert_eq!(find("hy-nomas").map(|b| b.package), Some("_/hy-nomas"));
        assert_eq!(find("hynomas").map(|b| b.package), Some("_/hy-nomas"));
        assert_eq!(
            find_by_application("hy_nomas:app").map(|b| b.package),
            Some("_/hy-nomas")
        );
        assert_eq!(find("_/flux-2@0.13.2").map(|b| b.package), Some("_/flux-2"));
        assert_eq!(
            find("flux-3-klein").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find("upscale-dat2").map(|b| b.package),
            Some("_/upscale-models")
        );
        assert_eq!(
            find_by_application("h3:app").map(|b| b.package),
            Some("_/minimax-h3")
        );
        assert_eq!(
            find_by_application("flux_3_klein:app").map(|b| b.package),
            Some("_/flux.3-klein")
        );
        assert_eq!(
            find_by_application("qwen_image_2:app").map(|b| b.package),
            Some("_/qwen-image-2")
        );
        assert_eq!(
            find("hidream-o1").map(|b| b.package),
            Some("_/hidream-o1")
        );
        assert_eq!(
            find_by_application("hidream_o1:app").map(|b| b.package),
            Some("_/hidream-o1")
        );
        assert_eq!(find("qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("_/qwen4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(find("qwen-4").map(|b| b.package), Some("_/qwen4"));
        assert_eq!(
            find_by_application("qwen4:app").map(|b| b.package),
            Some("_/qwen4")
        );
        assert_eq!(
            find("qwen4").map(|b| b.runtime),
            Some(BuiltinRuntime::Llm)
        );
        assert!(tool_of("flux-2/image").is_some());
        assert!(tool_of("qwen4/write").is_some());
        assert!(tool_of("hidream-o1/generate").is_some());
        assert!(tool_of("_/minimax-h3/generate").is_some());
        assert!(tool_of("orbit").is_some());
    }

    #[test]
    fn ideogram_4_6_builtin_exposes_magic_prompt_toggle_and_on_demand_lora_slot() {
        let builtin = find("ideogram-4-6").expect("ideogram-4-6 builtin");
        let parsed: serde_json::Value =
            serde_json::from_str(builtin.interface_json).expect("valid ideogram-4-6.json");
        let entrypoints = parsed["entrypoints"]
            .as_array()
            .expect("entrypoints array");
        for ep_name in ["generate", "image"] {
            let ep = entrypoints
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("missing entrypoint {ep_name}"));
            assert_eq!(ep["invocable"]["defaults"]["request/magic_prompt"], false);
            assert!(
                ep["invocable"]["parameters"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|p| p == "magic_prompt"),
                "{ep_name} missing magic_prompt parameter"
            );
            let field = ep["request"]["fields"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["name"] == "magic_prompt")
                .unwrap_or_else(|| panic!("{ep_name} missing magic_prompt field"));
            assert_eq!(field["default"], false);
            assert_eq!(field["type"], "bool");

            let expected_path = format!("{ep_name}.models.magic_prompt_lora");
            let slot = ep["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == expected_path)
                .unwrap_or_else(|| panic!("{ep_name} missing magic_prompt_lora slot"));
            assert_eq!(
                slot["default"],
                "ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0"
            );
            assert_eq!(slot["on_demand"], true);
            assert_eq!(slot["needs"], "request.magic_prompt == true");
            assert_eq!(slot["components"], serde_json::json!(["model"]));
        }
    }

    #[test]
    fn builtin_image_models_default_hidden_prompt_upsamplers_off_except_fibo_2() {
        // Owner decision (2026-12-13): default slow hidden per-model prompt upsamplers off in
        // favor of the universal live Prompt Rewriter, keeping them opt-in (`true`). Fibo 2.0
        // remains default-on because it requires structured JSON prompts from its VLM.
        let check_toggle = |pkg: &str, ep_name: &str, field_name: &str, expected: bool| {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed: serde_json::Value =
                serde_json::from_str(builtin.interface_json).expect("valid builtin json");
            let ep = parsed["entrypoints"]
                .as_array()
                .expect("entrypoints array")
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
            let default_key = format!("request/{field_name}");
            assert_eq!(
                ep["invocable"]["defaults"][&default_key], expected,
                "{pkg}/{ep_name} invocable default {default_key} mismatch"
            );
            let field = ep["request"]["fields"]
                .as_array()
                .expect("request fields")
                .iter()
                .find(|f| f["name"] == field_name)
                .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing {field_name} field"));
            assert_eq!(
                field["default"], expected,
                "{pkg}/{ep_name} field default {field_name} mismatch"
            );
        };

        check_toggle("ideogram-4-6", "generate", "magic_prompt", false);
        check_toggle("ideogram-4-6", "image", "magic_prompt", false);
        check_toggle("minimax-h3-image", "generate", "prompt_upsampling", false);
        check_toggle("hunyuan-image-3", "image", "prompt_upsampling", false);
        check_toggle("qwen-image-2", "generate", "prompt_upsampling", false);
        check_toggle("qwen-image-2", "generate_turbo", "prompt_upsampling", false);
        check_toggle("qwen-image-2", "image", "prompt_upsampling", false);
        check_toggle("p-h3-image", "generate", "prompt_upsampling", false);
        check_toggle("flux-2", "image", "prompt_upsampling", false);
        check_toggle("flux.3-klein", "image", "prompt_upsampling", false);

        check_toggle("fibo-2", "generate", "prompt_upsampling", false);
        check_toggle("fibo-2", "generate_turbo", "prompt_upsampling", false);
        check_toggle("fibo-2", "image", "prompt_upsampling", false);

        for (tool_id, field_name, expected_default) in [
            ("ideogram-4-6/image", "magic_prompt", false),
            ("minimax-h3-image/generate", "prompt_upsampling", false),
            ("hunyuan-image-3/image", "prompt_upsampling", false),
            ("qwen-image-2/image", "prompt_upsampling", false),
            ("p-h3-image/generate", "prompt_upsampling", false),
            ("flux-2/image", "prompt_upsampling", false),
            ("flux.3-klein/image", "prompt_upsampling", false),
            ("fibo-2/image", "prompt_upsampling", false),
        ] {
            let tool = tool_of(tool_id).unwrap_or_else(|| panic!("missing builtin tool {tool_id}"));
            let field = tool
                .fields
                .iter()
                .find(|f| f.field == field_name)
                .unwrap_or_else(|| panic!("{tool_id} missing ToolField {field_name}"));
            assert!(field.hidden, "{tool_id}.{field_name} must be hidden from Focus UI");
            assert_eq!(
                field.default,
                Some(serde_json::Value::Bool(expected_default)),
                "{tool_id}.{field_name} default mismatch"
            );
        }
    }

    #[test]
    fn builtin_image_models_expose_owner_approved_default_megapixels() {
        let check_default = |pkg: &str, ep_name: &str, expected: serde_json::Value| {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed: serde_json::Value =
                serde_json::from_str(builtin.interface_json).expect("valid builtin json");
            let ep = parsed["entrypoints"]
                .as_array()
                .expect("entrypoints array")
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
            assert_eq!(
                ep["invocable"]["defaults"]["request/megapixels"], expected,
                "{pkg}/{ep_name} invocable default megapixels mismatch"
            );
            let field = ep["request"]["fields"]
                .as_array()
                .expect("request fields")
                .iter()
                .find(|f| f["name"] == "megapixels")
                .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing megapixels field"));
            assert_eq!(
                field["default"], expected,
                "{pkg}/{ep_name} field default megapixels mismatch"
            );
            assert!(
                ep["invocable"]["parameters"]
                    .as_array()
                    .expect("parameters array")
                    .iter()
                    .any(|p| p == "megapixels"),
                "{pkg}/{ep_name} missing megapixels parameter"
            );
        };

        // Owner decision (2026-12-16): 2 MP default for Qwen-Image 2.1, FLUX.2, FLUX.3 Klein,
        // Krea 2, Ideogram 4.6, and SDXL (keeping 4 MP selectable where supported, and keeping
        // `upscale` at 4 MP / SDXL 8 MP); 2 MP default for MOSS-Image (`upscale` stays 4 MP);
        // P-H3-Image (`generate` null, `upscale` stays 8 MP).
        check_default("qwen-image-2", "generate", serde_json::json!(2));
        check_default("qwen-image-2", "generate_turbo", serde_json::json!(2));
        check_default("qwen-image-2", "image", serde_json::json!(2));
        check_default("qwen-image-2", "upscale", serde_json::json!(4));

        check_default("flux-2", "image", serde_json::json!(2));
        check_default("flux-2", "upscale", serde_json::json!(4));

        check_default("flux.3-klein", "image", serde_json::json!(2));
        check_default("flux.3-klein", "upscale", serde_json::json!(4));

        check_default("krea-2", "image", serde_json::json!(2));

        check_default("ideogram-4-6", "generate", serde_json::Value::Null);
        check_default("ideogram-4-6", "image", serde_json::json!(2));

        check_default("moss-image", "image", serde_json::json!(2));
        check_default("moss-image", "upscale", serde_json::json!(4));

        check_default("p-h3-image", "generate", serde_json::Value::Null);
        check_default("p-h3-image", "upscale", serde_json::json!(8));

        // Fibo 2.0 keeps default 1 MP on canvas until visually verified on GPU in Phase 3 (#4468).
        check_default("fibo-2", "image", serde_json::json!(1));
    }

    #[test]
    fn flux_2_builtin_declares_on_demand_turbo_lora_slot_gated_on_request_turbo() {
        let builtin = find("flux-2").expect("flux-2 builtin");
        let parsed: serde_json::Value =
            serde_json::from_str(builtin.interface_json).expect("valid flux-2.json");
        let entrypoints = parsed["entrypoints"].as_array().expect("entrypoints");
        let image = entrypoints
            .iter()
            .find(|e| e["name"] == "image")
            .expect("flux-2/image");
        let turbo_slot = image["models"]
            .as_array()
            .expect("image.models")
            .iter()
            .find(|m| m["path"] == "image.models.turbo_lora")
            .expect("flux-2/image missing turbo_lora slot");
        assert_eq!(turbo_slot["default"], "fal/flux-2-dev-turbo@0.2.0");
        assert_eq!(turbo_slot["class"], "Flux2TurboLoRA");
        assert_eq!(turbo_slot["on_demand"], true);
        assert_eq!(turbo_slot["needs"], "request.turbo");
        for ep_name in ["generate", "generate_turbo"] {
            let ep = entrypoints
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("flux-2/{ep_name}"));
            let slot = ep["models"]
                .as_array()
                .expect("models")
                .iter()
                .find(|m| m["path"] == format!("{ep_name}.models.turbo_lora"))
                .unwrap_or_else(|| panic!("flux-2/{ep_name} missing turbo_lora slot"));
            assert_eq!(slot["default"], "fal/flux-2-dev-turbo@0.2.0");
            assert_eq!(slot["on_demand"], true);
        }
    }

    #[test]
    fn sdxl_builtin_defaults_image_to_2mp_keeps_upscale_at_8mp_and_exposes_hidiffusion() {
        let builtin = find("sdxl").expect("sdxl builtin");
        let parsed: serde_json::Value =
            serde_json::from_str(builtin.interface_json).expect("valid sdxl.json");
        let entrypoints = parsed["entrypoints"]
            .as_array()
            .expect("entrypoints array");

        let generate = entrypoints
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("sdxl/generate entrypoint");
        assert_eq!(generate["invocable"]["defaults"]["request/hidiffusion"], serde_json::Value::Null);
        assert!(
            generate["invocable"]["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p == "hidiffusion"),
            "sdxl/generate missing hidiffusion parameter"
        );
        let hi_field = generate["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "hidiffusion")
            .expect("sdxl/generate missing hidiffusion field");
        assert_eq!(hi_field["default"], serde_json::Value::Null);
        assert_eq!(hi_field["type"], serde_json::json!({ "union": ["bool", "null"] }));
        assert_eq!(hi_field["wire"], "optional");

        let image = entrypoints
            .iter()
            .find(|e| e["name"] == "image")
            .expect("sdxl/image entrypoint");
        assert_eq!(image["invocable"]["defaults"]["request/megapixels"], 2);
        let img_mp = image["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .expect("sdxl/image missing megapixels field");
        assert_eq!(img_mp["default"], 2);
        assert_eq!(img_mp["type"], serde_json::json!({ "literal": [1, 2, 4, 8, 16] }));

        let upscale = entrypoints
            .iter()
            .find(|e| e["name"] == "upscale")
            .expect("sdxl/upscale entrypoint");
        assert_eq!(upscale["invocable"]["defaults"]["request/megapixels"], 8);
        let up_mp = upscale["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .expect("sdxl/upscale missing megapixels field");
        assert_eq!(up_mp["default"], 8);
    }

    #[test]
    fn qwen_image_2_and_ideogram_4_6_builtins_omit_retired_preserve_toggles() {
        // Owner decision (2026-12-13): hard-cut raw `keep_unchanged` (qwen-image-2) and `snapback`
        // (ideogram-4-6) toggles in favor of `<edit:name>` automatic smart pixel preservation.
        for (pkg, eps, retired_key) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..], "keep_unchanged"),
            ("ideogram-4-6", &["generate", "image"][..], "snapback"),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed: serde_json::Value =
                serde_json::from_str(builtin.interface_json).expect("valid builtin json");
            let entrypoints = parsed["entrypoints"].as_array().expect("entrypoints array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                let default_key = format!("request/{retired_key}");
                assert!(
                    ep["invocable"]["defaults"].get(&default_key).is_none(),
                    "{pkg}/{ep_name} must not expose retired default `{default_key}`"
                );
                assert!(
                    !ep["invocable"]["parameters"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|p| p == retired_key),
                    "{pkg}/{ep_name} must not expose retired parameter `{retired_key}`"
                );
                assert!(
                    !ep["request"]["fields"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|f| f["name"] == retired_key),
                    "{pkg}/{ep_name} must not expose retired field `{retired_key}`"
                );
            }
        }
    }

    #[test]
    fn face_identity_builtin_exposes_refine_faces_and_swap_face_tools() {
        let builtin = find("face-identity").expect("face-identity builtin");
        assert_eq!(builtin.package, "_/face-identity");
        assert_eq!(builtin.application, "face_identity:app");
        assert_eq!(builtin.runtime, BuiltinRuntime::Strassen);
        assert_eq!(builtin.model_family, Some("face-identity"));
        for alias in ["face-detailer", "face-swap", "refine-faces", "swap-face"] {
            assert_eq!(
                find(alias).map(|b| b.package),
                Some("_/face-identity"),
                "alias {alias} must resolve to _/face-identity"
            );
        }
        assert_eq!(
            find_by_application("face_identity:app").map(|b| b.package),
            Some("_/face-identity")
        );

        let extract = tool_of("face-identity/extract_faces").expect("extract_faces tool");
        assert_eq!(extract.id, "face-identity/extract_faces");
        assert_eq!(extract.label, "Extract faces");
        assert!(extract.fields.iter().any(|f| f.field == "references"));

        let refine = tool_of("face-identity/refine_faces").expect("refine_faces tool");
        assert_eq!(refine.id, "face-identity/refine_faces");
        assert_eq!(refine.label, "Refine faces");
        assert!(refine.fields.iter().any(|f| f.field == "image"));
        assert!(refine.fields.iter().any(|f| f.field == "references"));
        assert!(refine.fields.iter().any(|f| f.field == "strength"));

        let swap = tool_of("face-identity/swap_face").expect("swap_face tool");
        assert_eq!(swap.id, "face-identity/swap_face");
        assert_eq!(swap.label, "Swap face");
        assert!(swap.fields.iter().any(|f| f.field == "image"));
        assert!(swap.fields.iter().any(|f| f.field == "references"));
        assert!(swap.fields.iter().any(|f| f.field == "strength"));

        let parsed: serde_json::Value =
            serde_json::from_str(builtin.interface_json).expect("valid face-identity.json");
        let entrypoints = parsed["entrypoints"].as_array().expect("entrypoints array");
        assert_eq!(entrypoints.len(), 3);
        let extract_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "extract_faces")
            .expect("extract_faces entrypoint");
        assert_eq!(
            extract_ep["models"].as_array().unwrap().len(),
            1,
            "extract_faces must declare only face_detector"
        );
        let refine_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "refine_faces")
            .expect("refine_faces entrypoint");
        assert_eq!(refine_ep["invocable"]["defaults"]["request/strength"], 0.45);
        let swap_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "swap_face")
            .expect("swap_face entrypoint");
        assert_eq!(swap_ep["invocable"]["defaults"]["request/strength"], 1.0);
    }

    #[test]
    fn edit_capable_builtins_declare_edit_frame_and_hunyuan_declares_megapixels() {
        for (pkg, eps) in [
            ("qwen-image-2", &["generate", "generate_turbo", "image"][..]),
            ("ideogram-4-6", &["generate", "image"][..]),
            ("flux-2", &["generate", "generate_turbo", "image"][..]),
            ("minimax-h3-image", &["generate"][..]),
            ("p-h3-image", &["generate"][..]),
            ("sdxl", &["generate", "image"][..]),
            ("fibo-2", &["generate", "generate_turbo", "image"][..]),
        ] {
            let builtin = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let parsed: serde_json::Value =
                serde_json::from_str(builtin.interface_json).expect("valid builtin json");
            let entrypoints = parsed["entrypoints"].as_array().expect("entrypoints array");
            for ep_name in eps {
                let ep = entrypoints
                    .iter()
                    .find(|e| e["name"] == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing entrypoint {ep_name}"));
                assert_eq!(
                    ep["invocable"]["defaults"]["request/edit_frame"],
                    serde_json::Value::Null,
                    "{pkg}/{ep_name} must default request/edit_frame to null"
                );
                assert!(
                    ep["invocable"]["parameters"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|p| p == "edit_frame"),
                    "{pkg}/{ep_name} missing edit_frame parameter"
                );
                let field = ep["request"]["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|f| f["name"] == "edit_frame")
                    .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing edit_frame field"));
                assert_eq!(field["default"], serde_json::Value::Null);
                assert_eq!(field["wire"], "optional");
                assert_eq!(field["extra"]["hidden"], true);
                assert_eq!(field["extra"]["advanced"], true);
            }
            let iface = builtin.interface();
            for ep_name in eps {
                let callable = iface
                    .callables
                    .iter()
                    .find(|c| c.name == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} parsed interface missing {ep_name}"));
                assert!(
                    callable.field("edit_frame").is_some(),
                    "{pkg}/{ep_name} parsed callable missing edit_frame"
                );
            }
        }

        let hunyuan = find("hunyuan-image-3").expect("hunyuan-image-3 builtin");
        assert_eq!(hunyuan.release, "0.13.2");
        let iface = hunyuan.interface();
        for ep_name in ["generate", "generate_turbo", "image"] {
            let callable = iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("hunyuan-image-3 missing {ep_name}"));
            assert!(
                callable.field("megapixels").is_some(),
                "hunyuan-image-3/{ep_name} must declare megapixels"
            );
        }
    }

    #[test]
    fn legacy_python_packages_are_not_builtins() {
        for legacy in [
            // Both `hidream-o1` (#4320) and `hunyuan-image-3` (#4323) are now built-in Strassen packages.
            "ideogram-4",
            "qwen-image",
            "seedvr2",
            "pan2",
            "minimax-h3-tools",
        ] {
            assert!(
                !is_builtin(legacy),
                "legacy Python package {legacy} must not be a built-in"
            );
        }
    }

    #[test]
    fn cozy_llama_recipes_use_native_ggml_never_convrot_fp8_nvfp4_or_w4a8() {
        const COZY_LLAMA_CLASSES: &[&str] = &[
            "VisionLM",
            "Captioner",
            "Upsampler",
            "H3ImagePE",
            "H3TextEncoder",
        ];
        const FORBIDDEN_LLM_SCHEMES: &[&str] = &[
            "int8.convrot",
            "fp8.rowwise",
            "nvfp4",
            "w4a8.convrot",
            "svdq.nvfp4",
        ];

        for builtin in BUILTINS {
            let doc = builtin.interface_value();
            let recipes = doc["recipes"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default();
            let quantize_ep = doc["entrypoints"]
                .as_array()
                .and_then(|eps| eps.iter().find(|e| e["name"] == "quantize"));
            let weights_outputs: HashSet<&str> = quantize_ep
                .and_then(|ep| ep["weights_outputs"].as_array())
                .into_iter()
                .flatten()
                .filter_map(|w| w["output_id"].as_str())
                .collect();

            for recipe in recipes {
                let rname = recipe["name"].as_str().unwrap_or("<unnamed>");
                let lane = recipe["lane"].as_str().unwrap_or_default();
                assert!(
                    weights_outputs.contains(lane),
                    "{} recipe {rname} lane {lane:?} missing from quantize.weights_outputs ({weights_outputs:?})",
                    builtin.package
                );
                let plan = &recipe["plan"];
                if plan["kind"].as_str() != Some("quantization") {
                    continue;
                }
                let class = recipe["model"]["class"].as_str().unwrap_or_default();
                let default_enc = plan["encoding"].as_str().unwrap_or_default();
                let overrides = plan["encodings"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let includes = plan["include"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let excludes: HashSet<&str> = plan["exclude"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();

                if builtin.runtime == BuiltinRuntime::Llm || COZY_LLAMA_CLASSES.contains(&class) {
                    assert!(
                        default_enc.starts_with("ggml."),
                        "{} cozy-llama recipe {rname} (class {class}) must use ggml.* default encoding, got {default_enc:?}",
                        builtin.package
                    );
                    assert!(
                        !FORBIDDEN_LLM_SCHEMES.contains(&default_enc),
                        "{} cozy-llama recipe {rname} must not use {default_enc:?}",
                        builtin.package
                    );
                    for ov in overrides {
                        let ov_enc = ov["encoding"].as_str().unwrap_or_default();
                        assert!(
                            ov_enc.starts_with("ggml."),
                            "{} cozy-llama recipe {rname} override must use ggml.*, got {ov_enc:?}",
                            builtin.package
                        );
                    }
                    assert!(
                        matches!(lane, "q8_0" | "q4_k" | "q5_k" | "q6_k"),
                        "{} cozy-llama recipe {rname} must target a ggml lane, got {lane:?}",
                        builtin.package
                    );
                    for inc in includes {
                        let pat = inc.as_str().unwrap_or_default();
                        assert!(
                            !pat.contains(".visual."),
                            "{} cozy-llama recipe {rname} must not quantize vision tower pattern {pat:?}",
                            builtin.package
                        );
                    }
                    for required_exclude in [
                        "*visual.*",
                        "*embed_vision.*",
                        "*embed_audio.*",
                        "*mlp.gate.weight",
                    ] {
                        assert!(
                            excludes.contains(required_exclude),
                            "{} cozy-llama recipe {rname} missing exclude {required_exclude:?}",
                            builtin.package
                        );
                    }
                } else if builtin.package != "_/sdxl" {
                    // Mixed Strassen DiT + cozy-llama text_encoder/prompt_upsampler checkpoints
                    // must override every cozy-llama component to native ggml.q8_0/ggml.q4_k
                    // while keeping Strassen transformer/connectors recipes intact.
                    let comps: HashSet<&str> = plan["components"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .collect();
                    for llm_comp in ["text_encoder", "prompt_upsampler"] {
                        if comps.contains(llm_comp) {
                            let expected_pat = format!("{llm_comp}.*");
                            let has_ggml_override = overrides.iter().any(|ov| {
                                ov["pattern"].as_str() == Some(expected_pat.as_str())
                                    && ov["encoding"]
                                        .as_str()
                                        .is_some_and(|e| e.starts_with("ggml."))
                            });
                            assert!(
                                has_ggml_override,
                                "{} recipe {rname} includes cozy-llama component {llm_comp:?} without a ggml.* override for {expected_pat:?}",
                                builtin.package
                            );
                            assert!(
                                excludes.contains("*visual.*")
                                    && excludes.contains("*mlp.gate.weight"),
                                "{} recipe {rname} missing GGML safety excludes",
                                builtin.package
                            );
                        }
                    }
                }
            }
        }

        // Pure Strassen DiT/UNet/native-CUDA recipes remain intact.
        for pkg in ["qwen3", "qwen3.5", "qwen3.6"] {
            let doc = find(pkg).expect("qwen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            assert_eq!(
                lanes,
                HashSet::from(["q8_0", "q4_k"]),
                "{pkg} lanes mismatch"
            );
        }
        for (pkg, expected_lanes) in [
            ("hidream-o1", &["bf16", "int8"][..]),
            ("hunyuan-image-3", &["int8", "nvfp4", "w4a8"][..]),
            ("ideogram-4-6", &["int8", "fp8"][..]),
            ("sdxl", &["fp8", "int8", "w4a8"][..]),
        ] {
            let doc = find(pkg).expect("strassen builtin").interface_value();
            let lanes: HashSet<&str> = doc["recipes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["lane"].as_str())
                .collect();
            for lane in expected_lanes {
                assert!(
                    lanes.contains(*lane),
                    "{pkg} Strassen recipe lane {lane:?} must stay intact"
                );
            }
        }
    }

    #[test]
    fn force_bf16_components_are_not_quantized_in_builtin_recipes() {
        let ph3 = find("p-h3-image").expect("p-h3-image builtin");
        let ph3_doc: serde_json::Value =
            serde_json::from_str(ph3.interface_json).expect("valid p-h3-image.json");
        let ph3_gen = ph3_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("p-h3-image/generate");
        let ph3_exp = ph3_gen["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["path"] == "generate.models.expander")
            .expect("p-h3-image/generate missing expander slot");
        assert_eq!(ph3_exp["on_demand"], true);
        assert_eq!(ph3_exp["needs"], "request.prompt_upsampling == true");
        assert_eq!(ph3_exp["components"], serde_json::json!(["prompt_upsampler"]));

        let f3 = find("flux.3-klein").expect("flux.3-klein builtin");
        let f3_doc: serde_json::Value =
            serde_json::from_str(f3.interface_json).expect("valid flux.3-klein.json");
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = f3_doc["entrypoints"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            let exp_path = format!("{ep_name}.models.expander");
            let slot = ep["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == exp_path)
                .unwrap_or_else(|| panic!("flux.3-klein/{ep_name} missing expander slot"));
            assert_eq!(slot["on_demand"], true);
            assert_eq!(slot["needs"], "request.prompt_upsampling == true");
            assert_eq!(
                slot["default"],
                "black-forest-labs/flux-3-klein-upsampler@0.2.0"
            );
        }

        let k6 = find("kandinsky-6").expect("kandinsky-6 builtin");
        let k6_doc: serde_json::Value =
            serde_json::from_str(k6.interface_json).expect("valid kandinsky-6.json");
        let k6_gen = k6_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("kandinsky-6/generate");
        assert_eq!(k6_gen["models"][0]["loras"], serde_json::json!(["transformer"]));
        assert_eq!(k6_gen["invocable"]["defaults"]["request/expand_prompts"], false);
        let k6_up = k6_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "upscale")
            .expect("kandinsky-6/upscale");
        assert_eq!(
            k6_up["models"][0]["default"],
            "kandinskylab/kandinsky-6.0-vsr-2.0-distilled2steps@0.1.0"
        );
        assert_eq!(
            k6_up["invocable"]["defaults"]["request/resolution_scale"],
            2.25
        );
        for recipe in ph3_doc["recipes"].as_array().expect("recipes array") {
            let comps = recipe["plan"]["components"]
                .as_array()
                .expect("plan.components");
            assert!(
                !comps.iter().any(|c| c == "vae"),
                "p-h3-image recipe {} must not quantize force_bf16 vae",
                recipe["name"]
            );
            if let Some(include) = recipe["plan"]["include"].as_array() {
                assert!(
                    !include
                        .iter()
                        .filter_map(|p| p.as_str())
                        .any(|p| p.starts_with("vae.")),
                    "p-h3-image recipe {} must not include vae patterns",
                    recipe["name"]
                );
            }
        }
        assert_eq!(ph3.interface().recipes.len(), 3);

        let sdxl = find("sdxl").expect("sdxl builtin");
        let sdxl_doc: serde_json::Value =
            serde_json::from_str(sdxl.interface_json).expect("valid sdxl.json");
        for recipe in sdxl_doc["recipes"].as_array().expect("recipes array") {
            let comps = recipe["plan"]["components"]
                .as_array()
                .expect("plan.components");
            assert!(
                !comps
                    .iter()
                    .any(|c| c == "text_encoder" || c == "text_encoder_2"),
                "sdxl recipe {} must not quantize force_bf16 CLIP encoders",
                recipe["name"]
            );
            if let Some(include) = recipe["plan"]["include"].as_array() {
                assert!(
                    !include.iter().filter_map(|p| p.as_str()).any(|p| {
                        p.starts_with("text_encoder.") || p.starts_with("text_encoder_2.")
                    }),
                    "sdxl recipe {} must not include CLIP patterns",
                    recipe["name"]
                );
            }
        }
        assert_eq!(sdxl.interface().recipes.len(), 3);

        let h3 = find("minimax-h3").expect("minimax-h3 builtin");
        let h3_doc: serde_json::Value =
            serde_json::from_str(h3.interface_json).expect("valid minimax-h3.json");
        assert!(
            !h3_doc["recipes"]
                .as_array()
                .expect("recipes array")
                .iter()
                .any(|r| r["name"] == "upscaler_int8"),
            "minimax-h3 must not declare upscaler_int8 recipe for force_bf16 Conv3d upscaler"
        );
        assert_eq!(h3.interface().recipes.len(), 6);
    }

    #[test]
    fn qwen_llm_builtins_expose_optional_schema_field_on_ask() {
        for pkg in ["qwen4", "qwen3.6", "qwen3.5", "qwen3"] {
            let builtin = find(pkg).expect("qwen builtin");
            let interface = builtin.interface();
            let ask = interface
                .callables
                .iter()
                .find(|c| c.name == "ask")
                .unwrap_or_else(|| panic!("{pkg} missing ask entrypoint"));
            let schema_field = ask
                .field("schema")
                .unwrap_or_else(|| panic!("{pkg}/ask missing optional `schema` field"));
            assert_eq!(schema_field.wire, crate::interface::Wire::Optional);
            assert_eq!(schema_field.default, Some(serde_json::Value::Null));
            assert!(
                ask.result.fields.iter().any(|f| f.name == "texts"),
                "{pkg}/ask must preserve `texts` result field"
            );
        }
    }

    #[test]
    fn runtime_wiring_audit_builtins_expose_loras_masks_regions_camera_and_relayvsr_ratios() {
        // 1. FLUX.2 enables `transformer` LoRAs on all generation/edit/upscale entrypoints.
        let flux2 = find("flux-2").expect("flux-2 builtin");
        let flux2_iface = flux2.interface();
        assert!(flux2_iface.unavailable.is_empty());
        for ep_name in ["generate", "generate_turbo", "image", "upscale"] {
            let c = flux2_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("flux-2 missing {ep_name}"));
            let slot = c
                .models
                .iter()
                .find(|s| s.class == "Flux2")
                .unwrap_or_else(|| panic!("flux-2/{ep_name} missing Flux2 slot"));
            assert_eq!(
                slot.loras.as_deref(),
                Some(&["transformer".to_owned()][..]),
                "flux-2/{ep_name} must declare transformer LoRA support"
            );
        }

        // 2. Hy-Nomas exposes `camera_extrinsics` and `camera_wasd` alongside `transformer` LoRAs.
        let nomas = find("hy-nomas").expect("hy-nomas builtin");
        let nomas_iface = nomas.interface();
        assert!(nomas_iface.unavailable.is_empty());
        let nomas_gen = nomas_iface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .expect("hy-nomas/generate");
        assert!(nomas_gen.field("camera_extrinsics").is_some());
        assert!(nomas_gen.field("camera_wasd").is_some());
        assert_eq!(
            nomas_gen.models[0].loras.as_deref(),
            Some(&["transformer".to_owned()][..])
        );

        // 3. FLUX.3 Klein exposes `boxes`, `regions`, and `prompt_drafting` on generate/turbo/image.
        let klein = find("flux.3-klein").expect("flux.3-klein builtin");
        let klein_iface = klein.interface();
        assert!(klein_iface.unavailable.is_empty());
        for ep_name in ["generate", "generate_turbo", "image"] {
            let c = klein_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("flux.3-klein missing {ep_name}"));
            assert!(c.field("boxes").is_some(), "flux.3-klein/{ep_name} missing boxes");
            assert!(c.field("regions").is_some(), "flux.3-klein/{ep_name} missing regions");
            assert!(
                c.field("prompt_drafting").is_some(),
                "flux.3-klein/{ep_name} missing prompt_drafting"
            );
        }

        // 4. Fibo 2, Ideogram 4.6, Anima, Krea 2 expose optional `mask`.
        for (pkg, eps) in [
            ("fibo-2", &["generate", "generate_turbo", "image"][..]),
            ("ideogram-4-6", &["generate", "image"][..]),
            ("anima", &["generate", "image"][..]),
            ("krea-2", &["generate", "generate_turbo", "image"][..]),
        ] {
            let b = find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}"));
            let iface = b.interface();
            assert!(iface.unavailable.is_empty(), "{pkg} has unavailable callables");
            for ep_name in eps {
                let c = iface
                    .callables
                    .iter()
                    .find(|c| c.name == *ep_name)
                    .unwrap_or_else(|| panic!("{pkg} missing {ep_name}"));
                let mask = c
                    .field("mask")
                    .unwrap_or_else(|| panic!("{pkg}/{ep_name} missing mask field"));
                assert_eq!(mask.wire, crate::interface::Wire::Optional);
                assert_eq!(mask.default, Some(serde_json::Value::Null));
            }
        }

        // 5. Ideogram 4.6 `image` supports up to 16 MP; MOSS-Image `image` exposes `regions` + 4 MP;
        //    Krea 2 `image` exposes `control` with active CEL `needs`.
        let ideo_doc = find("ideogram-4-6").unwrap().interface_value();
        let ideo_img = ideo_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        let ideo_mp = ideo_img["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .unwrap();
        assert_eq!(
            ideo_mp["type"],
            serde_json::json!({ "literal": [1, 2, 4, 8, 16] })
        );

        let moss_doc = find("moss-image").unwrap().interface_value();
        let moss_img = moss_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        let moss_mp = moss_img["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "megapixels")
            .unwrap();
        assert_eq!(moss_mp["type"], serde_json::json!({ "literal": [1, 2, 4] }));
        assert!(
            moss_img["request"]["fields"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f["name"] == "regions")
        );

        let krea_doc = find("krea-2").unwrap().interface_value();
        let krea_img = krea_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "image")
            .unwrap();
        for fname in ["image", "denoise", "control", "mask"] {
            assert!(
                krea_img["request"]["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|f| f["name"] == fname),
                "krea-2/image missing {fname}"
            );
        }
        for kind in ["depth", "pose", "lineart", "inpaint"] {
            let slot = krea_img["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["path"] == format!("image.models.{kind}"))
                .unwrap();
            assert_ne!(
                slot["needs"].as_str(),
                Some("false"),
                "krea-2/image {kind} slot must have active CEL needs"
            );
        }

        // 6. RelayVSR relaxes `aspect_ratio` from `allowed: ["16:9"]` to range 0.25..=4.
        let rvsr_doc = find("relayvsr").unwrap().interface_value();
        let rvsr_up = rvsr_doc["entrypoints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "upscale")
            .unwrap();
        let ar = rvsr_up["request"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "aspect_ratio")
            .unwrap();
        assert!(ar["extra"]["ratios"].get("allowed").is_none());
        assert_eq!(ar["extra"]["ratios"]["min"], serde_json::json!(0.25));
        assert_eq!(ar["extra"]["ratios"]["max"], serde_json::json!(4));
    }

    #[test]
    fn ltx25_builtin_exposes_loras_keyframes_a2vid_ic_lora_4k_dfr_and_prompt_upsampling() {
        let builtin = find("ltx-2.5").expect("ltx-2.5 builtin");
        let parsed: serde_json::Value =
            serde_json::from_str(builtin.interface_json).expect("valid ltx-2.5.json");
        let entrypoints = parsed["entrypoints"].as_array().expect("entrypoints array");

        for ep_name in ["generate", "retake"] {
            let ep = entrypoints
                .iter()
                .find(|e| e["name"] == ep_name)
                .unwrap_or_else(|| panic!("missing entrypoint {ep_name}"));
            let models = ep["models"].as_array().unwrap();
            let model = models
                .iter()
                .find(|m| m["class"] == "Ltx25")
                .unwrap_or_else(|| panic!("{ep_name} missing Ltx25 model slot"));
            assert_eq!(model["loras"], serde_json::json!(["transformer"]));
            for companion in ["face_detector", "face_embedder", "face_swapper"] {
                let forbidden_path = format!("{ep_name}.models.{companion}");
                assert!(
                    !models.iter().any(|m| m["path"] == forbidden_path),
                    "{ep_name} must not duplicate face_identity slot {forbidden_path}"
                );
            }
        }

        let generate_ep = entrypoints
            .iter()
            .find(|e| e["name"] == "generate")
            .expect("generate entrypoint");
        let fields = generate_ep["request"]["fields"]
            .as_array()
            .expect("fields array");
        for name in [
            "last_frame",
            "audio_input",
            "video_input",
            "dfr",
            "prompt_upsampling",
        ] {
            assert!(
                fields.iter().any(|f| f["name"] == name),
                "ltx-2.5 generate missing field {name}"
            );
        }
        let res_field = fields
            .iter()
            .find(|f| f["name"] == "resolution")
            .expect("resolution field");
        assert_eq!(
            res_field["type"]["literal"],
            serde_json::json!(["720p", "1080p", "4k"])
        );
        assert_eq!(generate_ep["invocable"]["defaults"]["request/dfr"], false);
        assert_eq!(
            generate_ep["invocable"]["defaults"]["request/prompt_upsampling"],
            false
        );
        // Ensure full `Interface` parser accepts the updated builtin cleanly.
        let iface = builtin.interface();
        assert!(iface.callables.iter().any(|c| c.name == "generate"));
    }

    #[test]
    fn rgba_transparency_and_matting_builtins_expose_expected_fields() {
        // 1. birefnet exposes optional `output_mode` ("rgba"|"white"|"mask") + `output_format`.
        let biref = find("birefnet").expect("birefnet builtin");
        let biref_iface = biref.interface();
        let rb = biref_iface
            .callables
            .iter()
            .find(|c| c.name == "remove_background")
            .expect("birefnet/remove_background");
        assert!(rb.field("output_mode").is_some());
        assert!(rb.field("output_format").is_some());

        // 2. qwen-image-2 exposes optional `transparent: bool` on generate / generate_turbo / image.
        let qwen = find("qwen-image-2").expect("qwen-image-2 builtin");
        let qwen_iface = qwen.interface();
        for ep_name in ["generate", "generate_turbo", "image"] {
            let ep = qwen_iface
                .callables
                .iter()
                .find(|c| c.name == ep_name)
                .unwrap_or_else(|| panic!("qwen-image-2 missing {ep_name}"));
            let field = ep
                .field("transparent")
                .unwrap_or_else(|| panic!("qwen-image-2/{ep_name} missing transparent field"));
            assert_eq!(field.default, Some(serde_json::Value::Bool(false)));
        }

        // 3. rmbg-3 builtin resolves by name/aliases/app and shares Fibo-2 family.
        let rmbg3 = find("rmbg-3").expect("rmbg-3 builtin");
        assert_eq!(rmbg3.package, "_/rmbg-3");
        assert_eq!(rmbg3.application, "rmbg_3:app");
        assert_eq!(rmbg3.model_family, Some("fibo-2"));
        for alias in ["rmbg3", "rmbg-3.0", "fibo-edit-rmbg"] {
            assert_eq!(find(alias).map(|b| b.package), Some("_/rmbg-3"));
        }
        assert_eq!(
            find_by_application("rmbg_3:app").map(|b| b.package),
            Some("_/rmbg-3")
        );
        let rmbg3_tool = tool_of("rmbg-3/remove_background").expect("rmbg-3 tool");
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "image"));
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "output_mode"));
        assert!(rmbg3_tool.fields.iter().any(|f| f.field == "output_format"));
    }
}
