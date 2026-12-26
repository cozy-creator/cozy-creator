//! Deterministic Rust, TypeScript, and Python typed model stub generator from
//! `cozy_model_catalog::ALL_SPECS` (`cr-405`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod naming;
mod python;
mod rust_gen;
mod rust_sdk;
mod schema;
pub mod timers_and_env;
mod ts;

use std::fs;
use std::path::{Path, PathBuf};

use cozy_model_catalog::ALL_SPECS;
use cozy_plugin_spec::ModelSpec;

/// Relative path to the generated TypeScript SDK model stubs.
pub const TS_OUTPUT_PATH: &str = "sdk/ts/src/models.gen.ts";
/// Relative path to the generated Python SDK model stubs.
pub const PYTHON_OUTPUT_PATH: &str = "sdk/python/src/cozy/models.py";
/// Relative path to the generated Rust catalog target constants.
pub const RUST_OUTPUT_PATH: &str = "crates/cozy-model-catalog/src/targets.gen.rs";
/// Relative path to the generated Rust SDK typed model request structs and `CozyModels` client.
pub const RUST_SDK_OUTPUT_PATH: &str = "crates/cozy-sdk/src/models.gen.rs";

/// One deterministically generated file relative to the repository root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedFile {
    pub relative_path: &'static str,
    pub content: String,
}

/// One file that drifted or is missing during `--check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriftItem {
    pub path: PathBuf,
    pub reason: String,
}

/// Generate all Rust, TypeScript, and Python model stub files from [`ALL_SPECS`].
pub fn generate_all() -> Result<Vec<GeneratedFile>, String> {
    generate_all_for(ALL_SPECS)
}

/// Generate all model stub files from an explicit slice of [`ModelSpec`]s.
pub fn generate_all_for(specs: &[&'static ModelSpec]) -> Result<Vec<GeneratedFile>, String> {
    Ok(vec![
        GeneratedFile {
            relative_path: TS_OUTPUT_PATH,
            content: ts::generate(specs)?,
        },
        GeneratedFile {
            relative_path: PYTHON_OUTPUT_PATH,
            content: python::generate(specs)?,
        },
        GeneratedFile {
            relative_path: RUST_OUTPUT_PATH,
            content: rust_gen::generate(specs)?,
        },
        GeneratedFile {
            relative_path: RUST_SDK_OUTPUT_PATH,
            content: rust_sdk::generate(specs)?,
        },
    ])
}

/// Write all generated files under `repo_root`, returning the written absolute paths.
pub fn write_all(repo_root: &Path) -> Result<Vec<PathBuf>, String> {
    let files = generate_all()?;
    let mut written = Vec::with_capacity(files.len());
    for file in files {
        let dest = repo_root.join(file.relative_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
        fs::write(&dest, file.content.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", dest.display()))?;
        written.push(dest);
    }
    Ok(written)
}

/// Verify every generated file under `repo_root` matches byte-for-byte.
///
/// Returns `Ok(())` when all files match exactly, or `Err(drift_items)` listing every
/// missing or drifted path.
pub fn check_all(repo_root: &Path) -> Result<Vec<PathBuf>, Vec<DriftItem>> {
    let files = generate_all().map_err(|reason| {
        vec![DriftItem {
            path: repo_root.to_path_buf(),
            reason,
        }]
    })?;

    let mut checked = Vec::with_capacity(files.len());
    let mut drift = Vec::new();
    for file in files {
        let dest = repo_root.join(file.relative_path);
        match fs::read(&dest) {
            Ok(existing) if existing == file.content.as_bytes() => {
                checked.push(dest);
            }
            Ok(existing) => {
                let reason = first_diff_summary(&existing, file.content.as_bytes());
                drift.push(DriftItem { path: dest, reason });
            }
            Err(e) => {
                drift.push(DriftItem {
                    path: dest,
                    reason: format!("missing or unreadable ({e})"),
                });
            }
        }
    }

    if drift.is_empty() {
        Ok(checked)
    } else {
        Err(drift)
    }
}

fn first_diff_summary(actual: &[u8], expected: &[u8]) -> String {
    let actual_text = String::from_utf8_lossy(actual);
    let expected_text = String::from_utf8_lossy(expected);
    let mut actual_lines = actual_text.lines();
    let mut expected_lines = expected_text.lines();
    let mut line_no = 1usize;
    loop {
        match (actual_lines.next(), expected_lines.next()) {
            (Some(a), Some(e)) if a == e => line_no += 1,
            (a, e) => {
                return format!(
                    "differs at line {line_no} (actual {} bytes, expected {} bytes; on-disk: {:?}, expected: {:?})",
                    actual.len(),
                    expected.len(),
                    a.unwrap_or("<EOF>"),
                    e.unwrap_or("<EOF>"),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::naming::{
        canonical_target, request_type_name, short_package_id, sorted_entrypoints, sorted_specs,
        target_const_name, to_snake_case,
    };

    #[test]
    fn generates_every_model_with_unique_identifiers() {
        let specs = sorted_specs(ALL_SPECS);
        assert_eq!(specs.len(), ALL_SPECS.len());

        let mut targets = HashSet::new();
        let mut req_names = HashSet::new();
        let mut const_names = HashSet::new();
        let mut mod_names = HashSet::new();

        for spec in &specs {
            let pkg = short_package_id(spec);
            assert!(
                mod_names.insert(to_snake_case(pkg)),
                "duplicate module name for {pkg}",
            );
            for ep in sorted_entrypoints(spec) {
                let target = canonical_target(spec, ep);
                assert!(targets.insert(target.clone()), "duplicate target {target}");
                let req = request_type_name(spec, ep);
                assert!(
                    req_names.insert(req.clone()),
                    "duplicate request type name {req}",
                );
                let cst = target_const_name(spec, ep);
                assert!(
                    const_names.insert(cst.clone()),
                    "duplicate constant name {cst}",
                );
            }
        }
    }

    #[test]
    fn output_is_deterministic_and_contains_expected_typed_stubs() {
        let first = generate_all().expect("first codegen pass");
        let second = generate_all().expect("second codegen pass");
        assert_eq!(first, second, "codegen output must be byte-deterministic");
        assert_eq!(first.len(), 4);

        let ts = &first[0].content;
        assert!(ts.starts_with(
            "// AUTO-GENERATED by cozy-codegen from cozy-model-catalog ALL_SPECS. DO NOT EDIT."
        ));
        for expected in [
            "export type ModelMediaInput = ScopedArtifact | ArtifactRef | LocalFile | Uint8Array | string;",
            "export type ModelTarget =",
            "\"flux.3-klein/image\"",
            "\"qwen-image-2/image\"",
            "\"minimax-h3/generate\"",
            "\"seedvr2/upscale_image\"",
            "\"qwen4/ask\"",
            "export interface Flux3KleinImageRequest",
            "export interface QwenImage2ImageRequest",
            "export interface MinimaxH3GenerateRequest",
            "export interface Seedvr2UpscaleImageRequest",
            "export interface Qwen4AskRequest",
            "export const MODEL_SPECS:",
            "export interface CozyModels",
            "export function createModels(",
        ] {
            assert!(ts.contains(expected), "TS output missing `{expected}`");
        }
        assert!(!ts.contains("seedvr/upscale"));

        let py = &first[1].content;
        assert!(py.starts_with(
            "# AUTO-GENERATED by cozy-codegen from cozy-model-catalog ALL_SPECS. DO NOT EDIT."
        ));
        for expected in [
            "from __future__ import annotations",
            "from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypedDict",
            "MediaInput: TypeAlias = ScopedArtifact | ArtifactRef | Path | os.PathLike[str] | str",
            "ModelTarget: TypeAlias = Literal[",
            "FLUX_3_KLEIN_IMAGE: Final[Literal[\"flux.3-klein/image\"]] = \"flux.3-klein/image\"",
            "SEEDVR2_UPSCALE_IMAGE: Final[Literal[\"seedvr2/upscale_image\"]] = \"seedvr2/upscale_image\"",
            "class Flux3KleinImageRequest(TypedDict, total=False):",
            "class QwenImage2ImageRequest(TypedDict, total=False):",
            "class MinimaxH3GenerateRequest(TypedDict, total=False):",
            "class Seedvr2UpscaleImageRequest(TypedDict, total=False):",
            "class Qwen4AskRequest(TypedDict, total=False):",
            "class CozyModels:",
            "def create_models(client: CozyClient) -> CozyModels:",
            "ALL_TARGETS: Final[tuple[ModelTarget, ...]] =",
        ] {
            assert!(py.contains(expected), "Python output missing `{expected}`");
        }
        assert!(
            !py.contains("Any"),
            "Python output must not emit explicit `Any` (mypy disallow_any_explicit)"
        );
        assert!(
            !py.contains("Literal[2, 2.25, 4]"),
            "Python output must not put floats inside typing.Literal"
        );
        assert!(!py.contains("seedvr/upscale"));
        // The key requests had once (`stays`), not the word in a summary.
        assert!(!py.contains("\"stays\"") && !py.contains("stays:"));

        let rs = &first[2].content;
        assert!(rs.starts_with(
            "// AUTO-GENERATED by cozy-codegen from cozy-model-catalog ALL_SPECS. DO NOT EDIT."
        ));
        for expected in [
            "pub const ALL_TARGETS: &[&str] = &[",
            "pub const ALL_TARGET_SPECS: &[TargetSpec] = &[",
            "pub mod flux_3_klein {",
            "pub const IMAGE: &str = \"flux.3-klein/image\";",
            "pub mod seedvr2 {",
            "pub const UPSCALE_IMAGE: &str = \"seedvr2/upscale_image\";",
            "pub mod qwen4 {",
            "pub const ASK: &str = \"qwen4/ask\";",
        ] {
            assert!(rs.contains(expected), "Rust output missing `{expected}`");
        }
        assert!(!rs.contains("seedvr/upscale"));

        let rs_sdk = &first[3].content;
        assert!(rs_sdk.starts_with(
            "// AUTO-GENERATED by cozy-codegen from cozy-model-catalog ALL_SPECS. DO NOT EDIT."
        ));
        for expected in [
            "pub const ALL_TARGETS: &[&str] = &[",
            "pub struct Flux3KleinImageRequest {",
            "pub struct Seedvr2UpscaleImageRequest {",
            "pub struct Qwen4AskRequest {",
            "impl ModelRequest for Flux3KleinImageRequest {",
            "pub struct CozyModels<'a> {",
            "pub fn flux_3_klein(&self) -> Flux3KleinModels<'a> {",
            "pub fn seedvr2(&self) -> Seedvr2Models<'a> {",
        ] {
            assert!(
                rs_sdk.contains(expected),
                "Rust SDK output missing `{expected}`"
            );
        }
        assert!(!rs_sdk.contains("seedvr/upscale"));
    }

    #[test]
    fn write_and_check_detect_byte_for_byte_drift() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("cozy-codegen-test-{nanos}"));
        fs::create_dir_all(&tmp).expect("create temp dir");

        let written = write_all(&tmp).expect("write_all succeeds");
        assert_eq!(written.len(), 4);
        let checked = check_all(&tmp).expect("check_all passes after write_all");
        assert_eq!(checked.len(), 4);

        // Introduce single-byte drift in the TS file and verify check_all reports its exact path.
        let ts_path = tmp.join(TS_OUTPUT_PATH);
        let mut drifted = fs::read_to_string(&ts_path).expect("read ts");
        drifted.push_str("// drift\n");
        fs::write(&ts_path, drifted).expect("write drift");

        let err = check_all(&tmp).expect_err("check_all must fail on drift");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].path, ts_path);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn model_choice_enums_emit_typed_ts_unions_and_python_literals() {
        use cozy_plugin_spec::{
            EntrypointCapabilities, EntrypointSpec, ModelChoice, ModelInputs, OutputKind,
            PromptingSpec, RuntimeKind, entrypoint_spec,
        };

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ModelChoice)]
        enum DemoAudioMode {
            #[default]
            Original,
            Generate,
            Mute,
        }

        #[derive(Debug, PartialEq, ModelInputs)]
        #[cozy(entrypoint = "render", summary = "Demo choice codegen.")]
        struct DemoRenderInput {
            #[cozy(choice, default)]
            audio: DemoAudioMode,
            #[cozy(choice)]
            fallback_audio: Option<DemoAudioMode>,
            #[cozy(choice, default)]
            tracks: Vec<DemoAudioMode>,
            #[cozy(choice)]
            opt_tracks: Option<Vec<DemoAudioMode>>,
        }

        const DEMO_EPS: &[EntrypointSpec] = &[entrypoint_spec::<DemoRenderInput>(OutputKind::Video)];
        const DEMO_SPEC: ModelSpec = ModelSpec {
            id: "_/demo-choice",
            aliases: &[],
            title: "Demo Choice",
            summary: "Demo choice spec",
            runtime: RuntimeKind::Strassen,
            family: "demo-choice",
            application: "demo_choice:app",
            entrypoints: DEMO_EPS,
            slots: &[],
            parallel_degrees: &[1],
            canvas: None,
            prompting: PromptingSpec::NONE,
            prompt_guide: None,
            recipes: &[],
            retired_fields: &[],
            capabilities: EntrypointCapabilities::DEFAULT,
        };

        let files = generate_all_for(&[&DEMO_SPEC]).expect("codegen for ModelChoice spec");
        let ts = &files[0].content;
        for expected in [
            "audio?: \"original\" | \"generate\" | \"mute\";",
            "fallback_audio?: \"original\" | \"generate\" | \"mute\" | null;",
            "tracks?: Array<\"original\" | \"generate\" | \"mute\">;",
            "opt_tracks?: Array<\"original\" | \"generate\" | \"mute\"> | null;",
        ] {
            assert!(ts.contains(expected), "TS missing `{expected}`:\n{ts}");
        }

        let py = &files[1].content;
        for expected in [
            "audio: Literal[\"original\", \"generate\", \"mute\"]",
            "fallback_audio: Literal[\"original\", \"generate\", \"mute\"] | None",
            "tracks: Sequence[Literal[\"original\", \"generate\", \"mute\"]]",
            "opt_tracks: Sequence[Literal[\"original\", \"generate\", \"mute\"]] | None",
        ] {
            assert!(py.contains(expected), "Python missing `{expected}`:\n{py}");
        }

        let rs_sdk = &files[3].content;
        for expected in [
            "pub audio: Option<String>,",
            "pub fallback_audio: Option<String>,",
            "pub tracks: Option<Vec<String>>,",
            "pub opt_tracks: Option<Vec<String>>,",
        ] {
            assert!(
                rs_sdk.contains(expected),
                "Rust SDK missing `{expected}`:\n{rs_sdk}"
            );
        }
    }
}
