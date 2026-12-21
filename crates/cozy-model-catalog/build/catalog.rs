use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    module: String,
    id: String,
    aliases: Vec<String>,
    release: String,
    revision: u64,
    updated_at: String,
    title: String,
    summary: String,
    runtime: Runtime,
    family: String,
    application: String,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "snake_case")]
enum Runtime {
    Strassen,
    NativeLlm,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requirements {
    parallel_degrees: Vec<usize>,
    canvas: Option<Canvas>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Canvas {
    grid: u32,
    min_side: u32,
    max_side: u32,
    max_mp: f64,
    default_mp: f64,
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    println!("cargo:rerun-if-changed={}", path.display());
    let text = fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    toml::from_str(&text).map_err(|err| format!("{}: {err}", path.display()))
}

fn declaration(dir: &Path, conversions: &Path) -> Result<(String, String), String> {
    let Package {
        module,
        id,
        aliases,
        release,
        revision,
        updated_at,
        title,
        summary,
        runtime,
        family,
        application,
    } = read(&dir.join("model.toml"))?;
    let Requirements {
        parallel_degrees,
        canvas,
    } = read(&dir.join("requirements.toml"))?;
    if parallel_degrees.is_empty() || parallel_degrees.contains(&0) {
        return Err(format!(
            "{id}: parallel_degrees must contain positive degrees"
        ));
    }
    let canvas = match canvas {
        None => "None".to_owned(),
        Some(Canvas {
            grid,
            min_side,
            max_side,
            max_mp,
            default_mp,
        }) => {
            if grid == 0
                || min_side == 0
                || min_side > max_side
                || !(0.0 < default_mp && default_mp <= max_mp && max_mp.is_finite())
            {
                return Err(format!("{id}: invalid canvas bounds"));
            }
            format!(
                "Some(cozy_plugin_spec::CanvasPolicy {{
                grid: {grid}, min_side: {min_side}, max_side: {max_side},
                max_mp: {max_mp:?}, default_mp: {default_mp:?}
            }})"
            )
        }
    };
    let source = dir.join("src/catalog.rs");
    if !source.is_file() {
        return Err(format!("missing {}", source.display()));
    }
    // Preserve the original package surface without requiring model authors to ship recipes.
    let path = conversions.join(format!("{module}.rs"));
    let (conversion_module, entrypoints, recipes) = if path.is_file() {
        (
            format!("#[path = {path:?}] mod conversion;"),
            "&crate::with_conversion::<{ ENTRYPOINTS.len() + 1 }>(ENTRYPOINTS, conversion::POSITION, conversion::QUANTIZE)",
            "conversion::RECIPES",
        )
    } else {
        (String::new(), "ENTRYPOINTS", "&[]")
    };
    // Only the checked module identifier goes into Rust syntax. Strings use escaped literals.
    let body = format!(
        r#"
        pub mod {module} {{
            include!({source:?});
            {conversion_module}
            pub const SPEC: crate::ModelSpec = crate::ModelSpec {{
                id: {id:?}, aliases: &{aliases:?}, release: {release:?}, revision: {revision},
                updated_at: {updated_at:?}, title: {title:?}, summary: {summary:?},
                runtime: crate::RuntimeKind::{runtime:?}, family: {family:?}, application: {application:?},
                parallel_degrees: &{parallel_degrees:?}, canvas: {canvas},
                entrypoints: {entrypoints}, slots: SLOTS, prompting: PROMPTING,
                prompting_profiles: PROMPTING_PROFILES, recipes: {recipes}, retired_fields: RETIRED_FIELDS,
            }};
        }}
    "#
    );
    Ok((module, body))
}

fn insert(
    modules: &mut BTreeMap<String, String>,
    name: String,
    body: String,
) -> Result<(), String> {
    if !name.starts_with(|c: char| c.is_ascii_lowercase())
        || !name
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c == b'_' || c.is_ascii_digit())
    {
        return Err(format!("invalid catalog module {name:?}"));
    }
    if modules.insert(name.clone(), body).is_some() {
        return Err(format!("duplicate catalog module {name}"));
    }
    Ok(())
}

pub(crate) fn generate(root: &Path) -> Result<String, String> {
    let mut modules = BTreeMap::new();
    // Remove this loop with the last centrally declared package.
    let legacy = root.join("src/models");
    println!("cargo:rerun-if-changed={}", legacy.display());
    for entry in fs::read_dir(&legacy).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|ext| ext == "rs") {
            let name = path.file_stem().unwrap().to_string_lossy();
            insert(
                &mut modules,
                name.to_string(),
                format!("#[path = {path:?}] pub mod {name};"),
            )?;
        }
    }

    // Watch membership and opt-ins, never the implementation trees. A new workspace member
    // or a change to a model's Cargo.toml invalidates discovery on incremental builds.
    let workspace = root.join("../..");
    let conversions = workspace.join("recipes/quantization");
    println!("cargo:rerun-if-changed={}", conversions.display());
    let manifest: toml::Value = read(&workspace.join("Cargo.toml"))?;
    let members = manifest["workspace"]["members"]
        .as_array()
        .ok_or("expected workspace.members")?;
    for member in members {
        let path = member.as_str().ok_or("expected a workspace member path")?;
        if !path.starts_with("crates/models/") {
            continue;
        }
        let dir = workspace.join(path);
        let cargo: toml::Value = read(&dir.join("Cargo.toml"))?;
        let opt_in = cargo["package"]
            .get("metadata")
            .and_then(|m| m.get("cozy"))
            .and_then(|m| m.get("catalog"));
        match opt_in {
            Some(toml::Value::Boolean(true)) => {
                let (name, body) = declaration(&dir, &conversions)?;
                insert(&mut modules, name, body)?;
            }
            Some(_) => {
                return Err(format!(
                    "{path}: expected package.metadata.cozy.catalog = true"
                ));
            }
            None => {}
        }
    }

    let mut source = String::from("pub mod models {\n");
    for body in modules.values() {
        source.push_str(body);
        source.push('\n');
    }
    source.push_str("}\npub const CATALOG: &[&ModelSpec] = &ordered([\n");
    for name in modules.keys() {
        source.push_str(&format!("    &models::{name}::SPEC,\n"));
    }
    source.push_str("]);\n");
    Ok(source)
}
