use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn read(path: &Path) -> Result<toml::Value, String> {
    println!("cargo:rerun-if-changed={}", path.display());
    let text = fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    toml::from_str(&text).map_err(|err| format!("{}: {err}", path.display()))
}

fn declaration(
    dir: &Path,
    cargo: &toml::Value,
    conversions: &Path,
) -> Result<(String, String), String> {
    let module = cargo
        .get("lib")
        .and_then(|lib| lib.get("name"))
        .or_else(|| cargo["package"].get("name"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("{}: missing package or library name", dir.display()))?
        .replace('-', "_");
    let source = dir.join("src/catalog.rs");
    if !source.is_file() {
        return Err(format!("missing {}", source.display()));
    }
    // Preserve the original package surface without requiring model authors to ship recipes.
    let path = conversions.join(format!("{module}.rs"));
    let (conversion_module, extra) = if path.is_file() {
        (
            format!("#[path = {path:?}] mod conversion;"),
            "entrypoints: &crate::with_conversion::<{ MODEL.entrypoints.len() + 1 }>(MODEL.entrypoints, conversion::POSITION, conversion::QUANTIZE), recipes: conversion::RECIPES,",
        )
    } else {
        (String::new(), "")
    };
    let body = format!(
        r#"
        pub mod {module} {{
            include!({source:?});
            {conversion_module}
            pub const SPEC: crate::ModelSpec = crate::checked(crate::ModelSpec {{ {extra} ..MODEL }});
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
                let (name, body) = declaration(&dir, &cargo, &conversions)?;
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
