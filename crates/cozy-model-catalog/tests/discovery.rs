//! Exercise the actual catalog build step against a small workspace without a model library.
#![forbid(unsafe_code)]

#[path = "../build/catalog.rs"]
mod catalog;

use std::fs;
use std::path::Path;

const MODEL: &str = r#"
module = "sample"
id = "_/sample"
aliases = ["_/other-name"]
release = "1.0.0"
revision = 1
updated_at = "2026-12-20T00:00:00Z"
title = 'A "quoted" model'
summary = "sample"
runtime = "strassen"
family = "sample"
application = "sample:app"
"#;

fn workspace() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    fs::create_dir_all(dir.join("crates/catalog/src/models")).unwrap();
    fs::create_dir_all(dir.join("crates/models/sample/src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = ['crates/models/sample']",
    )
    .unwrap();
    let sample = dir.join("crates/models/sample");
    fs::write(
        sample.join("Cargo.toml"),
        "[package.metadata.cozy]\ncatalog = true",
    )
    .unwrap();
    fs::write(sample.join("src/catalog.rs"), "").unwrap();
    fs::write(sample.join("model.toml"), MODEL).unwrap();
    fs::write(sample.join("requirements.toml"), "parallel_degrees = [1]").unwrap();
    root
}

fn generate(dir: &Path) -> Result<String, String> {
    catalog::generate(&dir.join("crates/catalog"))
}

#[test]
fn only_explicit_members_contribute_public_models() {
    let root = workspace();
    let dir = root.path();
    let before = generate(dir).unwrap();
    assert_eq!(before.matches("&models::sample::SPEC").count(), 1);
    assert!(before.contains("recipes: &[]"));
    assert!(!before.contains("mod conversion"));
    let recipes = dir.join("recipes/quantization");
    fs::create_dir_all(&recipes).unwrap();
    fs::write(recipes.join("sample.rs"), "").unwrap();
    let published = generate(dir).unwrap();
    assert!(published.contains("mod conversion"));
    assert!(published.contains("recipes: conversion::RECIPES"));
    fs::remove_file(recipes.join("sample.rs")).unwrap();
    assert_eq!(generate(dir).unwrap(), before);
    assert!(before.contains(r#"title: "A \"quoted\" model""#));
    fs::write(dir.join("crates/models/sample/Cargo.toml"), "[package]").unwrap();
    assert!(!generate(dir).unwrap().contains("sample::SPEC"));
}

#[test]
fn migrating_a_package_requires_removing_the_central_copy() {
    let root = workspace();
    let dir = root.path();
    fs::write(dir.join("crates/catalog/src/models/sample.rs"), "").unwrap();
    assert!(
        generate(dir)
            .unwrap_err()
            .contains("duplicate catalog module sample")
    );
}

#[test]
fn missing_or_malformed_declarations_fail_before_compilation() {
    let root = workspace();
    let dir = root.path();
    let sample = dir.join("crates/models/sample");
    let requirements = sample.join("requirements.toml");
    for invalid in [
        "parallel_degrees = []",
        "parallel_degrees = [1, 0]",
        "parallel_degrees = [1]\nignored = 4",
        "parallel_degrees = [1]\n[canvas]\ngrid=0\nmin_side=1\nmax_side=16\nmax_mp=1.0\ndefault_mp=1.0",
        "parallel_degrees = [1]\n[canvas]\ngrid=8\nmin_side=1\nmax_side=16\nmax_mp=nan\ndefault_mp=1.0",
    ] {
        fs::write(&requirements, invalid).unwrap();
        assert!(generate(dir).is_err(), "{invalid}");
    }
    fs::remove_file(&requirements).unwrap();
    assert!(generate(dir).unwrap_err().contains("requirements.toml"));
    fs::write(requirements, "parallel_degrees = [1]").unwrap();
    fs::write(
        sample.join("model.toml"),
        MODEL.replace("sample", "bad-name"),
    )
    .unwrap();
    assert!(
        generate(dir)
            .unwrap_err()
            .contains("invalid catalog module")
    );
    fs::write(sample.join("model.toml"), MODEL).unwrap();
    fs::remove_file(sample.join("src/catalog.rs")).unwrap();
    assert!(generate(dir).unwrap_err().contains("catalog.rs"));
}
