//! Exercise the actual catalog build step against a small workspace without a model library.
#![forbid(unsafe_code)]

#[path = "../build/catalog.rs"]
mod catalog;

use std::fs;
use std::path::Path;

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
        "[package]\nname='sample'\n[package.metadata.cozy]\ncatalog=true",
    )
    .unwrap();
    fs::write(sample.join("src/catalog.rs"), "").unwrap();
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
    assert!(!before.contains("mod conversion"));
    let recipes = dir.join("recipes/quantization");
    fs::create_dir_all(&recipes).unwrap();
    fs::write(recipes.join("sample.rs"), "").unwrap();
    let published = generate(dir).unwrap();
    assert!(published.contains("mod conversion"));
    assert!(published.contains("recipes: conversion::RECIPES"));
    fs::remove_file(recipes.join("sample.rs")).unwrap();
    assert_eq!(generate(dir).unwrap(), before);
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
    fs::remove_file(sample.join("src/catalog.rs")).unwrap();
    assert!(generate(dir).unwrap_err().contains("catalog.rs"));
    fs::write(sample.join("src/catalog.rs"), "").unwrap();
    fs::write(
        sample.join("Cargo.toml"),
        "[package]\nname='sample'\n[package.metadata.cozy]\ncatalog='wrong'",
    )
    .unwrap();
    assert!(generate(dir).is_err());
}

#[test]
fn a_model_needs_no_extra_toml() {
    let root = workspace();
    let dir = root.path();
    let sample = dir.join("crates/models/sample");
    assert!(!sample.join("model.toml").exists());
    assert!(!sample.join("requirements.toml").exists());
    let result = generate(dir).expect("Cargo and a typed declaration must suffice");
    assert!(result.contains("&models::sample::SPEC"));
    fs::write(
        sample.join("Cargo.toml"),
        "[package]\nname='other-name'\n[package.metadata.cozy]\ncatalog=true",
    )
    .unwrap();
    assert!(generate(dir).unwrap().contains("&models::other_name::SPEC"));
    fs::write(sample.join("Cargo.toml"), "[package]\nname='other-name'\n[package.metadata.cozy]\ncatalog=true\n[lib]\nname='stable_name'").unwrap();
    assert!(
        generate(dir)
            .unwrap()
            .contains("&models::stable_name::SPEC")
    );
}
