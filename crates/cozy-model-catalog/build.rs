//! Compile package declarations into the metadata crate. No dependency on a model library.
#![forbid(unsafe_code)]

#[path = "build/catalog.rs"]
mod catalog;

fn main() {
    let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("catalog.rs");
    let source = catalog::generate(&root).unwrap_or_else(|err| panic!("model catalog: {err}"));
    std::fs::write(out, source).expect("write generated catalog");
}
