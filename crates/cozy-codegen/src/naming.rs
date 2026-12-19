//! Deterministic naming and ordering helpers shared across all codegen targets.

use cozy_plugin_spec::{EntrypointSpec, ModelSpec};

/// Canonical first-party short package name without any `_/` prefix
/// (e.g. `"_/flux.3-klein"` -> `"flux.3-klein"`).
pub(crate) fn short_package_id(spec: &ModelSpec) -> &str {
    spec.id.strip_prefix("_/").unwrap_or(spec.id)
}

/// Canonical `package/function` target string (e.g. `"flux.3-klein/image"`).
pub(crate) fn canonical_target(spec: &ModelSpec, ep: &EntrypointSpec) -> String {
    format!("{}/{}", short_package_id(spec), ep.name)
}

/// Return all model specs in deterministic lexicographical order by short package ID.
pub(crate) fn sorted_specs(specs: &[&'static ModelSpec]) -> Vec<&'static ModelSpec> {
    let mut ordered = specs.to_vec();
    ordered.sort_by(|a, b| short_package_id(a).cmp(short_package_id(b)));
    ordered
}

/// Return a model's entrypoints in deterministic lexicographical order by entrypoint name.
pub(crate) fn sorted_entrypoints(spec: &ModelSpec) -> Vec<&'static EntrypointSpec> {
    let mut ordered: Vec<&'static EntrypointSpec> = spec.entrypoints.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(b.name));
    ordered
}

/// Convert a package/entrypoint/field identifier into `PascalCase`.
///
/// Splits on non-alphanumeric separators (`.`, `-`, `_`, `/`, whitespace) and capitalizes
/// the leading character of each segment while preserving interior casing.
pub(crate) fn to_pascal_case(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for seg in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        if seg.is_empty() {
            continue;
        }
        let mut chars = seg.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.extend(chars);
        }
    }
    out
}

/// Convert a package/entrypoint identifier into `snake_case` (valid in Rust, TS, and Python).
pub(crate) fn to_snake_case(raw: &str) -> String {
    raw.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|seg| !seg.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("_")
}

/// Convert a package/entrypoint identifier into `SCREAMING_SNAKE_CASE`.
pub(crate) fn to_screaming_snake_case(raw: &str) -> String {
    to_snake_case(raw).to_ascii_uppercase()
}

/// Canonical typed request type name for `(spec, ep)`, e.g. `Flux3KleinImageRequest`.
pub(crate) fn request_type_name(spec: &ModelSpec, ep: &EntrypointSpec) -> String {
    format!(
        "{}{}Request",
        to_pascal_case(short_package_id(spec)),
        to_pascal_case(ep.name),
    )
}

/// Canonical `SCREAMING_SNAKE_CASE` constant name for `(spec, ep)`,
/// e.g. `FLUX_3_KLEIN_IMAGE`.
pub(crate) fn target_const_name(spec: &ModelSpec, ep: &EntrypointSpec) -> String {
    format!(
        "{}_{}",
        to_screaming_snake_case(short_package_id(spec)),
        to_screaming_snake_case(ep.name),
    )
}
