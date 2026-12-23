//! Static package prompt templates bundled via [`cozy_plugin_spec::PackageAssetBundle`] (`cr-439`).

#![forbid(unsafe_code)]

use cozy_plugin_spec::{AssetEntry, PackageAssetBundle};

pub const PE_CONTENT_RULES: &str = include_str!("../assets/pe_content_rules.txt");
pub const PE_XHIGH_PREAMBLE: &str = include_str!("../assets/pe_xhigh_preamble.txt");
pub const PH3_UPSCALE_PROMPT: &str = include_str!("../assets/ph3_upscale_prompt.txt");
pub const I2VA_ALIGNMENT_INSTRUCTION: &str = include_str!("../assets/i2va_alignment.txt");

const ASSET_ENTRIES: &[AssetEntry] = &[
    AssetEntry::text("assets/pe_content_rules.txt", PE_CONTENT_RULES),
    AssetEntry::text("assets/pe_xhigh_preamble.txt", PE_XHIGH_PREAMBLE),
    AssetEntry::text("assets/ph3_upscale_prompt.txt", PH3_UPSCALE_PROMPT),
    AssetEntry::text("assets/i2va_alignment.txt", I2VA_ALIGNMENT_INSTRUCTION),
];

/// Compile-time bundle of MiniMax-H3 static prompt templates (`cr-439`).
pub const MINIMAX_H3_ASSETS: PackageAssetBundle = PackageAssetBundle::new(ASSET_ENTRIES);
