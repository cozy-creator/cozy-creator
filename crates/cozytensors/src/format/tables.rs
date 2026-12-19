//! First-class precomputed side-file table index (`cozy.tables/1`, `tables/index.json`).
//!
//! Side-file tables live in a commit [`crate::format::Tree`] outside `model.cozytensors` so
//! precomputed schedules, modulation tables, or auxiliary lookup tensors can be attached,
//! upgraded, or selectively downloaded without rewriting immutable `.cozytensors` headers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::model::check_file;
use super::{check_format, invalid, is_digest, json, Result};

/// Canonical repository path for a commit's side-file table index.
pub const TABLE_INDEX_PATH: &str = "tables/index.json";

/// Document format tag for [`TableIndex`].
pub const TABLE_INDEX_FORMAT: &str = "cozy.tables/1";

/// Index of precomputed side-file tables attached to a checkpoint commit (`tables/index.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableIndex {
    pub format: String,
    #[serde(default)]
    pub tables: BTreeMap<String, TableEntry>,
    /// Optional lowercase hex SHA-256 digests keyed by repository side-file path (`entry.file`,
    /// `entry.meta`). Populated by `tfs table attach` and verified by `tfs table verify`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub digests: BTreeMap<String, String>,
}

/// One precomputed side-file table entry in [`TableIndex`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableEntry {
    /// Repository file path to the side-file payload (e.g. `"tables/adaln_fl2va_default.safetensors"`).
    pub file: String,
    /// Optional repository file path to companion JSON metadata (e.g. `"tables/adaln_fl2va_default.json"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<String>,
    /// Checkpoint component name covered by this table (e.g. `"transformer"` or `"transformer_ref"`).
    pub component: String,
    /// Tensor-key glob patterns in `component` whose weights can be skipped when this table is used.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replaces: Vec<String>,
    /// Logical table kind (e.g. `"adaln_table"`).
    pub kind: String,
    /// Optional deterministic fingerprint identifying the covered schedule / configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_fingerprint: Option<String>,
}

impl Default for TableIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl TableIndex {
    /// Create an empty `cozy.tables/1` index.
    pub fn new() -> Self {
        Self {
            format: TABLE_INDEX_FORMAT.to_owned(),
            tables: BTreeMap::new(),
            digests: BTreeMap::new(),
        }
    }

    /// Parse and validate a `cozy.tables/1` JSON document.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let index: Self = json::read(bytes, TABLE_INDEX_FORMAT)?;
        index.validate()?;
        Ok(index)
    }

    /// Validate and serialize to canonical sorted-key JSON bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        json::write(self)
    }

    /// Look up a side-file table entry by its canonical `table_id` (e.g. `"adaln/transformer/default"`).
    pub fn find(&self, table_id: &str) -> Option<&TableEntry> {
        self.tables.get(table_id)
    }

    /// Return all `(table_id, entry)` pairs targeting `component`, in deterministic key order.
    pub fn for_component<'a>(&'a self, component: &'a str) -> Vec<(&'a str, &'a TableEntry)> {
        self.tables
            .iter()
            .filter(|(_, entry)| entry.component == component)
            .map(|(id, entry)| (id.as_str(), entry))
            .collect()
    }

    /// Record the lowercase hex SHA-256 digest of a repository side-file (`entry.file` or
    /// `entry.meta`).
    pub fn set_digest(&mut self, path: impl Into<String>, sha256: impl Into<String>) {
        self.digests.insert(path.into(), sha256.into());
    }

    /// Look up the recorded SHA-256 hex digest for repository side-file `path`.
    pub fn digest_of(&self, path: &str) -> Option<&str> {
        self.digests.get(path).map(String::as_str)
    }

    fn validate(&self) -> Result<()> {
        check_format(&self.format, TABLE_INDEX_FORMAT)?;
        for (id, entry) in &self.tables {
            if id.trim().is_empty() {
                return invalid("table index contains an empty table id");
            }
            check_file(&entry.file)?;
            if let Some(ref meta) = entry.meta {
                check_file(meta)?;
            }
            if entry.component.trim().is_empty() {
                return invalid(format!("table {id:?} has an empty component name"));
            }
            if entry.kind.trim().is_empty() {
                return invalid(format!("table {id:?} has an empty kind"));
            }
        }
        for (path, digest) in &self.digests {
            check_file(path)?;
            if !is_digest(digest) {
                return invalid(format!(
                    "table index digest for {path:?} is not a 64-char lowercase sha256 hex digest: {digest:?}"
                ));
            }
        }
        Ok(())
    }
}

impl TableEntry {
    /// Tensor-key glob patterns in `self.component` replaced by this precomputed table.
    pub fn replaced_patterns(&self) -> &[String] {
        &self.replaces
    }

    /// True if `key` matches any pattern in `self.replaces`.
    pub fn matches_replaced_key(&self, key: &str) -> bool {
        self.replaces
            .iter()
            .any(|pattern| tensor_key_matches_pattern(key, pattern))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatternToken {
    Wildcard,
    Range {
        lo: Option<u64>,
        hi: Option<u64>,
        inclusive: bool,
    },
    Byte(u8),
}

fn parse_range_expr(expr: &str) -> Option<PatternToken> {
    let (lo_str, hi_str, inclusive) = if let Some((l, r)) = expr.split_once("..=") {
        (l, r, true)
    } else if let Some((l, r)) = expr.split_once("..") {
        (l, r, false)
    } else {
        return None;
    };
    let lo = if lo_str.is_empty() {
        None
    } else {
        Some(lo_str.parse::<u64>().ok()?)
    };
    let hi = if hi_str.is_empty() {
        None
    } else {
        Some(hi_str.parse::<u64>().ok()?)
    };
    if lo.is_none() && hi.is_none() {
        return None;
    }
    if inclusive && hi.is_none() {
        return None;
    }
    Some(PatternToken::Range { lo, hi, inclusive })
}

fn tokenize_pattern(pattern: &str) -> Vec<PatternToken> {
    let bytes = pattern.as_bytes();
    let mut tokens = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'*' => {
                if !matches!(tokens.last(), Some(PatternToken::Wildcard)) {
                    tokens.push(PatternToken::Wildcard);
                }
                i += 1;
            }
            b'{' => {
                if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == b'}') {
                    let end = i + 1 + rel_end;
                    if let Ok(inner) = std::str::from_utf8(&bytes[i + 1..end]) {
                        if let Some(tok) = parse_range_expr(inner) {
                            tokens.push(tok);
                            i = end + 1;
                            continue;
                        }
                    }
                }
                tokens.push(PatternToken::Byte(bytes[i]));
                i += 1;
            }
            b => {
                tokens.push(PatternToken::Byte(b));
                i += 1;
            }
        }
    }
    tokens
}

/// Match a tensor key against a clean glob/prefix/range pattern:
/// - Exact keys: `"norm_out.linear.weight"`
/// - Prefix patterns ending with `.`: `"encoder."` matches `"encoder.conv_in.weight"`
/// - `*` wildcards (zero or more characters): `"transformer_blocks.*.adaln_proj.*"`, `"*lm_head*"`, `"encoder.*"`
/// - Numeric range globs (`{lo..}`, `{..hi}`, `{..=hi}`, `{lo..hi}`, `{lo..=hi}`):
///   `"model.language_model.layers.{50..}.*"`, `"blocks.{0..12}.*"`
pub fn tensor_key_matches_pattern(key: &str, pattern: &str) -> bool {
    if pattern.is_empty() {
        return key.is_empty();
    }
    if pattern == "*" {
        return true;
    }
    if !pattern.contains('*') && !pattern.contains('{') {
        return if pattern.ends_with('.') {
            key.starts_with(pattern)
        } else {
            key == pattern
        };
    }

    let tokens = tokenize_pattern(pattern);
    let key_bytes = key.as_bytes();
    let klen = key_bytes.len();

    // O(P * K) DP over (token_index, key_byte_offset) avoiding exponential wildcard backtracking.
    let mut reachable = vec![false; klen + 1];
    reachable[0] = true;

    for tok in tokens {
        let mut next = vec![false; klen + 1];
        match tok {
            PatternToken::Wildcard => {
                let mut seen = false;
                for j in 0..=klen {
                    if reachable[j] {
                        seen = true;
                    }
                    if seen {
                        next[j] = true;
                    }
                }
            }
            PatternToken::Byte(expected) => {
                for j in 0..klen {
                    if reachable[j] && key_bytes[j] == expected {
                        next[j + 1] = true;
                    }
                }
            }
            PatternToken::Range { lo, hi, inclusive } => {
                for j in 0..klen {
                    if !reachable[j] {
                        continue;
                    }
                    // Consume the maximal contiguous ASCII digit segment starting at `j`
                    // (and reject mid-number starts where byte j-1 is also a digit).
                    if j > 0 && key_bytes[j - 1].is_ascii_digit() {
                        continue;
                    }
                    let mut end = j;
                    while end < klen && key_bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end == j {
                        continue;
                    }
                    if let Ok(num_str) = std::str::from_utf8(&key_bytes[j..end]) {
                        if let Ok(val) = num_str.parse::<u64>() {
                            let lo_ok = lo.is_none_or(|l| val >= l);
                            let hi_ok = hi.is_none_or(|h| if inclusive { val <= h } else { val < h });
                            if lo_ok && hi_ok {
                                next[end] = true;
                            }
                        }
                    }
                }
            }
        }
        reachable = next;
    }

    reachable[klen]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_index_roundtrips_and_validates() {
        let mut idx = TableIndex::new();
        idx.tables.insert(
            "adaln/transformer/default".into(),
            TableEntry {
                file: "tables/adaln_fl2va_default.safetensors".into(),
                meta: Some("tables/adaln_fl2va_default.json".into()),
                component: "transformer".into(),
                replaces: vec![
                    "transformer_blocks.*.adaln_proj.*".into(),
                    "time_embedder.*".into(),
                    "norm_out.linear.*".into(),
                ],
                kind: "adaln_table".into(),
                schedule_fingerprint: Some("sha256:abc123".into()),
            },
        );
        idx.tables.insert(
            "adaln/transformer_ref/default".into(),
            TableEntry {
                file: "tables/adaln_ref2va_default.safetensors".into(),
                meta: None,
                component: "transformer_ref".into(),
                replaces: vec!["transformer_blocks.*.adaln_proj.*".into()],
                kind: "adaln_table".into(),
                schedule_fingerprint: None,
            },
        );

        let bytes = idx.to_bytes().expect("serialize table index");
        let parsed = TableIndex::parse(&bytes).expect("parse table index");
        assert_eq!(parsed, idx);

        let fl2va = parsed.find("adaln/transformer/default").expect("find fl2va");
        assert_eq!(fl2va.replaced_patterns().len(), 3);
        assert!(fl2va.matches_replaced_key("transformer_blocks.17.adaln_proj.linear.weight"));
        assert!(fl2va.matches_replaced_key("time_embedder.linear_1.weight"));
        assert!(fl2va.matches_replaced_key("norm_out.linear.bias"));
        assert!(!fl2va.matches_replaced_key("transformer_blocks.17.attn.to_q.weight"));
        assert!(!fl2va.matches_replaced_key("norm_out.norm.weight"));

        let comp_entries = parsed.for_component("transformer_ref");
        assert_eq!(comp_entries.len(), 1);
        assert_eq!(comp_entries[0].0, "adaln/transformer_ref/default");

        // Rejects wrong format tag.
        let bad_fmt = br#"{"format":"cozy.tables/2","tables":{}}"#;
        assert!(TableIndex::parse(bad_fmt).is_err());

        // Rejects path traversal or chunks/ paths.
        let bad_path = br#"{"format":"cozy.tables/1","tables":{"x":{"file":"chunks/abc","component":"dit","kind":"adaln_table"}}}"#;
        assert!(TableIndex::parse(bad_path).is_err());

        // Records and validates canonical SHA-256 digests.
        let good_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        idx.set_digest("tables/adaln_fl2va_default.safetensors", good_sha);
        let bytes_with_digest = idx.to_bytes().expect("serialize with digest");
        let parsed_with_digest = TableIndex::parse(&bytes_with_digest).expect("parse with digest");
        assert_eq!(
            parsed_with_digest.digest_of("tables/adaln_fl2va_default.safetensors"),
            Some(good_sha)
        );
        // Canonical JSON places top-level keys in byte-sorted order: digests, format, tables.
        let json_str = std::str::from_utf8(&bytes_with_digest).unwrap();
        let d_pos = json_str.find("\"digests\":").unwrap();
        let f_pos = json_str.find("\"format\":").unwrap();
        let t_pos = json_str.find("\"tables\":").unwrap();
        assert!(d_pos < f_pos && f_pos < t_pos);

        // Rejects malformed digest strings.
        let mut bad_idx = idx.clone();
        bad_idx.set_digest("tables/adaln_fl2va_default.safetensors", "not-a-sha256");
        assert!(bad_idx.to_bytes().is_err());
        let bad_digest_json = br#"{"digests":{"tables/a.safetensors":"UPPERCASE"},"format":"cozy.tables/1","tables":{}}"#;
        assert!(TableIndex::parse(bad_digest_json).is_err());
    }

    #[test]
    fn tensor_key_pattern_matcher_handles_exact_prefix_wildcard_and_numeric_ranges() {
        // Exact match
        assert!(tensor_key_matches_pattern("norm_out.linear.weight", "norm_out.linear.weight"));
        assert!(!tensor_key_matches_pattern("norm_out.linear.weight_scale", "norm_out.linear.weight"));

        // Prefix ending in `.`
        assert!(tensor_key_matches_pattern("encoder.conv_in.weight", "encoder."));
        assert!(!tensor_key_matches_pattern("decoder.conv_in.weight", "encoder."));

        // Wildcards
        assert!(tensor_key_matches_pattern(
            "transformer_blocks.0.adaln_proj.linear.weight",
            "transformer_blocks.*.adaln_proj.*"
        ));
        assert!(tensor_key_matches_pattern(
            "transformer_blocks.39.adaln_proj.linear.bias",
            "transformer_blocks.*.adaln_proj.*"
        ));
        assert!(!tensor_key_matches_pattern(
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.*.adaln_proj.*"
        ));
        assert!(tensor_key_matches_pattern("lm_head.weight", "*lm_head*"));
        assert!(tensor_key_matches_pattern("model.lm_head.bias", "*lm_head*"));
        assert!(tensor_key_matches_pattern("encoder.mid_block.conv.weight", "encoder.*"));

        // Open-ended numeric range `{50..}`
        let pat_ge50 = "model.language_model.layers.{50..}.*";
        assert!(!tensor_key_matches_pattern("model.language_model.layers.0.self_attn.q_proj.weight", pat_ge50));
        assert!(!tensor_key_matches_pattern("model.language_model.layers.49.self_attn.q_proj.weight", pat_ge50));
        assert!(tensor_key_matches_pattern("model.language_model.layers.50.self_attn.q_proj.weight", pat_ge50));
        assert!(tensor_key_matches_pattern("model.language_model.layers.63.mlp.gate_proj.weight", pat_ge50));
        assert!(!tensor_key_matches_pattern("model.language_model.layers.abc.mlp.weight", pat_ge50));

        // Half-open `{0..10}` and closed `{0..=10}` ranges
        assert!(tensor_key_matches_pattern("blocks.0.attn.weight", "blocks.{0..10}.*"));
        assert!(tensor_key_matches_pattern("blocks.9.attn.weight", "blocks.{0..10}.*"));
        assert!(!tensor_key_matches_pattern("blocks.10.attn.weight", "blocks.{0..10}.*"));
        assert!(tensor_key_matches_pattern("blocks.10.attn.weight", "blocks.{0..=10}.*"));
        assert!(!tensor_key_matches_pattern("blocks.11.attn.weight", "blocks.{0..=10}.*"));

        // Upper-bounded `{..5}` and `{..=5}`
        assert!(tensor_key_matches_pattern("layers.4.weight", "layers.{..5}.weight"));
        assert!(!tensor_key_matches_pattern("layers.5.weight", "layers.{..5}.weight"));
        assert!(tensor_key_matches_pattern("layers.5.weight", "layers.{..=5}.weight"));
    }
}
