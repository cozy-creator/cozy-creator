//! Weight contracts (`spec/contract.md`): what one component of one package variant reads from a
//! checkpoint. A package generates them; a contract names no package, class or architecture.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::doc::path;
use super::{check_format, invalid, segment, Config, Dtype, Error, ObjectRef, Result};

/// The tag a contract carries.
pub const CONTRACT_FORMAT: &str = "cozy.weights/1";

/// One component of one package variant: the upstream config values its math depends on, and every
/// tensor it reads with the encodings each may be stored in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub format: String,
    /// The checkpoint component it reads (`transformer`).
    pub component: String,
    /// The package's name for this configuration (`klein-9b`).
    pub variant: String,
    /// Upstream config values the math depends on, as the variant sets them.
    #[serde(default, skip_serializing_if = "Config::is_empty")]
    pub config: Config,
    /// Keys of `config` whose absence from a checkpoint's config means the value given here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defaults: Vec<String>,
    /// Keys of `config` that may vary: the runtime regenerates the contract from a checkpoint's own
    /// config at Load, and an index does not match it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open: Vec<String>,
    /// Encoding classes: the plain dtypes and scheme names a tensor of the class may be stored as.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub encodings: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensors: Vec<Entry>,
    /// Repeated blocks, each expanded `count` times after `tensors`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<Blocks>,
    /// Run files the component must carry (`tokenizer.json`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<String>,
}

/// One tensor the variant reads: `[key, shape, class]` or `[key, shape, class, {used_by, keep}]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: String,
    /// Logical shape.
    pub shape: Vec<u64>,
    /// A key of [`Contract::encodings`].
    pub class: String,
    /// The entrypoints that read it; empty: every entrypoint.
    pub used_by: Vec<String>,
    /// The precision the math reads it at; other storage fits, with a warning.
    pub keep: Option<Dtype>,
}

/// `{prefix}.{i}.{key}` for every `i` below `count`, block by block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Blocks {
    pub prefix: String,
    pub count: u64,
    pub tensors: Vec<Entry>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Extra {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    used_by: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    keep: Option<Dtype>,
}

impl Serialize for Entry {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        if self.used_by.is_empty() && self.keep.is_none() {
            return (&self.key, &self.shape, &self.class).serialize(s);
        }
        let extra = Extra {
            used_by: self.used_by.clone(),
            keep: self.keep.clone(),
        };
        (&self.key, &self.shape, &self.class, extra).serialize(s)
    }
}

impl<'de> Deserialize<'de> for Entry {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Entry, D::Error> {
        let row = Vec::<serde_json::Value>::deserialize(d)?;
        let field = |i: usize| row.get(i).cloned().unwrap_or_default();
        let (key, shape, class) = match row.len() {
            3 | 4 => (field(0), field(1), field(2)),
            n => return Err(D::Error::custom(format!("a tensor entry has 3 or 4 elements, not {n}"))),
        };
        let extra: Extra = match row.len() {
            4 => serde_json::from_value(field(3)).map_err(D::Error::custom)?,
            _ => Extra::default(),
        };
        Ok(Entry {
            key: serde_json::from_value(key).map_err(D::Error::custom)?,
            shape: serde_json::from_value(shape).map_err(D::Error::custom)?,
            class: serde_json::from_value(class).map_err(D::Error::custom)?,
            used_by: extra.used_by,
            keep: extra.keep,
        })
    }
}

impl Contract {
    /// A contract from its JSON, refused unless [`Contract::check`] passes.
    pub fn from_json(bytes: &[u8]) -> Result<Contract> {
        let contract: Contract = serde_json::from_slice(bytes)
            .map_err(|e| Error::Invalid(format!("weight contract: {e}")))?;
        contract.check()?;
        Ok(contract)
    }

    /// Refuses a contract that breaks `spec/contract.md` §2: an unknown tag, a component that is
    /// not a segment, an empty or repeated key, a class `encodings` lacks, an empty class, a
    /// `defaults` or `open` key `config` lacks, an empty block, or an asset that is not a path.
    pub fn check(&self) -> Result<()> {
        check_format(&self.format, CONTRACT_FORMAT)?;
        if !segment(&self.component) || self.variant.is_empty() {
            return invalid(format!("weight contract: component {:?} or variant {:?}", self.component, self.variant));
        }
        if let Some((class, _)) = (self.encodings.iter()).find(|(c, a)| c.is_empty() || a.is_empty() || a.iter().any(String::is_empty)) {
            return invalid(format!("weight contract: encoding class {class:?} is unnamed or empty"));
        }
        if let Some(key) = self.defaults.iter().chain(&self.open).find(|k| !self.config.contains_key(*k)) {
            return invalid(format!("weight contract: {key:?} is in defaults or open but not in config"));
        }
        if let Some(b) = self.blocks.iter().find(|b| b.prefix.is_empty() || b.count == 0 || b.tensors.is_empty()) {
            return invalid(format!("weight contract: block {:?} is empty", b.prefix));
        }
        if let Some(asset) = self.assets.iter().find(|a| !path(a)) {
            return invalid(format!("weight contract: asset {asset:?} is not a path"));
        }
        let mut seen = BTreeSet::new();
        for e in self.expand() {
            if !self.encodings.contains_key(&e.class) {
                return invalid(format!("weight contract: {:?} has class {:?}, which encodings lacks", e.key, e.class));
            }
            if e.used_by.iter().any(String::is_empty) || !seen.insert(e.key.clone()) || e.key.is_empty() {
                return invalid(format!("weight contract: key {:?} is empty or repeated, or names an empty entrypoint", e.key));
            }
        }
        Ok(())
    }

    /// Every tensor with its full key, in canonical order: `tensors`, then each block's tensors for
    /// index 0, 1, … in turn.
    pub fn expand(&self) -> Vec<Entry> {
        let mut out = self.tensors.clone();
        for b in &self.blocks {
            for i in 0..b.count {
                out.extend(b.tensors.iter().map(|e| Entry {
                    key: format!("{}.{i}.{}", b.prefix, e.key),
                    ..e.clone()
                }));
            }
        }
        out
    }

    /// The contract's canonical bytes: RFC 8785 JSON canonicalization of the contract with every
    /// empty member omitted.
    pub fn canonical_json(&self) -> Result<Vec<u8>> {
        serde_json_canonicalizer::to_vec(self).map_err(|e| Error::Invalid(format!("weight contract: {e}")))
    }

    /// `sha256:<hex>` of [`Contract::canonical_json`]: the contract's name.
    pub fn digest(&self) -> Result<String> {
        Ok(ObjectRef::of(&self.canonical_json()?).id())
    }
}
