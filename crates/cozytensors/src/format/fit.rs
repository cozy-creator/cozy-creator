//! Fit (`spec/contract.md` §4–§6): whether a stored component satisfies a weight contract, as a
//! base checkpoint or as a LoRA of it. Fit says a checkpoint loads; it never says it was verified.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{Body, Component, ConfigValue, Contract, Entry, Result, Tensor};

/// The tag a fit report carries.
pub const FIT_FORMAT: &str = "cozy.fit/1";
/// The most problems, and separately warnings, a report lists; the rest are counted.
pub const FIT_CAP: usize = 64;

const LORA_A: &str = ".lora_A.weight";
const LORA_B: &str = ".lora_B.weight";
const ALPHA: &str = ".alpha";
const MAGNITUDE: &str = ".lora_magnitude_vector";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FitKind { Base, Adapter }

/// `Partial`: fits, except for tensors only the entrypoints in [`Fit::unavailable`] read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FitResult { Fits, Partial, Unfit }

/// Why a key does not fit (spec §4–§5); `Fidelity` is a warning: stored other than the precision kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason { Config, ConfigMissing, Missing, Shape, Encoding, Codec, Fidelity, Unpaired, Rank, AssetMissing }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub key: String,
    pub reason: Reason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<ConfigValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found: Option<ConfigValue>,
}

/// A fit report (`cozy.fit/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    pub format: String,
    pub kind: FitKind,
    pub component: String,
    pub variant: String,
    /// The contract's digest.
    pub contract: String,
    pub result: FitResult,
    /// For [`FitResult::Partial`]: the entrypoints that cannot run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable: Vec<String>,
    /// Contract tensors checked (base), or adapted modules plus whole tensors (adapter).
    pub checked: u64,
    /// Stored tensors the contract does not name (base).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unused: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<Problem>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub more_problems: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Problem>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub more_warnings: u64,
}

fn is_zero(n: &u64) -> bool { *n == 0 }

#[derive(Default)]
struct Report {
    problems: Vec<Problem>,
    more_problems: u64,
    warnings: Vec<Problem>,
    more_warnings: u64,
    unfit: bool,
    unavailable: BTreeSet<String>,
}

fn push(list: &mut Vec<Problem>, more: &mut u64, problem: Problem) {
    if list.len() < FIT_CAP { list.push(problem) } else { *more += 1 }
}

impl Report {
    /// A problem with a key every entrypoint reads makes the component unfit; one with a key only
    /// `used_by` reads makes those entrypoints unavailable.
    fn problem(&mut self, key: impl Into<String>, reason: Reason, expected: Option<ConfigValue>, found: Option<ConfigValue>, used_by: &[String]) {
        if used_by.is_empty() {
            self.unfit = true;
        }
        self.unavailable.extend(used_by.iter().cloned());
        let problem = Problem { key: key.into(), reason, expected, found };
        push(&mut self.problems, &mut self.more_problems, problem);
    }

    fn warning(&mut self, key: &str, reason: Reason, expected: ConfigValue, found: ConfigValue) {
        let warning = Problem { key: key.into(), reason, expected: Some(expected), found: Some(found) };
        push(&mut self.warnings, &mut self.more_warnings, warning);
    }

    fn finish(self, contract: &Contract, kind: FitKind, checked: usize, unused: usize) -> Result<Fit> {
        let result = match (self.unfit, self.unavailable.is_empty()) {
            (true, _) => FitResult::Unfit,
            (false, false) => FitResult::Partial,
            (false, true) => FitResult::Fits,
        };
        Ok(Fit {
            format: FIT_FORMAT.into(),
            kind,
            component: contract.component.clone(),
            variant: contract.variant.clone(),
            contract: contract.digest()?,
            result,
            unavailable: match result {
                FitResult::Partial => self.unavailable.into_iter().collect(),
                _ => Vec::new(),
            },
            checked: checked as u64,
            unused: unused as u64,
            problems: self.problems,
            more_problems: self.more_problems,
            warnings: self.warnings,
            more_warnings: self.more_warnings,
        })
    }
}

/// Config values are equal as JSON, numbers by value: `2000` equals `2000.0`.
fn same(a: &ConfigValue, b: &ConfigValue) -> bool {
    let int = |n: &serde_json::Number| n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from));
    match (a, b) {
        (ConfigValue::Number(x), ConfigValue::Number(y)) => match (int(x), int(y)) {
            (Some(i), Some(j)) => i == j,
            _ => x.as_f64() == y.as_f64(),
        },
        (ConfigValue::Array(x), ConfigValue::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b)),
        (ConfigValue::Object(x), ConfigValue::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

/// What a tensor is stored as: its dtype when plain, its scheme when encoded.
fn stored_as(t: &Tensor) -> &str {
    match &t.body {
        Body::Data(_) => t.dtype.name(),
        Body::Encoded { encoding, .. } => &encoding.scheme,
    }
}

impl Fit {
    /// Apply this component's verdict to an entrypoint declared by the package.
    /// Check every component required by that operation before advertising it.
    pub fn permits(&self, entrypoint: &str) -> bool {
        match self.result {
            FitResult::Fits => true,
            FitResult::Unfit => false,
            FitResult::Partial => !self.unavailable.iter().any(|entry| entry == entrypoint),
        }
    }
}

/// An adapter module's spec §4 tensors.
#[derive(Default)]
struct Factors<'a> {
    a: Option<&'a Tensor>,
    b: Option<&'a Tensor>,
    magnitude: Option<&'a Tensor>,
    alpha: Option<&'a Tensor>,
}

enum Item<'a> {
    Module(Factors<'a>),
    Whole(&'a Tensor),
}

impl Contract {
    /// How `component` fits as a base checkpoint (spec §5): config values first, in key order,
    /// then the tensors in canonical order, then the assets.
    pub fn fit(&self, component: &Component) -> Result<Fit> {
        let mut report = Report::default();
        for (key, want) in &self.config {
            match component.config.get(key) {
                Some(have) if same(want, have) => {}
                Some(have) => report.problem(key, Reason::Config, Some(want.clone()), Some(have.clone()), &[]),
                None if self.defaults.contains(key) => {}
                None => report.problem(key, Reason::ConfigMissing, Some(want.clone()), None, &[]),
            }
        }
        let entries = self.expand();
        let stored: HashMap<&str, &Tensor> = component.tensors.iter().map(|t| (t.key.as_str(), t)).collect();
        for e in &entries {
            let Some(t) = stored.get(e.key.as_str()) else {
                report.problem(&e.key, Reason::Missing, None, None, &e.used_by);
                continue;
            };
            let found = stored_as(t);
            if t.shape != e.shape {
                report.problem(&e.key, Reason::Shape, Some(json!(e.shape)), Some(json!(t.shape)), &e.used_by);
            } else if !self.encodings.get(&e.class).is_some_and(|accepted| accepted.iter().any(|n| n == found)) {
                report.problem(&e.key, Reason::Encoding, Some(json!(e.class)), Some(json!(found)), &e.used_by);
            } else if super::decode::check_tensor_metadata(t).is_err() {
                report.problem(&e.key, Reason::Codec, None, Some(json!(found)), &e.used_by);
            } else if let Some(keep) = e.keep.as_ref().filter(|k| k.name() != found) {
                report.warning(&e.key, Reason::Fidelity, json!(keep.name()), json!(found));
            }
        }
        for asset in self.assets.iter().filter(|a| !component.assets.contains_key(*a)) {
            report.problem(asset, Reason::AssetMissing, None, None, &[]);
        }
        let named: HashSet<&str> = entries.iter().map(|e| e.key.as_str()).collect();
        let unused = component.tensors.iter().filter(|t| !named.contains(t.key.as_str())).count();
        report.finish(self, FitKind::Base, entries.len(), unused)
    }

    /// How the LoRA `adapter` fits with this contract's component as its base (spec §6): every
    /// adapted module exists with matching dims, and every whole tensor it carries matches one.
    /// Modules and whole tensors are checked in byte order of their key.
    pub fn fit_adapter(&self, adapter: &Component) -> Result<Fit> {
        self.fit_adapter_with_targets(adapter, |_| {})
    }

    /// Visit canonical base entries during the existing module / whole-tensor match.
    pub(super) fn fit_adapter_with_targets(&self, adapter: &Component, mut visit: impl FnMut(&Entry)) -> Result<Fit> {
        let entries = self.expand();
        let base: HashMap<&str, &Entry> = entries.iter().map(|e| (e.key.as_str(), e)).collect();
        // Module paths and whole keys have distinct namespaces. A whole tensor
        // named "q" cannot shadow unpaired factors targeting "q.weight".
        let mut items: BTreeMap<(&str, bool), Item> = BTreeMap::new();
        for t in &adapter.tensors {
            let factor = [LORA_A, LORA_B, ALPHA, MAGNITUDE]
                .into_iter()
                .find_map(|suffix| t.key.strip_suffix(suffix).filter(|m| !m.is_empty()).map(|m| (m, suffix)));
            let Some((module, suffix)) = factor else {
                items.insert((&t.key, true), Item::Whole(t));
                continue;
            };
            if let Item::Module(f) = items.entry((module, false)).or_insert_with(|| Item::Module(Factors::default())) {
                match suffix {
                    LORA_A => f.a = Some(t),
                    LORA_B => f.b = Some(t),
                    MAGNITUDE => f.magnitude = Some(t),
                    ALPHA => f.alpha = Some(t),
                    _ => {}
                }
            }
        }
        let mut report = Report::default();
        for (&(key, _), item) in &items {
            match item {
                Item::Whole(t) => match base.get(key) {
                    None => report.problem(key, Reason::Missing, None, None, &[]),
                    Some(e) if e.shape != t.shape => {
                        report.problem(key, Reason::Shape, Some(json!(e.shape)), Some(json!(t.shape)), &[])
                    }
                    Some(entry) => visit(entry),
                },
                Item::Module(f) => {
                    let target = base.get(format!("{key}.weight").as_str()).copied();
                    module(&mut report, key, f, target);
                    if let Some(entry) = target {
                        visit(entry);
                    }
                }
            }
        }
        report.finish(self, FitKind::Adapter, items.len(), 0)
    }
}

/// A module adapting `W [out, in, k…]` fits with `lora_A [r, in, k…]`, `lora_B [out, r, 1…]` and
/// an optional magnitude `[out]`.
fn module(report: &mut Report, key: &str, f: &Factors, base: Option<&Entry>) {
    let Some(w) = base.map(|e| &e.shape) else {
        return report.problem(key, Reason::Missing, None, None, &[]);
    };
    let (Some(a), Some(b)) = (f.a, f.b) else {
        return report.problem(key, Reason::Unpaired, None, None, &[]);
    };
    let dims = w.len() >= 2
        && a.shape.len() == w.len()
        && b.shape.len() == w.len()
        && a.shape[1..] == w[1..]
        && b.shape[0] == w[0]
        && b.shape[2..].iter().all(|&d| d == 1);
    if !dims {
        let found: Vec<u64> = b.shape.first().copied().into_iter().chain(a.shape.iter().skip(1).copied()).collect();
        return report.problem(key, Reason::Shape, Some(json!(w)), Some(json!(found)), &[]);
    }
    if a.shape[0] == 0 || b.shape[1] == 0 {
        return report.problem(key, Reason::Rank, Some(json!("positive")), Some(json!(0)), &[]);
    }
    if a.shape[0] != b.shape[1] {
        return report.problem(key, Reason::Rank, Some(json!(a.shape[0])), Some(json!(b.shape[1])), &[]);
    }
    if let Some(alpha) = f.alpha.filter(|t| t.shape.iter().any(|&d| d != 1)) {
        report.problem(&alpha.key, Reason::Shape, Some(json!([])), Some(json!(alpha.shape)), &[]);
    }
    if let Some(m) = f.magnitude.filter(|m| m.shape != [w[0]]) {
        report.problem(format!("{key}{MAGNITUDE}"), Reason::Shape, Some(json!(vec![w[0]])), Some(json!(m.shape)), &[]);
    }
}
