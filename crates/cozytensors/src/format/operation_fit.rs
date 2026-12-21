//! Operation-level fit over the bindings of one concrete package variant.

use std::collections::{BTreeMap, BTreeSet};

use super::{Contract, Fit, FitKind, Header, Result, invalid};

#[derive(Clone, Copy, Debug)]
pub enum FitSource<'a> {
    /// Concrete contract for the selected variant.
    Base(&'a Contract),
    /// Resolve against the same contract as the selected base binding.
    Adapter {
        base_slot: &'a str,
        component: &'a str,
    },
}

/// One required component. Empty `used_by` means every declared operation.
#[derive(Clone, Copy, Debug)]
pub struct FitBinding<'a> {
    pub slot: &'a str,
    pub source: FitSource<'a>,
    pub used_by: &'a [&'a str],
}

impl FitBinding<'_> {
    fn required_for(&self, operation: &str) -> bool {
        self.used_by.is_empty() || self.used_by.contains(&operation)
    }
}

/// Results for a single choice of variant and headers.
#[derive(Debug)]
pub struct OperationFit<'a> {
    /// Weight-consuming operations permitted by every binding they use.
    pub available: BTreeSet<&'a str>,
    /// Reports by (slot, component). None means the slot or component was absent.
    pub bindings: BTreeMap<(&'a str, &'a str), Option<Fit>>,
    /// First inactive adapter target by (slot, component, operation). A structural
    /// adapter fit alone cannot tell whether this operation uses its targets.
    pub inactive_targets: BTreeMap<(&'a str, &'a str, &'a str), String>,
}

type BaseBindings<'a> = BTreeMap<(&'a str, &'a str), (FitBinding<'a>, &'a Contract)>;

fn index_bases<'a>(operations: &[&str], required: &[FitBinding<'a>]) -> Result<BaseBindings<'a>> {
    let declared: BTreeSet<_> = operations.iter().copied().collect();
    if declared.len() != operations.len() || declared.contains("") {
        return invalid("empty or repeated operation in package");
    }

    // Build the base index before resolving any adapter. The order of slots
    // in a package description must never select which variant an adapter uses.
    let mut bases = BTreeMap::new();
    for &binding in required {
        if binding.slot.is_empty() || binding.used_by.iter().any(|op| !declared.contains(op)) {
            return invalid(format!(
                "invalid slot or operation in {:?} binding",
                binding.slot
            ));
        }
        if let FitSource::Base(contract) = binding.source {
            contract.check()?;
            let entries = contract
                .tensors
                .iter()
                .chain(contract.blocks.iter().flat_map(|block| &block.tensors));
            if let Some(op) = entries
                .flat_map(|entry| &entry.used_by)
                .find(|op| !declared.contains(op.as_str()))
            {
                return invalid(format!(
                    "slot {:?} references undeclared operation {op:?}",
                    binding.slot
                ));
            }
            if !contract.open.is_empty() {
                return invalid(format!(
                    "slot {:?} requires a concrete contract at Load",
                    binding.slot
                ));
            }
            let key = (binding.slot, contract.component.as_str());
            if bases.insert(key, (binding, contract)).is_some() {
                return invalid(format!("repeated binding {key:?}"));
            }
        }
    }

    Ok(bases)
}

/// Evaluate all declared operations of a concrete variant. The caller resolves optional paths and
/// supplies every required binding, including those with no header. A missing
/// header or component blocks just the operations which need it. Malformed or
/// unresolved declarations return an error. No checkpoint payloads are read.
pub fn fit_operations<'a>(
    operations: &[&'a str],
    required: &[FitBinding<'a>],
    headers: &BTreeMap<&str, &'a Header>,
) -> Result<OperationFit<'a>> {
    let bases = index_bases(operations, required)?;
    let mut available: BTreeSet<_> = operations
        .iter()
        .copied()
        .filter(|op| required.iter().any(|b| b.required_for(op)))
        .collect();
    let mut bindings = BTreeMap::new();
    let mut inactive_targets = BTreeMap::new();
    let mut adapters: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
    for binding in required {
        let contract = match binding.source {
            FitSource::Base(contract) => contract,
            FitSource::Adapter {
                base_slot,
                component,
            } => {
                let Some(&(base, contract)) = bases.get(&(base_slot, component)) else {
                    return invalid(format!(
                        "no base binding {base_slot}/{component} for adapter {:?}",
                        binding.slot
                    ));
                };
                for &op in operations.iter().filter(|op| binding.required_for(op)) {
                    if !base.required_for(op) {
                        return invalid(format!(
                            "adapter {:?} requires inactive {base_slot}/{component} in {op}",
                            binding.slot
                        ));
                    }
                    adapters
                        .entry((binding.slot, op))
                        .or_default()
                        .insert(component);
                }
                contract
            }
        };
        let key = (binding.slot, contract.component.as_str());
        if bindings.contains_key(&key) {
            return invalid(format!("repeated binding {key:?}"));
        }
        let report = headers
            .get(binding.slot)
            .and_then(|h| h.component(&contract.component))
            .map(|c| match binding.source {
                FitSource::Base(_) => contract.fit(c),
                FitSource::Adapter { .. } => contract.fit_adapter_with_targets(c, |entry| {
                    if entry.used_by.is_empty() {
                        return;
                    }
                    for &op in operations {
                        if binding.required_for(op) && !entry.used_by.iter().any(|n| n == op) {
                            inactive_targets
                                .entry((key.0, key.1, op))
                                .or_insert_with(|| entry.key.clone());
                            available.remove(op);
                        }
                    }
                }),
            })
            .transpose()?;
        available.retain(|name| {
            !binding.required_for(name)
                || report.as_ref().is_some_and(|fit| {
                    fit.permits(name) && (fit.kind == FitKind::Base || fit.checked != 0)
                })
        });
        bindings.insert(key, report);
    }
    // A base can supply unused tensors. Dropping even one tensor-bearing adapter
    // component would silently change the requested update.
    for ((slot, op), components) in adapters {
        if let Some(header) = headers.get(slot) {
            for c in header.components() {
                if let Some(target) = c
                    .tensors
                    .first()
                    .filter(|_| !components.contains(c.name.as_str()))
                {
                    inactive_targets.insert((slot, c.name.as_str(), op), target.key.clone());
                    available.remove(op);
                }
            }
        }
    }
    Ok(OperationFit {
        available,
        bindings,
        inactive_targets,
    })
}
