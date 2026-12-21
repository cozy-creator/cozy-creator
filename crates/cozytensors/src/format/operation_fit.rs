//! Operation-level fit over the bindings of one concrete package variant.

use std::collections::{BTreeMap, BTreeSet};

use super::{Contract, Fit, Header, Result, invalid};

#[derive(Clone, Copy, Debug)]
pub enum FitSource<'a> {
    Base(&'a Contract),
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
}

/// Evaluate each binding once, then intersect its verdict with the declared operations.
pub fn fit_operations<'a>(
    operations: &[&'a str],
    required: &[FitBinding<'a>],
    headers: &BTreeMap<&str, &Header>,
) -> Result<OperationFit<'a>> {
    let declared: BTreeSet<_> = operations.iter().copied().collect();
    if declared.len() != operations.len() || declared.contains("") {
        return invalid("empty or repeated operation in package");
    }
    let mut available: BTreeSet<_> = operations
        .iter()
        .copied()
        .filter(|op| required.iter().any(|b| b.required_for(op)))
        .collect();
    let mut bindings = BTreeMap::new();
    for binding in required {
        if binding.slot.is_empty() || binding.used_by.iter().any(|op| !declared.contains(op)) {
            return invalid(format!(
                "invalid slot or operation in {:?} binding",
                binding.slot
            ));
        }
        let FitSource::Base(contract) = binding.source;
        let key = (binding.slot, contract.component.as_str());
        if bindings.contains_key(&key) {
            return invalid(format!("repeated binding {key:?}"));
        }
        contract.check()?;
        if !contract.open.is_empty() {
            return invalid(format!(
                "binding {key:?} requires a concrete contract at Load"
            ));
        }
        let report = headers
            .get(binding.slot)
            .and_then(|h| h.component(&contract.component))
            .map(|c| contract.fit(c))
            .transpose()?;
        available.retain(|name| {
            !binding.required_for(name) || report.as_ref().is_some_and(|fit| fit.permits(name))
        });
        bindings.insert(key, report);
    }
    Ok(OperationFit {
        available,
        bindings,
    })
}
