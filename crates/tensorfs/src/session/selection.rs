use std::collections::BTreeMap;

use crate::failure::{fail, Kind, Result};
use crate::format::{Body, ObjectRef};
use crate::store::Checkpoint;

use super::Selection;

/// Metadata selection only: the established header span walker decides the chunks.
pub(super) fn objects(checkpoint: &Checkpoint, selection: &Selection) -> Result<Vec<ObjectRef>> {
    let mut found = BTreeMap::new();
    let mut add = |object: &ObjectRef| -> Result<()> {
        // A duplicated asset or a pair of spans can disagree within one
        // selection. Reject before a later reference masks the first length.
        match found.entry(object.sha256.clone()) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(object.clone());
            }
            std::collections::btree_map::Entry::Occupied(entry)
                if entry.get().length != object.length =>
            {
                return fail(Kind::Integrity, format!("conflicting lengths for {}", object.id()));
            }
            _ => {}
        }
        Ok(())
    };
    match selection {
        Selection::All => {
            for object in checkpoint.header().objects() {
                add(object)?;
            }
        }
        Selection::MetadataOnly => {}
        Selection::ExactComponents(components) => {
            if components.is_empty() {
                return fail(Kind::Invalid, "a component plan needs at least one name; use MetadataOnly for no payload");
            }
            for object in crate::store::wanted_exact(checkpoint.header(), Some(components))? {
                add(&object)?;
            }
        }
        Selection::Components(components) => {
            for object in crate::store::wanted(checkpoint.header(), Some(components))? {
                add(&object)?;
            }
        }
        Selection::ComponentFilter {
            component,
            include,
            exclude: _,
            include_assets: _,
        } => {
            if component.is_empty() || include.as_ref().is_some_and(Vec::is_empty) {
                return fail(
                    Kind::Invalid,
                    "ComponentFilter requires a non-empty component name and non-empty include list (if provided)",
                );
            }
            for object in crate::store::wanted_filtered(
                checkpoint.header(),
                Some(checkpoint.repo_files()),
                std::slice::from_ref(selection),
            )? {
                add(&object)?;
            }
        }
        Selection::RepoFiles { paths } => {
            if paths.is_empty() {
                return fail(Kind::Invalid, "RepoFiles selection needs at least one path");
            }
            for object in crate::store::wanted_filtered(
                checkpoint.header(),
                Some(checkpoint.repo_files()),
                std::slice::from_ref(selection),
            )? {
                add(&object)?;
            }
        }
        Selection::Assets { component, names } => {
            let component = checkpoint.component(component)?;
            match names {
                None => {
                    for object in component.assets.values() {
                        add(object)?;
                    }
                }
                Some(names) => {
                    for name in names {
                        let object =
                            component
                                .assets
                                .get(name)
                                .ok_or_else(|| crate::failure::Failure {
                                    kind: Kind::NotFound,
                                    detail: format!("no asset {name:?}"),
                                })?;
                        add(object)?;
                    }
                }
            }
        }
        Selection::Tensors { component, keys } => {
            checkpoint.component(component)?;
            for key in keys {
                for (_, location) in checkpoint.tensor(component, key)?.locations() {
                    for span in checkpoint.header().spans(&location) {
                        add(&checkpoint.header().chunks[span.chunk])?;
                    }
                }
            }
        }
        Selection::Part {
            component,
            key,
            role,
            range,
        } => {
            let tensor = checkpoint.tensor(component, key)?;
            if role.is_none() && range.is_some() && matches!(&tensor.body, Body::Encoded { .. }) {
                return fail(
                    Kind::Invalid,
                    "an encoded raw byte range needs an explicit stored part role",
                );
            }
            let mut matched = false;
            for (name, location) in tensor.locations() {
                if role.as_deref().is_some_and(|wanted| wanted != name) {
                    continue;
                }
                matched = true;
                let range = range.clone().unwrap_or(0..location.length);
                if range.start > range.end || range.end > location.length {
                    return fail(
                        Kind::Invalid,
                        format!("{component}/{key}#{name}: range exceeds part length"),
                    );
                }
                let mut offset = 0;
                for span in checkpoint.header().spans(&location) {
                    if range.start < offset + span.length && range.end > offset {
                        add(&checkpoint.header().chunks[span.chunk])?;
                    }
                    offset += span.length;
                }
            }
            if !matched {
                return fail(
                    Kind::NotFound,
                    format!("no tensor part {component}/{key}#{role:?}"),
                );
            }
        }
    }
    Ok(found.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Header;
    use crate::store::Store;

    #[test]
    fn rejects_conflicting_lengths_within_a_single_selection_before_cache_access() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let (header, _, tokenizer) = crate::store::file::tests::fixture();
        let token = store.put_bytes(&tokenizer).unwrap();
        let mut model = header.components()[0].clone();
        model.assets.get_mut("same.json").unwrap().length += 1;
        let changed = Header::new(header.chunks.clone(), None, vec![model], BTreeMap::new()).unwrap();
        let ck = store.checkpoint(&store.put_bytes(&changed.to_cbor().unwrap()).unwrap()).unwrap();
        for selection in [
            Selection::All,
            Selection::Assets { component: "model".into(), names: None },
            Selection::Assets {
                component: "model".into(),
                names: Some(vec!["tokenizer.json".into(), "same.json".into()]),
            },
        ] {
            let err = objects(&ck, &selection).unwrap_err();
            assert_eq!(err.kind, Kind::Integrity);
            assert!(err.detail.contains(&token.sha256));
        }
        assert_eq!(store.read(&token).unwrap(), tokenizer);
    }
}
