//! Generic URL-to-store fetcher for signed release artifacts (`cozy` engine and Strassen runtime
//! bundles) and release manifests/checksums. Every fetched object lands through the machine's
//! TensorFS store verified against its SHA-256 digest.
use std::{path::PathBuf, sync::Arc};

use tensorfs::{
    err::{Code, Refusal, Result},
    fetch::{Boxed, Location, Origin},
    format::ObjectRef,
};

use crate::{
    origin::{Machine, Remote},
    stop::Stop,
};

/// Object `sha256` at `url` (its length asked of the server when not given), through the store:
/// its path there. `trust` is a PEM bundle of roots beyond the public ones.
pub(crate) fn object_at(
    machine: &Machine,
    url: &str,
    sha256: &str,
    length: Option<u64>,
    trust: Option<Vec<u8>>,
    order: u64,
    stop: &Stop,
) -> Result<PathBuf> {
    let length = match length {
        Some(length) => length,
        None => {
            let (probed, roots) = (url.to_string(), trust.clone());
            machine.block(stop, async move {
                tensorfs::fetch::length_pinned(&probed, roots.as_deref()).await
            })?
        }
    };
    let object = ObjectRef {
        sha256: sha256.into(),
        length,
    };
    fetch(machine, url, &object, trust.map(Arc::new), order, stop)
}

/// One object from one URL, through the store.
fn fetch(
    machine: &Machine,
    url: &str,
    object: &ObjectRef,
    trust: Option<Arc<Vec<u8>>>,
    order: u64,
    stop: &Stop,
) -> Result<PathBuf> {
    let remote = Remote {
        origin: Arc::new(Url(url.into())),
        trust,
    };
    machine.objects(&remote, std::slice::from_ref(object), order, stop)?;
    machine.store().path(object).map_err(|e| e.refusal())
}

/// A file at a fixed URL: the one object it serves.
struct Url(String);

impl Origin for Url {
    fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>> {
        Box::pin(async move {
            Ok(objects
                .iter()
                .map(|_| Location::Url {
                    url: self.0.clone(),
                    headers: vec![],
                })
                .collect())
        })
    }

    fn public(&self) -> bool {
        false
    }
}

/// A published text file (a release's manifest or signatures, a listing), asked again by the one retry rule
/// (`tensorfs::fetch::get_pinned`): what reads it judges it.
pub(crate) fn text(machine: &Machine, stop: &Stop, url: String) -> Result<String> {
    let asked = url.clone();
    let bytes = machine.block(stop, async move {
        let mut bytes = vec![];
        tensorfs::fetch::get_pinned(&asked, 0, &mut |at, frame| {
            bytes.truncate(at as usize);
            bytes.extend_from_slice(frame);
            Ok(())
        })
        .await
        .map(|()| bytes)
    })?;
    String::from_utf8(bytes).map_err(|e| Refusal {
        code: Code::ORIGIN_REFUSED,
        detail: format!("{}: {e}", tensorfs::fetch::shown(&url)),
    })
}
