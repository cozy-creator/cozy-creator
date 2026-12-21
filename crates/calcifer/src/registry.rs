//! The packages this computer's machine can run, as Calcifer last read them (cr-426).

use std::sync::{Arc, RwLock};

use api::{error::Error, registry::Registry};

use crate::Calcifer;

#[derive(Default)]
pub(crate) struct LocalPackages {
    held: RwLock<Option<Arc<Registry>>>,
}

impl LocalPackages {
    /// Reads the local machine's registry again. While it doesn't answer, the last one read
    /// stands; with none read yet, the caller is refused.
    pub(crate) async fn current(&self, calcifer: &Calcifer) -> Result<Arc<Registry>, Error> {
        let read = match calcifer.link("local") {
            Ok(Some(link)) => link.packages().await.map_err(|e| e.to_string()),
            Ok(None) => Err("it isn't ready yet".to_owned()),
            Err(e) => Err(e),
        };
        match read {
            Ok(registry) => {
                *self.held.write().unwrap_or_else(|e| e.into_inner()) = Some(registry.clone());
                Ok(registry)
            }
            Err(why) => self.held().ok_or_else(|| {
                Error::unavailable(
                    "packages_unknown",
                    format!("Cozy can't list its built-in packages until this computer's machine answers: {why}"),
                )
            }),
        }
    }

    /// The registry last read, for code that can't wait on the machine.
    pub(crate) fn held(&self) -> Option<Arc<Registry>> {
        self.held.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Stands in for the local machine's answer where tests have no runtime binary to describe.
    #[cfg(test)]
    pub(crate) fn hold(&self, registry: Registry) {
        *self.held.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(registry));
    }
}
