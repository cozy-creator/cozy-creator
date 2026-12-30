//! Rentals that stay the same machine wherever they run (`NodeStatus::keeps_projects`), and so keep projects. This computer remembers each by its
//! public key, and says nothing to another one in its place. What a project has on one opens with a key made here from the project's own
//! secret and the machine's public key. The machine gets that key as the project is opened and keeps it nowhere; the secret goes nowhere.
use std::{collections::{BTreeMap, HashMap}, io, path::PathBuf, sync::{Arc, LazyLock, Mutex}};

use api::error::{Error, Kind};
use platform::paths::Home;
use project_vault::wrap::{WorkerProjectRoot, worker_project_root_from_raw};

/// Made from the secret and the id of a project that isn't encrypted here.
#[derive(Clone, Debug)]
pub(crate) struct StoreRoot(pub(crate) Arc<WorkerProjectRoot>);

impl StoreRoot {
    pub(crate) fn of(secret: &[u8; 32], project: &str) -> Option<Self> {
        worker_project_root_from_raw(secret, project, 1).ok().map(|root| Self(Arc::new(root)))
    }
}

/// It, or why a project has none: its secret can't be read or kept.
pub(crate) type Store = Result<StoreRoot, String>;

impl PartialEq for StoreRoot {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_bytes() == other.0.as_bytes()
    }
}
impl Eq for StoreRoot {}

/// A rental, and this computer's home.
#[derive(Clone)]
pub(crate) struct Rented {
    pub(crate) id: String,
    pub(crate) home: Home,
}

/// The SHA-256 of each rental's public key in hex, by the home and the rental.
static KNOWN: LazyLock<Mutex<HashMap<PathBuf, BTreeMap<String, String>>>> = LazyLock::new(Mutex::default);

fn unread(why: impl std::fmt::Display) -> Error {
    Error::new(Kind::Internal, "known_machines", format!("This computer's list of rented machines can't be used: {why}."))
}

impl Rented {
    fn file(&self) -> PathBuf {
        self.home.keys().join("machines.json")
    }

    fn with<T>(&self, f: impl FnOnce(&mut BTreeMap<String, String>) -> Result<T, Error>) -> Result<T, Error> {
        let mut known = KNOWN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !known.contains_key(self.home.root()) {
            let read = match std::fs::read(self.file()) {
                Ok(raw) => serde_json::from_slice(&raw).map_err(|_| unread(format!("{} can't be read", self.file().display())))?,
                // Not remembered: the home may not be there yet, and its list is read once it is.
                Err(error) if error.kind() == io::ErrorKind::NotFound => return f(&mut BTreeMap::new()),
                Err(error) => return Err(unread(error)),
            };
            known.insert(self.home.root().to_owned(), read);
        }
        f(known.get_mut(self.home.root()).expect("just read"))
    }

    /// Its public key's SHA-256, if it's one that stays the same.
    pub(crate) fn known(&self) -> Result<Option<String>, Error> {
        self.with(|known| Ok(known.get(&self.id).cloned()))
    }

    /// It is this one from now on. Written down before anything is sent to it.
    pub(crate) fn remember(&self, spki: &[u8; 32]) -> Result<(), Error> {
        self.with(|known| {
            let mut next = known.clone();
            next.entry(self.id.clone()).or_insert_with(|| hex::encode(spki));
            platform::durable::private_dir(&self.home.keys()).map_err(unread)?;
            platform::durable::replace(&self.file(), &serde_json::to_vec(&next).map_err(unread)?, 0o600).map_err(unread)?;
            *known = next;
            Ok(())
        })
    }
}

/// Said before anything of the project is sent.
pub(crate) fn no_key(why: &str) -> Error {
    Error::new(Kind::Conflict, "project_key_missing", format!("Cozy sent nothing of this project to that machine, as {why}."))
        .remedy("Try again, or run it on another machine.")
}

pub(crate) fn another() -> Error {
    Error::new(Kind::Conflict, "another_machine", "This isn't the machine you rented, so Cozy sent it nothing.")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A home that isn't there yet has no list, and that isn't remembered: once it's there, what it says counts, and nothing new is written over it.
    #[test]
    fn rentals_are_known_once_the_list_is_there() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::at(dir.path().join("home"));
        let [one, other] = ["one", "other"].map(|id| Rented { id: id.into(), home: home.clone() });
        assert_eq!(one.known().unwrap(), None);
        std::fs::create_dir_all(home.keys()).unwrap();
        std::fs::write(one.file(), serde_json::json!({ "one": hex::encode([1; 32]) }).to_string()).unwrap();
        other.remember(&[2; 32]).unwrap();
        one.remember(&[3; 32]).unwrap();
        assert_eq!(one.known().unwrap(), Some(hex::encode([1; 32])));
        let kept: BTreeMap<String, String> = serde_json::from_slice(&std::fs::read(one.file()).unwrap()).unwrap();
        assert_eq!(kept, BTreeMap::from([("one".to_owned(), hex::encode([1; 32])), ("other".to_owned(), hex::encode([2; 32]))]));
    }
}
