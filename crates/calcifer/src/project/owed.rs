//! What a project's walk still owes. It can be read, changed and added to, and nothing of it goes away but by the ways out here, so no render is
//! dropped without a word (cl-1833): it's sent (`WalkFile::sends`), owed again (`WalkFile::owe_again`), its version is listed (`Lock::lands`), it
//! leaves with nothing to say on its box (`WalkFile::leaves`), or it fails, which its box says from the same write on (`Lock::fails`).
use std::{collections::BTreeMap, ops::{Deref, DerefMut}};

use serde::{Deserialize, Serialize};

use api::calcifer::project::UpscaleFailed;

use super::{folder::{Ask, Failed, Lock, Owed, Pending, Take, WalkFile}, graph::name_key};

/// How a take leaves the walk with nothing to say on its box. One that can't be made fails instead (`Lock::fails`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// What it was asked for is there.
    Made,
    /// Its box has already what it would make, or has it made by a take on its way.
    Stands,
    /// A person canceled it, or deleted its box.
    Canceled,
}

/// Takes `key` out of what's asked and what's on its way, if it's there: its box's name, and what of it was on its way.
fn out(pending: &mut OnItsWay, walk: &mut Owed, key: &str) -> (Option<String>, Option<Pending>) {
    let mut name = None;
    for ask in &mut walk.asks {
        let Some(take) = ask.takes.iter().find(|take| take.key == key) else { continue };
        // Tried once, whichever way it went: only a new render asks again.
        ask.sent.insert(name_key(&take.asset));
        name = Some(take.asset.clone());
        ask.takes.0.retain(|take| take.key != key);
    }
    let sent: Vec<String> = pending.0.iter().filter(|(under, sent)| sent.job_of(under) == key).map(|(under, _)| under.clone()).collect();
    let sent = sent.iter().filter_map(|under| pending.0.remove(under)).last();
    (name.or_else(|| sent.as_ref().map(|sent| sent.asset.clone())), sent)
}

impl WalkFile {
    /// Take `key` leaves, as `how` says.
    pub(crate) fn leaves(&mut self, key: &str, how: Left) {
        let (name, _) = out(&mut self.pending, &mut self.walk, key);
        tracing::debug!("a take leaves its walk: {how:?}, known {}", name.is_some());
    }

    /// Take `pending.job` of render `pending.ask` is noted as sent under `key`, just before its run is recorded.
    pub(crate) fn sends(&mut self, key: &str, pending: Pending) {
        let job = pending.job_of(key);
        if let Some(ask) = self.walk.asks.iter_mut().find(|ask| ask.id == pending.ask) {
            ask.sent.insert(name_key(&pending.asset));
            ask.takes.0.retain(|take| take.key != job);
        }
        self.pending.0.insert(key.to_owned(), pending);
    }

    /// One shot of video `pending.job` is noted as sent under `key`. The video itself stays asked for until it's put together.
    pub(crate) fn sends_shot(&mut self, key: &str, pending: Pending) {
        self.pending.0.insert(key.to_owned(), pending);
    }

    /// What was noted as sent under `key` never was: its render owes it again, under the same key and number, unless someone stopped it. False:
    /// nothing says what it was asked as, so it stays, and is its caller's to end (`Lock::fails`).
    #[must_use]
    pub(crate) fn owe_again(&mut self, key: &str) -> bool {
        let Some(sent) = self.pending.0.get(key) else { return true };
        // A shot's run: its video is still asked for, and asks for it again.
        if sent.stopped || sent.version.of_shot.is_some() {
            self.pending.0.remove(key);
            return true;
        }
        let Some(ask) = self.walk.asks.iter_mut().find(|ask| ask.id == sent.ask).filter(|_| sent.take.is_some()) else { return false };
        let Some(Pending { asset, take: Some(take), .. }) = self.pending.0.remove(key) else { return false };
        ask.sent.remove(&name_key(&asset));
        ask.takes.push(Take { asset, ..*take });
        true
    }

    /// What was sent under `key` is over: its version is listed, or its box is gone. Its job may have more to send.
    pub(crate) fn over(&mut self, key: &str) {
        self.pending.0.remove(key);
    }

    /// This copy of a walk without what was sent under `keys`: what a look at it leaves out. It's never saved.
    pub(crate) fn looked_at_without(mut self, keys: &[String]) -> Self {
        self.pending.0.retain(|key, _| !keys.contains(key));
        self
    }
}

impl Lock {
    /// As `WalkFile::leaves`.
    pub(crate) fn leaves(&mut self, key: &str, _how: Left) {
        out(&mut self.pending, &mut self.walk, key);
    }

    /// Take `key` can't be made: its box says why from this write on. `there`: whether its box is still in the project; a deleted one gets no row,
    /// which would stand in the way of its undo. False: the walk had no such take.
    pub(crate) fn fails(&mut self, key: &str, kind: &str, failed: Failed, there: impl Fn(&str) -> bool) -> bool {
        let asked = self.walk.asks.iter().flat_map(|ask| &ask.takes).find(|take| take.key == key).and_then(|take| take.upscales().map(str::to_owned));
        let upscales = asked.or_else(|| Some(self.pending.get(key)?.version.upscale_of.as_ref()?.take.clone()));
        let (Some(name), _) = out(&mut self.pending, &mut self.walk, key) else { return false };
        if there(&name) {
            self.failed(&name, kind, upscales.map(|take| (take, key)), failed);
        }
        true
    }

    /// Box `name` says why, or with `upscale`, its take's id and its own, that take does: the take is there, and nothing of the box failed.
    pub(crate) fn failed(&mut self, name: &str, kind: &str, upscale: Option<(String, &str)>, failed: Failed) {
        let held = self.asset_mut(name, kind);
        match upscale {
            Some((take, id)) => drop(held.upscales_failed.insert(take, UpscaleFailed { id: id.to_owned(), error: failed.error, run: failed.run })),
            None => held.failed = Some(failed),
        }
    }

    /// Render `id` is done. A take of it that nobody ended stays, and is its caller's to end first (`fails`).
    pub(crate) fn finishes(&mut self, id: &str) {
        self.walk.asks.0.retain(|ask| ask.id != id || !ask.takes.is_empty());
        if self.walk.asks.is_empty() {
            self.walk.asked.clear();
        }
    }

    /// Whether what was sent under `key` is a version of its box already, by its id.
    pub(crate) fn lists(&self, key: &str) -> bool {
        self.pending.get(key).filter(|sent| !sent.version.id.is_empty()).is_some_and(|sent| {
            self.asset(&sent.asset).is_some_and(|held| held.on_record().any(|version| version.id == sent.version.id))
        })
    }

    /// What was sent under `key` is listed as its box's version in this write. Its job may have more to send.
    pub(crate) fn lands(&mut self, key: &str) -> Option<Pending> {
        self.pending.0.remove(key)
    }
}

impl Failed {
    /// Before it had a run.
    pub(crate) fn of(error: api::error::Error) -> Self {
        Self { inputs: None, error, run: None }
    }
}

impl Ask {
    /// This render, which no walk has yet, without the takes of it that `gone` names: another makes them, or they were canceled as it was planned.
    pub(crate) fn planned_without(&mut self, mut gone: impl FnMut(&Take) -> bool) {
        self.takes.0.retain(|take| !gone(take));
    }
}

/// Of the walk's: nothing is taken out of it here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct List<T>(Vec<T>);

impl<T> Default for List<T> {
    fn default() -> Self { Self(vec![]) }
}

impl<T> Deref for List<T> {
    type Target = [T];
    fn deref(&self) -> &[T] { &self.0 }
}

impl<T> DerefMut for List<T> {
    fn deref_mut(&mut self) -> &mut [T] { &mut self.0 }
}

impl<T> List<T> {
    pub(crate) fn push(&mut self, one: T) { self.0.push(one); }

    /// For `skip_serializing_if`.
    pub(crate) fn is_none(held: &Self) -> bool { held.0.is_empty() }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) { self.0.clear(); }
}

impl<T> From<Vec<T>> for List<T> {
    fn from(held: Vec<T>) -> Self { Self(held) }
}

impl<T> FromIterator<T> for List<T> {
    fn from_iter<I: IntoIterator<Item = T>>(held: I) -> Self { Self(held.into_iter().collect()) }
}

impl<T> Extend<T> for List<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, more: I) { self.0.extend(more); }
}

impl<T> IntoIterator for List<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter { self.0.into_iter() }
}

impl<'a, T> IntoIterator for &'a List<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}

impl<'a, T> IntoIterator for &'a mut List<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter_mut() }
}

/// What's on its way, by the key it was sent under: as `List`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct OnItsWay(BTreeMap<String, Pending>);

impl Deref for OnItsWay {
    type Target = BTreeMap<String, Pending>;
    fn deref(&self) -> &Self::Target { &self.0 }
}

impl OnItsWay {
    pub(crate) fn get_mut(&mut self, key: &str) -> Option<&mut Pending> { self.0.get_mut(key) }
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut Pending> { self.0.values_mut() }
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (&String, &mut Pending)> { self.0.iter_mut() }
    pub(crate) fn is_none(held: &Self) -> bool { held.0.is_empty() }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) { self.0.clear(); }

    /// On its way with nothing asked for it.
    #[cfg(test)]
    pub(crate) fn insert(&mut self, key: String, sent: Pending) -> Option<Pending> { self.0.insert(key, sent) }

    /// As a project was written that a test begins with.
    #[cfg(test)]
    pub(crate) fn given(held: BTreeMap<String, Pending>) -> Self { Self(held) }
}

impl Extend<(String, Pending)> for OnItsWay {
    fn extend<I: IntoIterator<Item = (String, Pending)>>(&mut self, more: I) { self.0.extend(more); }
}

impl<'a> IntoIterator for &'a mut OnItsWay {
    type Item = (&'a String, &'a mut Pending);
    type IntoIter = std::collections::btree_map::IterMut<'a, String, Pending>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter_mut() }
}

impl IntoIterator for OnItsWay {
    type Item = (String, Pending);
    type IntoIter = std::collections::btree_map::IntoIter<String, Pending>;
    fn into_iter(self) -> Self::IntoIter { self.0.into_iter() }
}

impl<'a> IntoIterator for &'a OnItsWay {
    type Item = (&'a String, &'a Pending);
    type IntoIter = std::collections::btree_map::Iter<'a, String, Pending>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}
