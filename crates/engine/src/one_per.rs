//! One at a time for each key; who has another key doesn't wait.
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{Arc, Mutex, PoisonError},
};

pub(crate) struct OnePer<K>(Mutex<HashMap<K, Arc<Mutex<()>>>>);

impl<K> Default for OnePer<K> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<K: Clone + Eq + Hash> OnePer<K> {
    /// `f`, once nobody else is at `key`.
    pub(crate) fn at<T>(&self, key: &K, f: impl FnOnce() -> T) -> T {
        let one = self
            .0
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_default()
            .clone();
        let done = {
            let _one = one.lock().unwrap_or_else(PoisonError::into_inner);
            f()
        };
        let mut all = self.0.lock().unwrap();
        if Arc::strong_count(&one) == 2 {
            all.remove(key);
        }
        done
    }
}
