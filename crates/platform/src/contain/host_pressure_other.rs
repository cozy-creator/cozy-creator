//! Off Linux no event of the system's comes in time: the watcher is nudged, or looks again after a while.
use super::HostMode;
use crate::Result;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

pub struct Pressure(Nudge);

/// Engine's own events wake the watcher for a look.
#[derive(Clone, Default)]
pub struct Nudge(Arc<(Mutex<bool>, Condvar)>);

impl Nudge {
    pub fn send(&self) {
        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.0.1.notify_one();
    }
}

impl Pressure {
    pub fn arm(_: HostMode) -> Result<Self> {
        Ok(Self(Nudge::default()))
    }

    pub fn nudge(&self) -> Nudge {
        self.0.clone()
    }

    /// Blocks until a nudge comes, or `at_most` is over.
    pub fn wait(&mut self, at_most: Option<Duration>) -> Result<()> {
        let (nudged, came) = &*self.0.0;
        let still = nudged.lock().unwrap_or_else(PoisonError::into_inner);
        let mut nudged = match at_most {
            None => came.wait_while(still, |nudged| !*nudged).unwrap_or_else(PoisonError::into_inner),
            Some(time) => came.wait_timeout_while(still, time, |nudged| !*nudged).unwrap_or_else(PoisonError::into_inner).0,
        };
        *nudged = false;
        Ok(())
    }
}
