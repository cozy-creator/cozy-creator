//! Following one machine's updates on Calcifer's event stream (used by `machine end` and `machine rent`).
use api::{
    calcifer::{Machine, StreamEvent},
    error::{Error, Kind},
};

use tokio::task::JoinHandle;

use super::route;
use crate::calcifer_client::{Client, Watch};

type Resubscribe = JoinHandle<Result<(Watch<StreamEvent>, Machine), Error>>;

/// One machine as Calcifer says it changes, known by its rental id where it has one: the Hub may
/// rename a rental while it boots.
pub(crate) struct Following {
    watch: Watch<StreamEvent>,
    name: String,
    rental_id: Option<String>,
    /// Subscribing and reading again, which takes as long as the machine takes to answer.
    again: Option<Resubscribe>,
}

impl Following {
    /// Subscribes, then reads the machine (by name, alias or rental id): a change in between is
    /// in the stream.
    pub(crate) async fn open(calcifer: &Client, name: &str) -> Result<(Self, Machine), Error> {
        let (watch, machine) = Self::read(calcifer, name).await?;
        let following = Self {
            watch,
            name: machine.name.clone(),
            rental_id: machine.rental_id.clone(),
            again: None,
        };
        Ok((following, machine))
    }

    async fn read(calcifer: &Client, name: &str) -> Result<(Watch<StreamEvent>, Machine), Error> {
        let watch = calcifer.changes().await?;
        let machine = calcifer.get(&route(name)?).await?;
        Ok((watch, machine))
    }

    /// The machine as it next changes; `None` once it left the list.
    pub(crate) async fn next(&mut self, calcifer: &Client) -> Result<Option<Machine>, Error> {
        loop {
            match self.watch.change().await {
                Some(StreamEvent::MachineUpdated { machine }) if self.is(&machine) => {
                    self.name.clone_from(&machine.name);
                    return Ok(Some(*machine));
                }
                Some(StreamEvent::MachineRemoved { name }) if name == self.name => return Ok(None),
                Some(_) => {}
                // A stream that ended (Calcifer restarted, or this fell behind) may have missed a
                // change: subscribe and read again. One no longer named here has left the list.
                None => {
                    let again = self.again.get_or_insert_with(|| {
                        let id = self.rental_id.clone().unwrap_or_else(|| self.name.clone());
                        let calcifer = calcifer.clone();
                        tokio::spawn(async move { Self::read(&calcifer, &id).await })
                    });
                    let read = again.await;
                    self.again = None;
                    let read = read.map_err(|e| Error::new(Kind::Internal, "follow_failed", e.to_string()))?;
                    let (mut watch, machine) = match read {
                        Err(e) if e.kind == Kind::NotFound => return Ok(None),
                        read => read?,
                    };
                    watch.quiet = self.watch.quiet;
                    self.watch = watch;
                    self.name.clone_from(&machine.name);
                    self.rental_id.clone_from(&machine.rental_id);
                    return Ok(Some(machine));
                }
            }
        }
    }

    fn is(&self, machine: &Machine) -> bool {
        match &self.rental_id {
            Some(id) => machine.rental_id.as_ref() == Some(id),
            None => machine.name == self.name,
        }
    }
}
