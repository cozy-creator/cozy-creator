//! A message to a chat can be several asks in a row: its model calls a function, Cozy does that and asks it on. Meanwhile their machine keeps
//! the GPU free for the next one, so a render beside them pauses once and not for each (cl-1950).
use api::{
    calcifer::{Event, Run},
    error::Error,
    ids::RunId,
};
use tokio::sync::broadcast::error::RecvError;

use super::{Project, graph::name_key, host::Host};

/// `run`, an ask of chat `chat`, once it ended. From when its machine took it on, that holds.
pub(super) async fn ended(host: &Host, project: &Project, chat: &str, run: &RunId) -> Result<Run, Error> {
    let api = host.api();
    let calcifer = &api.calcifer;
    let mut tail = calcifer.subscribe();
    let ended = host.ended(run);
    tokio::pin!(ended);
    loop {
        let taken = host.any(run).filter(|run| run.accepted_at_ms.is_some()).and_then(|run| run.machine);
        if let Some(machine) = taken {
            let mut holds = project.holds.lock().expect("holds lock");
            if holds.get(chat).is_none_or(|(on, hold)| *on != machine || hold.over()) {
                holds.insert(chat.to_owned(), (machine, calcifer.hold(run)));
            }
            break;
        }
        loop {
            tokio::select! {
                done = &mut ended => return done,
                heard = tail.recv() => match heard {
                    Ok((id, event)) if id == *run => {
                        // It can't go there now: what it would be free for may be what it waits for, as an update does for the render.
                        if matches!(event, Event::Waiting { reason, .. } if !reason.is_empty()) {
                            project.holds.lock().expect("holds lock").remove(chat);
                        }
                        break;
                    }
                    Ok(_) => {}
                    Err(RecvError::Lagged(_)) => break,
                    Err(RecvError::Closed) => return ended.await,
                },
            }
        }
    }
    ended.await
}

/// Lets go for those of `boxes` that are chats: their next ask doesn't go now, and what it waits for, a render or a machine, may be what the
/// GPU is kept from.
pub(super) fn let_go<'a>(project: &Project, boxes: impl Iterator<Item = &'a str>) {
    let mut holds = project.holds.lock().expect("holds lock");
    if !holds.is_empty() {
        boxes.for_each(|name| drop(holds.remove(&name_key(name))));
    }
}

/// Lets go for each chat of which nothing goes on by itself any more: it's through, or waits for its person or a render.
pub(super) fn settle(project: &Project) {
    let mut holds = project.holds.lock().expect("holds lock");
    if holds.is_empty() {
        return;
    }
    let Ok(walk) = project.folder.walk_now() else { return holds.clear() };
    let mut going: std::collections::BTreeSet<String> = walk.walk.works.values().filter(|work| work.goes_on()).map(|work| name_key(&work.name)).collect();
    going.extend(walk.pending.values().filter(|pending| pending.version.turn.is_some()).map(|pending| name_key(&pending.asset)));
    going.extend(walk.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| take.chat.is_some()).map(|take| name_key(&take.asset)));
    holds.retain(|chat, _| going.contains(chat));
}
