//! This computer's machine, `local`: Calcifer starts it when something uses it and it exits
//! after 15 minutes idle, so nothing enables it. `cozy machine share` lets another
//! computer join via a single-use pairing token, which keeps it up.
use std::path::{Path, PathBuf};

use platform::lock::{Kind as LockKind, LockFile};
use api::error::Error;
use serde::Serialize;

use crate::Context;

/// The machine's root as Engine reads it: the config's `[machine] root` as written now.
fn machine_root(ctx: &Context) -> Result<PathBuf, Error> {
    let path = ctx.home.config();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let (config, _) = api::config::Config::parse(&text, &path.display().to_string())?;
    Ok(config.machine.root(&ctx.home))
}

fn lock(root: &Path) -> PathBuf {
    root.join("var/lib/cozy/machine/agent.lock")
}

/// What this computer's machine does with the binary `cozy update` installed: none runs, so the
/// next use starts it; or the one running moves to it once its runs end (its update is a job of
/// `local`'s: `cozy machine show local`), else once idle.
#[derive(Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(crate) enum Adopted {
    NotRunning,
    MovesWhenIdle,
    Moves,
}

pub(crate) fn adopt(ctx: &Context) -> Result<Adopted, Error> {
    let lock = lock(&machine_root(ctx)?);
    let free = !lock.exists() || matches!(LockFile::new(lock).try_lock(LockKind::Exclusive), Ok(Some(_)));
    Ok(match free {
        true => Adopted::NotRunning,
        false => Adopted::MovesWhenIdle,
    })
}
