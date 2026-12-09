//! The `machine-daemon` binary: thin remote machine daemon for RunPod/Vast pods and standalone
//! engine/Calcifer tests. `cozy machine serve` is the product's entry.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
use clap::{Parser, Subcommand};
use engine::{config::Flags, serve};
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "machine-daemon", version = ::api::VERSION)]
struct MachineDaemon {
    #[command(subcommand)]
    mode: Option<Mode>,
    #[command(flatten)]
    flags: Flags,
}

#[derive(Subcommand)]
enum Mode {
    /// The machine (the default): this computer's, or with --rental a pod's.
    Run(Flags),
    /// What this binary is, as JSON.
    Version {
        #[arg(long)]
        json: bool,
    },
    /// The machine's own process opening its GPUs.
    #[command(hide = true)]
    ProbeGpus {
        ids: String,
        #[arg(long)]
        contexts: bool,
    },
}

fn main() -> ExitCode {
    let daemon = MachineDaemon::parse();
    let done = match daemon.mode {
        None => return serve::machine(daemon.flags.lifetime()),
        Some(Mode::Run(flags)) => return serve::machine(flags.lifetime()),
        Some(Mode::Version { .. }) => serve::version(),
        Some(Mode::ProbeGpus { ids, contexts }) => {
            let contexts = contexts.then(|| "--contexts".into());
            return serve::probe_gpus(std::iter::once(ids.into()).chain(contexts));
        }
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!("{error}");
            ExitCode::FAILURE
        }
    }
}
