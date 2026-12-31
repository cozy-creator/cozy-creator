pub(crate) mod auth;
mod cozy1;
pub(crate) mod http;
pub(crate) mod machine_runs;
pub(crate) mod machine_status;
pub(crate) mod machine_update;
mod server;
pub(crate) mod vault;

/// The machine API's types and Cozy-Cap live in `api`, shared with Calcifer and the CLI.
pub(crate) use api::{machine::capability, machine as v1};

pub(crate) use server::{booting, serve, serve_http, spawn_webrtc, tls, Boot, Leaf, MachineIdentity, RemotePairListener, WebRtcHandle};

pub(crate) const MACHINE_STOPPED: &str = "machine_stopped";

/// What a call or a stream on a machine that stopped ends with; its caller asks the one started next.
pub(crate) fn machine_stopped() -> ::api::error::Error {
    ::api::error::Error::unavailable(MACHINE_STOPPED, "this computer's machine is stopped")
}
