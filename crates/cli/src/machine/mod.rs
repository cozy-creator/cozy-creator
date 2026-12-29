//! `cozy machine`: this computer's machine (`local`, started when used), machines rented on any
//! Hub, and other computers' machines added by address. Every machine is reached through Calcifer.
use std::{
    io::{IsTerminal as _, Read as _},
    path::PathBuf,
    process::ExitCode,
};

use clap::Subcommand;
use api::{
    calcifer::{
        JoinMachine, Machine, MachineKind, MachineList, MachineShare, PeerTier,
        ShareMachine, UnsharedPeer, clock,
    },
    error::{Error, Kind},
};

use crate::{Context, output};

mod end;
mod source;
mod history;
pub(crate) mod list;
mod live;
mod local;
pub(crate) use end::activate;
pub(crate) use local::{Adopted, adopt};
mod rent;

pub(crate) use list::status_fields;
pub(crate) use live::Following;
pub(crate) use rent::{Followed, Notices, agreed, follow as until_ready};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand, Debug)]
enum Verb {
    /// List local, rented and added machines.
    #[command(alias = "list")]
    Ls {
        /// Show rental history and daily spending totals.
        #[arg(long)]
        history: bool,
        /// Show rental history from the last 90s, 30m, 48h, 7d, or 2w.
        #[arg(long, value_name = "DURATION", value_parser = crate::util::parse_since)]
        since: Option<jiff::SignedDuration>,
    },
    /// Show rental history and daily spending totals.
    History {
        /// Show rental history from the last 90s, 30m, 48h, 7d, or 2w.
        #[arg(long, value_name = "DURATION", value_parser = crate::util::parse_since)]
        since: Option<jiff::SignedDuration>,
    },
    /// Show a machine's status and activity.
    Show {
        /// Machine name or rental ID.
        name: String,
    },
    /// Show a machine's logs.
    Logs {
        /// Machine name or rental ID.
        name: String,
        #[command(flatten)]
        query: crate::daemon::LogQuery,
    },
    // Follows the order to its end. Exit 0 means ready, 1 means the order ended
    // without a machine, and 3 means the caller stopped following a live order.
    // JSON emits the quote, rental.accepted, and the ready or unfollowed record.
    /// Rent a machine, or list available GPUs when no SKU is given.
    Rent(rent::Rent),
    // Billing stops when the Hub confirms termination. Ctrl-C stops following
    // the request while Calcifer continues to carry it out.
    /// End a rental or remove an added machine after its outputs arrive.
    #[command(aliases = ["rm", "remove"])]
    End {
        /// Machine name or rental ID.
        name: String,
        /// Accepted for compatibility; `cozy machine end` always shuts down immediately.
        #[arg(long)]
        force: bool,
    },
    /// Reset a rental's 15-minute idle timer.
    Keepalive {
        /// Rental name or ID.
        name: String
    },
    /// Wake a parked rental and attach its client-sealed portable volume if configured.
    Wake {
        /// Rental name or ID.
        name: String,
        /// Optional region name scoping this account's local portable encrypted volume key file.
        #[arg(long, value_name = "REGION")]
        volume_region: Option<String>,
        /// Explicitly pin a newly encountered or changed volume host (`HOST_ID=SHA256`).
        #[arg(long = "trust-volume-host", value_name = "HOST_ID=SHA256")]
        trust_volume_host: Vec<String>,
    },
    /// Evict idle GPU executors/daemons and pause speculative prewarm (or `--resume` prewarm).
    Evict {
        /// Machine name or rental ID.
        name: String,
        /// Resume speculative prewarm on this machine instead of evicting idle executors.
        #[arg(long)]
        resume: bool,
    },
    /// Deterministically replay a machine's scheduler WAL and verify state hashes.
    Replay {
        /// Machine name or rental ID (defaults to `local`).
        #[arg(default_value = "local")]
        name: String,
        /// Optional starting WAL sequence number.
        #[arg(long, value_name = "SEQ")]
        from_seq: Option<u64>,
    },
    /// Open a root SSH session on a rental, or run a command.
    Ssh {
        /// Rental name or ID.
        name: String,
        /// Remote command to run instead of opening a shell.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Update a machine's Cozy binary or Strassen runtime.
    Update {
        /// Machine name or rental ID.
        name: String,
        // A dev binary on local also replaces the installed CLI and Calcifer.
        /// Cozy binary version, local binary or source checkout.
        #[arg(long, value_name = "VERSION|PATH")]
        engine: Option<String>,
        /// Strassen sidecar file, .tar.gz bundle, or artifact dir to hot-swap (dev).
        #[arg(long, value_name = "PATH")]
        strassen: Option<String>,
        /// Compile a local Cozy checkout on your dev rental and hot-swap it without SSH.
        #[arg(long, value_name = "DIR")]
        source: Option<String>,
        /// Compile --engine DIR or --strassen DIR on your dev rental before activation.
        #[arg(long)]
        remote_build: bool,
        /// List the selected source paths, sizes and digest without uploading or starting an update.
        #[arg(long)]
        list_source: bool,
        // This development limit persists across machine updates and restarts.
        /// Limit memory per GPU, e.g. 8GiB. Use off to remove the limit.
        #[arg(long, value_name = "SIZE|off", value_parser = gpu_memory_limit)]
        gpu_memory_limit: Option<u64>,
        /// Use shared or dedicated GPU mode.
        #[arg(long, value_name = "shared|dedicated", value_parser = machine_mode)]
        mode: Option<api::config::MachineMode>,
    },
    /// Pin this project's runs to these machines, each run to whichever finishes first; with none, any machine.
    Use {
        /// Machine names, by space or comma (`local,ryuk`).
        #[arg(value_name = "MACHINE", value_delimiter = ',')]
        machines: Vec<String>,
    },
    /// Create a short-lived single-use pairing token to share this computer's machine.
    Share {
        /// `compute`: the joining computer may run work here, behind yours. `vault`: it's yours too, so it may also sync encrypted projects, and its chats and rewrites go first and pause a render here, as this computer's do.
        #[arg(long, default_value = "compute", value_name = "compute|vault", value_parser = peer_tier)]
        tier: PeerTier,
        /// Token lifetime in seconds (default 300, max 900).
        #[arg(long, default_value_t = 300, value_name = "SECONDS")]
        ttl: u64,
    },
    /// Pair with another computer's machine using a single-use token from `cozy machine share`.
    /// Reads the token from `--token-file <FILE|->`, piped stdin, or an interactive prompt (never argv).
    Join {
        /// Read the pairing token from this file (`-` for stdin).
        #[arg(long, value_name = "FILE")]
        token_file: Option<PathBuf>,
        /// Local alias to use for this paired machine.
        #[arg(long, value_name = "ALIAS")]
        name: Option<String>,
    },
    /// Remove a paired peer from this computer's allowlist and close its open streams.
    Unshare {
        /// Peer name (from `cozy machine show local`) or base64url public key.
        name: String,
    },
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.verb {
        Verb::Ls { history, since } if history || since.is_some() => history::list(ctx, since).await,
        Verb::Ls { .. } => list::list(ctx).await,
        Verb::History { since } => history::list(ctx, since).await,
        Verb::Show { name } => list::show(ctx, &name).await,
        Verb::Logs { name, query } => crate::daemon::machine_log(ctx, &name, &query).await,
        Verb::Rent(rent) => rent::exec(ctx, rent).await,
        Verb::End { name, force } => end::end(ctx, &name, force).await,
        Verb::Keepalive { name } => end::keepalive(ctx, &name).await,
        Verb::Wake {
            name,
            volume_region,
            trust_volume_host,
        } => wake(ctx, &name, volume_region, trust_volume_host).await,
        Verb::Evict { name, resume } => end::evict(ctx, &name, resume).await,
        Verb::Replay { name, from_seq } => end::replay(ctx, &name, from_seq).await,
        Verb::Ssh { name, command } => ssh(ctx, &name, &command).await,
        Verb::Update {
            name,
            engine,
            strassen,
            source,
            remote_build,
            list_source,
            gpu_memory_limit,
            mode,
        } => {
            end::update(
                ctx,
                &name,
                engine,
                strassen,
                source,
                remote_build,
                list_source,
                gpu_memory_limit,
                mode,
            )
            .await
        }
        Verb::Share { tier, ttl } => share(ctx, tier, ttl).await,
        Verb::Join { token_file, name } => join(ctx, token_file, name).await,
        Verb::Unshare { name } => unshare(ctx, &name).await,
        Verb::Use { machines } => use_machines(ctx, machines).await,
    }
}

/// What a person is told of a machine that takes no work of an encrypted project.
fn takes_no_encrypted(m: &api::calcifer::Machine) -> Option<&str> {
    let said = m.status.as_ref()?.takes_no_encrypted.trim_end_matches('.');
    (!said.is_empty()).then_some(said)
}

/// `cozy machine use` (cl-873): the current project's machines, which its runs and renders go to unless a run names its own.
async fn use_machines(ctx: &Context, machines: Vec<String>) -> Result<ExitCode, Error> {
    let project = crate::project::identity(ctx).await?;
    let path = crate::calcifer_client::path(&["v1", "projects", &project.id, "machines"]);
    let kept: api::calcifer::project::Machines = ctx.calcifer().await?.put(&path, &api::calcifer::project::Machines { machines, ..Default::default() }).await?;
    if ctx.json {
        output::json(&kept);
        return Ok(ExitCode::SUCCESS);
    }
    let said = match kept.machines.as_slice() {
        [] => "This project's runs go to any machine.".to_owned(),
        [one] => format!("This project's runs go to {one}."),
        names => format!("This project's runs go to {}, each to whichever finishes first.", names.join(", ")),
    };
    output::say(ctx, &said);
    kept.said.iter().for_each(|passed_over| output::warn(passed_over));
    output::next(ctx, &["cozy run <[org/]package/function>", "cozy status"]);
    Ok(ExitCode::SUCCESS)
}

fn machine_mode(text: &str) -> Result<api::config::MachineMode, String> {
    match text {
        "shared" => Ok(api::config::MachineMode::Shared),
        "dedicated" => Ok(api::config::MachineMode::Dedicated),
        _ => Err("mode must be shared or dedicated".into()),
    }
}

fn peer_tier(text: &str) -> Result<PeerTier, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "compute" => Ok(PeerTier::Compute),
        "vault" | "vault_peer" => Ok(PeerTier::VaultPeer),
        _ => Err("tier must be compute or vault".into()),
    }
}

/// `--gpu-memory-limit`: a size, or `off` (0, which the machine reads as no limit).
fn gpu_memory_limit(text: &str) -> Result<u64, String> {
    match text {
        "off" => Ok(0),
        size => match api::config::parse_size(size)? {
            0 => Err("a limit of 0 bytes: write `off` to lift it".into()),
            bytes => Ok(bytes),
        },
    }
}

/// The route of one machine, by name, alias or rental id: `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`.
pub(crate) fn route(name: &str) -> Result<String, Error> {
    let mut bytes = name.bytes();
    let first = bytes.next().is_some_and(|b| b.is_ascii_alphanumeric());
    if !first
        || name.len() > 128
        || !bytes.all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err(Error::new(
            Kind::Usage,
            "machine_name_invalid",
            format!("{name:?} is not a machine name or rental id"),
        )
        .next("cozy machine ls"));
    }
    Ok(format!("/v1/machines/{name}"))
}

/// The machine `text` names, by Calcifer's one resolver: a live machine's name or the name it had
/// before, or any machine's rental id. Every `--on` that reads a machine resolves it here.
pub(crate) async fn machine(ctx: &Context, text: &str) -> Result<Machine, Error> {
    ctx.calcifer().await?.get(&route(text)?).await
}

/// How `machine show` and `ls` read machines: inside a project, as that project's own reader, which hears its runs waiting on a
/// machine's downloads by name, not only counted (cl-1230).
pub(crate) async fn reader(ctx: &Context) -> Vec<(&'static str, String)> {
    crate::project::address(ctx).await.map(|project| vec![("project", project.id)]).unwrap_or_default()
}

async fn unshare(ctx: &Context, name: &str) -> Result<ExitCode, Error> {
    api::calcifer::local_usable("local")?;
    let path = crate::calcifer_client::path(&["v1", "machines", "local", "peers", name.trim()]);
    let answer: UnsharedPeer = ctx.calcifer().await?.delete(&path).await?;
    if ctx.json {
        output::json(&answer);
        return Ok(ExitCode::SUCCESS);
    }
    if answer.removed {
        output::say(ctx, &format!("Unshared this computer with {}. Its open streams have been closed.", answer.name));
    } else {
        output::say(ctx, &format!("{} was not in this computer's allowlist.", answer.name));
    }
    Ok(ExitCode::SUCCESS)
}

async fn share(ctx: &Context, tier: PeerTier, ttl: u64) -> Result<ExitCode, Error> {
    let ask = ShareMachine {
        tier: Some(tier),
        ttl_secs: Some(ttl),
    };
    let shared: MachineShare = ctx
        .calcifer()
        .await?
        .post("/v1/machines/share", &ask, None)
        .await?;
    if ctx.json {
        output::json(&shared);
        return Ok(ExitCode::SUCCESS);
    }
    let expires = clock((shared.expires_at_ms - now_ms()).max(0));
    let addresses = if shared.addresses.is_empty() {
        "—".to_owned()
    } else {
        shared.addresses.join(", ")
    };
    output::Record::new()
        .field("tier", shared.tier.as_str())
        .field("expires in", expires)
        .field("addresses", addresses)
        .field("token", &shared.token)
        .note("on the other computer: cozy machine join --token-file - (or paste at the `cozy machine join` prompt)")
        .print(ctx);
    Ok(ExitCode::SUCCESS)
}

fn read_pairing_token(token_file: Option<&PathBuf>) -> Result<String, Error> {
    let io_err = |e: std::io::Error| {
        Error::new(
            Kind::Usage,
            "pairing_token_unreadable",
            format!("cannot read pairing token: {e}"),
        )
    };
    let raw = if let Some(path) = token_file {
        let mut bytes = Vec::new();
        if path.as_os_str() == "-" {
            std::io::stdin()
                .take(4097)
                .read_to_end(&mut bytes)
                .map_err(io_err)?;
        } else {
            std::fs::File::open(path)
                .map_err(io_err)?
                .take(4097)
                .read_to_end(&mut bytes)
                .map_err(io_err)?;
        }
        if bytes.len() > 4096 {
            return Err(Error::new(
                Kind::Usage,
                "pairing_token_invalid",
                "pairing token exceeds 4096 bytes",
            ));
        }
        String::from_utf8(bytes)
            .map_err(|_| {
                Error::new(
                    Kind::Usage,
                    "pairing_token_invalid",
                    "pairing token must be UTF-8",
                )
            })?
            .trim()
            .to_owned()
    } else if !std::io::stdin().is_terminal() {
        let mut bytes = Vec::new();
        std::io::stdin()
            .take(4097)
            .read_to_end(&mut bytes)
            .map_err(io_err)?;
        if bytes.len() > 4096 {
            return Err(Error::new(
                Kind::Usage,
                "pairing_token_invalid",
                "pairing token exceeds 4096 bytes",
            ));
        }
        String::from_utf8(bytes)
            .map_err(|_| {
                Error::new(
                    Kind::Usage,
                    "pairing_token_invalid",
                    "pairing token must be UTF-8",
                )
            })?
            .trim()
            .to_owned()
    } else {
        crate::project::vault::credential(None, "Pairing token: ", false)?
            .trim()
            .to_owned()
    };
    if raw.is_empty() {
        return Err(Error::new(
            Kind::Usage,
            "pairing_token_invalid",
            "an empty pairing token is not accepted",
        ));
    }
    Ok(raw)
}

async fn join(ctx: &Context, token_file: Option<PathBuf>, name: Option<String>) -> Result<ExitCode, Error> {
    if let Some(ref alias) = name {
        route(alias)?;
    }
    let token = read_pairing_token(token_file.as_ref())?;
    let ask = JoinMachine { token, name };
    let joined: Machine = ctx
        .calcifer()
        .await?
        .post("/v1/machines/join", &ask, None)
        .await?;
    if ctx.json {
        output::json(&joined);
        return Ok(ExitCode::SUCCESS);
    }
    output::Record::new()
        .field("machine", &joined.name)
        .field("tier", joined.tier.map_or("—", |t| t.as_str()))
        .field("address", joined.address.as_deref().unwrap_or("—"))
        .field(
            "fingerprint",
            joined.fingerprint.map_or("—".into(), |f| f.to_string()),
        )
        .field("state", list::state_cell(&joined))
        .print(ctx);
    output::next(
        ctx,
        &[
            &format!("cozy run <[org/]package/function> --on {}", joined.name),
            &format!("cozy machine show {}", joined.name),
        ],
    );
    Ok(ExitCode::SUCCESS)
}

/// `cozy machine wake`: wakes a parked rental through Calcifer.
async fn wake(
    ctx: &Context,
    name: &str,
    volume_region: Option<String>,
    trust_volume_host: Vec<String>,
) -> Result<ExitCode, Error> {
    let path = format!("{}/wake", route(name)?);
    let mut trusted_host_fingerprints = rent::parse_trusted_host_fingerprints(&trust_volume_host)?;
    let calcifer = ctx.calcifer().await?;
    let volume_region = volume_region
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let woke: Machine = loop {
        let body = api::calcifer::WakeMachineRequest {
            volume_region: volume_region.clone(),
            trusted_host_fingerprints: trusted_host_fingerprints.clone(),
        };
        match calcifer.post::<_, Machine>(&path, &body, None).await {
            Ok(woke) => break woke,
            Err(e) if e.code == "host_identity_unpinned" => {
                if let Some((host_id, fp)) = rent::confirm_unpinned_host(ctx, &e)? {
                    trusted_host_fingerprints.insert(host_id, fp);
                    continue;
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        }
    };
    if ctx.json {
        output::json(&woke);
        return Ok(ExitCode::SUCCESS);
    }
    anstream::println!("{}: {}", woke.called(), list::state_cell(&woke));
    Ok(ExitCode::SUCCESS)
}

/// `cozy machine ssh`: runs `Machine.ssh`, for a rental rented with `--ssh`.
async fn ssh(ctx: &Context, name: &str, command: &[String]) -> Result<ExitCode, Error> {
    let m = machine(ctx, name).await?;
    let Some(login) = &m.ssh else {
        return Err(no_login(ctx, &m).await);
    };
    let mut ssh = ssh_command(&login.args, command)?;
    let unstarted = |e: std::io::Error| {
        Error::new(Kind::Unavailable, "ssh_unavailable", format!("ssh: {e}"))
            .remedy("install an OpenSSH client")
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        Err(unstarted(ssh.exec()))
    }
    #[cfg(not(unix))]
    {
        let status = ssh.status().map_err(unstarted)?;
        Ok(ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8))
    }
}

fn ssh_command(login_args: &[String], command: &[String]) -> Result<std::process::Command, Error> {
    let Some((program, rest)) = login_args.split_first() else {
        return Err(Error::new(
            Kind::Unavailable,
            "ssh_unavailable",
            "machine SSH login has no command to run",
        ));
    };
    let mut ssh = std::process::Command::new(program);
    ssh.args(rest);
    if !command.is_empty() {
        ssh.arg("--").args(command);
    }
    Ok(ssh)
}

/// Why `machine ssh` has no login for `m`: not a rental, this computer signed out of its Hub (whose
/// word is the login, checked first: a listing kept from before says nothing now), rented without a key,
/// not ready yet, or its Hub's word missing (it did not answer).
async fn no_login(ctx: &Context, m: &Machine) -> Error {
    let name = &m.name;
    if m.kind != MachineKind::Rental {
        return Error::new(Kind::Usage, "machine_ssh_none", format!("{name} is not a rental; connect using its owner's SSH details"));
    }
    let list = match ctx.calcifer().await {
        Ok(calcifer) => calcifer.get::<MachineList>("/v1/machines?refresh=true").await.ok(),
        Err(_) => None,
    };
    let hub = &m.hub;
    if list.as_ref().is_some_and(|list| list.signed_out.contains(hub)) {
        return Error::credential(
            "not_logged_in",
            format!("{name}'s SSH login comes from its Hub, and this computer is not signed in to {hub}"),
        )
        .next(ctx.config.login(hub));
    }
    match &m.rental {
        Some(rental) if rental.ssh_key => {
            Error::new(Kind::Unavailable, "machine_ssh_booting", format!("{name} is not ready yet: root logs in with your SSH key once it is"))
                .next(format!("cozy machine show {name}"))
        }
        Some(rental) => Error::new(Kind::Usage, "machine_ssh_none", format!("{name} has no SSH key; keys must be added when renting"))
            .next(format!("cozy machine rent {} --ssh", rental.sku)),
        None => match list.as_ref().and_then(|list| list.unanswered.iter().find(|problem| problem.hub == *hub)) {
            Some(problem) => Error::new(
                Kind::Unavailable,
                "hub_unanswered",
                format!("{name}'s SSH login comes from its Hub, which did not answer: {}", problem.message),
            )
            .next(format!("cozy machine ssh {name}")),
            None => Error::new(
                Kind::Unavailable,
                "machine_ssh_unheard",
                format!("{name}'s Hub has not said how to reach it yet"),
            )
            .next(format!("cozy machine show {name}")),
        },
    }
}

/// Whether a machine advertises the zero-Python Strassen native executor.
pub(crate) fn is_strassen(status: &api::calcifer::MachineStatus) -> bool {
    status.node.executor_backend.eq_ignore_ascii_case("strassen")
}

/// The line `machine ls` and `status` show where this OS runs no models itself (no `local`).
pub(crate) fn local_note() -> Option<String> {
    let off = api::calcifer::local_usable("local").err()?;
    Some(format!("{}: {}", off.message, off.remedy.as_deref().unwrap_or_default()))
}

/// Money as people read it: `$3.19`.
pub(crate) fn usd(micros: i64) -> String {
    format!("${:.2}", micros as f64 / 1e6)
}

use crate::util::now_ms;

#[cfg(test)]
mod tests {
    use super::{Args, Verb, ssh_command};
    use clap::Parser;

    #[derive(Parser)]
    struct MachineCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn ssh_command_rejects_empty_login_args_without_panicking() {
        let error = ssh_command(&[], &[]).unwrap_err();
        assert_eq!(error.code, "ssh_unavailable");

        let cmd = ssh_command(&["ssh".into(), "root@example".into()], &["uptime".into()]).unwrap();
        assert_eq!(cmd.get_program(), "ssh");
        let args: Vec<_> = cmd.get_args().collect();
        assert_eq!(args, ["root@example", "--", "uptime"]);
    }

    #[test]
    fn machine_end_accepts_rm_and_remove_aliases() {
        for alias in ["end", "rm", "remove"] {
            let parsed = MachineCli::try_parse_from(["machine", alias, "ryuk"]).unwrap();
            assert!(matches!(parsed.args.verb, Verb::End { ref name, force: false } if name == "ryuk"));
        }
    }

    #[test]
    fn machine_history_and_ls_since_use_unified_duration_parser() {
        let parsed = MachineCli::try_parse_from(["machine", "history"]).unwrap();
        assert!(matches!(parsed.args.verb, Verb::History { since: None }));

        let parsed = MachineCli::try_parse_from(["machine", "history", "--since", "90s"]).unwrap();
        assert!(matches!(
            parsed.args.verb,
            Verb::History { since: Some(d) } if d == jiff::SignedDuration::from_secs(90)
        ));

        let parsed = MachineCli::try_parse_from(["machine", "ls", "--since", "7d"]).unwrap();
        assert!(matches!(
            parsed.args.verb,
            Verb::Ls { history: false, since: Some(d) } if d == jiff::SignedDuration::from_secs(7 * 86_400)
        ));
    }

    #[test]
    fn machine_update_rejects_removed_runtime_and_tensorfs_flags() {
        assert!(MachineCli::try_parse_from([
            "machine",
            "update",
            "ryuk",
            "--runtime",
            "0.30.0",
        ]).is_err());
        assert!(MachineCli::try_parse_from([
            "machine",
            "update",
            "ryuk",
            "--tensorfs",
            "0.4.0",
        ]).is_err());
    }

    #[test]
    fn machine_share_and_join_parse_expected_flags() {
        let default_share = MachineCli::try_parse_from(["machine", "share"]).unwrap();
        assert!(matches!(
            default_share.args.verb,
            Verb::Share {
                tier: api::calcifer::PeerTier::Compute,
                ttl: 300
            }
        ));

        let vault_share = MachineCli::try_parse_from([
            "machine", "share", "--tier", "vault", "--ttl", "600",
        ])
        .unwrap();
        assert!(matches!(
            vault_share.args.verb,
            Verb::Share {
                tier: api::calcifer::PeerTier::VaultPeer,
                ttl: 600
            }
        ));

        let join_default = MachineCli::try_parse_from(["machine", "join"]).unwrap();
        assert!(matches!(
            join_default.args.verb,
            Verb::Join {
                token_file: None,
                name: None
            }
        ));

        let join_named = MachineCli::try_parse_from([
            "machine",
            "join",
            "--token-file",
            "-",
            "--name",
            "studio",
        ])
        .unwrap();
        assert!(matches!(
            join_named.args.verb,
            Verb::Join { ref token_file, name: Some(ref alias) }
                if token_file.as_deref() == Some(std::path::Path::new("-")) && alias == "studio"
        ));

        assert!(MachineCli::try_parse_from(["machine", "join", "cozy-pair://v1/abc"]).is_err());
    }

    #[test]
    fn machine_evict_parses_default_and_resume_flags() {
        let evict = MachineCli::try_parse_from(["machine", "evict", "tonton"]).unwrap();
        assert!(matches!(
            evict.args.verb,
            Verb::Evict { ref name, resume: false } if name == "tonton"
        ));

        let resume = MachineCli::try_parse_from(["machine", "evict", "tonton", "--resume"]).unwrap();
        assert!(matches!(
            resume.args.verb,
            Verb::Evict { ref name, resume: true } if name == "tonton"
        ));
    }

    #[test]
    fn machine_replay_parses_default_and_from_seq_flags() {
        let local = MachineCli::try_parse_from(["machine", "replay"]).unwrap();
        assert!(matches!(local.args.verb, Verb::Replay { ref name, from_seq: None } if name == "local"));
        let seq = MachineCli::try_parse_from(["machine", "replay", "--from-seq", "42"]).unwrap();
        assert!(matches!(seq.args.verb, Verb::Replay { ref name, from_seq: Some(42) } if name == "local"));
        let remote = MachineCli::try_parse_from(["machine", "replay", "pod-1", "--from-seq", "7"]).unwrap();
        assert!(matches!(remote.args.verb, Verb::Replay { ref name, from_seq: Some(7) } if name == "pod-1"));
    }
}
