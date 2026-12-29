//! `cozy machine rent`: the catalog, and one paid order Calcifer places and keeps under its key.
use std::{
    io::Write as _,
    process::ExitCode,
};

use api::{
    calcifer::{Agreed, Ended, Machine, MachineKind, MachineState, NewMachine, Quote, RentalSku, RentalSkus, Rented, RunQuote, usd_an_hour},
    config::Origin,
    error::{Error, Kind},
};

use super::{Following, list::state_cell};
use crate::{Context, calcifer_client::Client, output};

#[derive(clap::Args, Debug)]
pub(crate) struct Rent {
    /// GPU product to rent. Omit to list available products.
    sku: Option<String>,
    /// Number of GPUs.
    #[arg(long, requires = "sku", value_parser = clap::value_parser!(u32).range(1..))]
    gpus: Option<u32>,
    /// Minimum disk space in GB. Defaults to 300 (a host that offers less gives its largest).
    #[arg(long, requires = "sku", value_parser = clap::value_parser!(u32).range(1..))]
    disk_gb: Option<u32>,
    /// SSH public key file. Omit the path to use your default key.
    #[arg(long, requires = "sku", value_name = "PUBLIC_KEY_FILE", num_args = 0..=1)]
    ssh: Option<Option<std::path::PathBuf>>,
    // Dev-only. The Hub prefers a datacenter with an NFS drive for this provider.
    /// Choose the GPU provider.
    #[arg(long, requires = "sku", value_parser = ["runpod", "vast"])]
    provider: Option<String>,
    /// Worker container image override (e.g. `strassen-cu132-linux-x86`).
    #[arg(long, requires = "sku", value_name = "IMAGE")]
    image: Option<String>,
    /// Region name scoping this account's local portable encrypted volume key file.
    #[arg(long, requires = "sku", value_name = "REGION")]
    volume_region: Option<String>,
    /// Acknowledge that your encrypted portable volume key lives only on this computer.
    #[arg(long, requires = "sku")]
    acknowledge_volume_key_loss: bool,
    /// Explicitly pin an unpinned remote volume host (`HOST_ID=SHA256`) before sealing an existing volume key.
    #[arg(long = "trust-volume-host", requires = "sku", value_name = "HOST_ID=SHA256")]
    trust_volume_host: Vec<String>,
}

pub(crate) async fn exec(ctx: &Context, rent: Rent) -> Result<ExitCode, Error> {
    let hub = ctx.hub();
    let provider = rent.provider.clone();
    let image = rent
        .image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let volume_region = rent
        .volume_region
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let Some(sku) = rent.sku else {
        return catalog(ctx, hub).await;
    };
    let gpus = rent.gpus.unwrap_or(1);
    let ssh_key = rent.ssh.as_ref().map(|file| ssh_key(ctx, file.as_deref())).transpose()?;
    let mut trusted_host_fingerprints = parse_trusted_host_fingerprints(&rent.trust_volume_host)?;
    // One key names this order: Calcifer keeps the ask under it, and a retry never orders twice.
    let mut key = crate::util::mint_key("rent");
    let ask = |agreed, ack_loss, trusted: &std::collections::BTreeMap<String, String>| NewMachine::Rent {
        sku: sku.clone(),
        hub: hub.to_string(),
        gpus: rent.gpus,
        disk_gb: rent.disk_gb,
        provider: provider.clone(),
        agreed,
        ssh_key: ssh_key.clone(),
        image: image.clone(),
        volume_region: volume_region.clone(),
        acknowledge_volume_key_loss: ack_loss,
        trusted_host_fingerprints: trusted.clone(),
    };
    let calcifer = ctx.calcifer().await?;
    // The Hub's price for exactly this order, agreed before it is placed or resumed. Calcifer
    // admits the product first: an explicit ask is honoured or refused, never widened.
    let quote: Quote = calcifer
        .post(
            "/v1/rental-quotes",
            &ask(None, rent.acknowledge_volume_key_loss, &trusted_host_fingerprints),
            None,
        )
        .await?;
    let quoted = RunQuote {
        sku: sku.clone(),
        gpus: Some(gpus),
        quote,
        note: None,
    };
    if !agree(ctx, &quoted)? {
        output::say(ctx, "nothing was rented");
        return Ok(ExitCode::SUCCESS);
    }
    let acknowledge_volume_key_loss = acknowledge_loss(
        ctx,
        quoted.quote.volume_key_loss_disclosure.as_deref(),
        rent.acknowledge_volume_key_loss,
    )?;
    if quoted.quote.volume_key_loss_disclosure.is_some() && !acknowledge_volume_key_loss {
        output::say(ctx, "nothing was rented");
        return Ok(ExitCode::SUCCESS);
    }
    let agreed = Some(Agreed {
        usd_micros_per_hour: quoted.quote.agreed.usd_micros_per_hour,
        acknowledge_volume_key_loss,
    });
    // Register SIGINT/SIGTERM before POST /v1/machines so Ctrl-C while the order is in flight
    // warns the user and exits UNFOLLOWED (3) rather than silently orphaning a paid rental.
    let stop = crate::util::interrupt();
    tokio::pin!(stop);
    let rented: Rented = loop {
        let order = ask(agreed, acknowledge_volume_key_loss, &trusted_host_fingerprints);
        let post = calcifer.post::<_, Rented>("/v1/machines", &order, Some(&key));
        let answer = tokio::select! {
            answer = post => answer,
            _ = &mut stop => {
                return Ok(interrupted_before_accept(ctx, &sku, gpus));
            }
        };
        match answer {
            Ok(rented) => break rented,
            Err(e) if e.code == "host_identity_unpinned" => {
                if let Some((host_id, fp)) = confirm_unpinned_host(ctx, &e)? {
                    trusted_host_fingerprints.insert(host_id, fp);
                    key = crate::util::mint_key("rent");
                    continue;
                }
                return Err(e);
            }
            // An answer lost on the way back may still have placed the order, which Calcifer keeps.
            Err(e) if matches!(e.kind, Kind::Unavailable | Kind::Internal) => {
                let e = match e.remedy {
                    Some(_) => e,
                    None => e.remedy("The rental may have started. Check before renting again"),
                };
                let e = e.next("cozy machine ls");
                output::refusal(ctx, &e);
                return Ok(ExitCode::from(UNFOLLOWED));
            }
            Err(e) => return Err(e),
        }
    };
    if ctx.json {
        // The order stands from here, so a script that stops watching mid-boot can name and end it.
        output::ndjson(&serde_json::json!({
            "type": "rental.accepted",
            "rental_id": rented.machine.rental_id,
            "name": rented.machine.name,
            "placeholder": rented.machine.placeholder,
            "sku": sku,
            "gpus": gpus,
            "replay": rented.replay,
        }));
    }
    let mut notices = Notices::default();
    for note in notices.fresh(&rented.machine) {
        output::say(ctx, note);
    }
    if let Some(asked) = rent.disk_gb.filter(|asked| rented.quote.disk_gb < *asked) {
        output::warn(&format!(
            "the Hub plans a {} GB disk, below the {asked} GB asked",
            rented.quote.disk_gb
        ));
    }
    let machine = match follow_with_stop(ctx, rented.machine.clone(), notices, stop).await? {
        Followed::Ready(machine) => machine,
        Followed::Unfollowed => return Ok(ExitCode::from(UNFOLLOWED)),
    };
    if ctx.json {
        output::ndjson(&rental_ready(Rented { machine, ..rented }));
        return Ok(ExitCode::SUCCESS);
    }
    let name = machine.handle();
    let mut record = output::Record::new()
        .field("machine", machine.called())
        .field("gpus", gpus)
        .field("$/hour", usd_an_hour(hourly(&machine, &rented.quote)));
    if let Some(ssh) = machine.rental.as_ref().and_then(|r| r.ssh.as_deref()) {
        record = record.field("ssh", ssh);
    }
    record = record
        .note(format!("billing continues until `cozy machine end {name}` confirms its release"))
        .note("it ends itself after 15 minutes idle (no queued or running work)");
    if let Some(note) = super::takes_no_encrypted(&machine) {
        record = record.note(note);
    }
    if gpus > 1 && gpus % 2 == 1 {
        record = record.note(
            "an odd GPU count leaves one GPU out of parallel runs, which shard at even counts",
        );
    }
    record.print(ctx);
    output::next(
        ctx,
        &[
            &format!("cozy run <[org/]package/function> --on {name}"),
            &format!("cozy machine end {name}"),
        ],
    );
    // The last line is the order's end, for a person and a script alike.
    anstream::println!("{name}: {}", state_cell(&machine));
    Ok(ExitCode::SUCCESS)
}

/// The OpenSSH public key `--ssh` names (none: the user's own), as one line; which file it is, said.
fn ssh_key(ctx: &Context, file: Option<&std::path::Path>) -> Result<String, Error> {
    let (file, key) = match file {
        Some(file) => {
            let key = api::config::read_ssh_public_key_file(file).map_err(|err| {
                if err.code == "ssh_key_invalid" {
                    err.remedy("Provide the .pub file with --ssh <file>")
                } else {
                    err
                }
            })?;
            (file.to_path_buf(), key)
        }
        None => api::config::read_default_ssh_public_key(&ctx.user_home).map_err(|err| {
            if err.code == "ssh_key_missing" {
                Error::new(Kind::Usage, "ssh_key_missing", "no SSH public key in ~/.ssh")
                    .remedy("Create a key with `ssh-keygen -t ed25519`, or provide an existing .pub file with --ssh <file>")
                    .next("cozy machine rent <sku> --ssh <file>")
            } else if err.code == "ssh_key_invalid" {
                err.remedy("Provide the .pub file with --ssh <file>")
            } else {
                err
            }
        })?,
    };
    output::say(ctx, &format!("root logs in with {}", file.display()));
    Ok(key)
}

/// What the Hub says of a rental for a person to know: why it runs off the requester's continent.
/// The Hub places a rental after it accepts the order, so a follower says it once it appears.
#[derive(Default)]
pub(crate) struct Notices(Vec<String>);

impl Notices {
    /// The rental's notices not said yet, now counted as said.
    pub(crate) fn fresh<'a>(&mut self, machine: &'a Machine) -> Vec<&'a str> {
        let rental = machine.rental.as_ref();
        let fresh: Vec<&str> = rental
            .into_iter()
            .filter_map(|r| r.placement_note.as_deref())
            .filter(|note| !self.0.iter().any(|said| said == note))
            .collect();
        self.0.extend(fresh.iter().map(|note| note.to_string()));
        fresh
    }
}

/// What a renter is charged: the GPUs and the Hub's one price an hour (`1× L40S at $1.64/h`).
fn price(sku: &str, gpus: u32, q: &Quote) -> String {
    let at = q.provider.iter().chain(&q.datacenter).map(|w| format!(" {w}")).collect::<String>();
    let at = if at.is_empty() { at } else { format!(" on{at}") };
    format!("{gpus}× {} at {}/h{at}", sku.to_ascii_uppercase(), usd_an_hour(q.usd_micros_per_hour))
}

/// What `machine` costs an hour, which may be less than its order's quote.
fn hourly(machine: &Machine, quote: &Quote) -> i64 {
    machine.rental.as_ref().map(|r| r.usd_micros_per_hour).filter(|&usd| usd > 0).unwrap_or(quote.usd_micros_per_hour)
}

/// The renter's yes to `quoted` (said as `price`, then what is still open):
/// `--yes`, else a person's on a terminal (a no is `false`). With neither nothing is rented, and
/// the refusal carries the offer, in text and JSON. `--json` first prints the quote as one line,
/// for tools to check: the machine, our price an hour, and the disk the Hub sized for it. Once the
/// Hub accepts the order, `cozy machine rent` prints `{"type":"rental.accepted", rental_id, name}`
/// at once, and the machine's document when it is ready.
pub(crate) fn agree(ctx: &Context, quoted: &RunQuote) -> Result<bool, Error> {
    quoted.quote.warnings.iter().for_each(|warning| output::warn(warning));
    if ctx.json {
        output::ndjson(&serde_json::json!({
            "type": "rental.quote",
            "quote": {
                "sku": quoted.sku,
                "gpus": quoted.gpus.unwrap_or(1),
                "usd_micros_per_hour": quoted.quote.usd_micros_per_hour,
                "container_disk_gb": quoted.quote.disk_gb,
                "provider": quoted.quote.provider,
                "datacenter": quoted.quote.datacenter,
                "note": quoted.note,
            }
        }));
    }
    let offer = price(&quoted.sku, quoted.gpus.unwrap_or(1), &quoted.quote);
    if ctx.yes {
        output::say(ctx, &format!("Renting {offer}"));
        if let Some(note) = &quoted.note {
            output::say(ctx, note);
        }
        return Ok(true);
    }
    if !output::can_ask(ctx) {
        return Err(Error::new(Kind::Usage, "quote_unagreed", format!("Rental not confirmed: {offer}. Nothing was rented"))
            .remedy("Run the same command with --yes to accept this price"));
    }
    if let Some(note) = &quoted.note {
        anstream::eprintln!("{note}");
    }
    anstream::eprint!("Rent {offer}? [Y/n] ");
    let _ = std::io::stderr().flush();
    Ok(read_confirm(&mut std::io::stdin().lock()))
}

/// Reads a `[Y/n]` confirmation line; EOF (Ctrl-D), read errors, or any non-yes answer returns `false`.
fn read_confirm(reader: &mut impl std::io::BufRead) -> bool {
    let mut line = String::new();
    if !matches!(reader.read_line(&mut line), Ok(1..)) {
        return false;
    }
    matches!(line.trim().to_ascii_lowercase().as_str(), "" | "y" | "yes")
}

/// Reads an explicit `[y/N]` acknowledgement line; requires `"y"` or `"yes"` explicitly (blank /
/// EOF / anything else returns `false`).
fn read_explicit_yes(reader: &mut impl std::io::BufRead) -> bool {
    let mut line = String::new();
    if !matches!(reader.read_line(&mut line), Ok(1..)) {
        return false;
    }
    matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

/// Obtains explicit user acknowledgement of first-use portable volume key loss disclosure before
/// creating a local encrypted volume key for the first time.
fn acknowledge_loss(
    ctx: &Context,
    disclosure: Option<&str>,
    already_flag_acked: bool,
) -> Result<bool, Error> {
    let Some(disclosure) = disclosure else {
        return Ok(already_flag_acked);
    };
    if already_flag_acked {
        return Ok(true);
    }
    if !output::can_ask(ctx) {
        return Err(Error::new(
            Kind::Usage,
            "volume_key_loss_acknowledgement_required",
            disclosure,
        )
        .remedy("Re-run with --acknowledge-volume-key-loss after confirming you understand this key lives only on this computer."));
    }
    anstream::eprintln!("\n{disclosure}");
    anstream::eprint!("I understand and want to create a local volume key on this computer [y/N] ");
    let _ = std::io::stderr().flush();
    Ok(read_explicit_yes(&mut std::io::stdin().lock()))
}

/// Consistent NDJSON envelope for a ready rental, matching `rental.quote`/`rental.accepted`/`rental.unfollowed`.
fn rental_ready(rented: Rented) -> output::TypedEvent<Rented> {
    output::TypedEvent { kind: "rental.ready", payload: rented }
}

/// Emitted when SIGINT/SIGTERM arrives while `POST /v1/machines` is still in flight.
fn interrupted_before_accept(ctx: &Context, sku: &str, gpus: u32) -> ExitCode {
    if ctx.json {
        output::ndjson(&serde_json::json!({
            "type": "rental.unfollowed",
            "rental_id": serde_json::Value::Null,
            "name": serde_json::Value::Null,
            "sku": sku,
            "gpus": gpus,
            "lost": "interrupted while placing rental order; check `cozy machine ls` before renting again",
        }));
    } else {
        output::warn("interrupted while placing the rental order; the rental may have started and may begin billing");
        output::next(ctx, &["cozy machine ls"]);
        anstream::println!(
            "{gpus}× {}: rental order may still be live; check `cozy machine ls` before renting again",
            sku.to_ascii_uppercase()
        );
    }
    ExitCode::from(UNFOLLOWED)
}

/// Parses repeatable `--trust-volume-host HOST_ID=SHA256` entries into a validated map.
pub(crate) fn parse_trusted_host_fingerprints(
    entries: &[String],
) -> Result<std::collections::BTreeMap<String, String>, Error> {
    let mut map = std::collections::BTreeMap::new();
    for raw in entries {
        let Some((host, fp)) = raw.split_once('=') else {
            return Err(Error::new(
                Kind::Usage,
                "trust_volume_host_invalid",
                format!("--trust-volume-host {raw:?} must have the form HOST_ID=SHA256"),
            ));
        };
        let host = host.trim();
        let fp = fp.trim().to_ascii_lowercase();
        if host.is_empty() || fp.len() != 64 || !fp.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::new(
                Kind::Usage,
                "trust_volume_host_invalid",
                format!(
                    "--trust-volume-host {raw:?} must specify a non-empty HOST_ID and 64-hex SHA-256 fingerprint"
                ),
            ));
        }
        map.insert(host.to_owned(), fp);
    }
    Ok(map)
}

/// Prompts interactively for explicit confirmation when Calcifer refuses to seal an existing
/// volume key to an unpinned remote host (`host_identity_unpinned`).
pub(crate) fn confirm_unpinned_host(
    ctx: &Context,
    err: &Error,
) -> Result<Option<(String, String)>, Error> {
    if err.code != "host_identity_unpinned" || !output::can_ask(ctx) {
        return Ok(None);
    }
    let Some(meta) = err.metadata.as_ref() else {
        return Ok(None);
    };
    let Some(host_id) = meta.get("host_id").and_then(|v| v.as_str()) else {
        return Ok(None);
    };
    let Some(fp) = meta
        .get("identity_fingerprint_sha256")
        .and_then(|v| v.as_str())
    else {
        return Ok(None);
    };
    let endpoint = meta
        .get("key_proof_endpoint")
        .and_then(|v| v.as_str())
        .unwrap_or("—");
    anstream::eprintln!("\nUnpinned remote volume host:");
    if let Some(prev) = meta.get("previous_host_id").and_then(|v| v.as_str()) {
        anstream::eprintln!("  previous host: {prev}");
    }
    anstream::eprintln!("  host_id:     {host_id}");
    anstream::eprintln!("  endpoint:    {endpoint}");
    anstream::eprintln!("  fingerprint: {fp}");
    anstream::eprint!("Pin this host identity and seal your existing volume key to it? [y/N] ");
    let _ = std::io::stderr().flush();
    if read_explicit_yes(&mut std::io::stdin().lock()) {
        Ok(Some((host_id.to_owned(), fp.to_owned())))
    } else {
        Ok(None)
    }
}

/// The price a `new` run's or render's quote was agreed at (`agree`), plus explicit first-use
/// portable volume key loss acknowledgement when required: none for one that rents nothing.
/// Declined, it is refused `quote_declined`, saying what wasn't sent.
pub(crate) fn agreed(
    ctx: &Context,
    quoted: Option<&RunQuote>,
    unsent: &str,
    acknowledge_volume_key_loss: bool,
) -> Result<Option<Agreed>, Error> {
    let Some(quoted) = quoted else { return Ok(None) };
    if !agree(ctx, quoted)? {
        return Err(Error::new(
            Kind::Usage,
            "quote_declined",
            format!("nothing was rented and {unsent}"),
        ));
    }
    let acked = acknowledge_loss(
        ctx,
        quoted.quote.volume_key_loss_disclosure.as_deref(),
        acknowledge_volume_key_loss,
    )?;
    if quoted.quote.volume_key_loss_disclosure.is_some() && !acked {
        return Err(Error::new(
            Kind::Usage,
            "quote_declined",
            format!("nothing was rented and {unsent}"),
        ));
    }
    Ok(Some(Agreed {
        usd_micros_per_hour: quoted.quote.agreed.usd_micros_per_hour,
        acknowledge_volume_key_loss: acked,
    }))
}

/// What following an order came to: its machine ready, or the follower stopped (and said so)
/// while the order goes on.
pub(crate) enum Followed {
    Ready(Machine),
    Unfollowed,
}

/// `machine rent`'s exit once it stops following an order that goes on (Ctrl-C, SIGTERM, Calcifer
/// lost): 0 is a ready machine, and 1 an order that ended without one.
const UNFOLLOWED: u8 = api::error::exit_code::UNFOLLOWED as u8;

/// Follows an order over Calcifer's machine events until it ends: its machine ready, or the order
/// ended, which its Hub says only once nothing of it bills. Everything between is progress, said on
/// stderr as it changes (an attempt that found no capacity, the order placed again elsewhere, its
/// rename) and never a verdict: the exit code and the last line are. Ctrl-C or SIGTERM ends an order
/// with no pod and nothing queued on it, whose renter was all that kept it waiting; otherwise it
/// stops following only, and says the order goes on.
pub(crate) async fn follow(
    ctx: &Context,
    booting: Machine,
    notices: Notices,
) -> Result<Followed, Error> {
    follow_with_stop(ctx, booting, notices, crate::util::interrupt()).await
}

async fn follow_with_stop(
    ctx: &Context,
    booting: Machine,
    mut notices: Notices,
    stop: impl Future<Output = ()>,
) -> Result<Followed, Error> {
    let id = booting
        .rental_id
        .clone()
        .unwrap_or_else(|| booting.name.clone());
    let mut machine = booting;
    tokio::pin!(stop);
    let calcifer = match ctx.calcifer().await {
        Ok(calcifer) => calcifer,
        Err(e) => return Ok(unfollowed(ctx, &machine, Some(e))),
    };
    let opened = tokio::select! {
        opened = Following::open(&calcifer, &id) => opened,
        _ = &mut stop => return stopped_waiting(ctx, &calcifer, &machine).await,
    };
    let mut following = match opened {
        Ok((following, now)) => {
            machine = now;
            following
        }
        Err(e) => return Ok(unfollowed(ctx, &machine, Some(e))),
    };
    let interactive = !ctx.json && ctx.term.stderr;
    let status = crate::progress::Line::stderr(interactive, None, |s| {
        format!("{} {} · {}", s.spinner(), s.msg(), s.elapsed())
    });
    status.steady(std::time::Duration::from_millis(120));
    let outcome = async {
        let (mut said, mut said_at) = (String::new(), std::time::Instant::now());
        loop {
            for note in notices.fresh(&machine) {
                if interactive {
                    status.println(api::names::shown(note));
                } else {
                    output::say(ctx, note);
                }
            }
            match machine.state {
                MachineState::Ready | MachineState::Stopped => return Ok(Followed::Ready(machine)),
                MachineState::Ended => return Err(ended(&machine)),
                // Ending lives until its Hub affirms the end; Unknown is a newer Calcifer's word.
                MachineState::Booting | MachineState::Ending | MachineState::Unknown => {
                    let line = format!("{}: {}", machine.called(), state_cell(&machine));
                    // A terminal redraws one live line; pipes retain the existing sparse status log.
                    let words = |text: &str| {
                        text.chars()
                            .filter(|c| !c.is_ascii_digit())
                            .collect::<String>()
                    };
                    let same = words(&line) == words(&said);
                    if line != said && (!same || said_at.elapsed().as_secs() >= 10) {
                        if interactive {
                            status.set_message(api::names::shown(&line));
                        } else {
                            output::say(ctx, &line);
                        }
                        (said, said_at) = (line, std::time::Instant::now());
                    }
                }
            }
            let next = tokio::select! {
                next = following.next(&calcifer) => next,
                _ = &mut stop => return stopped_waiting(ctx, &calcifer, &machine).await,
            };
            machine = match next {
                Ok(Some(next)) => next,
                // It left the list, which shows no ended machine: its record says where it stands.
                Ok(None) => match calcifer.get(&super::route(&id)?).await {
                    Ok(now) => now,
                    Err(e) => return Ok(unfollowed(ctx, &machine, Some(e))),
                },
                Err(e) => return Ok(unfollowed(ctx, &machine, Some(e))),
            };
        }
    }
    .await;
    status.finish_and_clear();
    outcome
}

/// The renter stopped waiting. An order the Hub has found no pod for, with no function run queued on
/// it, ends here: nothing else would ever end it, and it bills nothing. One with a pod or a queued
/// function run goes on.
async fn stopped_waiting(ctx: &Context, calcifer: &Client, machine: &Machine) -> Result<Followed, Error> {
    // An order sent back to replan still shows the attempt that failed, and it has no pod either.
    let placed = machine.attempt.as_ref().is_some_and(|attempt| {
        !matches!(attempt.state.as_str(), "replanable_failed" | "not_created" | "failed" | "released")
    });
    if placed || machine.queued > 0 || machine.running > 0 {
        return Ok(unfollowed(ctx, machine, None));
    }
    let id = machine.rental_id.as_deref().unwrap_or(&machine.name);
    let asked = match calcifer.delete::<Ended>(&super::route(id)?).await {
        Ok(asked) => asked.machine,
        Err(e) => return Ok(unfollowed(ctx, machine, Some(e))),
    };
    // Said only once its Hub affirms it ended, as `cozy machine end` says it.
    let order = asked.kind == MachineKind::Rental && asked.rental_id.is_none();
    if !order {
        super::end::confirmed(ctx, calcifer, asked).await?;
    }
    Err(Error::new(
        Kind::Unavailable,
        "rental_ended",
        format!("{}: ended while waiting for a machine, nothing bills", machine.called()),
    ))
}

/// Says the follower stopped (`lost`: Calcifer could not be followed) while the order goes on,
/// and how to find and end it.
fn unfollowed(ctx: &Context, machine: &Machine, lost: Option<Error>) -> Followed {
    let name = machine.handle();
    let why = lost.map(|e| e.into_message());
    if ctx.json {
        output::ndjson(&serde_json::json!({
            "type": "rental.unfollowed",
            "rental_id": machine.rental_id,
            "name": name,
            "lost": why,
        }));
        return Followed::Unfollowed;
    }
    let stopped = why.map_or_else(|| "stopped following".to_owned(), |why| format!("lost Calcifer: {why}"));
    output::next(ctx, &["cozy machine ls", &format!("cozy machine end {name}")]);
    // The last line is the verdict, as a ready machine's is.
    anstream::println!("{}: still live, bills once its machine is ready ({stopped})", machine.called());
    Followed::Unfollowed
}

/// The order ended without a machine: its Hub says so only once nothing of it bills. One line, the
/// verdict, last.
fn ended(m: &Machine) -> Error {
    let why = m.reason.as_deref().unwrap_or("its Hub ended it");
    Error::new(
        Kind::Unavailable,
        "rental_ended",
        format!("{}: ended without a machine, nothing bills ({why})", m.called()),
    )
    .next(m.rental.as_ref().map_or_else(|| "cozy machine rent".to_owned(), |rental| format!("cozy machine rent {}", rental.sku)))
}

/// The catalog, cheapest first: each product's GPUs and what we charge for them an hour
/// (`GET /v1/rental-skus`).
async fn catalog(ctx: &Context, hub: &Origin) -> Result<ExitCode, Error> {
    let query = [("hub", hub.to_string())];
    let RentalSkus { rental_skus: skus } = ctx.calcifer().await?.get_query("/v1/rental-skus", &query).await?;
    if ctx.json {
        output::json(&skus);
        return Ok(ExitCode::SUCCESS);
    }
    let mut table = output::Table::new(
        ctx,
        ["NAME", "GPU", "GPUS", "COMPUTE", "VRAM", "$/HOUR"],
    );
    for sku in &skus {
        table = table.row(catalog_row(sku));
    }
    table.print();
    match skus.is_empty() {
        false => {
            output::say(ctx, "Prices are for the fewest GPUs, an hour.");
            output::next(ctx, &["cozy machine rent <name> [--gpus N]"]);
        }
        true => output::say(ctx, "No machine is for rent on this Hub right now."),
    }
    Ok(ExitCode::SUCCESS)
}

fn catalog_row(sku: &RentalSku) -> [String; 6] {
    let counts: Vec<String> = sku
        .widths
        .iter()
        .map(|w| w.accelerator_count.to_string())
        .collect();
    let gpus = if counts.is_empty() {
        "—".into()
    } else {
        counts.join(", ")
    };
    let compute = match sku.compute_capability.as_str() {
        "" => "—".into(),
        cc => format!("sm_{}", cc.replace('.', "")),
    };
    let price = sku
        .widths
        .first()
        .map_or_else(|| "—".into(), |w| usd_an_hour(w.price_usd_micros_per_hour));
    [
        sku.name.clone(),
        sku.accelerator_model.clone(),
        gpus,
        compute,
        if sku.vram_gb > 0 {
            format!("{} GB", sku.vram_gb)
        } else {
            "—".into()
        },
        price,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        rent: Rent,
    }

    #[test]
    fn rent_cli_parses_optional_image_flag() {
        let without = TestCli::try_parse_from(["rent", "rtx-5090"]).unwrap();
        assert_eq!(without.rent.sku.as_deref(), Some("rtx-5090"));
        assert_eq!(without.rent.image, None);

        let with_image =
            TestCli::try_parse_from(["rent", "rtx-5090", "--image", "strassen-cu132-linux-x86"])
                .unwrap();
        assert_eq!(with_image.rent.sku.as_deref(), Some("rtx-5090"));
        assert_eq!(
            with_image.rent.image.as_deref(),
            Some("strassen-cu132-linux-x86")
        );

        // `--image` requires `sku`, matching `--gpus` / `--disk-gb` / `--provider`.
        assert!(TestCli::try_parse_from(["rent", "--image", "strassen-cu132-linux-x86"]).is_err());
    }

    #[test]
    fn confirm_returns_false_on_eof_and_never_places_rental() {
        assert!(!read_confirm(&mut std::io::Cursor::new(b"")));
        assert!(!read_confirm(&mut std::io::Cursor::new(b"n\n")));
        assert!(!read_confirm(&mut std::io::Cursor::new(b"no\n")));
        assert!(read_confirm(&mut std::io::Cursor::new(b"\n")));
        assert!(read_confirm(&mut std::io::Cursor::new(b"y\n")));
        assert!(read_confirm(&mut std::io::Cursor::new(b"Yes\n")));

        // Explicit [y/N] loss acknowledgement MUST default to false on blank/EOF!
        assert!(!read_explicit_yes(&mut std::io::Cursor::new(b"")));
        assert!(!read_explicit_yes(&mut std::io::Cursor::new(b"\n")));
        assert!(!read_explicit_yes(&mut std::io::Cursor::new(b"n\n")));
        assert!(read_explicit_yes(&mut std::io::Cursor::new(b"y\n")));
        assert!(read_explicit_yes(&mut std::io::Cursor::new(b"YES\n")));
    }

    #[test]
    fn rent_cli_parses_volume_region_and_loss_ack_flags() {
        let fp = "ab".repeat(32);
        let trust_arg = format!("host-02={fp}");
        let parsed = TestCli::try_parse_from([
            "rent",
            "rtx-5090",
            "--volume-region",
            "us-east",
            "--acknowledge-volume-key-loss",
            "--trust-volume-host",
            &trust_arg,
        ])
        .unwrap();
        assert_eq!(parsed.rent.volume_region.as_deref(), Some("us-east"));
        assert!(parsed.rent.acknowledge_volume_key_loss);
        let trusted = parse_trusted_host_fingerprints(&parsed.rent.trust_volume_host).unwrap();
        assert_eq!(trusted.get("host-02").map(String::as_str), Some(fp.as_str()));
        assert!(parse_trusted_host_fingerprints(&["host-02=nothex".into()]).is_err());
        assert!(TestCli::try_parse_from(["rent", "--acknowledge-volume-key-loss"]).is_err());
    }

    #[test]
    fn agree_refuses_without_prompting_under_json_mode() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Context::new(
            true,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(dir.path()),
                user_home: dir.path().into(),
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let quoted: RunQuote = serde_json::from_value(serde_json::json!({
            "sku": "rtx-5090",
            "gpus": 1,
            "quote": {
                "usd_micros_per_hour": 1_500_000,
                "disk_gb": 300,
                "expected_hours": 1.0,
                "expected_download_gb": 0,
                "expected_total_usd_micros": 1_500_000,
                "agreed": { "usd_micros_per_hour": 1_500_000 }
            }
        }))
        .unwrap();
        let err = agree(&ctx, &quoted).unwrap_err();
        assert_eq!(err.code, "quote_unagreed");
    }

    #[test]
    fn agreed_propagates_volume_key_loss_disclosure_for_run_on_new() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Context::new(
            false,
            false,
            true,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(dir.path()),
                user_home: dir.path().into(),
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let quoted: RunQuote = serde_json::from_value(serde_json::json!({
            "sku": "rtx-pro-6000",
            "gpus": 1,
            "quote": {
                "usd_micros_per_hour": 1_500_000,
                "disk_gb": 300,
                "expected_hours": 1.0,
                "expected_download_gb": 0,
                "expected_total_usd_micros": 1_500_000,
                "agreed": { "usd_micros_per_hour": 1_500_000 },
                "portable_volume_supported": true,
                "volume_key_loss_disclosure": api::volume_key::VOLUME_KEY_LOSS_DISCLOSURE
            }
        }))
        .unwrap();
        // With --yes alone (non-interactive stdin) and without --acknowledge-volume-key-loss,
        // `agreed` must require explicit loss acknowledgement.
        if !output::can_ask(&ctx) {
            let err = agreed(&ctx, Some(&quoted), "the run was not sent", false).unwrap_err();
            assert_eq!(err.code, "volume_key_loss_acknowledgement_required");
        }
        // With --acknowledge-volume-key-loss, `agreed` propagates `acknowledge_volume_key_loss = true`.
        let accepted = agreed(&ctx, Some(&quoted), "the run was not sent", true)
            .unwrap()
            .expect("accepted quote");
        assert_eq!(accepted.usd_micros_per_hour, 1_500_000);
        assert!(accepted.acknowledge_volume_key_loss);
    }

    /// An order and a run agree to the price they were shown, here $1.441, and not to more: if it has risen, that's said, and nothing is
    /// rented (cl-1721).
    #[tokio::test]
    async fn an_order_and_a_run_agree_to_the_price_they_were_shown() {
        use std::{io::{Read as _, Write as _}, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering::Relaxed}}};
        use serde_json::{Value, json};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let agreed = Arc::<Mutex<Vec<(String, i64)>>>::default();
        let (heard, risen) = (agreed.clone(), Arc::new(AtomicBool::new(false)));
        let rose = risen.clone();
        std::thread::spawn(move || for socket in listener.incoming() {
            let (mut socket, mut raw, mut part) = (socket.unwrap(), Vec::new(), [0; 4096]);
            let (line, body) = loop {
                let n = socket.read(&mut part).unwrap();
                raw.extend_from_slice(&part[..n]);
                let asked = String::from_utf8_lossy(&raw).into_owned();
                let Some((head, body)) = asked.split_once("\r\n\r\n") else { continue };
                let length = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:")?.trim().parse().ok()).unwrap_or(0);
                if n == 0 || body.len() >= length { break (head.lines().next().unwrap_or_default().to_owned(), body.to_owned()); }
            };
            let quote = json!({"usd_micros_per_hour": 1_441_000, "disk_gb": 300, "expected_hours": 1.0, "expected_download_gb": 30,
                "expected_total_usd_micros": 1_441_000, "agreed": {"usd_micros_per_hour": 1_441_000}});
            let (path, body) = (line.split(' ').nth(1).unwrap_or_default().to_owned(), serde_json::from_str::<Value>(&body).unwrap_or_default());
            let most = body.pointer("/agreed/usd_micros_per_hour").and_then(Value::as_i64);
            if let Some(most) = most { heard.lock().unwrap().push((path.clone(), most)); }
            let refused = |code: &str, message: &str| ("409 Conflict", json!(api::error::Envelope { error: Error::new(Kind::Conflict, code, message) }));
            let (status, answer) = match path.as_str() {
                "/v1/rental-quotes" => ("200 OK", quote),
                "/v1/run-quotes" => ("200 OK", json!({"sku": "rtx-4090", "quote": quote})),
                "/v1/machines" if rose.load(Relaxed) => refused("rental.price_rose", "rtx-4090 now costs $1.55/h, above the $1.44/h agreed"),
                "/v1/machines" => ("200 OK", json!({"quote": quote, "replay": false, "machine": {"name": "ryuk", "kind": "rental", "state": "ready", "hub": "https://tensorhub.com"}})),
                _ => refused("not_here", "Not here"),
            };
            let answer = answer.to_string();
            let _ = write!(socket, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}", answer.len());
        });

        let dir = tempfile::tempdir().unwrap();
        let loaded = api::config::Loaded { config: Default::default(), home: platform::paths::Home::under(dir.path()), user_home: dir.path().into(), warnings: vec![] };
        let ctx = Context::new(true, false, true, loaded, output::Term::detect()).with_calcifer(Client::for_test(dir.path(), address));
        for rose in [false, true] {
            risen.store(rose, Relaxed);
            let ended = exec(&ctx, TestCli::try_parse_from(["rent", "rtx-4090"]).unwrap().rent).await;
            assert_eq!(std::mem::take(&mut *agreed.lock().unwrap()), [("/v1/machines".to_owned(), 1_441_000)]);
            assert_eq!(ended.err().map(|e| e.code.clone()), rose.then(|| "rental.price_rose".to_owned()));
        }
        let on = Some(api::calcifer::On::New("rtx-4090".into()));
        assert_eq!(crate::run::job(&ctx, api::calcifer::hub::job::MODEL_DOWNLOAD, &json!({}), on, None, None).await.unwrap_err().code, "not_here");
        assert_eq!(std::mem::take(&mut *agreed.lock().unwrap()), [("/v1/runs".to_owned(), 1_441_000)]);
    }

    #[test]
    fn a_price_is_told_as_it_is() {
        for (micros, shown) in [(1_441_000, "$1.441"), (1_440_000, "$1.44"), (3_403_001, "$3.404"), (400, "$0.001"), (90_000_000, "$90.00")] {
            assert_eq!(usd_an_hour(micros), shown);
        }
    }

    #[test]
    fn catalog_row_handles_empty_widths_without_panicking() {
        let sku: RentalSku = serde_json::from_value(serde_json::json!({
            "name": "empty-sku",
            "accelerator_model": "RTX 5090",
            "compute_capability": "12.0",
            "vram_gb": 32,
            "widths": []
        }))
        .unwrap();
        let row = catalog_row(&sku);
        assert_eq!(row[0], "empty-sku");
        assert_eq!(row[2], "—");
        assert_eq!(row[3], "sm_120");
        assert_eq!(row[4], "32 GB");
        assert_eq!(row[5], "—");
    }

    #[test]
    fn rental_ready_emits_type_and_flattened_rented_fields() {
        let rented: Rented = serde_json::from_value(serde_json::json!({
            "machine": {
                "name": "ryuk",
                "kind": "rental",
                "state": "ready",
                "hub": "https://tensorhub.com"
            },
            "quote": {
                "usd_micros_per_hour": 1_500_000,
                "disk_gb": 300,
                "expected_hours": 1.0,
                "expected_download_gb": 0,
                "expected_total_usd_micros": 1_500_000,
                "agreed": { "usd_micros_per_hour": 1_500_000 }
            },
            "replay": false
        }))
        .unwrap();
        let value = serde_json::to_value(rental_ready(rented)).unwrap();
        assert_eq!(value["type"], "rental.ready");
        assert_eq!(value["machine"]["name"], "ryuk");
        assert_eq!(value["replay"], false);
    }
}
