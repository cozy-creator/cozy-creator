//! `cozy machine rent`: the catalog, and one paid order Calcifer places and keeps under its key.
use std::{
    io::Write as _,
    process::ExitCode,
};

use api::{
    calcifer::{Agreed, Ended, Machine, MachineKind, MachineState, NewMachine, Quote, RentalSku, RentalSkus, Rented, RunQuote},
    config::Origin,
    error::{Error, Kind},
};

use super::{Following, list::state_cell, usd};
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
}

pub(crate) async fn exec(ctx: &Context, rent: Rent) -> Result<ExitCode, Error> {
    let hub = ctx.hub();
    let provider = rent.provider.clone();
    let image = rent
        .image
        .clone()
        .or_else(|| std::env::var("COZY_RENTAL_IMAGE").ok())
        .and_then(|value| {
            let trimmed = value.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
    let Some(sku) = rent.sku else {
        return catalog(ctx, hub).await;
    };
    let gpus = rent.gpus.unwrap_or(1);
    let ssh_key = rent.ssh.as_ref().map(|file| ssh_key(ctx, file.as_deref())).transpose()?;
    // One key names this order: Calcifer keeps the ask under it, and a retry never orders twice.
    let key = mint_key();
    let ask = |agreed| NewMachine::Rent {
        sku: sku.clone(),
        hub: hub.to_string(),
        gpus: rent.gpus,
        disk_gb: rent.disk_gb,
        provider: provider.clone(),
        agreed,
        ssh_key: ssh_key.clone(),
        image: image.clone(),
    };
    let calcifer = ctx.calcifer().await?;
    // The Hub's price for exactly this order, agreed before it is placed or resumed. Calcifer
    // admits the product first: an explicit ask is honoured or refused, never widened.
    let quote = calcifer.post("/v1/rental-quotes", &ask(None), None).await?;
    let quoted = RunQuote {
        sku: sku.clone(),
        gpus: Some(gpus),
        quote,
        why: None,
        alternatives: vec![],
        warnings: vec![],
    };
    if !agree(ctx, &quoted)? {
        output::say(ctx, "nothing was rented");
        return Ok(ExitCode::SUCCESS);
    }
    let agreed = Some(quoted.quote.agreed);
    // Register SIGINT/SIGTERM before POST /v1/machines so Ctrl-C while the order is in flight
    // warns the user and exits UNFOLLOWED (3) rather than silently orphaning a paid rental.
    let stop = stopped();
    tokio::pin!(stop);
    let order = ask(agreed);
    let post = calcifer.post::<_, Rented>("/v1/machines", &order, Some(&key));
    let rented: Rented = tokio::select! {
        answer = post => match answer {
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
            answer => answer?,
        },
        _ = &mut stop => {
            return Ok(interrupted_before_accept(ctx, &sku, gpus));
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
        .field("$/hour", usd(rented.quote.usd_micros_per_hour));
    if let Some(ssh) = machine.rental.as_ref().and_then(|r| r.ssh.as_deref()) {
        record = record.field("ssh", ssh);
    }
    record = record
        .note(format!("billing continues until `cozy machine end {name}` confirms its release"))
        .note("it ends itself after 15 minutes idle (no queued or running work)");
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
    let file = match file {
        Some(file) => file.to_path_buf(),
        None => ["id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"]
            .iter()
            .map(|name| ctx.user_home.join(".ssh").join(name))
            .find(|path| path.is_file())
            .ok_or_else(|| {
                Error::new(Kind::Usage, "ssh_key_missing", "no SSH public key in ~/.ssh")
                    .remedy("Create a key, or provide an existing .pub file with --ssh <file>")
                    .next("ssh-keygen -t ed25519")
            })?,
    };
    let text = std::fs::read_to_string(&file).map_err(|e| {
        Error::new(Kind::Usage, "ssh_key_unreadable", format!("{}: {e}", file.display()))
    })?;
    let key = text.trim();
    let one_line = !key.is_empty() && !key.contains(['\n', '\r', '\0']) && key.len() <= 8192;
    if !one_line || key.contains("PRIVATE KEY") {
        return Err(Error::new(
            Kind::Usage,
            "ssh_key_invalid",
            format!("{} must contain one OpenSSH public key, not a private key", file.display()),
        )
        .remedy("Provide the .pub file with --ssh <file>"));
    }
    output::say(ctx, &format!("root logs in with {}", file.display()));
    Ok(key.to_owned())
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
    format!("{gpus}× {} at {}/h{at}", sku.to_ascii_uppercase(), usd(q.usd_micros_per_hour))
}

/// A quote as `price` says it, then why the Hub placed it there and the machines it would rent
/// instead, each against the pick: its time and its price an hour.
fn placed(q: &RunQuote) -> String {
    let mut said = price(&q.sku, q.gpus.unwrap_or(1), &q.quote);
    if let Some(why) = &q.why {
        said += &format!("\n  {why}");
    }
    for a in &q.alternatives {
        let label = match a.label.is_empty() {
            true => String::new(),
            false => format!(" ({})", a.label),
        };
        said += &format!(
            "\n  or {}× {}{label}: {:.2}× the time, {}/h",
            a.gpus,
            a.sku.to_ascii_uppercase(),
            a.time,
            usd(a.usd_micros_per_hour),
        );
    }
    if !q.alternatives.is_empty() {
        said += "\n  rent another with --on new:<sku> [--gpus N]";
    }
    said
}

/// The renter's yes to `quoted` (said as `placed`: its first line the offer, the rest why):
/// `--yes`, else a person's on a terminal (a no is `false`). With neither nothing is rented, and
/// the refusal carries the offer, in text and JSON. `--json` first prints the quote as one line,
/// for tools to check: the machine, our price an hour, and the disk the Hub sized for it. Once the
/// Hub accepts the order, `cozy machine rent` prints `{"type":"rental.accepted", rental_id, name}`
/// at once, and the machine's document when it is ready.
pub(crate) fn agree(ctx: &Context, quoted: &RunQuote) -> Result<bool, Error> {
    quoted.quote.warnings.iter().chain(&quoted.warnings).for_each(|warning| output::warn(warning));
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
                "why": quoted.why,
                "alternatives": quoted.alternatives,
            }
        }));
    }
    let said = placed(quoted);
    let (offer, why) = said.split_once('\n').unwrap_or((&said, ""));
    if ctx.yes {
        output::say(ctx, &format!("Renting {offer}"));
        if !why.is_empty() {
            output::say(ctx, why);
        }
        return Ok(true);
    }
    if !output::can_ask(ctx) {
        return Err(Error::new(Kind::Usage, "quote_unagreed", format!("Rental not confirmed: {offer}. Nothing was rented"))
            .remedy("Run the same command with --yes to accept this price"));
    }
    if !why.is_empty() {
        anstream::eprintln!("{why}");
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

/// Consistent NDJSON envelope for a ready rental, matching `rental.quote`/`rental.accepted`/`rental.unfollowed`.
#[derive(serde::Serialize)]
struct RentalReady {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(flatten)]
    rented: Rented,
}

fn rental_ready(rented: Rented) -> RentalReady {
    RentalReady { kind: "rental.ready", rented }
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

/// The price a `new` run's or render's quote was agreed at (`agree`): none for one that rents nothing. Declined, it is refused
/// `quote_declined`, saying what wasn't sent.
pub(crate) fn agreed(ctx: &Context, quoted: Option<&RunQuote>, unsent: &str) -> Result<Option<Agreed>, Error> {
    let Some(quoted) = quoted else { return Ok(None) };
    if !agree(ctx, quoted)? {
        return Err(Error::new(Kind::Usage, "quote_declined", format!("nothing was rented and {unsent}")));
    }
    Ok(Some(quoted.quote.agreed))
}

/// What following an order came to: its machine ready, or the follower stopped (and said so)
/// while the order goes on.
pub(crate) enum Followed {
    Ready(Machine),
    Unfollowed,
}

/// `machine rent`'s exit once it stops following an order that goes on (Ctrl-C, SIGTERM, Calcifer
/// lost): 0 is a ready machine, and 1 an order that ended without one.
const UNFOLLOWED: u8 = 3;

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
    follow_with_stop(ctx, booting, notices, stopped()).await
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

/// Ctrl-C, or SIGTERM from a supervisor (`timeout`).
async fn stopped() {
    #[cfg(unix)]
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(mut term) => tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        },
        Err(_) => {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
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

fn mint_key() -> String {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    format!("rent-{}", hex::encode(bytes))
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
        .map_or_else(|| "—".into(), |w| usd(w.price_usd_micros_per_hour));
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
