//! `cozy login|logout|whoami`: this computer's device key at each Hub, through Calcifer
//! (CALCIFER-API.md "Account"). Login enrolls a key by an emailed code; every later call signs in
//! with it silently. Codes and names are read from stdin, never from argv. `--export` enrolls a
//! key for another computer (CI) into a file, which that computer installs with `--key`.
use std::{io::Write as _, path::PathBuf, process::ExitCode};

use api::{
    config::Origin,
    error::{Error, Kind},
    calcifer::hub::{Account, At, Code, CodeAnswer, CodeRequest, KeyInstall, Naming, Proven, Purpose, SignedOut},
};
use serde_json::json;

use crate::{Context, calcifer_client::{Client, path}, machine::usd, output};

#[derive(clap::Args, Debug)]
pub(crate) struct Login {
    /// Account email. Prompts when omitted.
    email: Option<String>,
    /// Save a login key for another computer or CI to FILE.
    #[arg(long, value_name = "FILE", conflicts_with = "key")]
    export: Option<PathBuf>,
    /// Sign in with a previously exported key.
    #[arg(long, value_name = "FILE", conflicts_with = "email")]
    key: Option<PathBuf>,
}

fn at(hub: &Origin) -> At {
    At { hub: Some(hub.to_string()) }
}

/// Enrolls this computer's key by the code the Hub emails, then names the account if it has
/// no name yet. A key already accepted for this email is kept.
pub(crate) async fn login(ctx: &Context, args: Login) -> Result<ExitCode, Error> {
    let hub = ctx.hub();
    let calcifer = ctx.calcifer().await?;
    if args.key.is_some() || args.export.is_some() {
        calcifer.own_account().await?;
    }
    if let Some(file) = &args.key {
        let key = std::fs::read_to_string(file).map_err(|e| {
            Error::credential("hub_credential", format!("{}: {e}", file.display())).next(ctx.config.login(hub))
        })?;
        let ask = KeyInstall { hub: Some(hub.to_string()), key };
        let account = calcifer.put("/v1/account/key", &ask).await?;
        return signed_in(ctx, &calcifer, hub, account, "signed in").await;
    }
    let email = match &args.email {
        Some(email) => email.trim().to_owned(),
        None => ask_line(ctx, "Your Tensorhub account's email: ", "email")?,
    };
    let email = email.as_str();
    if let Some(file) = &args.export {
        let Proven::Export(key) = prove(ctx, &calcifer, hub, Purpose::Export, Some(email)).await? else {
            return Err(unexpected());
        };
        platform::durable::replace(file, key.key.as_bytes(), 0o600)
            .map_err(|e| Error::new(Kind::Internal, "key_unwritable", e.to_string()))?;
        if ctx.json {
            output::json(&json!({
                "status": "exported", "hub": hub, "email": key.email, "device_key": key.device_key, "file": file,
            }));
        } else {
            output::Record::new()
                .field("status", "exported")
                .field("hub", hub)
                .field("email", &key.email)
                .field("device key", &key.device_key)
                .field("file", file.display())
                .print(ctx);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let now: Option<Account> = match calcifer.get_query("/v1/account", &at(hub)).await {
        Ok(account) => Some(account),
        Err(e) if e.kind == Kind::Credential => None,
        Err(e) => return Err(e),
    };
    if let Some(now) = now
        && now.logged_in
        && now.email.as_deref().is_some_and(|e| e.eq_ignore_ascii_case(email))
    {
        return signed_in(ctx, &calcifer, hub, now, "already signed in").await;
    }
    let Proven::SignIn(account) = prove(ctx, &calcifer, hub, Purpose::SignIn, Some(email)).await? else {
        return Err(unexpected());
    };
    signed_in(ctx, &calcifer, hub, account, "signed in").await
}

/// The longest of the Hub's waits for a code that `cozy login` sits out rather than says.
const CODE_WAIT_MOST: u64 = 60;

/// Has the Hub email a code for `purpose`, and answers it with what the user types. Asked too soon with no code out,
/// it waits as long as the Hub says, once.
async fn prove(
    ctx: &Context,
    calcifer: &Client,
    hub: &Origin,
    purpose: Purpose,
    email: Option<&str>,
) -> Result<Proven, Error> {
    let ask = CodeRequest { hub: Some(hub.to_string()), purpose, email: email.map(str::to_owned) };
    let mut sent: Code = calcifer.post("/v1/account/codes", &ask, None).await?;
    if let Some(wait) = sent.retry_after_s.filter(|wait| sent.id.is_none() && *wait <= CODE_WAIT_MOST) {
        output::warn(&format!("The Hub sends {} its next code in {wait} s: asking then", sent.email));
        tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
        sent = calcifer.post("/v1/account/codes", &ask, None).await?;
    }
    let Some(id) = sent.id.clone() else {
        let wait = sent.retry_after_s.unwrap_or_default();
        let said = format!("the Hub sends {} no code for another {wait} s", sent.email);
        return Err(Error::unavailable("rate_limited", said).remedy("ask again then").with_retry_after_s(sent.retry_after_s));
    };
    let said = match sent.retry_after_s {
        Some(wait) => format!("A code already went to {}: use it, or ask again in {wait} s. Code: ", sent.email),
        None => format!("A code was sent to {}. Code: ", sent.email),
    };
    let code = ask_line(ctx, &said, "code")?;
    calcifer.post(&path(&["v1", "account", "codes", &id]), &CodeAnswer { code }, None).await
}

fn unexpected() -> Error {
    Error::new(Kind::Internal, "untyped_answer", "Calcifer returned an unexpected sign-in response")
}

/// Reports the account a key signs in as, naming it first when it has no name yet.
async fn signed_in(
    ctx: &Context,
    calcifer: &Client,
    hub: &Origin,
    mut account: Account,
    status: &str,
) -> Result<ExitCode, Error> {
    // A taken or invalid name asks again; an empty line ends the login.
    while account.account.is_none() {
        let name = ask_line(ctx, "Tensorhub account name: ", "account name")?;
        let ask = Naming { hub: Some(hub.to_string()), name };
        match calcifer.put("/v1/account/name", &ask).await {
            Err(e) if matches!(e.code.as_str(), "account.name_unavailable" | "account.name_invalid") => {
                output::warn(&format!("{} ({})", e.message, e.code));
            }
            named => account = named?,
        }
    }
    let (email, name) = (account.email.unwrap_or_default(), account.account.unwrap_or_default());
    if ctx.json {
        output::json(&json!({
            "status": status, "hub": hub, "email": email, "account": name, "device_key": account.device_key,
        }));
    } else {
        output::Record::new()
            .field("status", status)
            .field("hub", hub)
            .field("email", &email)
            .field("account", &name)
            .print(ctx);
    }
    Ok(ExitCode::SUCCESS)
}

#[derive(clap::Args, Debug)]
pub(crate) struct Logout {
    /// Sign out all computers using an emailed verification code.
    #[arg(long)]
    everywhere: bool,
}

/// Erases this computer's key, whatever the Hub answers: one this computer enrolled is revoked at
/// the Hub first, one installed with `--key` only forgotten here (another computer may use it).
pub(crate) async fn logout(ctx: &Context, args: Logout) -> Result<ExitCode, Error> {
    let hub = ctx.hub();
    let calcifer = ctx.calcifer().await?;
    let mut out = None;
    if args.everywhere {
        match prove(ctx, &calcifer, hub, Purpose::SignOutEverywhere, None).await {
            Ok(Proven::SignOutEverywhere(signed_out)) => out = Some(signed_out),
            Ok(_) => return Err(unexpected()),
            // Signed out already: there is no key to prove a mailbox with.
            Err(e) if e.code == "not_logged_in" => {}
            Err(e) => return Err(e),
        }
    }
    let out: SignedOut = match out {
        Some(out) => out,
        None => calcifer.delete_query("/v1/account", &at(hub)).await?,
    };
    if ctx.json {
        output::json(&out);
        return Ok(ExitCode::SUCCESS);
    }
    let mut record = output::Record::new().field("status", &out.status).field("hub", &out.hub);
    if let Some(email) = &out.email {
        record = record.field("email", email);
    }
    if out.everywhere {
        record = record.field("other computers", "signed out");
    }
    for note in out.notes {
        record = record.note(note);
    }
    record.print(ctx);
    Ok(ExitCode::SUCCESS)
}

#[derive(clap::Args, Debug)]
pub(crate) struct Whoami {}

/// Who this computer signs in as at the command's Hub, as that Hub says: the account, its credit
/// (`unmetered` where the Hub does not meter it) and the Hub's page to buy more.
pub(crate) async fn whoami(ctx: &Context, _args: Whoami) -> Result<ExitCode, Error> {
    let hub = ctx.hub();
    let account: Account = ctx.calcifer().await?.get_query("/v1/account", &at(hub)).await?;
    if ctx.json {
        output::json(&account);
        return Ok(ExitCode::SUCCESS);
    }
    let mut record = output::Record::new();
    match (account.logged_in, account.key_refused) {
        (true, _) => {
            record = record
                .field("account", account.account.as_deref().unwrap_or("none yet"))
                .field("email", account.email.as_deref().unwrap_or_default());
            if !account.orgs.is_empty() {
                record = record.field("orgs", account.orgs.join(", "));
            }
            if account.billing.is_some() {
                record = record.field("balance", account.balance_usd_micros.map_or("unmetered".into(), usd));
            }
            record = record.field("device key", account.device_key.as_deref().unwrap_or_default());
            if let Some(buy) = &account.buy_credits {
                record = record.note(format!("Buy credits at {buy}"));
            }
        }
        (false, true) => {
            let reason = account
                .key_refused_reason
                .as_deref()
                .unwrap_or("this computer's key is no longer accepted");
            record = record.field("login", reason);
        }
        (false, false) => record = record.field("login", "not signed in"),
    }
    record.print(ctx);
    if !account.logged_in || account.account.is_none() {
        output::next(ctx, &[&ctx.config.login(hub)]);
    }
    Ok(ExitCode::SUCCESS)
}

/// One line from stdin after a prompt on stderr.
fn ask_line(ctx: &Context, prompt: &str, what: &str) -> Result<String, Error> {
    if !output::can_ask(ctx) {
        return Err(Error::new(
            Kind::Usage,
            "input_missing",
            format!("Cannot prompt for {what} without an interactive terminal"),
        )
        .remedy("Run interactively without --json, or sign in with --key <file>"));
    }
    anstream::eprint!("{prompt}");
    let _ = anstream::stderr().flush();
    let mut line = String::new();
    let read = std::io::stdin()
        .read_line(&mut line)
        .map_err(|e| Error::new(Kind::Usage, "input_unreadable", format!("the {what}: {e}")))?;
    if read == 0 {
        return Err(Error::new(
            Kind::Usage,
            "input_missing",
            format!("Enter your {what}"),
        ));
    }
    let line = line.trim();
    if line.is_empty() {
        return Err(Error::new(
            Kind::Usage,
            "input_missing",
            format!("Enter your {what}"),
        ));
    }
    Ok(line.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ask_line_refuses_under_json_mode_without_prompting() {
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
        let err = ask_line(&ctx, "Email: ", "email").unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "input_missing");
    }
}
