//! `cozy config`: inspect and update `~/.cozy/config.toml` through Calcifer (`GET`/`PATCH /v1/settings`, `cl-1380`).
use std::io::{self, BufRead as _, Write as _};
use std::process::ExitCode;

use api::{
    calcifer::{ConfigEntry, ConfigSetRequest, ConfigSetResponse, Settings},
    config,
    error::{Error, Kind},
};

use crate::{calcifer_client::path, context::Context, output};

/// Show or change this computer's settings in `~/.cozy/config.toml`.
#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// None: list every key this build reads.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Every setting this build reads, with its value and source.
    #[command(alias = "ls")]
    List,
    /// One setting's value.
    Get { key: String },
    /// Change one setting. Secrets are prompted at the terminal, never passed on argv.
    Set {
        key: String,
        value: Option<String>,
    },
    /// Remove a setting from `config.toml` (revert to default).
    Unset { key: String },
}

/// Asks the person how much Cozy's models may take of this computer, as `unset` says it (`NO_BUDGET`), and keeps that. Refused: `unset`.
pub(crate) async fn budget(calcifer: &crate::calcifer_client::Client, unset: Error) -> Result<(), Error> {
    let offered = unset.next.first().and_then(|command| command.split(' ').next_back()).unwrap_or_default().to_owned();
    anstream::eprintln!("{}", unset.message);
    anstream::eprint!("Up to {offered}? [Y/n, or another figure like 150GB] ");
    let _ = io::stderr().flush();
    let mut line = String::new();
    let _ = io::stdin().lock().read_line(&mut line);
    let value = match line.trim() {
        _ if !line.ends_with('\n') => return Err(unset),
        said if ["", "y", "yes"].contains(&said.to_ascii_lowercase().as_str()) => offered,
        said if said.starts_with(|c: char| c.is_ascii_digit()) => if said.ends_with(|c: char| c.is_ascii_digit()) { format!("{said}GB") } else { said.to_owned() },
        _ => return Err(unset),
    };
    let set = ConfigSetRequest { key: "machine.models_budget".into(), value: Some(value) };
    calcifer.patch::<_, ConfigSetResponse>(&path(&["v1", "settings"]), &set).await.map(drop)
}

/// Says, before a model that a person names comes to this computer, how far models may fill it, if they never set that.
pub(crate) async fn unbudgeted(ctx: &Context) -> Result<(), Error> {
    let settings: Settings = ctx.calcifer().await?.get(&path(&["v1", "settings"])).await?;
    if settings.entries.iter().any(|entry| entry.key == "machine.models_budget" && entry.value.is_empty()) {
        output::say(ctx, "Cozy's models may fill this computer until 50 GB are free. To set a limit: `cozy config set machine.models_budget 100GB`.");
    }
    Ok(())
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    let at = path(&["v1", "settings"]);
    match args.command.unwrap_or(Command::List) {
        Command::List => {
            let settings: Settings = client.get(&at).await?;
            if ctx.json {
                output::json(&settings);
                return Ok(ExitCode::SUCCESS);
            }
            for entry in &settings.entries {
                println!(
                    "{} = {} ({})",
                    entry.key,
                    display_value(entry),
                    entry.source.label()
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Get { key } => {
            let spec = resolve_key_for_cli(&key)?;
            let settings: Settings = client.get(&at).await?;
            let entry = settings
                .entries
                .iter()
                .find(|e| e.key == spec.key)
                .ok_or_else(|| {
                    Error::new(
                        Kind::Usage,
                        "config_dev_hidden",
                        format!("`{}` requires `dev = true`", spec.key),
                    )
                    .remedy("Enable `dev = true` with `cozy config set dev true`")
                })?;
            if ctx.json {
                output::json(entry);
                return Ok(ExitCode::SUCCESS);
            }
            println!(
                "{} = {} ({})",
                entry.key,
                display_value(entry),
                entry.source.label()
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::Set { key, value } => {
            let spec = resolve_key_for_cli(&key)?;
            let raw = if spec.secret {
                if value.is_some() {
                    return Err(Error::new(
                        Kind::Usage,
                        "secret_on_argv",
                        format!(
                            "`{}` is a secret and must not be passed on the command line",
                            spec.key
                        ),
                    )
                    .remedy(format!("Run `cozy config set {}` and enter it at the prompt", spec.key)));
                }
                read_secret_from_terminal(spec.key)?
            } else {
                value.ok_or_else(|| {
                    Error::new(
                        Kind::Usage,
                        "setting_value",
                        format!("missing value for `{}`", spec.key),
                    )
                    .remedy(format!("cozy config set {} <value>", spec.key))
                })?
            };
            let req = ConfigSetRequest {
                key: spec.key.to_owned(),
                value: Some(raw),
            };
            let resp: ConfigSetResponse = client.patch(&at, &req).await?;
            if ctx.json {
                output::json(&resp);
                return Ok(ExitCode::SUCCESS);
            }
            print_updated(&resp);
            Ok(ExitCode::SUCCESS)
        }
        Command::Unset { key } => {
            let spec = resolve_key_for_cli(&key)?;
            let req = ConfigSetRequest {
                key: spec.key.to_owned(),
                value: None,
            };
            let resp: ConfigSetResponse = client.patch(&at, &req).await?;
            if ctx.json {
                output::json(&resp);
                return Ok(ExitCode::SUCCESS);
            }
            print_updated(&resp);
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn resolve_key_for_cli(key: &str) -> Result<&'static config::KeySpec, Error> {
    if let Some(spec) = config::key_spec(key) {
        return Ok(spec);
    }
    if let Some(err) = config::retired_key_error(key) {
        return Err(err);
    }
    Err(Error::new(
        Kind::Usage,
        "config_unknown_key",
        format!("`{key}` is not a setting this cozy reads"),
    )
    .remedy("Run `cozy config list` to see available keys"))
}

fn display_value(entry: &ConfigEntry) -> &str {
    if entry.value.is_empty() {
        "(unset)"
    } else {
        &entry.value
    }
}

fn print_updated(resp: &ConfigSetResponse) {
    let when = if resp.applied_live {
        "applied live"
    } else {
        "applies at the next `cozy restart`"
    };
    println!(
        "{} = {} ({when})",
        resp.entry.key,
        display_value(&resp.entry)
    );
}

fn read_secret_from_terminal(key: &str) -> Result<String, Error> {
    let mut stderr = io::stderr().lock();
    let _ = write!(stderr, "Enter value for {key}: ");
    let _ = stderr.flush();
    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| Error::new(Kind::Usage, "secret_read", format!("could not read secret: {e}")))?;
    let trimmed = line.trim().to_owned();
    if trimmed.is_empty() {
        return Err(Error::new(
            Kind::Usage,
            "secret_empty",
            format!("empty secret for `{key}`; use `cozy config unset {key}` to clear it"),
        ));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct ConfigCli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn config_ls_alias_get_set_and_unset_parse() {
        for alias in ["ls", "list"] {
            let parsed = ConfigCli::try_parse_from(["config", alias]).unwrap();
            assert!(matches!(parsed.args.command, Some(Command::List)));
        }
        let parsed = ConfigCli::try_parse_from(["config", "get", "prompt_enhancer"]).unwrap();
        assert!(matches!(parsed.args.command, Some(Command::Get { .. })));

        let parsed_set = ConfigCli::try_parse_from(["config", "set", "dev", "true"]).unwrap();
        assert!(matches!(parsed_set.args.command, Some(Command::Set { .. })));

        let parsed_unset = ConfigCli::try_parse_from(["config", "unset", "machine.listen_host"]).unwrap();
        assert!(matches!(parsed_unset.args.command, Some(Command::Unset { .. })));
    }

    #[test]
    fn retired_dev_mode_key_is_refused_loudly() {
        let err = resolve_key_for_cli("dev_mode").unwrap_err();
        assert_eq!(err.code, "config_retired");
        let err2 = resolve_key_for_cli("calcifer.dev_mode").unwrap_err();
        assert_eq!(err2.code, "config_retired");
    }

    #[test]
    fn shorthand_and_dotted_keys_resolve_canonically() {
        assert_eq!(resolve_key_for_cli("prompt_enhancer").unwrap().key, "calcifer.prompt_enhancer");
        assert_eq!(resolve_key_for_cli("use_ssh").unwrap().key, "calcifer.use_ssh");
        assert_eq!(resolve_key_for_cli("dev").unwrap().key, "dev");
        assert_eq!(resolve_key_for_cli("machine.gpu_memory_limit").unwrap().key, "machine.gpu_memory_limit");
        assert!(resolve_key_for_cli("huggingface_token").unwrap().secret);
    }
}
