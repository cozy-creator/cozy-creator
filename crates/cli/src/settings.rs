//! `cozy config`: this computer's settings Calcifer holds (`GET` and `PUT /v1/settings`), in config.toml's `[calcifer]`.
use std::process::ExitCode;

use api::{
    calcifer::Settings,
    error::{Error, Kind},
};
use clap::ValueEnum;

use crate::{calcifer_client::path, context::Context, output};

/// Show or change this computer's settings.
#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// None: list them.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Every setting and its value.
    #[command(alias = "ls")]
    List,
    /// One setting's value.
    Get { key: Key },
    /// Change one setting: true or false.
    Set { key: Key, value: String },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Key {
    /// Send anonymous performance data: each run's function, package, versions, GPU, size and times, never its prompts,
    /// inputs, outputs or names, and nothing that says who ran it.
    #[value(name = "send_performance_data")]
    SendPerformanceData,
    /// Developer mode: unlocks dev-only features such as `use_ssh`.
    #[value(name = "dev_mode")]
    DevMode,
    /// Automatically attach your default SSH public key (`~/.ssh/id_ed25519.pub` or `id_rsa.pub`) to every rental; requires `dev_mode = true`.
    #[value(name = "use_ssh")]
    UseSsh,
}

impl Key {
    fn name(self) -> &'static str {
        match self {
            Key::SendPerformanceData => "send_performance_data",
            Key::DevMode => "dev_mode",
            Key::UseSsh => "use_ssh",
        }
    }

    fn of(self, settings: &Settings) -> bool {
        match self {
            Key::SendPerformanceData => settings.send_performance_data,
            Key::DevMode => settings.dev_mode,
            Key::UseSsh => settings.use_ssh,
        }
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    let at = path(&["v1", "settings"]);
    let mut settings: Settings = client.get(&at).await?;
    let (shown, all) = match args.command.unwrap_or(Command::List) {
        Command::List => (Key::value_variants().to_vec(), true),
        Command::Get { key } => (vec![key], false),
        Command::Set { key, value } => {
            let value = boolean(&value)?;
            apply_setting(&mut settings, key, value)?;
            settings = client.put(&at, &settings).await?;
            (vec![key], false)
        }
    };
    if ctx.json {
        if all {
            output::json(&settings);
        } else {
            output::json(&json_for_keys(&shown, &settings));
        }
        return Ok(ExitCode::SUCCESS);
    }
    for key in shown {
        println!("{} = {}", key.name(), key.of(&settings));
    }
    Ok(ExitCode::SUCCESS)
}

fn apply_setting(settings: &mut Settings, key: Key, value: bool) -> Result<(), Error> {
    match key {
        Key::SendPerformanceData => settings.send_performance_data = value,
        Key::DevMode => settings.dev_mode = value,
        Key::UseSsh => settings.use_ssh = value,
    }
    api::config::validate_dev_ssh(settings.dev_mode, settings.use_ssh)
}

fn json_for_keys(keys: &[Key], settings: &Settings) -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::with_capacity(keys.len());
    for &key in keys {
        map.insert(key.name().to_owned(), serde_json::Value::Bool(key.of(settings)));
    }
    map
}

fn boolean(value: &str) -> Result<bool, Error> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "on" | "yes" => Ok(true),
        "false" | "off" | "no" => Ok(false),
        _ => Err(Error::new(Kind::Usage, "setting_value", format!("{value:?} is not true or false"))
            .remedy("cozy config set send_performance_data false")),
    }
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
    fn config_ls_alias_and_get_json_only_emit_requested_key() {
        for alias in ["ls", "list"] {
            let parsed = ConfigCli::try_parse_from(["config", alias]).unwrap();
            assert!(matches!(parsed.args.command, Some(Command::List)));
        }
        let parsed = ConfigCli::try_parse_from(["config", "get", "send_performance_data"]).unwrap();
        let Some(Command::Get { key }) = parsed.args.command else { panic!("expected get") };
        let settings = Settings {
            send_performance_data: false,
            dev_mode: false,
            use_ssh: false,
        };
        let out = json_for_keys(&[key], &settings);
        assert_eq!(out.len(), 1);
        assert_eq!(out.get("send_performance_data"), Some(&serde_json::Value::Bool(false)));
    }

    #[test]
    fn config_set_enforces_use_ssh_requires_dev_mode() {
        let parsed = ConfigCli::try_parse_from(["config", "set", "use_ssh", "true"]).unwrap();
        assert!(matches!(parsed.args.command, Some(Command::Set { key: Key::UseSsh, .. })));
        let parsed_dev = ConfigCli::try_parse_from(["config", "set", "dev_mode", "true"]).unwrap();
        assert!(matches!(parsed_dev.args.command, Some(Command::Set { key: Key::DevMode, .. })));

        let mut settings = Settings::default();
        let err = apply_setting(&mut settings, Key::UseSsh, true).unwrap_err();
        assert_eq!(err.code, "use_ssh_requires_dev_mode");

        let mut enabled = Settings::default();
        apply_setting(&mut enabled, Key::DevMode, true).unwrap();
        apply_setting(&mut enabled, Key::UseSsh, true).unwrap();
        assert!(enabled.dev_mode && enabled.use_ssh);

        let err_disable = apply_setting(&mut enabled, Key::DevMode, false).unwrap_err();
        assert_eq!(err_disable.code, "use_ssh_requires_dev_mode");
    }
}
