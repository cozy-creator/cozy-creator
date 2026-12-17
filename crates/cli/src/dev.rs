//! Dev-only options and subcommands (DEV.md): in no `--help`, and refused unless the config says
//! `dev = true`. They are ours, not the official interface; anyone may turn them on.
use api::error::{Error, Kind};

/// Every dev-only option or subcommand: the command it belongs to below `cozy`, then its id (a
/// subcommand's name, or an option's field name).
const DEV_ONLY: &[(&[&str], &str)] = &[
    (&["machine", "rent"], "provider"),
    (&["machine", "update"], "source"),
    (&["machine", "update"], "remote_build"),
    (&["machine", "update"], "list_source"),
    (&["run"], "attention_capture"),
    (&["model", "show"], "gpu"),
    (&["model", "show"], "components"),
    (&["update"], "rc"),
];

/// `cozy`'s grammar with every dev-only entry hidden.
pub(crate) fn hide(command: clap::Command) -> clap::Command {
    DEV_ONLY.iter().fold(command, |command, (path, id)| at(command, path, id))
}

fn at(command: clap::Command, path: &[&str], id: &str) -> clap::Command {
    match path.split_first() {
        Some((name, rest)) => mut_subcommand_in_place(command, name, |sub| at(sub, rest, id)),
        None if command.get_arguments().any(|arg| arg.get_id() == id) => command.mut_arg(id, |arg| arg.hide(true)),
        None => mut_subcommand_in_place(command, id, |sub| sub.hide(true)),
    }
}

/// Mutates a named subcommand in place so hiding dev-only options does not trigger
/// `clap::Command::mut_subcommand`'s remove-and-push reordering in `--help`.
fn mut_subcommand_in_place(
    command: clap::Command,
    name: &str,
    f: impl FnOnce(clap::Command) -> clap::Command,
) -> clap::Command {
    let mut f = Some(f);
    let updated = command.mut_subcommands(|sub| {
        if sub.get_name() == name {
            f.take().expect("duplicate subcommand name")(sub)
        } else {
            sub
        }
    });
    assert!(f.is_none(), "Command `{name}` is undefined");
    updated
}

/// Refuses a dev-only entry the command line used, unless `dev`.
pub(crate) fn admit(matches: &clap::ArgMatches, dev: bool) -> Result<(), Error> {
    if dev {
        return Ok(());
    }
    for (path, id) in DEV_ONLY {
        let Some(matches) = path.iter().try_fold(matches, |m, name| m.subcommand_matches(name)) else {
            continue;
        };
        let spelled = if matches.subcommand_name() == Some(*id) {
            id.to_string()
        } else if matches.ids().any(|given| given.as_str() == *id)
            && matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
        {
            format!("--{}", id.replace('_', "-"))
        } else {
            continue;
        };
        return Err(Error::new(Kind::Usage, "dev_only", format!("`cozy {} {spelled}` is dev-only", path.join(" ")))
            .remedy("put `dev = true` at the top of ~/.cozy/config.toml"));
    }
    // xs-248: `cozy machine update --engine/--strassen <path>` (local binaries, archives, or checkouts)
    // is dev-only; signed release versions (`0.29.0`, `strassen-v0.29.15`) remain available to all users.
    if let Some(update) = matches
        .subcommand_matches("machine")
        .and_then(|m| m.subcommand_matches("update"))
    {
        if let Some(val) = update.get_one::<String>("engine") {
            if is_dev_engine_path(val) {
                return Err(Error::new(
                    Kind::Usage,
                    "dev_only",
                    "`cozy machine update --engine <path>` is dev-only".to_owned(),
                )
                .remedy("put `dev = true` at the top of ~/.cozy/config.toml"));
            }
        }
        if let Some(val) = update.get_one::<String>("strassen") {
            if is_dev_strassen_path(val) {
                return Err(Error::new(
                    Kind::Usage,
                    "dev_only",
                    "`cozy machine update --strassen <path>` is dev-only".to_owned(),
                )
                .remedy("put `dev = true` at the top of ~/.cozy/config.toml"));
            }
        }
    }
    Ok(())
}

fn looks_like_local_path(val: &str) -> bool {
    let p = std::path::Path::new(val);
    p.exists() || val.contains(['/', '\\']) || val.starts_with('.') || val.starts_with('~')
}

fn is_dev_engine_path(val: &str) -> bool {
    looks_like_local_path(val)
}

fn is_dev_strassen_path(val: &str) -> bool {
    !platform::release::strassen_tag_valid(val) || std::path::Path::new(val).exists()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory as _;

    #[test]
    fn dev_source_switches_are_development_only() {
        let source = hide(crate::Cli::command())
            .try_get_matches_from(["cozy", "machine", "update", "pod", "--source", "."])
            .unwrap();
        assert_eq!(admit(&source, false).unwrap_err().code, "dev_only");
        admit(&source, true).unwrap();
        let matches = hide(crate::Cli::command())
            .try_get_matches_from([
                "cozy",
                "machine",
                "update",
                "pod",
                "--remote-build",
                "--engine",
                ".",
                "--strassen",
                ".",
                "--list-source",
            ])
            .unwrap();
        assert_eq!(admit(&matches, false).unwrap_err().code, "dev_only");
        admit(&matches, true).unwrap();
        let released = hide(crate::Cli::command())
            .try_get_matches_from(["cozy", "machine", "update", "pod", "--engine", "0.29.0"])
            .unwrap();
        admit(&released, false).unwrap();
        let released_strassen = hide(crate::Cli::command())
            .try_get_matches_from([
                "cozy",
                "machine",
                "update",
                "pod",
                "--strassen",
                "strassen-v0.29.15",
            ])
            .unwrap();
        admit(&released_strassen, false).unwrap();

        for argv in [
            vec!["cozy", "machine", "update", "pod", "--engine", "./target/release/cozy"],
            vec!["cozy", "machine", "update", "pod", "--engine", "."],
            vec!["cozy", "machine", "update", "pod", "--strassen", "./target/release"],
            vec!["cozy", "machine", "update", "pod", "--strassen", "/tmp/cozy-runtime"],
        ] {
            let local_path = hide(crate::Cli::command())
                .try_get_matches_from(argv.clone())
                .unwrap();
            assert_eq!(
                admit(&local_path, false).unwrap_err().code,
                "dev_only",
                "expected dev_only refusal for {argv:?}"
            );
            admit(&local_path, true).unwrap();
        }
    }

    #[test]
    fn update_rc_flag_is_development_only() {
        for argv in [
            vec!["cozy", "update", "--rc"],
            vec!["cozy", "update", "--rc", "rc-0.29.0"],
            vec!["cozy", "update", "--rc=rc-0.29.0"],
        ] {
            let matches = hide(crate::Cli::command())
                .try_get_matches_from(argv.clone())
                .unwrap();
            assert_eq!(
                admit(&matches, false).unwrap_err().code,
                "dev_only",
                "expected dev_only refusal for {argv:?}"
            );
            admit(&matches, true).unwrap();
        }

        for argv in [
            vec!["cozy", "update"],
            vec!["cozy", "update", "0.29.0"],
            vec!["cozy", "update", "--sidecars"],
        ] {
            let matches = hide(crate::Cli::command())
                .try_get_matches_from(argv)
                .unwrap();
            admit(&matches, false).unwrap();
        }
    }

    #[test]
    fn hide_preserves_subcommand_order_while_hiding_dev_only_entries() {
        let mut raw = crate::Cli::command();
        raw.build();
        let mut hidden = hide(crate::Cli::command());
        hidden.build();

        let sub_names = |cmd: &clap::Command| -> Vec<String> {
            cmd.get_subcommands().map(|sub| sub.get_name().to_owned()).collect()
        };
        assert_eq!(sub_names(&hidden), sub_names(&raw));
        for group in ["model", "machine"] {
            assert_eq!(
                sub_names(hidden.find_subcommand(group).unwrap()),
                sub_names(raw.find_subcommand(group).unwrap()),
                "subcommand order changed under `{group}`",
            );
        }

        for (path, id) in DEV_ONLY {
            let mut cmd = &hidden;
            for name in *path {
                cmd = cmd.find_subcommand(name).unwrap_or_else(|| panic!("missing `{name}`"));
            }
            if let Some(arg) = cmd.get_arguments().find(|arg| arg.get_id() == *id) {
                assert!(arg.is_hide_set(), "dev-only arg `{id}` under `{path:?}` should be hidden");
            } else {
                let sub = cmd.find_subcommand(id).unwrap_or_else(|| panic!("missing `{id}`"));
                assert!(sub.is_hide_set(), "dev-only subcommand `{id}` under `{path:?}` should be hidden");
            }
        }
    }
}
