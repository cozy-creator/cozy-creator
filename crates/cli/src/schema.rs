//! `cozy schema [COMMAND...]`: machine-readable JSON manifest of all public CLI commands,
//! flags, mutability/cost annotations, and process exit codes. Pure in-memory introspection of
//! clap's command tree; never starts Calcifer or touches a project database.
use std::{collections::BTreeSet, process::ExitCode};

use api::error::{Error, exit_code};
use clap::{ArgAction, CommandFactory as _};
use serde::Serialize;

use crate::{Context, output};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Optional subcommand path to inspect (for example: `machine rent`).
    #[arg(value_name = "COMMAND")]
    command: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mutability {
    ReadOnly,
    MutatesProject,
    MutatesLocal,
    MutatesCloud,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Cost {
    None,
    MayIncurCloudSpend,
    IncursCloudSpend,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Annotation {
    mutability: Mutability,
    cost: Cost,
    requires_project: bool,
    interactive: bool,
}

const fn meta(
    mutability: Mutability,
    cost: Cost,
    requires_project: bool,
    interactive: bool,
) -> Annotation {
    Annotation {
        mutability,
        cost,
        requires_project,
        interactive,
    }
}

/// Authoritative mutability, cost, project-scope, and interactivity annotations for every
/// public `cozy` command and subcommand path. Checked exhaustively by unit tests.
const ANNOTATIONS: &[(&str, Annotation)] = &[
    ("new", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("open", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("unlock", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("lock", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("close", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("compare", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("run", meta(Mutability::MutatesProject, Cost::MayIncurCloudSpend, true, false)),
    ("run ls", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("run show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("run wait", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("run watch", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("run cancel", meta(Mutability::MutatesProject, Cost::None, false, false)),
    ("run retry", meta(Mutability::MutatesProject, Cost::MayIncurCloudSpend, false, false)),
    ("run release", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("workflow", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("workflow run", meta(Mutability::MutatesCloud, Cost::MayIncurCloudSpend, false, false)),
    ("workflow watch", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("workflow output", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("workflow ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("workflow cancel", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("get", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("apply", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("diff", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("delete", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("place", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("explain", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("inspect", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("render", meta(Mutability::MutatesProject, Cost::MayIncurCloudSpend, true, false)),
    ("status", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("plan", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("prefetch", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("key", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault encrypt", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault unlock", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault lock", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault decrypt", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault status", meta(Mutability::ReadOnly, Cost::None, true, false)),
    ("vault sync", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault clone", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("vault passphrase", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault recovery", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("vault rotate", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("machine", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine history", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine logs", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine rent", meta(Mutability::MutatesCloud, Cost::IncursCloudSpend, false, false)),
    ("machine end", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("machine keepalive", meta(Mutability::MutatesCloud, Cost::MayIncurCloudSpend, false, false)),
    ("machine evict", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("machine replay", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("machine ssh", meta(Mutability::MutatesCloud, Cost::None, false, true)),
    ("machine update", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("machine use", meta(Mutability::MutatesProject, Cost::None, true, false)),
    ("machine share", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("machine join", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("machine unshare", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("model", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("model ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("model show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("model edit", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("model install", meta(Mutability::MutatesLocal, Cost::MayIncurCloudSpend, false, false)),
    ("model uninstall", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("model upload", meta(Mutability::MutatesCloud, Cost::MayIncurCloudSpend, false, false)),
    ("model quantize", meta(Mutability::MutatesCloud, Cost::MayIncurCloudSpend, false, false)),
    ("model publish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("model unpublish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("model delete", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("lora", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("lora ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("lora show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("lora install", meta(Mutability::MutatesLocal, Cost::MayIncurCloudSpend, false, false)),
    ("lora uninstall", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("lora edit", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("lora upload", meta(Mutability::MutatesCloud, Cost::MayIncurCloudSpend, false, false)),
    ("lora publish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("lora unpublish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("lora delete", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("package", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("package ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("package show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("package install", meta(Mutability::MutatesLocal, Cost::MayIncurCloudSpend, false, false)),
    ("package uninstall", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("package build", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("package publish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("package delete", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("package yank", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("dataset", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("dataset ls", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("dataset show", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("dataset push", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("dataset clone", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("dataset pull", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("dataset publish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("dataset unpublish", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("dataset delete", meta(Mutability::MutatesCloud, Cost::None, false, false)),
    ("discover", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("route", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("top", meta(Mutability::ReadOnly, Cost::None, false, true)),
    ("schema", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("update", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("doctor", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("config", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("config list", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("config get", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("config set", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("config unset", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("restart", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("login", meta(Mutability::MutatesLocal, Cost::None, false, true)),
    ("logout", meta(Mutability::MutatesLocal, Cost::None, false, false)),
    ("whoami", meta(Mutability::ReadOnly, Cost::None, false, false)),
    ("completion", meta(Mutability::ReadOnly, Cost::None, false, false)),
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ExitCodeSchema {
    code: i32,
    name: &'static str,
    kinds: &'static [&'static str],
    meaning: &'static str,
}

const EXIT_CODES: &[ExitCodeSchema] = &[
    ExitCodeSchema {
        code: exit_code::OK,
        name: "ok",
        kinds: &[],
        meaning: "Success",
    },
    ExitCodeSchema {
        code: exit_code::INTERNAL,
        name: "internal",
        kinds: &["internal"],
        meaning: "Internal error, or a run that ended failed or canceled",
    },
    ExitCodeSchema {
        code: exit_code::USAGE,
        name: "usage",
        kinds: &["usage", "validation"],
        meaning: "Usage or validation error",
    },
    ExitCodeSchema {
        code: exit_code::UNFOLLOWED,
        name: "unfollowed",
        kinds: &[],
        meaning: "Caller detached or interrupted while live work continues",
    },
    ExitCodeSchema {
        code: exit_code::NOT_FOUND,
        name: "not_found",
        kinds: &["not_found"],
        meaning: "Requested resource does not exist",
    },
    ExitCodeSchema {
        code: exit_code::CREDENTIAL,
        name: "credential",
        kinds: &["credential", "forbidden"],
        meaning: "Missing/invalid credential or forbidden",
    },
    ExitCodeSchema {
        code: exit_code::CONFLICT,
        name: "conflict",
        kinds: &["conflict"],
        meaning: "Conflict, concurrent writer, or idempotency collision",
    },
    ExitCodeSchema {
        code: exit_code::UNAVAILABLE,
        name: "unavailable",
        kinds: &["unavailable", "capacity"],
        meaning: "Transient unavailability or capacity exhaustion",
    },
];

#[derive(Debug, Serialize)]
struct SchemaManifest {
    schema_version: &'static str,
    name: &'static str,
    version: &'static str,
    global_flags: Vec<ArgSchema>,
    exit_codes: Vec<ExitCodeSchema>,
    commands: Vec<CommandSchema>,
}

#[derive(Debug, Serialize)]
struct CommandSchema {
    name: String,
    path: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    aliases: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    about: Option<String>,
    mutability: Mutability,
    cost: Cost,
    requires_project: bool,
    interactive: bool,
    /// For a valid request these command-specific results take precedence over generic errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    result_codes: Option<&'static [(i32, &'static str)]>,
    args: Vec<ArgSchema>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    subcommands: Vec<CommandSchema>,
}

#[derive(Debug, Serialize)]
struct ArgSchema {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    long: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    short: Option<String>,
    positional: bool,
    required: bool,
    multiple: bool,
    takes_value: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    value_name: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    possible_values: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    default_values: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    help: Option<String>,
}

pub(crate) async fn exec(_ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let manifest = build(&args.command)?;
    output::json(&manifest);
    Ok(ExitCode::SUCCESS)
}

fn build(filter: &[String]) -> Result<SchemaManifest, Error> {
    let mut root = crate::dev::hide(crate::Cli::command());
    root.build();

    let global_flags = collect_args(&root, true);

    let commands = if filter.is_empty() {
        root.get_subcommands()
            .filter(|sub| !sub.is_hide_set())
            .map(|sub| build_command(sub, &[]))
            .collect()
    } else {
        let (matched, parent_path) = find_command(&root, filter)?;
        vec![build_command(matched, &parent_path)]
    };

    Ok(SchemaManifest {
        schema_version: "1",
        name: "cozy",
        version: ::api::VERSION,
        global_flags,
        exit_codes: EXIT_CODES.to_vec(),
        commands,
    })
}

fn find_command<'a>(
    root: &'a clap::Command,
    path: &[String],
) -> Result<(&'a clap::Command, Vec<String>), Error> {
    let mut current = root;
    let mut parents = Vec::with_capacity(path.len().saturating_sub(1));
    for (idx, word) in path.iter().enumerate() {
        let next = current
            .get_subcommands()
            .filter(|sub| !sub.is_hide_set())
            .find(|sub| sub.get_name() == word || sub.get_all_aliases().any(|alias| alias == word));
        let Some(sub) = next else {
            return Err(Error::not_found(
                "unknown_command",
                format!("Unknown command: cozy {}", path.join(" ")),
            )
            .next("cozy schema"));
        };
        if idx + 1 < path.len() {
            parents.push(sub.get_name().to_owned());
        }
        current = sub;
    }
    Ok((current, parents))
}

fn build_command(cmd: &clap::Command, parents: &[String]) -> CommandSchema {
    let name = cmd.get_name().to_owned();
    let mut segments = parents.to_vec();
    segments.push(name.clone());
    let key = segments.join(" ");
    let annotation = lookup(&key).unwrap_or(meta(Mutability::Unknown, Cost::Unknown, false, false));

    let mut aliases: Vec<String> = cmd.get_all_aliases().map(str::to_owned).collect();
    aliases.sort();
    aliases.dedup();

    let about = cmd
        .get_about()
        .map(|s| s.to_string().trim().to_owned())
        .filter(|s| !s.is_empty());

    let args = collect_args(cmd, false);
    let subcommands = cmd
        .get_subcommands()
        .filter(|sub| !sub.is_hide_set())
        .map(|sub| build_command(sub, &segments))
        .collect();

    CommandSchema {
        name,
        path: format!("cozy {key}"),
        aliases,
        about,
        mutability: annotation.mutability,
        cost: annotation.cost,
        requires_project: annotation.requires_project,
        interactive: annotation.interactive,
        result_codes: match key.as_str() {
            "diff" => Some(&[(0, "no changes"), (1, "changes"), (2, "would refuse")]),
            "apply" => Some(&[(0, "applied"), (1, "refused")]),
            "plan" => Some(&[(0, "previewed"), (1, "known blocker")]),
            _ => None,
        },
        args,
        subcommands,
    }
}

fn lookup(key: &str) -> Option<Annotation> {
    ANNOTATIONS
        .iter()
        .find(|(path, _)| *path == key)
        .map(|(_, meta)| *meta)
}

fn collect_args(cmd: &clap::Command, only_global: bool) -> Vec<ArgSchema> {
    cmd.get_arguments()
        .filter(|arg| {
            !arg.is_hide_set()
                && !matches!(arg.get_id().as_str(), "help" | "version")
                && (only_global == arg.is_global_set())
        })
        .map(|arg| {
            let takes_value = arg.get_action().takes_values();
            let multiple = matches!(
                arg.get_action(),
                ArgAction::Append | ArgAction::Count
            ) || arg.get_num_args().is_some_and(|range| range.max_values() > 1);
            let value_name = if takes_value {
                arg.get_value_names()
                    .and_then(|names| names.first())
                    .map(|n| n.as_str().to_owned())
            } else {
                None
            };
            let possible_values = if takes_value {
                arg.get_possible_values()
                    .into_iter()
                    .filter(|v| !v.is_hide_set())
                    .map(|v| v.get_name().to_owned())
                    .collect()
            } else {
                vec![]
            };
            let default_values = arg
                .get_default_values()
                .iter()
                .map(|v| v.to_string_lossy().into_owned())
                .collect();
            let help = arg
                .get_help()
                .map(|h| h.to_string().trim().to_owned())
                .filter(|s| !s.is_empty());

            ArgSchema {
                name: arg.get_id().as_str().to_owned(),
                long: arg.get_long().map(|l| format!("--{l}")),
                short: arg.get_short().map(|s| format!("-{s}")),
                positional: arg.is_positional(),
                required: arg.is_required_set(),
                multiple,
                takes_value,
                value_name,
                possible_values,
                default_values,
                help,
            }
        })
        .collect()
}

#[cfg(test)]
fn public_command_paths(cmd: &clap::Command, prefix: &[String], out: &mut BTreeSet<String>) {
    for sub in cmd.get_subcommands().filter(|sub| !sub.is_hide_set()) {
        let mut path = prefix.to_vec();
        path.push(sub.get_name().to_owned());
        out.insert(path.join(" "));
        public_command_paths(sub, &path, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::error::Kind;

    #[test]
    fn annotations_match_public_command_tree_exhaustively() {
        let mut root = crate::dev::hide(crate::Cli::command());
        root.build();

        let mut public = BTreeSet::new();
        public_command_paths(&root, &[], &mut public);

        let mut annotated = BTreeSet::new();
        for (path, _) in ANNOTATIONS {
            assert!(
                annotated.insert((*path).to_owned()),
                "duplicate schema annotation for `{path}`"
            );
        }

        let missing: Vec<&String> = public.difference(&annotated).collect();
        let stale: Vec<&String> = annotated.difference(&public).collect();
        assert!(
            missing.is_empty(),
            "public commands missing from schema::ANNOTATIONS: {missing:?}"
        );
        assert!(
            stale.is_empty(),
            "stale entries in schema::ANNOTATIONS not in public CLI tree: {stale:?}"
        );

        // Full manifest builds cleanly and serializes as compact JSON.
        let manifest = build(&[]).expect("full schema manifest builds");
        assert_eq!(manifest.schema_version, "1");
        assert_eq!(manifest.name, "cozy");
        assert_eq!(manifest.version, ::api::VERSION);
        assert!(!manifest.global_flags.is_empty());
        assert_eq!(manifest.exit_codes.len(), 8);
        let compact = output::format_json(&manifest);
        assert!(!compact.contains('\n'));
    }

    #[test]
    fn every_error_kind_maps_to_declared_exit_code_entry() {
        let all_kinds = [
            Kind::Usage,
            Kind::Validation,
            Kind::NotFound,
            Kind::Credential,
            Kind::Forbidden,
            Kind::Conflict,
            Kind::Capacity,
            Kind::Unavailable,
            Kind::Internal,
        ];

        for kind in all_kinds {
            // Exhaustive match guarantees adding a new `Kind` fails to compile until added here.
            let kind_name = match kind {
                Kind::Usage => "usage",
                Kind::Validation => "validation",
                Kind::NotFound => "not_found",
                Kind::Credential => "credential",
                Kind::Forbidden => "forbidden",
                Kind::Conflict => "conflict",
                Kind::Capacity => "capacity",
                Kind::Unavailable => "unavailable",
                Kind::Internal => "internal",
            };
            assert_eq!(serde_json::to_value(kind).unwrap(), kind_name);
            let entry = EXIT_CODES
                .iter()
                .find(|entry| entry.code == kind.exit_code())
                .unwrap_or_else(|| panic!("no EXIT_CODES entry for {kind:?} (exit {})", kind.exit_code()));
            assert!(
                entry.kinds.contains(&kind_name),
                "EXIT_CODES[{}] does not list kind `{kind_name}`",
                entry.code
            );
        }

        // Codes 0..=7 are all represented in order.
        let codes: Vec<i32> = EXIT_CODES.iter().map(|e| e.code).collect();
        assert_eq!(codes, [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn filter_selects_subcommand_path_and_rejects_unknown_with_not_found() {
        let filtered = build(&["machine".into(), "rent".into()]).unwrap();
        assert_eq!(filtered.commands.len(), 1);
        assert_eq!(filtered.commands[0].path, "cozy machine rent");
        assert_eq!(filtered.commands[0].mutability, Mutability::MutatesCloud);
        assert_eq!(filtered.commands[0].cost, Cost::IncursCloudSpend);

        // Aliases resolve cleanly too.
        let via_alias = build(&["machine".into(), "list".into()]).unwrap();
        assert_eq!(via_alias.commands[0].path, "cozy machine ls");

        // Machine evict and deterministic scheduler replay annotations resolve cleanly.
        let evict = build(&["machine".into(), "evict".into()]).unwrap();
        assert_eq!(evict.commands[0].path, "cozy machine evict");
        assert_eq!(evict.commands[0].mutability, Mutability::MutatesCloud);
        assert_eq!(evict.commands[0].cost, Cost::None);

        let replay = build(&["machine".into(), "replay".into()]).unwrap();
        assert_eq!(replay.commands[0].path, "cozy machine replay");
        assert_eq!(replay.commands[0].mutability, Mutability::ReadOnly);
        assert_eq!(replay.commands[0].cost, Cost::None);

        // Top-level `close` synonym for `lock` is exposed in schema with matching mutability.
        let close = build(&["close".into()]).unwrap();
        assert_eq!(close.commands.len(), 1);
        assert_eq!(close.commands[0].path, "cozy close");
        assert_eq!(close.commands[0].mutability, Mutability::MutatesProject);
        assert_eq!(close.commands[0].cost, Cost::None);

        // Exposed model authoring subcommands resolve cleanly.
        for verb in ["upload", "quantize", "publish"] {
            let found = build(&["model".into(), verb.into()]).unwrap();
            assert_eq!(found.commands[0].path, format!("cozy model {verb}"));
        }

        // Hidden / dev-only subcommands and flags are not exposed.
        let update = build(&["update".into()]).unwrap();
        assert_eq!(update.commands[0].path, "cozy update");
        assert!(
            !update.commands[0].args.iter().any(|arg| arg.name == "rc"),
            "dev-only `--rc` flag must stay hidden from `cozy schema update`"
        );

        for path in [
            ["package", "build"],
            ["package", "publish"],
            ["config", "unset"],
            ["lora", "upload"],
            ["lora", "publish"],
        ] {
            let found = build(&[path[0].into(), path[1].into()]).unwrap();
            assert_eq!(found.commands[0].path, format!("cozy {} {}", path[0], path[1]));
        }

        let unknown = build(&["nonexistent".into()]).unwrap_err();
        assert_eq!(unknown.kind, Kind::NotFound);
        assert_eq!(unknown.exit_code(), exit_code::NOT_FOUND);
    }
}
