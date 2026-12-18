//! `cozy package`: find packages on a Hub, keep them on machines, and build/publish your own.
//!
//! Install, update and uninstall run on a machine through Calcifer; the machine resolves and
//! installs releases. Publishing sends a built `cozy.package/1` directory (`manifest.json` +
//! optional `module.wasm` / `kernels/*`) by content for Calcifer to validate and upload to the Hub.
use std::{path::PathBuf, process::ExitCode};

use clap::Subcommand;
use api::error::{Error, Kind};

use crate::{Context, output, run::Placement};
use api::target::Published;

pub(crate) mod author;
mod catalog;
mod browse;
mod machine;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Search the Hub's packages, or list installed packages with --on.
    #[command(alias = "list")]
    Ls {
        /// Search words.
        query: Vec<String>,
        /// Maximum packages to show.
        #[arg(long, default_value_t = 20)]
        limit: u32,
        /// Skip this many matching catalog packages.
        #[arg(long, default_value_t = 0)]
        offset: u32,
        /// List installed packages on local, a named machine, or all machines.
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
    },
    /// Show a package's releases and details from the Hub.
    Show {
        /// `[org/]name[@release]`.
        package: String,
    },
    /// Install a package, directory, `.wasm` module, or public repository on a machine.
    Install {
        /// Package reference, ./directory, module.wasm, or a repository's URL[@ref] (https://github.com/<owner>/<repository>).
        #[arg(add = clap_complete::ArgValueCompleter::new(crate::completion::local))]
        package: String,
        #[command(flatten)]
        placement: Placement,
    },
    /// Uninstall packages from a machine.
    Uninstall {
        /// [org/]name or local/name.
        #[arg(required = true)]
        packages: Vec<String>,
        #[command(flatten)]
        placement: Placement,
    },
    /// Build a `cozy.package/1` package directory (`cozy.toml` -> deterministic `manifest.json` + optional `.wasm`).
    Build {
        /// Package directory containing `cozy.toml` (default: current directory).
        dir: Option<PathBuf>,
        /// Output directory for `manifest.json` (and `module.wasm`, if built). Defaults to the package directory.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// Skip running `cargo build --target wasm32-wasip2 --release` even if `Cargo.toml` is present.
        #[arg(long)]
        skip_cargo: bool,
    },
    /// Publish a built `cozy.package/1` package directory (`manifest.json` + optional `module.wasm`).
    Publish {
        /// Package directory containing `manifest.json` (default: current directory).
        dir: Option<PathBuf>,
        /// Use the first-party root namespace (Hub admins only).
        #[arg(long)]
        root: bool,
    },
    /// Permanently delete your package and all its releases from the Hub.
    Delete {
        /// [org/]name.
        package: String,
    },
    /// Yank a release so new unpinned installs skip it.
    Yank {
        /// [org/]name@release
        release: String,
        /// Restore the yanked release.
        #[arg(long)]
        undo: bool,
    },
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.command {
        Command::Ls { query, limit, offset, on } => match on {
            Some(on) => machine::list(ctx, (on != "all").then(|| on.into()), &query).await,
            None => catalog::search(ctx, &query.join(" "), output::at_most("--limit", limit, 200), offset).await,
        },
        Command::Show { package } => catalog::show(ctx, &PackageRef::parse(&package)?).await,
        // A public repository's URL: Calcifer fetches it at a commit and installs it as local code (cl-1127).
        Command::Install { package, placement } if api::target::Git::parse(&package).is_some() => {
            machine::install(ctx, package.trim().to_owned(), None, None, placement.on()?, None).await
        }
        Command::Install { package, placement } => match local(ctx, &package)? {
            Some(path) => {
                let on = placement.on()?;
                let (code, project) = crate::send::Sender::local_code(ctx, &path).await?;
                machine::install(ctx, String::new(), Some(code), None, on, project).await
            }
            None => {
                let named = PackageRef::parse(&package)?;
                machine::install(ctx, named.package(), None, named.release, placement.on()?, None).await
            }
        },
        Command::Uninstall {
            packages,
            placement,
        } => {
            let names = names(&packages)?;
            // A local package installed in a project leaves that project; outside any, the machine's.
            let project = match names.iter().any(|name| name.starts_with("local/")) {
                true => crate::project::here(ctx).await?,
                false => None,
            };
            machine::uninstall(ctx, &names, placement.on()?, project).await
        }
        Command::Build { dir, out, skip_cargo } => author::build(ctx, dir, out, skip_cargo).await,
        Command::Publish { dir, root } => author::publish(ctx, dir, root).await,
        Command::Delete { package } => author::delete(ctx, &PackageRef::parse(&package)?).await,
        Command::Yank { release, undo } => {
            author::yank(ctx, &PackageRef::parse(&release)?, undo).await
        }
    }
}

/// `[org/]name[@release]`, lowercased: names are one identity in any case. No org is the root's
/// (first-party), org [`ROOT`] on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageRef {
    pub org: String,
    pub name: String,
    pub release: Option<String>,
}

impl PackageRef {
    /// A package target without a function (`run::target`'s grammar): `x/y` is account x's
    /// package y.
    pub(crate) fn parse(text: &str) -> Result<Self, Error> {
        let invalid = || Error::new(Kind::Usage, "package_ref_invalid", format!("Invalid package reference: {text:?}"))
            .remedy("Use [org/]name[@release]").next("cozy package ls");
        let (package, release) = match Published::parse(text.trim()).map_err(|_| invalid())? {
            Published { package, function: None, release, .. } => (package, release),
            Published { owned: Some(owned), release, .. } => (owned, release),
            _ => return Err(invalid()),
        };
        let (org, name) = package.split_once('/').ok_or_else(invalid)?;
        Ok(Self { org: org.into(), name: name.into(), release })
    }

    pub(crate) fn package(&self) -> String {
        format!("{}/{}", self.org, self.name)
    }
}

impl std::fmt::Display for PackageRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.release {
            Some(release) => write!(f, "{}/{}@{release}", self.org, self.name),
            None => write!(f, "{}/{}", self.org, self.name),
        }
    }
}

/// The package local code `text` names here (`run::local`), which goes by content.
pub(crate) fn local(ctx: &Context, text: &str) -> Result<Option<PathBuf>, Error> {
    let cwd = std::env::current_dir().map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
    match crate::run::local(ctx, text, &cwd)? {
        Some((package, None)) => Ok(Some(package)),
        Some((_, Some(function))) => Err(Error::new(Kind::Usage, "package_ref_invalid", format!("{text} selects function {function}; use the package directory or `.wasm` module"))
            .next("cozy package --help")),
        None => Ok(None),
    }
}

/// Names to uninstall: `[org/]name` (or `local/name`), with no release.
fn names(texts: &[String]) -> Result<Vec<String>, Error> {
    texts
        .iter()
        .map(|text| match PackageRef::parse(text)? {
            parsed => {
                if parsed.release.is_some() {
                    output::warn(&format!("{text}: a machine holds one release of a package: uninstalling {}", parsed.package()));
                }
                Ok(parsed.package())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    #[derive(Debug, Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    #[test]
    fn uninstall_is_the_only_public_spelling() {
        let parsed = Cli::try_parse_from(["package", "uninstall", "local/example", "--on", "local"]).unwrap();
        let Command::Uninstall { packages, .. } = parsed.args.command else { panic!("expected uninstall") };
        assert_eq!(packages, ["local/example"]);
        let command = Cli::command();
        assert!(command.get_subcommands().any(|command| command.get_name() == "uninstall"));
        assert!(!command.get_subcommands().any(|command| command.get_name() == "remove"));
        assert_eq!(Cli::try_parse_from(["package", "remove", "local/example"]).unwrap_err().kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert!(Cli::try_parse_from(["package", "delete", "example"]).is_ok());
        assert!(Cli::try_parse_from(["package", "lock", "--help"]).is_err());
        assert!(Cli::try_parse_from(["package", "info", "example"]).is_err());
    }

    #[test]
    fn package_show_parses_package_and_optional_release() {
        let parsed = Cli::try_parse_from(["package", "show", "sdxl"]).unwrap();
        assert!(matches!(parsed.args.command, Command::Show { ref package } if package == "sdxl"));
        let parsed = Cli::try_parse_from(["package", "show", "acme/tool@1.2.3"]).unwrap();
        assert!(matches!(parsed.args.command, Command::Show { ref package } if package == "acme/tool@1.2.3"));
    }
}
