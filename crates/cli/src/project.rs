//! Current-directory project lookup and explicit project creation.
use std::{io::{ErrorKind, IsTerminal as _}, path::PathBuf, process::ExitCode};

use api::{
    calcifer::project::{Open, Opened, State},
    error::{Error, Kind},
};

use crate::{Context, output, run::mint_key};

pub(crate) mod vault;

pub(crate) fn directory() -> Result<String, Error> {
    let directory = std::env::current_dir()
        .map_err(|error| Error::new(Kind::Unavailable, "cwd", format!("the current directory: {error}")))?;
    directory.into_os_string().into_string()
        .map_err(|_| Error::new(Kind::Usage, "project_path", "the current directory is not a UTF-8 path"))
}

/// Identify the current project without evaluating its canvas or checking its files, unlocking it first at a terminal when it is locked.
pub(crate) async fn identity(ctx: &Context) -> Result<api::calcifer::project::Address, Error> {
    unlocking(ctx, None, || address(ctx)).await
}

/// Identify the project at `dir`, unlocking it first at a terminal when it is locked.
pub(crate) async fn identity_at(ctx: &Context, dir: &std::path::Path) -> Result<api::calcifer::project::Address, Error> {
    let resolved = std::path::absolute(dir)
        .map_err(|error| Error::new(Kind::Usage, "project_path", error.to_string()))?;
    let utf8 = resolved
        .clone()
        .into_os_string()
        .into_string()
        .map_err(|_| Error::new(Kind::Usage, "project_path", "the project directory is not a UTF-8 path"))?;
    unlocking(ctx, Some(resolved), || async {
        let path = crate::calcifer_client::path(&["v1", "projects", &utf8, "address"]);
        ctx.calcifer().await?.get(&path).await.map_err(|error: Error| match error.code.as_str() {
            "project_not_found" => not_in_a_project(&utf8),
            _ => error,
        })
    })
    .await
}

/// The project `named` by its id, its name or its folder, unlocking a folder first at a terminal when it is locked.
pub(crate) async fn identity_of(ctx: &Context, named: &str) -> Result<api::calcifer::project::Address, Error> {
    let reference = vault::resolve_project_target(None, Some(named.to_owned()))?;
    let folder = api::target::written_as_path(&reference).then(|| PathBuf::from(&reference));
    let path = crate::calcifer_client::path(&["v1", "projects", &reference, "address"]);
    unlocking(ctx, folder, || async { ctx.calcifer().await?.get(&path).await }).await
}

/// The current project's address as it stands, asking nothing: for what reads a project only when one is open.
pub(crate) async fn address(ctx: &Context) -> Result<api::calcifer::project::Address, Error> {
    let directory = directory()?;
    let path = crate::calcifer_client::path(&["v1", "projects", &directory, "address"]);
    ctx.calcifer().await?.get(&path).await.map_err(|error: Error| match error.code.as_str() {
        "project_not_found" => not_in_a_project(&directory),
        _ => error,
    })
}

/// `read`, with a locked or pending-lock project unlocked first at a terminal, as `cozy open` does (cl-1002): every verb goes on.
/// `--json` and pipes never ask for a credential: they get `project_locked`, which names `cozy vault unlock`. A project busy
/// converting (`storage_update_required`) is not unlocked here: its refusal stands, and nothing is asked.
async fn unlocking<T, F, Fut>(ctx: &Context, directory: Option<PathBuf>, read: F) -> Result<T, Error>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T, Error>>,
{
    match read().await {
        Err(error) if error.code == "project_locked" && !ctx.json && std::io::stdin().is_terminal() && ctx.term.stderr => {
            if !vault::locked_at(ctx, directory.clone()).await {
                return Err(error);
            }
            vault::unlock_for_open_at(ctx, directory).await?;
            read().await
        }
        answer => answer,
    }
}

/// The current project's id, for a run: outside any project, refused as a run is (cl-1028: every run is kept in its project).
pub(crate) async fn for_run(ctx: &Context) -> Result<String, Error> {
    match identity(ctx).await {
        Ok(project) => Ok(project.id),
        Err(error) if error.code == "not_in_a_project" => Err(api::calcifer::project::unnamed()),
        Err(error) => Err(error),
    }
}

/// The current project's id; None outside any project.
pub(crate) async fn here(ctx: &Context) -> Result<Option<String>, Error> {
    match identity(ctx).await {
        Ok(project) => Ok(Some(project.id)),
        Err(error) if error.code == "not_in_a_project" => Ok(None),
        Err(error) => Err(error),
    }
}

/// The existing project containing the current directory.
pub(crate) async fn current(ctx: &Context) -> Result<State, Error> {
    let project = directory()?;
    let path = format!("{}?assets={}", crate::calcifer_client::path(&["v1", "projects", &project]), ctx.full);
    unlocking(ctx, None, || async { ctx.calcifer().await?.get::<State>(&path).await }).await.map_err(|error| match error.code.as_str() {
        "project_not_found" => not_in_a_project(&project),
        _ => error,
    })
}

fn not_in_a_project(directory: &str) -> Error {
    let name = std::path::Path::new(directory).file_name().and_then(|name| name.to_str()).unwrap_or(directory);
    Error::new(Kind::Usage, "not_in_a_project", format!("{name:?} is not a Cozy project."))
        .remedy("Navigate to a project directory, or create one with cozy new <directory>.")
        .next("cozy new <directory>")
}

/// Show or change the current project's key (cl-987): its runs are `KEY-N`, `SE-5`, named so from any folder.
#[derive(clap::Args, Debug)]
pub(crate) struct KeyArgs {
    /// Its new key: 2 to 10 letters and digits, a letter first. The key it had still names its runs.
    key: Option<String>,
}

pub(crate) async fn key(ctx: &Context, args: KeyArgs) -> Result<ExitCode, Error> {
    let project = identity(ctx).await?.id;
    let path = crate::calcifer_client::path(&["v1", "projects", &project, "key"]);
    let client = ctx.calcifer().await?;
    let answer: api::calcifer::project::Key = match args.key {
        None => client.get(&path).await?,
        Some(key) => client.put(&path, &api::calcifer::project::Key { key, former: vec![] }).await?,
    };
    if ctx.json {
        output::json(&answer);
        return Ok(ExitCode::SUCCESS);
    }
    println!("{}: its runs are {}-1, {}-2, …", answer.key, answer.key, answer.key);
    if !answer.former.is_empty() {
        println!("formerly {}, which name them still", answer.former.join(", "));
    }
    Ok(ExitCode::SUCCESS)
}

/// Create a project at the given path.
#[derive(clap::Args, Debug)]
pub(crate) struct New {
    /// Project directory, relative to the current directory or absolute. Use . for the current directory.
    #[arg(value_hint = clap::ValueHint::DirPath)]
    directory: PathBuf,
    /// Create without encryption, allowing an existing directory with files.
    #[arg(long, conflicts_with_all = ["passphrase_file", "recovery_out"])]
    unencrypted: bool,
    /// Read the new passphrase from a file or - for stdin instead of a local terminal prompt.
    #[arg(long, value_name = "FILE")]
    passphrase_file: Option<PathBuf>,
    /// Save the recovery secret to a new private file outside the project. Otherwise it is shown once.
    #[arg(long, value_name = "FILE")]
    recovery_out: Option<PathBuf>,
    /// Do not open the project in a browser after creating it.
    #[arg(long)]
    no_open: bool,
}

pub(crate) async fn create(ctx: &Context, args: New) -> Result<ExitCode, Error> {
    let directory = std::path::absolute(&args.directory)
        .map_err(|error| Error::new(Kind::Usage, "project_path", error.to_string()))?;
    // Repeating New on an existing project reads its identity; it never asks for a new credential or changes storage.
    let existing = if ["project.db", "project.vault.keys.json"].iter().any(|file| directory.join(file).exists()) {
        let client = ctx.calcifer().await?;
        let path = crate::calcifer_client::path(&["v1", "projects", &directory.to_string_lossy(), "address"]);
        Some(client.get::<api::calcifer::project::Address>(&path).await?)
    } else { None };
    let passphrase = if args.unencrypted || existing.is_some() { None } else {
        match std::fs::read_dir(&directory) {
            Ok(mut entries) => {
                if entries.next().is_some() {
                    return Err(api::calcifer::project::folder_not_empty(&directory));
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(Error::new(Kind::Unavailable, "project_io", format!("Could not read {}: {error}", directory.display()))),
        }
        if args.passphrase_file.is_none() && !std::io::stdin().is_terminal() {
            return Err(Error::new(Kind::Usage, "vault_credential", "new projects are encrypted; a noninteractive caller must supply a passphrase file or explicitly choose unencrypted storage")
                .next("cozy new <directory> --passphrase-file <file>").next("cozy new --unencrypted <directory>"));
        }
        if let Some(output) = &args.recovery_out {
            if output.exists() { return Err(Error::new(Kind::Conflict, "vault_recovery_exists", "the recovery output file already exists; choose a new path")); }
            let status = api::calcifer::project::VaultStatus { encrypted: true, state: "new".into(), path: directory.clone(), view: None,
                expires_at_ms: None, idle_timeout_s: api::calcifer::project::DEFAULT_VAULT_IDLE_SECONDS, next: vec![], holding: String::new() };
            vault::recovery_location(output, &status)?;
        }
        Some(vault::credential(args.passphrase_file.as_ref(), "New project passphrase: ", true)?)
    };
    let client = ctx.calcifer().await?;
    let creating = (!args.unencrypted && existing.is_none()).then(|| {
        let meter = crate::progress::Transfer::stderr(ctx.term.stderr, "Creating encrypted project");
        meter.finalizing("Preparing encrypted storage");
        meter
    });
    let request = Open { path: directory.clone(), unencrypted: args.unencrypted, passphrase, ..Open::default() };
    let key = args.unencrypted.then(mint_key);
    if existing.is_none() && request.passphrase.is_some() { client.own_account().await?; }
    let (id, code, key, path, created, mut recovery_secret) = if let Some(address) = existing {
        (address.id, address.code, address.key, directory.clone(), false, None)
    } else { match if args.unencrypted {
        client.post::<_, Opened>("/v1/projects", &request, key.as_deref()).await
    } else {
        client.private_post::<_, Opened>("/v1/projects", &request).await
    } {
        Ok(opened) => (opened.id, opened.code, opened.key, opened.path, true, opened.recovery_secret),
        Err(error) if error.code == "project_exists" => {
            let path = crate::calcifer_client::path(&["v1", "projects", &directory.to_string_lossy()]);
            let state: State = client.get(&format!("{path}?assets=false")).await?;
            (state.id, state.code, state.key, state.path, false, None)
        }
        Err(error) => return Err(error),
    } };
    // Its readable view, when it has one now; the recovery secret it was made with is kept whatever the project's state.
    let view = match created && !args.unencrypted {
        true => {
            let status_path = crate::calcifer_client::path(&["v1", "projects", &directory.to_string_lossy(), "vault"]);
            client.get::<api::calcifer::project::VaultStatus>(&status_path).await.ok().and_then(|status| status.view)
        }
        false => None,
    };
    if let Some(meter) = &creating { meter.finish_and_clear(); }
    let message = if created {
        format!("Created project {code} at {}. Its runs are {key}-1, {key}-2, ….", path.display())
    } else {
        format!("Project not created. {} already contains project {code}, whose runs are {key}-N.", path.display())
    };
    if let (Some(output), Some(secret)) = (&args.recovery_out, &recovery_secret) {
        vault::save_recovery(output, secret)?;
        recovery_secret = None;
        output::say(ctx, &format!("recovery secret saved to {}; keep a copy off this computer", output.display()));
    }
    let url = crate::open::project_url(&client, &code).ok();
    let mut document = serde_json::json!({ "id": id, "code": code, "key": key, "path": path, "created": created, "message": message });
    if let Some(url) = &url { document["url"] = serde_json::json!(url); }
    if let Some(view) = view { document["view"] = serde_json::json!(view); }
    if ctx.json {
        if let Some(secret) = recovery_secret { document["recovery_secret"] = secret.into(); }
        output::document(ctx, &document)?;
    } else {
        let mut browser = None;
        if should_auto_open(ctx, args.no_open)
            && let Some(url) = &url
        {
            match crate::open::open_browser(url).await {
                Ok(launched) => browser = Some(launched),
                Err(why) => output::warn(&format!("could not open browser ({why}); open {url} directly")),
            }
        }
        anstream::println!("{message}");
        let record = new_record(ctx, url.as_deref(), browser.as_deref(), document["view"].as_str());
        record.print(ctx);
        if let Some(secret) = recovery_secret { vault::show_recovery(ctx, &secret); }
        output::next(ctx, &[&next_open_hint(&args.directory)]);
    }
    Ok(ExitCode::SUCCESS)
}

fn should_auto_open(ctx: &Context, no_open: bool) -> bool {
    !no_open && !ctx.json && ctx.term.stdout
}

fn new_record(ctx: &Context, url: Option<&str>, browser: Option<&str>, view: Option<&str>) -> output::Record {
    let mut record = output::Record::new();
    if let Some(url) = url {
        record = record.field("url", url);
    }
    if let Some(browser) = browser {
        record = record.field("browser", browser);
    }
    if let Some(view) = view {
        record = record.field("view", output::link(ctx, std::path::Path::new(view)));
    }
    record
}

fn next_open_hint(directory: &std::path::Path) -> String {
    let display = directory.display().to_string();
    if display.is_empty() || display == "." {
        return "cozy open".into();
    }
    if display.chars().any(char::is_whitespace) {
        format!("cozy open {display:?}")
    } else {
        format!("cozy open {display}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct NewCli {
        #[command(flatten)]
        args: New,
    }

    fn test_ctx(json: bool, stdout_tty: bool) -> Context {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.keep();
        let mut term = output::Term::detect();
        term.stdout = stdout_tty;
        Context::new(
            json,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(&path),
                user_home: path,
                warnings: vec![],
            },
            term,
        )
    }

    #[test]
    fn new_cli_parses_no_open_flag() {
        let default_args = NewCli::try_parse_from(["new", "first"]).unwrap().args;
        assert_eq!(default_args.directory, PathBuf::from("first"));
        assert!(!default_args.no_open);

        let opted_out = NewCli::try_parse_from(["new", "first", "--no-open"]).unwrap().args;
        assert!(opted_out.no_open);
    }

    #[test]
    fn auto_open_respects_no_open_json_and_tty() {
        assert!(should_auto_open(&test_ctx(false, true), false));
        assert!(!should_auto_open(&test_ctx(false, true), true));
        assert!(!should_auto_open(&test_ctx(true, true), false));
        assert!(!should_auto_open(&test_ctx(false, false), false));
    }

    #[test]
    fn new_record_prints_bare_unquoted_clickable_url() {
        let ctx = test_ctx(false, false);
        let url = "http://127.0.0.1:8818/p/abc123";
        let lines = new_record(&ctx, Some(url), Some("chrome"), None).lines();
        assert!(lines.iter().any(|line| line.contains(url) && !line.contains(&format!("\"{url}\""))));
    }

    #[test]
    fn next_open_hint_formats_directory_cleanly() {
        assert_eq!(next_open_hint(std::path::Path::new("first")), "cozy open first");
        assert_eq!(next_open_hint(std::path::Path::new(".")), "cozy open");
        assert_eq!(next_open_hint(std::path::Path::new("my project")), "cozy open \"my project\"");
    }
}
