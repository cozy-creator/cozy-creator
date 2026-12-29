//! Local encryption credentials are read from a terminal or an explicit file/stdin, never argv or environment variables.
use std::{io::{IsTerminal as _, Read as _, Write as _}, path::{Path, PathBuf}, process::ExitCode};
use api::{
    calcifer::project::{
        VaultAsk, VaultCloneRequest, VaultCloneResult, VaultCopyKey, VaultCopyKeys, VaultStatus,
        VaultSyncRequest, VaultSyncResult, VaultSyncStatus,
    },
    error::{Error, Kind},
};
use serde::Serialize;
use crate::{Context, calcifer_client::VaultAnswer, output};

#[derive(clap::Args, Debug)]
struct Encrypt {
    /// Read the new passphrase from this file instead of prompting. Use - for stdin.
    #[arg(long, value_name = "FILE")]
    passphrase_file: Option<PathBuf>,
    /// Save the new recovery secret to a new, owner-only file. Otherwise it is shown once.
    #[arg(long, value_name = "FILE")]
    recovery_out: Option<PathBuf>,
    /// Lock after this many seconds without activity; the project's runs and renders are activity. 0 disables idle expiry.
    #[arg(long, default_value_t = api::calcifer::project::DEFAULT_VAULT_IDLE_SECONDS)]
    idle: u64,
    /// Maximum unlock duration in seconds, even while active; reached while the project's runs or renders go on, it locks when they end. 0 disables the maximum.
    #[arg(long, default_value_t = 0)]
    max_duration: u64,
}

#[derive(clap::Args, Debug)]
struct Unlock {
    /// Read the passphrase from this file instead of prompting. Use - for stdin.
    #[arg(long, value_name = "FILE", conflicts_with = "recovery_file")]
    passphrase_file: Option<PathBuf>,
    /// Use a saved recovery secret from this file. Use - for stdin.
    #[arg(long, value_name = "FILE")]
    recovery_file: Option<PathBuf>,
    /// Lock after this many seconds without activity. 0 disables idle expiry.
    #[arg(long, default_value_t = api::calcifer::project::DEFAULT_VAULT_IDLE_SECONDS)]
    idle: u64,
    /// Maximum unlock duration in seconds, even while active. 0 disables the maximum.
    #[arg(long, default_value_t = 0)]
    max_duration: u64,
}

#[derive(clap::Args, Debug)]
pub(crate) struct UnlockArgs {
    /// Project directory to unlock. Defaults to the current directory.
    #[arg(value_hint = clap::ValueHint::DirPath)]
    directory: Option<PathBuf>,
    #[command(flatten)]
    unlock: Unlock,
}

#[derive(clap::Args, Debug)]
pub(crate) struct LockArgs {
    /// Project directory to lock. Defaults to the current directory.
    #[arg(value_hint = clap::ValueHint::DirPath)]
    directory: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
struct SyncArgs {
    /// Paired VaultPeer machine name to sync with.
    machine: String,
    /// Project directory or project ID when working from elsewhere.
    #[arg(long, value_name = "PATH_OR_ID")]
    project: Option<String>,
}

#[derive(clap::Args, Debug)]
struct StatusArgs {
    /// Project directory or project ID when working from elsewhere.
    #[arg(long, value_name = "PATH_OR_ID")]
    project: Option<String>,
    /// Also query a specific paired VaultPeer machine for live remote vault usage.
    #[arg(long, value_name = "MACHINE")]
    machine: Option<String>,
}

#[derive(clap::Args, Debug)]
struct CloneArgs {
    /// Paired VaultPeer machine holding the encrypted vault.
    machine: String,
    /// Opaque 64-character hex vault identifier on the peer machine.
    vault_id: String,
    /// Destination directory for the cloned local Cozy project.
    #[arg(value_hint = clap::ValueHint::DirPath)]
    dest_dir: PathBuf,
    /// Read the project passphrase from this file instead of prompting. Use - for stdin.
    #[arg(long, value_name = "FILE", conflicts_with = "recovery_file")]
    passphrase_file: Option<PathBuf>,
    /// Read the saved recovery secret from this file instead of prompting. Use - for stdin.
    #[arg(long, value_name = "FILE")]
    recovery_file: Option<PathBuf>,
    /// Materialize the cloned project without local encrypted mount storage.
    #[arg(long)]
    unencrypted: bool,
}

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// A project directory when working from elsewhere. On Windows, leave the project directory before encrypting, decrypting or rotating.
    #[arg(long, value_name = "DIRECTORY", value_hint = clap::ValueHint::DirPath)]
    directory: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Encrypt the current project and open its readable view.
    Encrypt(Encrypt),
    /// Unlock with a passphrase or saved recovery secret.
    Unlock(Unlock),
    /// Lock the current project and unmount its readable view, ending its runs and renders first.
    Lock,
    /// Decrypt the unlocked project in place, returning it to ordinary local storage.
    Decrypt,
    /// Encryption and zero-knowledge peer sync status, plus the readable mount path if unlocked.
    Status(StatusArgs),
    /// Sync encrypted CRDT deltas and media blobs with a paired VaultPeer machine.
    Sync(SyncArgs),
    /// Clone an encrypted project from a paired VaultPeer machine into a local directory.
    Clone(CloneArgs),
    /// Change the passphrase of an unlocked project without rewriting its files.
    Passphrase {
        #[arg(long, value_name = "FILE")]
        passphrase_file: Option<PathBuf>,
    },
    /// Replace a lost recovery secret on an unlocked project. Existing copied old keybags remain outside this change.
    Recovery {
        #[arg(long, value_name = "FILE")]
        recovery_out: Option<PathBuf>,
    },
    /// Re-encrypt all retained local content using a fresh key. Requires the project to be unlocked.
    Rotate {
        #[arg(long, value_name = "FILE")]
        passphrase_file: Option<PathBuf>,
        #[arg(long, value_name = "FILE")]
        recovery_out: Option<PathBuf>,
    },
}

fn ask(action: &str) -> VaultAsk {
    VaultAsk { action: action.into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None }
}

pub(crate) fn credential(path: Option<&PathBuf>, prompt: &str, confirm: bool) -> Result<String, Error> {
    let io = |e: std::io::Error| Error::new(Kind::Usage, "vault_credential", format!("cannot read the credential: {e}"));
    let value = if let Some(path) = path {
        let mut bytes = Vec::new();
        if path.as_os_str() == "-" {
            std::io::stdin().take(4097).read_to_end(&mut bytes).map_err(io)?;
        } else {
            std::fs::File::open(path).map_err(io)?.take(4097).read_to_end(&mut bytes).map_err(io)?;
        }
        if bytes.len() > 4096 { return Err(Error::new(Kind::Usage, "vault_credential", "credential exceeds 4096 bytes")); }
        String::from_utf8(bytes).map_err(|_| Error::new(Kind::Usage, "vault_credential", "credential must be UTF-8"))?.trim_end_matches(['\r', '\n']).to_owned()
    } else {
        let value = prompt_password(prompt).map_err(io)?;
        if confirm && value != prompt_password("Again: ").map_err(io)? {
            return Err(Error::new(Kind::Usage, "vault_passphrase_mismatch", "the passphrases do not match"));
        }
        value
    };
    if value.is_empty() { return Err(Error::new(Kind::Usage, "vault_credential", "an empty credential is not accepted")); }
    Ok(value)
}

/// Prompts on the controlling terminal and reads one line without echoing typed characters.
#[cfg(unix)]
fn prompt_password(prompt: &str) -> std::io::Result<String> {
    use rustix::termios::{LocalModes, OptionalActions, SpecialCodeIndex, Termios, tcgetattr, tcsetattr};

    struct Restore<'a> {
        tty: &'a std::fs::File,
        saved: Termios,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            let _ = tcsetattr(self.tty, OptionalActions::Now, &self.saved);
        }
    }

    let tty = std::fs::OpenOptions::new().read(true).write(true).open("/dev/tty")?;
    let saved = tcgetattr(&tty).map_err(std::io::Error::from)?;
    let mut hidden = saved.clone();
    // Clear ISIG alongside ECHO/ICANON so Ctrl-C arrives as 0x03 and restores the terminal cleanly.
    hidden.local_modes.remove(LocalModes::ECHO | LocalModes::ICANON | LocalModes::ISIG | LocalModes::ECHONL);
    hidden.special_codes[SpecialCodeIndex::VMIN] = 1;
    hidden.special_codes[SpecialCodeIndex::VTIME] = 0;
    tcsetattr(&tty, OptionalActions::Now, &hidden).map_err(std::io::Error::from)?;
    let restore = Restore { tty: &tty, saved };

    (&tty).write_all(prompt.as_bytes())?;
    (&tty).flush()?;

    let result = read_hidden_line(&mut &tty);
    drop(restore);
    let _ = (&tty).write_all(b"\n");
    let _ = (&tty).flush();
    result
}

/// Byte-editing reader for a raw, non-echoing terminal: handles Enter, Backspace/DEL on UTF-8,
/// Ctrl-U, Ctrl-C (`Interrupted`), Ctrl-D, and skips stray control bytes / ANSI escape sequences.
#[cfg(any(unix, test))]
fn read_hidden_line(reader: &mut impl std::io::Read) -> std::io::Result<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Esc { None, Start, Csi, Ss3 }

    let mut out = String::new();
    let mut utf8 = [0u8; 4];
    let mut utf8_len = 0usize;
    let mut esc = Esc::None;
    let mut byte = [0u8; 1];

    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Ok(out),
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
        let b = byte[0];
        if b == 0x03 {
            return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "interrupted"));
        }
        if matches!(b, b'\r' | b'\n') {
            return Ok(out);
        }
        match esc {
            Esc::Start => {
                esc = match b {
                    b'[' => Esc::Csi,
                    b'O' => Esc::Ss3,
                    _ => Esc::None,
                };
                continue;
            }
            Esc::Ss3 => {
                esc = Esc::None;
                continue;
            }
            Esc::Csi => {
                if b == 0x1b {
                    esc = Esc::Start;
                } else if (0x40..=0x7e).contains(&b) || !(0x20..=0x3f).contains(&b) {
                    esc = Esc::None;
                }
                continue;
            }
            Esc::None => {}
        }

        if utf8_len > 0 && (b & 0xc0) != 0x80 {
            utf8_len = 0;
        }
        match b {
            0x04 => return Ok(out),
            0x7f | 0x08 => {
                utf8_len = 0;
                out.pop();
            }
            0x15 => {
                utf8_len = 0;
                out.clear();
            }
            0x1b => {
                utf8_len = 0;
                esc = Esc::Start;
            }
            0x00..=0x1f => {}
            0x20..=0x7e => out.push(b as char),
            0x80..=0xff => {
                if (b & 0xc0) != 0x80 {
                    utf8[0] = b;
                    utf8_len = 1;
                } else if utf8_len > 0 && utf8_len < utf8.len() {
                    utf8[utf8_len] = b;
                    utf8_len += 1;
                } else {
                    utf8_len = 0;
                    continue;
                }
                match std::str::from_utf8(&utf8[..utf8_len]) {
                    Ok(text) => {
                        out.push_str(text);
                        utf8_len = 0;
                    }
                    Err(error) if error.error_len().is_some() => utf8_len = 0,
                    Err(_) => {}
                }
            }
        }
    }
}

#[cfg(windows)]
fn prompt_password(prompt: &str) -> std::io::Result<String> {
    rpassword::prompt_password(prompt)
}

pub(super) fn recovery_location(output: &Path, status: &VaultStatus) -> Result<(), Error> {
    let refuse = |why: &str| Error::new(Kind::Usage, "vault_recovery_location", why)
        .remedy("Save the recovery secret outside the project, with a copy on another device");
    let name = output.file_name().ok_or_else(|| refuse("recovery output must name a new file"))?;
    let parent = output.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent = platform::durable::canonical(parent).map_err(|_| refuse("the recovery output parent must already exist locally"))?;
    if !parent.is_dir() { return Err(refuse("the recovery output parent must be a local directory")); }
    let destination = parent.join(name);
    // Recovery output belongs to the client; a remote Calcifer's paths may not exist here.
    for root in std::iter::once(&status.path).chain(status.view.iter()) {
        if let Ok(root) = platform::durable::canonical(root)
            && destination.starts_with(root)
        {
            return Err(refuse("The recovery secret cannot be saved inside the project or its unlocked view"));
        }
    }
    Ok(())
}

pub(super) fn save_recovery(path: &Path, secret: &str) -> Result<(), Error> {
    let failed = |e: String| Error::new(Kind::Unavailable, "vault_recovery_save", format!("Cannot save the recovery secret to {}: {e}", path.display()))
        .remedy("Keep the project unlocked and replace its recovery secret")
        .next("cozy vault recovery --recovery-out <file>");
    let mut file = platform::durable::create_private_new(path).map_err(|e| failed(e.to_string()))?;
    writeln!(file, "{secret}").and_then(|()| file.sync_all()).map_err(|e| failed(e.to_string()))
}

/// A new recovery secret no one could read, as the command's output was closed.
pub(super) fn recovery_unshown() -> Error {
    Error::new(Kind::Unavailable, "vault_recovery_unshown", "The new recovery secret couldn't be shown: the command's output was closed")
        .remedy("Replace it with another one").next("cozy vault recovery")
}

/// Prints `document`. If it `has_recovery`, a closed output is an error.
pub(super) fn print_json<T: serde::Serialize>(document: &T, has_recovery: bool) -> Result<(), Error> {
    let shown = output::try_json(document);
    if has_recovery && !matches!(shown, Ok(output::StdoutState::Open)) { return Err(recovery_unshown()); }
    shown.map(drop)
}

/// Whether it was shown.
pub(super) fn show_recovery(ctx: &Context, secret: &str) -> bool {
    output::say(ctx, "Save this recovery secret on another device or in your password manager. TensorHub does not receive it:");
    output::try_say(ctx, secret)
}

/// Whether the current folder's project is an encrypted one that is locked or pending lock: what a verb unlocks at a terminal before it goes on.
/// A storage conversion (`storage_update_required`) is not treated as unlockable here.
pub(crate) async fn locked_at(ctx: &Context, directory: Option<PathBuf>) -> bool {
    let (Ok(path), Ok(client)) = (vault_path(directory), ctx.calcifer().await) else { return false };
    client.get::<VaultStatus>(&path).await.is_ok_and(|status| is_unlockable(&status))
}

fn is_unlockable(status: &VaultStatus) -> bool {
    status.encrypted && matches!(status.state.as_str(), "locked" | "locking")
}

fn vault_path(directory: Option<PathBuf>) -> Result<String, Error> {
    // A locked project has no readable state yet. Address the vault by directory.
    let directory = match directory {
        Some(directory) => std::path::absolute(directory)
            .map_err(|e| Error::new(Kind::Usage, "project_path", e.to_string()))?
            .into_os_string().into_string()
            .map_err(|_| Error::new(Kind::Usage, "project_path", "the directory is not a UTF-8 path"))?,
        None => super::directory()?,
    };
    Ok(crate::calcifer_client::path(&["v1", "projects", &directory, "vault"]))
}

async fn change(ctx: &Context, path: &str, request: VaultAsk, recovery_out: Option<PathBuf>) -> Result<ExitCode, Error> {
    if recovery_out.as_ref().is_some_and(|path| path.exists()) {
        return Err(Error::new(Kind::Conflict, "vault_recovery_exists", "the recovery output file already exists; choose a new path"));
    }
    let client = ctx.calcifer().await?;
    if let Some(output) = &recovery_out {
        let status: VaultStatus = client.get(path).await?;
        recovery_location(output, &status)?;
    }
    let VaultAnswer { mut changed, operation } = request_vault(ctx, &client, path, &request).await?;
    if let (Some(path), Some(secret)) = (&recovery_out, &changed.recovery_secret) {
        save_recovery(path, secret)?;
        changed.recovery_secret = None;
        output::say(ctx, &format!("recovery secret saved to {}; keep a copy off this computer", path.display()));
    }
    for skipped in &changed.skipped_files {
        output::warn(&format!("retained-media link skipped: {}; its project reference was preserved", skipped.display()));
    }
    for run in &changed.unsaved {
        output::warn(&format!("{run}'s outputs weren't saved: their save had stopped moving when the project locked"));
    }
    for run in &changed.deferred {
        output::warn(&format!("{run}'s outputs will be saved when its machine answers"));
    }
    if let Some(owed) = &changed.owed {
        output::warn(owed);
    }
    if let Some(unfinished) = &changed.unfinished {
        output::warn(unfinished);
    }
    // Calcifer keeps a new recovery secret until it was shown here, or saved.
    if ctx.json {
        print_json(&changed, changed.recovery_secret.is_some())?;
        client.vault_read(&operation).await;
        return Ok(ExitCode::SUCCESS);
    }
    if !changed.ended.is_empty() {
        let runs: Vec<String> = changed.ended.iter().map(u64::to_string).collect();
        output::say(ctx, &format!("ended the project's runs {} before locking", runs.join(", ")));
    }
    show(ctx, &changed.vault);
    if request.action == "encrypt" && changed.unfinished.is_none() {
        output::say(ctx, "The unencrypted project was removed. Special tools can still read it until the disk reuses its space.");
        output::say(ctx, "If it was open in a normal browser window, clear that browser's cache and its data for Cozy too.");
    }
    for line in keys_changed(&request.action, &changed.stale_copies) { output::say(ctx, &line); }
    if changed.recovery_secret.is_some_and(|secret| !show_recovery(ctx, &secret)) { return Err(recovery_unshown()); }
    client.vault_read(&operation).await;
    Ok(ExitCode::SUCCESS)
}

/// What a changed passphrase, recovery secret or key leaves to do: the synced copies the old one still opens, and what a leak calls for.
fn keys_changed(action: &str, stale_copies: &[String]) -> Vec<String> {
    let old = match action {
        "passphrase" | "rotate" | "encrypt" => "passphrase",
        "recovery" => "recovery secret",
        _ => return vec![],
    };
    let mut lines: Vec<String> = stale_copies.iter()
        .map(|machine| format!("The old {old} still opens the copy on {machine} until you sync it: cozy vault sync {machine}"))
        .collect();
    if !matches!(action, "rotate" | "encrypt") {
        lines.push(format!("If the old {old} leaked, also run cozy vault rotate. Someone may already have used it to get the project's key, which this change keeps."));
    }
    lines
}

/// What a synced copy that doesn't open with this project's passphrase or recovery secret calls for.
fn copy_differs(machine: &str, keys: Option<VaultCopyKeys>) -> Vec<String> {
    let Some(keys) = keys else { return vec![] };
    [(keys.passphrase, "passphrase", "passphrase"), (keys.recovery, "recovery secret", "recovery")].into_iter()
        .filter_map(|(key, name, command)| match key {
            VaultCopyKey::Current => None,
            VaultCopyKey::Outdated => Some(format!("The copy on {machine} still opens with the old {name} until you sync it: cozy vault sync {machine}")),
            VaultCopyKey::Different => Some(format!("The copy on {machine} has a different {name}, and Cozy can't tell whether it's newer, so syncing leaves it. To replace it, set a new one here (cozy vault {command}), then sync.")),
        })
        .collect()
}

/// Prompted unlocks allow three credential attempts; explicit files/stdin and other errors never repeat.
async fn request_vault(ctx: &Context, client: &crate::calcifer_client::Client, path: &str, request: &VaultAsk) -> Result<VaultAnswer, Error> {
    if request.action != "unlock" || request.passphrase.is_some() || request.recovery_secret.is_some() {
        return request_once(ctx, client, path, request).await;
    }
    if ctx.json || !std::io::stdin().is_terminal() || !ctx.term.stderr {
        return Err(Error::new(Kind::Usage, "vault_credential", "unlocking with --json or without an interactive terminal requires a credential file")
            .next("cozy vault unlock --passphrase-file <file>")
            .next("cozy vault unlock --recovery-file <file>"));
    }
    let mut prompted = request.clone();
    for attempt in 1..=3 {
        let typed = credential(None, "Project passphrase or recovery secret: ", false)?;
        if recovery_shaped(&typed) { prompted.recovery_secret = Some(typed); } else { prompted.passphrase = Some(typed); }
        let result = request_once(ctx, client, path, &prompted).await;
        (prompted.passphrase, prompted.recovery_secret) = (None, None);
        match result {
            Err(error) if error.kind == Kind::Credential && error.code == "vault_unlock_failed" && attempt < 3 => {
                let remaining = 3 - attempt;
                let noun = if remaining == 1 { "attempt" } else { "attempts" };
                output::warn(&format!("That did not unlock this project. Try again ({remaining} {noun} remaining)."));
            }
            result => return result,
        }
    }
    unreachable!("the final credential attempt returns its result")
}

/// What is typed at the prompt is a recovery secret when it has one's shape (`cozy1`, then 72 hex digits; any case, dashes
/// and spaces as shown); anything else is the passphrase.
fn recovery_shaped(typed: &str) -> bool {
    let compact: String = typed.chars().filter(|c| !c.is_ascii_whitespace() && *c != '-').collect();
    compact.get(..5).is_some_and(|prefix| prefix.eq_ignore_ascii_case("cozy1"))
        && compact.len() == 77
        && compact[5..].bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The private stream and progress renderer are shared without command result/status output.
async fn request_once(ctx: &Context, client: &crate::calcifer_client::Client, path: &str, request: &VaultAsk) -> Result<VaultAnswer, Error> {
    // No client idempotency cache for responses containing a recovery secret.
    let meter = crate::progress::Transfer::stderr(ctx.term.stderr, format!("vault {}", request.action));
    let result = client.vault(path, request, |progress| {
        use crate::calcifer_client::VaultProgress;
        match progress {
            VaultProgress::Accepted { .. } => meter.finalizing("accepted"),
            VaultProgress::Notice { message } => meter.println(message),
            VaultProgress::Progress { phase, files_done, bytes_done, files_total, bytes_total } => {
                meter.update(crate::progress::TransferCounts {
                    files_done, files_total: (files_total > 0).then_some(files_total),
                    bytes_done, bytes_total: (bytes_total > 0).then_some(bytes_total), bytes_moved: bytes_done,
                });
                match phase {
                    "copying" | "verifying" => meter.phase(phase),
                    _ => meter.finalizing(phase),
                }
            }
        }
    }).await;
    meter.finish_and_clear();
    result
}

/// Called only after Open verified an interactive terminal. No status or secret preamble reaches stdout.
pub(crate) async fn unlock_for_open_at(ctx: &Context, directory: Option<PathBuf>) -> Result<(), Error> {
    let path = vault_path(directory)?;
    let request = ask("unlock");
    let client = ctx.calcifer().await?;
    let VaultAnswer { changed, operation } = request_vault(ctx, &client, &path, &request).await?;
    client.vault_read(&operation).await;
    if !changed.vault.encrypted || changed.vault.state != "unlocked" {
        return Err(Error::new(Kind::Conflict, "project_locked", "the project did not remain unlocked; try unlocking it again")
            .next("cozy vault unlock"));
    }
    if let Some(unfinished) = &changed.unfinished { output::warn(unfinished); }
    Ok(())
}

fn show(ctx: &Context, status: &VaultStatus) {
    output::say(ctx, &format!("{}: {}", status.path.display(), status.state));
    if let Some(view) = &status.view { output::say(ctx, &format!("readable view: {}", output::link(ctx, view))); }
    if status.encrypted && status.state == "unlocked" { output::say(ctx, "Open an encrypted project only in the private window that `cozy open` opens."); }
    for kept in &status.kept { output::warn(kept); }
    output::nexts(ctx, &status.next);
}

async fn encrypt(ctx: &Context, path: &str, args: Encrypt) -> Result<ExitCode, Error> {
    output::warn("Earlier independent plaintext copies, backups and shared cache copies are not erased. Protect or remove them separately.");
    output::say(ctx, "The unencrypted project is removed once its encrypted copy is verified.");
    let mut request = ask("encrypt");
    request.passphrase = Some(credential(args.passphrase_file.as_ref(), "New project passphrase: ", true)?);
    request.idle_timeout_s = Some(args.idle);
    request.max_duration_s = Some(args.max_duration);
    change(ctx, path, request, args.recovery_out).await
}

async fn unlock(ctx: &Context, path: &str, args: Unlock) -> Result<ExitCode, Error> {
    let mut request = ask("unlock");
    if let Some(path) = &args.recovery_file { request.recovery_secret = Some(credential(Some(path), "Recovery secret: ", false)?); }
    else if let Some(path) = &args.passphrase_file { request.passphrase = Some(credential(Some(path), "Project passphrase: ", false)?); }
    request.idle_timeout_s = Some(args.idle);
    request.max_duration_s = Some(args.max_duration);
    change(ctx, path, request, None).await
}

fn resolve_project_target(
    directory: Option<PathBuf>,
    project: Option<String>,
) -> Result<String, Error> {
    if let Some(raw) = project {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(Error::new(
                Kind::Usage,
                "project_path",
                "project path or ID must not be empty",
            ));
        }
        if api::target::written_as_path(trimmed) || Path::new(trimmed).exists() {
            return std::path::absolute(trimmed)
                .map_err(|e| Error::new(Kind::Usage, "project_path", e.to_string()))?
                .into_os_string()
                .into_string()
                .map_err(|_| {
                    Error::new(
                        Kind::Usage,
                        "project_path",
                        "the project directory is not a UTF-8 path",
                    )
                });
        }
        return Ok(trimmed.to_owned());
    }
    match directory {
        Some(directory) => std::path::absolute(directory)
            .map_err(|e| Error::new(Kind::Usage, "project_path", e.to_string()))?
            .into_os_string()
            .into_string()
            .map_err(|_| {
                Error::new(
                    Kind::Usage,
                    "project_path",
                    "the directory is not a UTF-8 path",
                )
            }),
        None => super::directory(),
    }
}

#[derive(Serialize)]
struct CombinedVaultStatus {
    #[serde(flatten)]
    vault: VaultStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    sync: Option<VaultSyncStatus>,
}

fn show_sync_status(ctx: &Context, sync: &VaultSyncStatus) {
    if !sync.encrypted {
        return;
    }
    let mut record = output::Record::new()
        .field("vault id", &sync.vault_id)
        .field("generation", sync.generation)
        .field(
            "local",
            format!("{} delta(s), {} blob(s)", sync.local_deltas, sync.local_blobs),
        );
    match (&sync.last_sync_machine, sync.last_sync_at_ms) {
        (Some(machine), Some(at_ms)) => {
            record = record.field(
                "last sync",
                format!("{machine} ({}, seq {})", output::age(at_ms), sync.last_synced_seq),
            );
        }
        _ => {
            record = record.field("last sync", "never");
        }
    }
    record.print(ctx);
    for peer in &sync.peers {
        let mut details = vec![format!("synced seq {}", peer.last_synced_seq)];
        if let Some(remote_seq) = peer.remote_latest_seq {
            details.push(format!("remote seq {remote_seq}"));
        }
        if let (Some(bytes), Some(quota)) = (peer.remote_bytes, peer.remote_quota_bytes) {
            details.push(format!("usage {}", output::byte_progress(bytes, quota, " / ")));
        }
        if let Some(err) = &peer.remote_error {
            details.push(format!("peer error: {err}"));
        }
        output::say(ctx, &format!("peer {}: {}", peer.machine, details.join(", ")));
        for line in copy_differs(&peer.machine, peer.keys) { output::say(ctx, &line); }
    }
}

async fn status_cmd(
    ctx: &Context,
    directory: Option<PathBuf>,
    args: StatusArgs,
) -> Result<ExitCode, Error> {
    let target = resolve_project_target(directory, args.project)?;
    let vault_route = crate::calcifer_client::path(&["v1", "projects", &target, "vault"]);
    let sync_route = crate::calcifer_client::path(&["v1", "projects", &target, "vault", "status"]);
    let client = ctx.calcifer().await?;
    let local: VaultStatus = client.get(&vault_route).await?;
    let sync: Option<VaultSyncStatus> = match args.machine.as_deref() {
        Some(machine) => client
            .get_query(&sync_route, &[("machine", machine)])
            .await
            .ok(),
        None => client.get(&sync_route).await.ok(),
    };
    if ctx.json {
        output::json(&CombinedVaultStatus { vault: local, sync });
        return Ok(ExitCode::SUCCESS);
    }
    show(ctx, &local);
    if let Some(sync) = &sync {
        show_sync_status(ctx, sync);
    }
    Ok(ExitCode::SUCCESS)
}

async fn sync_cmd(
    ctx: &Context,
    directory: Option<PathBuf>,
    args: SyncArgs,
) -> Result<ExitCode, Error> {
    let target = resolve_project_target(directory, args.project)?;
    let route = crate::calcifer_client::path(&["v1", "projects", &target, "vault", "sync"]);
    let client = ctx.calcifer().await?;
    let request = VaultSyncRequest {
        machine: args.machine.clone(),
    };
    let result: VaultSyncResult = client.post(&route, &request, None).await?;
    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }
    output::say(
        ctx,
        &format!(
            "Synced encrypted vault with {} (seq {}).",
            result.machine, result.remote_latest_seq
        ),
    );
    output::Record::new()
        .field("vault id", &result.vault_id)
        .field("generation", result.generation)
        .field(
            "deltas",
            format!("{} pushed, {} pulled", result.pushed_deltas, result.pulled_deltas),
        )
        .field(
            "blobs",
            format!(
                "{} uploaded, {} downloaded",
                result.uploaded_blobs, result.downloaded_blobs
            ),
        )
        .field(
            "remote usage",
            output::byte_progress(result.remote_bytes, result.remote_quota_bytes, " / "),
        )
        .print(ctx);
    for held in &result.renamed {
        let what = match held.ours {
            true => format!("This computer's box {} is now called {}, because a box from another computer has that name.", held.from, held.to),
            false => format!("A box from another computer is now called {}, because this project already has one called {}.", held.to, held.from),
        };
        output::warn(&format!("{what} If something that mentions one of them should use the other, change it there."));
    }
    for line in copy_differs(&result.machine, result.keys) { output::warn(&line); }
    if result.replaced {
        output::warn(&format!("The copy on {} isn't the one of your last sync: it was lost, or an older one was put back. Cozy sent again what was missing there. Edits from your other computers may be missing there until each of them syncs once more.", result.machine));
    }
    Ok(ExitCode::SUCCESS)
}

async fn clone_cmd(ctx: &Context, args: CloneArgs) -> Result<ExitCode, Error> {
    let dest_dir = std::path::absolute(&args.dest_dir)
        .map_err(|e| Error::new(Kind::Usage, "project_path", e.to_string()))?;
    let (passphrase, recovery_secret) = if let Some(path) = &args.recovery_file {
        (None, Some(credential(Some(path), "Recovery secret: ", false)?))
    } else if let Some(path) = &args.passphrase_file {
        (Some(credential(Some(path), "Project passphrase: ", false)?), None)
    } else {
        if ctx.json || !std::io::stdin().is_terminal() || !ctx.term.stderr {
            return Err(Error::new(
                Kind::Usage,
                "vault_credential",
                "cloning with --json or without an interactive terminal requires a credential file",
            )
            .next("cozy vault clone <machine> <vault_id> <dest_dir> --passphrase-file <file>")
            .next("cozy vault clone <machine> <vault_id> <dest_dir> --recovery-file <file>"));
        }
        let typed = credential(None, "Project passphrase or recovery secret: ", false)?;
        if recovery_shaped(&typed) {
            (None, Some(typed))
        } else {
            (Some(typed), None)
        }
    };
    let client = ctx.calcifer().await?;
    client.own_account().await?;
    let request = VaultCloneRequest {
        machine: args.machine,
        vault_id: args.vault_id,
        dest_dir,
        passphrase,
        recovery_secret,
        unencrypted: args.unencrypted,
    };
    let result: VaultCloneResult = client.private_post("/v1/vaults/clone", &request).await?;
    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }
    output::say(
        ctx,
        &format!(
            "Cloned vault {} from {} into {}.",
            result.vault_id,
            result.machine,
            result.path.display()
        ),
    );
    let mut record = output::Record::new()
        .field("project", &result.project_id)
        .field(
            "storage",
            if result.encrypted { "encrypted" } else { "unencrypted" },
        )
        .field("deltas", result.deltas_applied)
        .field("blobs", result.blobs_downloaded);
    if !result.code.is_empty() {
        record = record.field("code", &result.code);
    }
    record.print(ctx);
    output::next(ctx, &[&super::next_open_hint(&args.dest_dir)]);
    Ok(ExitCode::SUCCESS)
}

pub(crate) async fn unlock_cmd(ctx: &Context, args: UnlockArgs) -> Result<ExitCode, Error> {
    let path = vault_path(args.directory)?;
    unlock(ctx, &path, args.unlock).await
}

pub(crate) async fn lock_cmd(ctx: &Context, args: LockArgs) -> Result<ExitCode, Error> {
    let path = vault_path(args.directory)?;
    change(ctx, &path, ask("lock"), None).await
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.command {
        Command::Status(status_args) => status_cmd(ctx, args.directory, status_args).await,
        Command::Sync(sync_args) => sync_cmd(ctx, args.directory, sync_args).await,
        Command::Clone(clone_args) => clone_cmd(ctx, clone_args).await,
        other => {
            let path = vault_path(args.directory)?;
            match other {
                Command::Encrypt(args) => encrypt(ctx, &path, args).await,
                Command::Unlock(args) => unlock(ctx, &path, args).await,
                Command::Lock => change(ctx, &path, ask("lock"), None).await,
                Command::Decrypt => change(ctx, &path, ask("decrypt"), None).await,
                Command::Passphrase { passphrase_file } => {
                    let mut request = ask("passphrase");
                    request.passphrase =
                        Some(credential(passphrase_file.as_ref(), "New project passphrase: ", true)?);
                    change(ctx, &path, request, None).await
                }
                Command::Recovery { recovery_out } => {
                    change(ctx, &path, ask("recovery"), recovery_out).await
                }
                Command::Rotate {
                    passphrase_file,
                    recovery_out,
                } => {
                    let mut request = ask("rotate");
                    request.passphrase = Some(credential(
                        passphrase_file.as_ref(),
                        "Passphrase for the new key generation: ",
                        true,
                    )?);
                    change(ctx, &path, request, recovery_out).await
                }
                Command::Status(_) | Command::Sync(_) | Command::Clone(_) => unreachable!(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::read_hidden_line;
    use std::io::{Cursor, ErrorKind};

    fn read(bytes: &[u8]) -> std::io::Result<String> {
        read_hidden_line(&mut Cursor::new(bytes))
    }

    #[test]
    fn hidden_line_terminates_on_cr_or_lf() {
        assert_eq!(read(b"secret\r").unwrap(), "secret");
        assert_eq!(read(b"secret\n").unwrap(), "secret");
        assert_eq!(read(b"first\rsecond\n").unwrap(), "first");
    }

    #[test]
    fn hidden_line_handles_backspace_on_ascii_and_utf8() {
        assert_eq!(read(b"ab\x7fc\x08d\n").unwrap(), "ad");
        // Backspace on empty buffer is a no-op.
        assert_eq!(read(b"\x7f\x08ok\r").unwrap(), "ok");
        // Multi-byte UTF-8: DEL pops one full scalar value, not a single byte.
        let mut input = "café🦀!".as_bytes().to_vec();
        input.extend_from_slice(&[0x7f, 0x08, b'?', b'\r']);
        assert_eq!(read(&input).unwrap(), "café?");
    }

    #[test]
    fn hidden_line_handles_ctrl_u_ctrl_c_and_ctrl_d() {
        // Ctrl-U clears everything typed so far.
        assert_eq!(read(b"wrong\x15right\n").unwrap(), "right");
        // Ctrl-C returns Interrupted (even mid-line or mid-escape sequence).
        assert_eq!(read(b"abc\x03").unwrap_err().kind(), ErrorKind::Interrupted);
        assert_eq!(read(b"abc\x1b[\x03").unwrap_err().kind(), ErrorKind::Interrupted);
        // Ctrl-D finishes immediately (empty or non-empty).
        assert_eq!(read(b"\x04").unwrap(), "");
        assert_eq!(read(b"typed\x04ignored").unwrap(), "typed");
    }

    #[test]
    fn hidden_line_ignores_stray_controls_and_escape_sequences() {
        // Arrow keys (CSI), SS3 F-key, and stray control bytes do not leak into the passphrase.
        assert_eq!(read(b"a\x1b[Ab\x1b[1;5Dc\x1bOP\x01\x07d\r").unwrap(), "abcd");
    }

    #[test]
    fn locked_at_treats_locking_as_unlockable() {
        let status = |encrypted: bool, state: &str| api::calcifer::project::VaultStatus {
            encrypted,
            state: state.into(),
            path: std::path::PathBuf::from("/tmp/project"),
            view: None,
            expires_at_ms: None,
            idle_timeout_s: 900,
            next: vec![],
            holding: String::new(),
            held_by: String::new(),
            kept: vec![],
            joined: vec![],
        };
        assert!(super::is_unlockable(&status(true, "locked")));
        assert!(super::is_unlockable(&status(true, "locking")));
        assert!(!super::is_unlockable(&status(true, "unlocked")));
        assert!(!super::is_unlockable(&status(true, "storage_update_required")));
        assert!(!super::is_unlockable(&status(false, "plain")));
        assert!(!super::is_unlockable(&status(false, "locking")));
    }

    #[test]
    fn vault_sync_status_and_clone_cli_arguments_parse() {
        use clap::Parser;

        #[derive(Parser)]
        struct VaultCli {
            #[command(flatten)]
            args: super::Args,
        }

        let sync = VaultCli::try_parse_from(["vault", "sync", "home-nas", "--project", "proj-123"])
            .unwrap()
            .args;
        match sync.command {
            super::Command::Sync(args) => {
                assert_eq!(args.machine, "home-nas");
                assert_eq!(args.project.as_deref(), Some("proj-123"));
            }
            other => panic!("expected sync, got {other:?}"),
        }

        let status = VaultCli::try_parse_from([
            "vault",
            "status",
            "--project",
            "./film",
            "--machine",
            "home-nas",
        ])
        .unwrap()
        .args;
        match status.command {
            super::Command::Status(args) => {
                assert_eq!(args.project.as_deref(), Some("./film"));
                assert_eq!(args.machine.as_deref(), Some("home-nas"));
            }
            other => panic!("expected status, got {other:?}"),
        }

        let vault_id = "a".repeat(64);
        let cloned = VaultCli::try_parse_from([
            "vault",
            "clone",
            "home-nas",
            &vault_id,
            "./dest",
            "--passphrase-file",
            "./pass.txt",
            "--unencrypted",
        ])
        .unwrap()
        .args;
        match cloned.command {
            super::Command::Clone(args) => {
                assert_eq!(args.machine, "home-nas");
                assert_eq!(args.vault_id, vault_id);
                assert_eq!(args.dest_dir, std::path::PathBuf::from("./dest"));
                assert_eq!(
                    args.passphrase_file,
                    Some(std::path::PathBuf::from("./pass.txt"))
                );
                assert!(args.recovery_file.is_none());
                assert!(args.unencrypted);
            }
            other => panic!("expected clone, got {other:?}"),
        }

        assert!(
            VaultCli::try_parse_from([
                "vault",
                "clone",
                "home-nas",
                &"b".repeat(64),
                "./dest",
                "--passphrase-file",
                "a.txt",
                "--recovery-file",
                "b.txt",
            ])
            .is_err()
        );
    }

    #[test]
    fn top_level_unlock_and_lock_parse_alongside_open_and_vault() {
        use crate::{Cli, Command as RootCommand};
        use clap::Parser as _;

        let cli = Cli::try_parse_from(["cozy", "unlock"]).unwrap();
        let Some(RootCommand::Unlock(args)) = cli.command else {
            panic!("expected top-level unlock");
        };
        assert_eq!(args.directory, None);
        assert_eq!(args.unlock.passphrase_file, None);
        assert_eq!(args.unlock.recovery_file, None);
        assert_eq!(
            args.unlock.idle,
            api::calcifer::project::DEFAULT_VAULT_IDLE_SECONDS
        );
        assert_eq!(args.unlock.max_duration, 0);

        let cli = Cli::try_parse_from([
            "cozy",
            "unlock",
            "./my-project",
            "--passphrase-file",
            "./pass.txt",
            "--idle",
            "0",
            "--max-duration",
            "3600",
            "--json",
        ])
        .unwrap();
        assert!(cli.json);
        let Some(RootCommand::Unlock(args)) = cli.command else {
            panic!("expected top-level unlock");
        };
        assert_eq!(
            args.directory,
            Some(std::path::PathBuf::from("./my-project"))
        );
        assert_eq!(
            args.unlock.passphrase_file,
            Some(std::path::PathBuf::from("./pass.txt"))
        );
        assert_eq!(args.unlock.recovery_file, None);
        assert_eq!(args.unlock.idle, 0);
        assert_eq!(args.unlock.max_duration, 3600);

        let cli = Cli::try_parse_from(["cozy", "unlock", "--recovery-file", "-"]).unwrap();
        let Some(RootCommand::Unlock(args)) = cli.command else {
            panic!("expected top-level unlock");
        };
        assert_eq!(
            args.unlock.recovery_file,
            Some(std::path::PathBuf::from("-"))
        );
        assert_eq!(args.unlock.passphrase_file, None);

        assert!(
            Cli::try_parse_from([
                "cozy",
                "unlock",
                "--passphrase-file",
                "a.txt",
                "--recovery-file",
                "b.txt",
            ])
            .is_err()
        );

        let cli = Cli::try_parse_from(["cozy", "lock"]).unwrap();
        let Some(RootCommand::Lock(args)) = cli.command else {
            panic!("expected top-level lock");
        };
        assert_eq!(args.directory, None);

        let cli = Cli::try_parse_from(["cozy", "lock", "./my-project", "--json"]).unwrap();
        assert!(cli.json);
        let Some(RootCommand::Lock(args)) = cli.command else {
            panic!("expected top-level lock");
        };
        assert_eq!(
            args.directory,
            Some(std::path::PathBuf::from("./my-project"))
        );

        let cli = Cli::try_parse_from(["cozy", "close"]).unwrap();
        let Some(RootCommand::Close(args)) = cli.command else {
            panic!("expected top-level close");
        };
        assert_eq!(args.directory, None);

        let cli = Cli::try_parse_from(["cozy", "close", "./my-project", "--json"]).unwrap();
        assert!(cli.json);
        let Some(RootCommand::Close(args)) = cli.command else {
            panic!("expected top-level close");
        };
        assert_eq!(
            args.directory,
            Some(std::path::PathBuf::from("./my-project"))
        );

        let cli = Cli::try_parse_from(["cozy", "open", "./my-project"]).unwrap();
        assert!(matches!(cli.command, Some(RootCommand::Open(_))));

        let cli = Cli::try_parse_from([
            "cozy",
            "vault",
            "--directory",
            "./my-project",
            "unlock",
            "--passphrase-file",
            "./pass.txt",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(RootCommand::Vault(super::Args {
                directory: Some(_),
                command: super::Command::Unlock(_),
            }))
        ));

        let cli = Cli::try_parse_from(["cozy", "vault", "lock"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(RootCommand::Vault(super::Args {
                directory: None,
                command: super::Command::Lock,
            }))
        ));
    }

    #[test]
    fn a_changed_passphrase_names_the_copies_the_old_one_opens() {
        let lines = super::keys_changed("passphrase", &["nas".into()]);
        assert!(lines[0].contains("cozy vault sync nas") && lines[1].contains("cozy vault rotate"), "{lines:?}");
        for action in ["rotate", "encrypt"] { assert_eq!(super::keys_changed(action, &["nas".into()]).len(), 1); }
        assert!(super::keys_changed("unlock", &[]).is_empty());
    }

    #[test]
    fn a_copy_s_line_names_the_one_that_differs() {
        use api::calcifer::project::{VaultCopyKey::{Current, Different}, VaultCopyKeys};
        let lines = super::copy_differs("nas", Some(VaultCopyKeys { passphrase: Current, recovery: Different }));
        assert!(lines.len() == 1 && lines[0].contains("cozy vault recovery") && !lines[0].contains("passphrase"), "{lines:?}");
    }
}
