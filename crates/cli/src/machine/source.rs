//! Source for a remote development build. Git supplies the allowlisted names,
//! the worktree supplies their bytes, and the ZIP digest identifies this build.
use std::{
    fs::{self, File},
    io::{self, Read, Seek, Write},
    path::{Path, PathBuf},
    process::Command,
};

use api::error::{Error, Kind};
use tempfile::NamedTempFile;
use zip::{CompressionMethod, DateTime, ZipWriter, write::SimpleFileOptions};

const ROOT_FILES: &[&str] = &["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"];
const TREES: &[&str] = &["crates/", "vendor/"];
const MAX_FILES: usize = 10_000;
const MAX_BYTES: u64 = 192 * 1024 * 1024;
const MAX_ARCHIVE: u64 = api::machine::DEV_SOURCE_LIMIT;

fn invalid(reason: impl Into<String>) -> Error {
    Error::new(Kind::Validation, "source_archive_invalid", reason)
}

fn failed(why: impl std::fmt::Display) -> Error {
    Error::new(
        Kind::Unavailable,
        "source_archive_failed",
        format!("Could not package the Cozy checkout: {why}"),
    )
}

fn git(root: &Path, args: &[&str]) -> Result<String, Error> {
    let output = Command::new("git")
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_INDEX_FILE")
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(args)
        .output()
        .map_err(failed)?;
    if !output.status.success() {
        return Err(invalid(format!(
            "git {} failed in {}. Choose a Cozy Git checkout with a commit.",
            args[0],
            root.display()
        )));
    }
    String::from_utf8(output.stdout).map_err(|_| invalid("The checkout contains a non-UTF-8 path."))
}

fn safe(name: &str) -> bool {
    !name.contains(['\\', ':'])
        && !name.chars().any(char::is_control)
        && name.split('/').all(|part| {
            !part.is_empty() && !part.ends_with(['.', ' ']) && !part.eq_ignore_ascii_case(".git")
        })
}

// Do not send local configuration even if it was accidentally added to the index.
fn sensitive(name: &str) -> bool {
    name.split('/').any(|part| {
        let lower = part.to_ascii_lowercase();
        let stem = lower
            .trim_start_matches('.')
            .split('.')
            .next()
            .unwrap_or_default();
        matches!(
            stem,
            "env"
                | "credentials"
                | "credential"
                | "secrets"
                | "secret"
                | "password"
                | "passwd"
                | "id_rsa"
                | "id_dsa"
                | "id_ed25519"
                | "id_ecdsa"
                | "netrc"
                | "npmrc"
                | "pypirc"
                | "dockerconfigjson"
                | "git-credentials"
                | "kubeconfig"
                | "service-account"
                | "service_account"
        ) || matches!(lower.as_str(), ".ssh" | ".aws")
            || lower.ends_with(".env")
            || lower.rsplit_once('.').is_some_and(|(_, ext)| {
                matches!(ext, "pem" | "key" | "p12" | "pfx" | "jks" | "kdbx")
            })
    })
}

// Catch embedded keys and provider tokens without including their value in the refusal.
fn contains_key(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    if text.contains(concat!("PRIVATE ", "KEY-----")) && text.contains("-----BEGIN ") {
        return true;
    }
    if text.lines().any(|line| {
        let Some((key, value)) = line.split_once(['=', ':']) else {
            return false;
        };
        let key = key
            .trim()
            .trim_start_matches("export ")
            .trim_matches(['\'', '"']);
        let value = value.trim().trim_start_matches(['\'', '"']);
        if !matches!(
            key,
            "API_KEY"
                | "AWS_SECRET_ACCESS_KEY"
                | "GITHUB_TOKEN"
                | "HF_TOKEN"
                | "PASSWORD"
                | "PRIVATE_KEY"
                | "api_key"
                | "password"
                | "secret_key"
                | "client_secret"
        ) {
            return false;
        }
        value
            .bytes()
            .take_while(|v| v.is_ascii_alphanumeric() || b"_+=-/".contains(v))
            .count()
            >= 12
    }) {
        return true;
    }
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .any(|s| {
            s.len() >= 20
                && (s.starts_with("ghp_")
                    || s.starts_with("github_pat_")
                    || s.starts_with("sk-")
                    || s.starts_with("xoxb-")
                    || s.starts_with("AKIA") && s.len() == 20
                    || s.strip_prefix("hf_")
                        .is_some_and(|token| token.bytes().all(|b| b.is_ascii_alphanumeric())))
        })
}

// Open every directory relative to its already-open parent so a directory
// replaced by a symlink during packaging cannot redirect subsequent reads.
#[cfg(unix)]
fn source_file(root: &Path, name: &str) -> io::Result<File> {
    use rustix::fs::{Mode, OFlags, open, openat};
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
    let mut dir = open(root, flags | OFlags::DIRECTORY, Mode::empty())?;
    let mut parts = name.split('/').peekable();
    while let Some(part) = parts.next() {
        let how = if parts.peek().is_some() {
            flags | OFlags::DIRECTORY
        } else {
            flags
        };
        dir = openat(&dir, part, how, Mode::empty())?;
    }
    Ok(dir.into())
}

#[cfg(windows)]
fn source_file(root: &Path, name: &str) -> io::Result<File> {
    use std::os::windows::fs::MetadataExt;
    let mut path = root.to_owned();
    for part in name.split('/') {
        path.push(part);
        if fs::symlink_metadata(&path)?.file_attributes() & 0x400 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unexpected reparse point",
            ));
        }
    }
    platform::durable::open_nofollow(&path, fs::OpenOptions::new().read(true))
        .map_err(io::Error::other)
}

fn manifest(data: &[u8]) -> Result<toml::Table, Error> {
    std::str::from_utf8(data)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid("Invalid Cargo.toml in the Cozy checkout."))
}

/// Keep the checked names fixed across the async scope check. A later
/// git add or a reappearing deleted file cannot enter this archive.
struct Checkout {
    root: PathBuf,
    sha: String,
    files: Vec<(String, bool)>,
}

impl Checkout {
    fn paths(&self) -> impl Iterator<Item = PathBuf> + '_ {
        std::iter::once(self.root.clone())
            .chain(self.files.iter().map(|(name, _)| self.root.join(name)))
    }
}

pub(super) async fn archive(ctx: &crate::Context, root: &Path) -> Result<NamedTempFile, Error> {
    let checkout = plan(root)?;
    crate::send::independent_build_sources(
        ctx,
        std::iter::once(root.to_owned()).chain(checkout.paths()),
    )
    .await?;
    pack(checkout)
}

pub(super) fn list(ctx: &crate::Context, archive: &NamedTempFile) -> Result<(), Error> {
    list_to(ctx.json, archive, &mut anstream::stdout().lock())
}

fn list_to(json: bool, archive: &NamedTempFile, out: &mut impl Write) -> Result<(), Error> {
    let write_failed = |error: io::Error| {
        Error::internal(
            "stdout_write",
            format!("Could not write the source listing: {error}"),
        )
    };
    let bytes = archive.as_file().metadata().map_err(failed)?.len();
    let digest = api::digests::of(None, archive.path())?;
    let mut zip = zip::ZipArchive::new(archive.as_file()).map_err(failed)?;
    let mut entries = Vec::new();
    for i in 0..zip.len() {
        let file = zip.by_index(i).map_err(failed)?;
        let path = file.name().map_err(failed)?;
        if json {
            entries.push(serde_json::json!({"path": path, "bytes": file.size()}));
        } else if crate::output::stdout_state(writeln!(out, "{:>10}  {path}", file.size()))
            .map_err(write_failed)?
            == crate::output::StdoutState::Closed
        {
            return Ok(());
        }
    }
    let final_write = if json {
        let doc = serde_json::json!({"files": entries, "archive_bytes": bytes, "digest": digest});
        writeln!(out, "{}", crate::output::format_json(&doc))
    } else {
        writeln!(
            out,
            "{} entries, {bytes} compressed bytes, {digest}",
            zip.len()
        )
    };
    crate::output::stdout_result(final_write.and_then(|()| out.flush())).map_err(write_failed)?;
    Ok(())
}

fn plan(root: &Path) -> Result<Checkout, Error> {
    if !fs::symlink_metadata(root).map_err(failed)?.is_dir() {
        return Err(invalid("Select the Cozy checkout directory itself."));
    }
    // --show-prefix emits an empty first line only from the checkout root.
    let head = git(root, &["rev-parse", "--show-prefix", "HEAD"])?;
    let Some(("", sha)) = head.split_once('\n') else {
        return Err(invalid("Select the root of the Cozy checkout."));
    };
    let sha = sha.trim();
    if !matches!(sha.len(), 40 | 64) || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("Git did not return a commit ID."));
    }
    let mut args = vec!["ls-files", "-z", "--stage", "--"];
    args.extend_from_slice(ROOT_FILES);
    args.extend_from_slice(TREES);
    let tracked = git(root, &args)?;
    let root = fs::canonicalize(root).map_err(failed)?;
    let mut files = Vec::new();
    for entry in tracked.split_terminator('\0') {
        let Some((index, name)) = entry.split_once('\t') else {
            return Err(invalid("Invalid Git index record."));
        };
        let mode = index.split_once(' ').map(|(mode, _)| mode);
        if !index.ends_with(" 0") || !matches!(mode, Some("100644" | "100755")) || !safe(name) {
            return Err(invalid(format!(
                "Refusing an unsafe, linked or unmerged source entry: {name:?}"
            )));
        }
        if !api::machine::dev_source_file(name) {
            continue;
        }
        // An unstaged deletion stays in the index. Inspect names only here,
        // before the project check. The actual opens below never follow links.
        match fs::symlink_metadata(root.join(name)) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Err(invalid(format!("{name} is not a regular file."))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(failed(format!("{name}: {e}"))),
        }
        if sensitive(name) {
            return Err(invalid(format!(
                "Refusing possible credential file {name}."
            )));
        }
        if files.len() + 1 >= MAX_FILES {
            return Err(invalid("Source archive exceeds 10,000 entries."));
        }
        files.push((name.to_owned(), mode == Some("100755")));
    }
    if !ROOT_FILES
        .iter()
        .all(|required| files.iter().any(|(name, _)| name == *required))
    {
        return Err(invalid(
            "The checkout needs Cargo.toml, Cargo.lock and rust-toolchain.toml.",
        ));
    }
    Ok(Checkout {
        root,
        sha: sha.to_owned(),
        files,
    })
}

fn pack(Checkout { root, sha, files }: Checkout) -> Result<NamedTempFile, Error> {
    let mut file = NamedTempFile::new().map_err(failed)?;
    let mut zip = ZipWriter::new(file.as_file_mut());
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(3))
        .last_modified_time(DateTime::DEFAULT)
        .unix_permissions(0o644);
    zip.start_file("COZY_COMMIT", options).map_err(failed)?;
    zip.write_all(sha.as_bytes()).map_err(failed)?;
    let mut remaining = MAX_BYTES - sha.len() as u64;
    let mut data = Vec::new();
    let (mut workspace, mut binary) = (false, false);
    for (name, indexed_executable) in files {
        let name = name.as_str();
        let input = source_file(&root, name).map_err(|e| failed(format!("{name}: {e}")))?;
        let meta = input.metadata().map_err(failed)?;
        if !meta.is_file() {
            return Err(invalid(format!("{name} is not a regular file.")));
        }
        if meta.len() > remaining {
            return Err(invalid("Source archive exceeds 192 MiB of source."));
        }
        data.clear();
        input
            .take(remaining + 1)
            .read_to_end(&mut data)
            .map_err(failed)?;
        remaining = remaining
            .checked_sub(data.len() as u64)
            .ok_or_else(|| invalid("Source archive exceeds 192 MiB of source."))?;
        if std::str::from_utf8(&data).is_err() {
            return Err(invalid(format!("Refusing a binary source file: {name}.")));
        }
        if contains_key(&data) {
            return Err(invalid(format!("Refusing possible credentials in {name}.")));
        }
        match name {
            "Cargo.toml" => {
                workspace = manifest(&data)?
                    .get("workspace")
                    .is_some_and(toml::Value::is_table)
            }
            "crates/cozy/Cargo.toml" => {
                binary = manifest(&data)?
                    .get("package")
                    .and_then(|p| p.get("name"))
                    .and_then(toml::Value::as_str)
                    == Some("cozy")
            }
            _ => {}
        }
        let executable =
            platform::durable::mode(&meta).map_or(indexed_executable, |bits| bits & 0o111 != 0);
        zip.start_file(
            name,
            options.unix_permissions(if executable { 0o755 } else { 0o644 }),
        )
        .map_err(failed)?;
        zip.write_all(&data).map_err(failed)?;
    }
    if !(workspace && binary) {
        return Err(invalid(
            "Expected a workspace Cargo.toml and the cozy package at crates/cozy/Cargo.toml.",
        ));
    }
    zip.finish().map_err(failed)?;
    if file.as_file().metadata().map_err(failed)?.len() > MAX_ARCHIVE {
        return Err(invalid("Compressed source archive exceeds 64 MiB."));
    }
    file.as_file_mut().rewind().map_err(failed)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::{TempDir, tempdir};
    use zip::ZipArchive;

    fn pack_checkout(root: &Path) -> Result<NamedTempFile, Error> {
        pack(plan(root)?)
    }

    #[test]
    fn scope_covers_root_and_nested_tracked_files_without_walking_untracked_trees() {
        let repo = checkout();
        let root = repo.path().canonicalize().unwrap();
        let nested = root.join("crates/sub/project/src");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("app.rs"), "").unwrap();
        git(&root, &["add", "crates/sub/project/src/app.rs"]).unwrap();
        fs::write(nested.join("project.db"), "").unwrap();
        fs::remove_file(root.join("crates/old.rs")).unwrap();
        let selected = plan(&root).unwrap();
        let paths: Vec<_> = selected.paths().collect();
        assert_eq!(paths.first(), Some(&root));
        assert!(paths.contains(&nested.join("app.rs")));
        assert!(!paths.contains(&nested.join("project.db")));
        assert!(!paths.contains(&root.join("crates/old.rs")));
        assert!(!paths.contains(&root.join("docs/private.txt")));
        fs::write(root.join("crates/old.rs"), "appeared after checks").unwrap();
        let archive = pack(selected).unwrap();
        let mut zip = ZipArchive::new(archive.as_file()).unwrap();
        assert!(zip.by_name("crates/old.rs").is_err());
    }

    fn checkout() -> TempDir {
        let repo = tempdir().unwrap();
        let root = repo.path();
        git(root, &["init", "-q"]).unwrap();
        for (name, contents) in [
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/cozy\"]\n"),
            ("Cargo.lock", "version = 4\n"),
            ("rust-toolchain.toml", ""),
            ("crates/image.png", "unrelated media"),
            ("crates/notes.md", "unrelated document"),
            ("crates/cozy/Cargo.toml", "[package]\nname = \"cozy\"\n"),
            ("crates/cozy/src/main.rs", "old"),
            ("vendor/retired.rs", "deleted"),
            (
                "crates/engine/src/machine/update/dev-toolchain.sh",
                "#!/bin/sh\n",
            ),
            ("crates/old.rs", "deleted from index"),
            ("docs/private.txt", "outside build roots"),
            ("local.toml", "not a build input"),
        ] {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }
        git(root, &["add", "."]).unwrap();
        git(
            root,
            &[
                "-c",
                "user.name=Paul Fidika",
                "-c",
                "user.email=paul@fidika.com",
                "-c",
                "commit.gpgSign=false",
                "-c",
                "core.hooksPath=.git/no-hooks",
                "commit",
                "-qm",
                "fixture",
            ],
        )
        .unwrap();
        repo
    }

    #[test]
    fn packages_the_index_names_and_current_bytes_reproducibly() {
        let repo = checkout();
        let root = repo.path();
        fs::write(root.join("crates/cozy/src/main.rs"), "staged").unwrap();
        fs::write(root.join("crates/new file.rs"), "added").unwrap();
        git(
            root,
            &["add", "crates/cozy/src/main.rs", "crates/new file.rs"],
        )
        .unwrap();
        fs::write(root.join("crates/cozy/src/main.rs"), "working copy").unwrap();
        fs::write(root.join("vendor/new.rs"), "intent to add").unwrap();
        git(root, &["add", "-N", "vendor/new.rs"]).unwrap();
        fs::create_dir(root.join("scripts")).unwrap();
        fs::write(root.join("scripts/not-for-build"), "private").unwrap();
        fs::write(root.join("crates/.env"), "private").unwrap();
        fs::remove_file(root.join("vendor/retired.rs")).unwrap();
        git(root, &["rm", "--cached", "crates/old.rs"]).unwrap();
        git(
            root,
            &[
                "update-index",
                "--chmod=+x",
                "crates/engine/src/machine/update/dev-toolchain.sh",
            ],
        )
        .unwrap();
        #[cfg(unix)]
        platform::durable::set_mode(
            &root.join("crates/engine/src/machine/update/dev-toolchain.sh"),
            0o755,
        )
        .unwrap();

        let a = pack_checkout(root).unwrap();
        let b = pack_checkout(root).unwrap();
        assert_eq!(fs::read(a.path()).unwrap(), fs::read(b.path()).unwrap());
        let mut zip = ZipArchive::new(a.as_file()).unwrap();
        assert_eq!(zip.len(), 9);
        let head = git(root, &["rev-parse", "HEAD"]).unwrap();
        for (name, expected) in [
            ("COZY_COMMIT", head.trim()),
            ("crates/cozy/src/main.rs", "working copy"),
            ("crates/new file.rs", "added"),
            ("vendor/new.rs", "intent to add"),
        ] {
            let mut f = zip.by_name(name).unwrap();
            assert_eq!(f.compression(), CompressionMethod::Deflated);
            let mut contents = String::new();
            f.read_to_string(&mut contents).unwrap();
            assert_eq!(contents, expected);
        }
        assert_eq!(
            zip.by_name("crates/engine/src/machine/update/dev-toolchain.sh")
                .unwrap()
                .unix_mode()
                .unwrap()
                & 0o777,
            0o755
        );
        for absent in [
            "crates/.env",
            "scripts/not-for-build",
            "crates/image.png",
            "crates/notes.md",
            "docs/private.txt",
            "local.toml",
            "crates/old.rs",
            "vendor/retired.rs",
        ] {
            assert!(zip.by_name(absent).is_err());
        }
    }

    #[test]
    fn refuses_private_inputs_and_wrong_workspaces() {
        let repo = checkout();
        let root = repo.path();
        fs::write(root.join("crates/credentials.rs"), "private").unwrap();
        git(root, &["add", "-f", "crates/credentials.rs"]).unwrap();
        assert!(pack_checkout(root).is_err());
        fs::remove_file(root.join("crates/credentials.rs")).unwrap();
        fs::write(
            root.join("crates/old.rs"),
            concat!("-----BEGIN OPENSSH PRIVATE ", "KEY-----"),
        )
        .unwrap();
        assert!(pack_checkout(root).is_err());
        fs::write(root.join("crates/old.rs"), "").unwrap();
        fs::write(
            root.join("crates/cozy/Cargo.toml"),
            "[package]\nname = \"other\"",
        )
        .unwrap();
        assert!(pack_checkout(root).is_err());
        assert!(pack_checkout(&root.join("crates/cozy")).is_err());
        for bad in [
            "scripts/../.git/config",
            "scripts/./config",
            "web/\\tmp",
            "web//file",
            "crates/C:/key",
        ] {
            assert!(!safe(bad));
        }
    }

    #[test]
    fn dev_source_uses_indexed_rename_and_rejects_credential_edits() {
        let repo = checkout();
        let root = repo.path();
        git(root, &["mv", "crates/old.rs", "crates/new.rs"]).unwrap();
        let file = pack_checkout(root).unwrap();
        let mut zip = ZipArchive::new(file.as_file()).unwrap();
        assert!(zip.by_name("crates/new.rs").is_ok());
        assert!(zip.by_name("crates/old.rs").is_err());
        fs::write(
            root.join("crates/new.rs"),
            concat!("sk-", "refuse-a-credential-in-source"),
        )
        .unwrap();
        let error = pack_checkout(root).unwrap_err();
        assert_eq!(error.code, "source_archive_invalid");
        assert!(!error.message.contains("refuse-a-credential-in-source"));
        // Innocent words containing a secret prefix mid-token must not trip the scanner.
        fs::write(
            root.join("crates/new.rs"),
            "const DISK_LABEL: &str = \"disk-management-scheduler-task\";\n",
        )
        .unwrap();
        assert!(pack_checkout(root).is_ok());
    }

    #[test]
    fn sparse_input_over_limit_is_refused_before_reading() {
        let repo = checkout();
        let root = repo.path();
        File::create(root.join("vendor/retired.rs"))
            .unwrap()
            .set_len(MAX_BYTES + 1)
            .unwrap();
        assert!(pack_checkout(root).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn never_follows_a_replaced_file_or_directory() {
        use std::os::unix::fs::symlink;
        let repo = checkout();
        let root = repo.path();
        let file = root.join("vendor/retired.rs");
        fs::remove_file(&file).unwrap();
        symlink("../docs/private.txt", &file).unwrap();
        assert!(pack_checkout(root).is_err());
        git(root, &["add", "vendor/retired.rs"]).unwrap();
        assert!(pack_checkout(root).is_err());
        git(root, &["rm", "-f", "vendor/retired.rs"]).unwrap();
        fs::rename(root.join("crates"), root.join("outside")).unwrap();
        symlink("outside", root.join("crates")).unwrap();
        assert!(pack_checkout(root).is_err());
    }

    #[test]
    fn list_handles_closed_pipe_and_propagates_other_write_errors() {
        struct FailWriter(io::ErrorKind);
        impl Write for FailWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(self.0, "simulated write failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let repo = checkout();
        let archive = pack_checkout(repo.path()).unwrap();
        for json in [false, true] {
            list_to(json, &archive, &mut FailWriter(io::ErrorKind::BrokenPipe)).unwrap();
            let err = list_to(
                json,
                &archive,
                &mut FailWriter(io::ErrorKind::PermissionDenied),
            )
            .unwrap_err();
            assert_eq!(err.code, "stdout_write");
        }
    }
}
