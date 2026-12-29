//! The CLI's one way in for files, the page's: each goes to Calcifer by content (`PUT /v1/files/sha256:<hex>`) and is named by its
//! digest. What Calcifer holds is skipped, and a part it holds is resumed. A folder is its tree document (`api::tree`), sent after
//! its files, and local code is its package's tree (`api::code`). Calcifer reads no path of this computer's.
use std::{
    collections::{BTreeMap, BTreeSet},
    io::SeekFrom,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use api::{
    calcifer::{Sent, path_key, project::{Address, VaultStatus}},
    code::LocalCode,
    error::{Error, Kind},
    ids::Digest,
    machine::missing,
    target::{spelled, written_as_path},
};
use serde_json::Value;
use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};

use crate::{
    Context,
    calcifer_client::Client,
    progress::{Transfer, TransferCounts},
};

/// The most of a file one PUT carries.
const PART: u64 = 64 << 20;

struct Sending {
    line: Transfer,
    counts: TransferCounts,
}

impl Sending {
    fn new(ctx: &Context, quiet: bool) -> Self {
        let line = match quiet {
            true => Transfer::on_terminal(ctx.term.stderr, "Sending files"),
            false => Transfer::stderr(ctx.term.stderr, "Sending files"),
        };
        let counts = TransferCounts {
            files_done: 0,
            files_total: None,
            bytes_done: 0,
            bytes_total: None,
            bytes_moved: 0,
        };
        line.update(counts);
        Self { line, counts }
    }

    fn totals(&mut self, files: u64, bytes: u64) {
        self.counts.files_total = Some(files);
        self.counts.bytes_total = Some(bytes);
        self.line.update(self.counts);
    }

    fn position(&self, file_done: u64) {
        self.line.update(TransferCounts {
            bytes_done: self.counts.bytes_done.saturating_add(file_done),
            ..self.counts
        });
    }

    fn finished(&mut self, length: u64) {
        self.counts.files_done += 1;
        self.counts.bytes_done = self.counts.bytes_done.saturating_add(length);
        self.line.update(self.counts);
    }
}

impl Drop for Sending {
    fn drop(&mut self) {
        self.line.finish_and_clear();
    }
}

pub(crate) struct Sender<'a> {
    ctx: &'a Context,
    calcifer: Client,
    project: Option<String>,
    /// No progress off a terminal: `said` is its one line.
    quiet: bool,
    /// The files that moved bytes, and the bytes.
    sent: (AtomicU64, AtomicU64),
}

impl<'a> Sender<'a> {
    pub(crate) async fn new(ctx: &'a Context) -> Result<Self, Error> {
        Ok(Self {
            ctx,
            calcifer: ctx.calcifer().await?,
            project: None,
            quiet: false,
            sent: Default::default(),
        })
    }

    pub(crate) async fn for_project(ctx: &'a Context, project: &str) -> Result<Self, Error> {
        Ok(Self {
            ctx,
            calcifer: ctx.calcifer().await?,
            project: Some(project.to_owned()),
            quiet: false,
            sent: Default::default(),
        })
    }

    /// Whether `path` (a folder: with its files) is independent of any project. A plaintext project's own goes too, with no memo of its
    /// path (cl-1066, fix don't refuse); an encrypted one's goes only where it stays encrypted (cl-1585).
    pub(crate) async fn independent(&self, path: &Path, tree: bool) -> Result<bool, Error> {
        if self.encrypts().await? { return Ok(false); }
        let owners = project_input(self.ctx, path, tree).await?;
        if owners.iter().any(|owner| owner.encrypted) {
            let what = if tree { "holds a file of an encrypted project" } else { "is in an encrypted project" };
            return Err(Error::new(Kind::Forbidden, "project_source_scope", format!("{} {what}, and Cozy would keep it unencrypted.", path.display()))
                .remedy("Copy it out of the project first, if you want that"));
        }
        Ok(self.project.is_none() && owners.is_empty())
    }

    /// Whether what's sent is kept in an encrypted project.
    async fn encrypts(&self) -> Result<bool, Error> {
        let Some(project) = &self.project else { return Ok(false) };
        Ok(self.calcifer.get::<VaultStatus>(&crate::calcifer_client::path(&["v1", "projects", project, "vault"])).await?.encrypted)
    }

    /// The package at `path` as local code from here: in a project, that project's (its copy and generation are the project's);
    /// outside any, the machine's, as a Hub package is (Paul 11-13: installed packages are machine-wide). The project, if any.
    pub(crate) async fn local_code(ctx: &'a Context, path: &Path) -> Result<(LocalCode, Option<String>), Error> {
        match crate::project::here(ctx).await? {
            Some(project) => Ok((Self::for_project(ctx, &project).await?.code(path).await?, Some(project))),
            None => Ok((Self::independent_code(ctx, path).await?, None)),
        }
    }

    /// Maintenance may stage code only after every actual source path is proven outside a project.
    pub(crate) async fn independent_code(ctx: &'a Context, path: &Path) -> Result<LocalCode, Error> {
        let plan = source_plan(path).await?;
        source_scope(ctx, &plan, CodeScope::Independent).await?;
        warn_left_out(plan.left());
        let path = std::fs::canonicalize(path).map_err(|error| unreadable(path, error))?;
        ctx.calcifer().await?.post("/v1/maintenance/source", &serde_json::json!({ "path": path }), None).await
    }

    /// No progress off a terminal; `said` says what it sent, once.
    pub(crate) fn quiet(self) -> Self {
        Self { quiet: true, ..self }
    }

    /// What it sent, in a line: `sent 2 files, 4.1 MiB`. None: nothing moved.
    pub(crate) fn said(&self) -> Option<String> {
        let (files, bytes) = (self.sent.0.load(Ordering::Relaxed), self.sent.1.load(Ordering::Relaxed));
        (files > 0).then(|| format!("sent {files} file{}, {}", if files == 1 { "" } else { "s" }, crate::util::bytes(bytes)))
    }

    fn memo(&self) -> PathBuf {
        self.ctx.home.cache_dir().join("independent-digests-v1")
    }

    /// The file at `path`, held by Calcifer: its digest.
    pub(crate) async fn file(&self, path: &Path) -> Result<Digest, Error> {
        // An exported project file keeps no global memo of its path.
        let independent = self.independent(path, false).await?;
        let mut progress = Sending::new(self.ctx, self.quiet);
        progress.line.phase("Checking file");
        let (at, memo) = (path.to_owned(), (self.project.is_none() && independent).then(|| self.memo()));
        let digest = tokio::task::spawn_blocking(move || api::digests::of(memo.as_deref(), &at))
            .await
            .map_err(|e| Error::internal("digest", e.to_string()))??;
        if api::digests::named_for(path).is_some_and(|saved| saved != digest) {
            let message = format!("{} is damaged: its bytes aren't the ones it was saved with.", path.display());
            return Err(Error::new(Kind::Validation, "input_damaged", message).remedy("Make it again, or put a sound copy of the file in its place.").next("cozy status --check-files"));
        }
        let length = std::fs::metadata(path)
            .map_err(|e| unreadable(path, e))?
            .len();
        progress.totals(1, length);
        self.bytes(path, digest, length, &mut progress).await?;
        Ok(digest)
    }

    /// The folder at `root`, each file and then its tree document held by Calcifer: the document's digest.
    pub(crate) async fn tree(&self, root: &Path) -> Result<Digest, Error> {
        let independent = self.independent(root, true).await?;
        let mut progress = Sending::new(self.ctx, self.quiet);
        progress.line.phase("Checking folder");
        let (at, memo) = (root.to_owned(), (self.project.is_none() && independent).then(|| self.memo()));
        let staged = tokio::task::spawn_blocking(move || api::stage::stage(&at, memo.as_deref()))
            .await
            .map_err(|e| Error::internal("stage", e.to_string()))??;
        let digest = Digest::of(&staged.document);
        let length = staged.document.len() as u64;
        progress.totals(
            staged.files.len() as u64 + 1,
            staged
                .files
                .iter()
                .map(|file| file.length)
                .sum::<u64>()
                .saturating_add(length),
        );
        for file in &staged.files {
            self.bytes(&file.path, file.digest, file.length, &mut progress)
                .await?;
        }
        progress.line.phase("Sending folder manifest");
        if self
            .calcifer
            .held_for(&digest, self.project.as_deref())
            .await?
            .is_some()
        {
            self.calcifer
                .put_part_for(
                    &digest,
                    staged.document.into(),
                    0,
                    length,
                    self.project.as_deref(),
                )
                .await?;
            progress.counts.bytes_moved = progress.counts.bytes_moved.saturating_add(length);
        }
        progress.finished(length);
        Ok(digest)
    }

    /// The package at `path` (a folder or a script) as local code: its tree, each file and then the document held by Calcifer
    /// (`api::code`). What never goes is said.
    pub(crate) async fn code(&self, path: &Path) -> Result<LocalCode, Error> {
        let Some(project) = self.project.as_deref() else {
            return Err(code_scope_refused());
        };
        let plan = source_plan(path).await?;
        source_scope(self.ctx, &plan, CodeScope::Project(project)).await?;
        warn_left_out(plan.left());
        let staged = tokio::task::spawn_blocking(move || plan.stage(None))
            .await.map_err(|error| Error::internal("stage", error.to_string()))??;
        self.prepared_code(staged).await
    }

    async fn prepared_code(&self, staged: api::code::Staged) -> Result<LocalCode, Error> {
        let mut progress = Sending::new(self.ctx, self.quiet);
        progress.line.phase("Checking local code");
        let code = staged.code();
        let length = staged.document.len() as u64;
        progress.totals(
            staged.files.len() as u64 + 1,
            staged
                .files
                .iter()
                .map(|file| file.length)
                .sum::<u64>()
                .saturating_add(length),
        );
        for file in &staged.files {
            self.bytes(&file.path, file.digest, file.length, &mut progress)
                .await?;
        }
        progress.line.phase("Sending code manifest");
        if self
            .calcifer
            .held_for(&code.tree, self.project.as_deref())
            .await?
            .is_some()
        {
            self.calcifer
                .put_part_for(
                    &code.tree,
                    staged.document.into(),
                    0,
                    length,
                    self.project.as_deref(),
                )
                .await?;
            progress.counts.bytes_moved = progress.counts.bytes_moved.saturating_add(length);
        }
        progress.finished(length);
        Ok(code)
    }

    /// `path`'s `length` bytes under `digest`, but what Calcifer holds of them, until Calcifer holds the file whole: another sender of
    /// the same file can hold ranges this one skipped and not finish them (cl-864).
    async fn bytes(
        &self,
        path: &Path,
        digest: Digest,
        length: u64,
        progress: &mut Sending,
    ) -> Result<(), Error> {
        progress.line.phase(&format!(
            "Sending {}",
            path.file_name().map(|name| name.to_string_lossy()).unwrap_or_default()
        ));
        let moved = progress.counts.bytes_moved;
        let answer = self.whole(path, digest, length, progress).await;
        let delta = progress.counts.bytes_moved.saturating_sub(moved);
        if delta > 0 {
            self.sent.0.fetch_add(1, Ordering::Relaxed);
            self.sent.1.fetch_add(delta, Ordering::Relaxed);
        }
        answer
    }

    async fn whole(&self, path: &Path, digest: Digest, length: u64, progress: &mut Sending) -> Result<(), Error> {
        for _ in 0..3 {
            let Some(held) = self
                .calcifer
                .held_for(&digest, self.project.as_deref())
                .await?
            else {
                progress.finished(length);
                return Ok(());
            };
            if self.missing(path, digest, length, &held, progress).await? {
                progress.finished(length);
                return Ok(());
            }
        }
        let said = format!(
            "Calcifer holds only part of {} after three sends",
            path.display()
        );
        Err(Error::new(Kind::Unavailable, "file_incomplete", said).next("cozy doctor"))
    }

    /// The bytes of `path` Calcifer doesn't hold (`held`), sent: whether that made the file whole.
    async fn missing(
        &self,
        path: &Path,
        digest: Digest,
        length: u64,
        held: &[(u64, u64)],
        progress: &mut Sending,
    ) -> Result<bool, Error> {
        if length == 0 {
            return self
                .calcifer
                .put_part_for(&digest, bytes::Bytes::new(), 0, 0, self.project.as_deref())
                .await;
        }
        let gaps = missing(held, length);
        let mut file_done = length - gaps.iter().map(|(start, end)| end - start).sum::<u64>();
        progress.position(file_done);
        let mut file = tokio::fs::File::open(path)
            .await
            .map_err(|e| unreadable(path, e))?;
        let mut whole = false;
        for (start, end) in gaps {
            let mut at = start;
            file.seek(SeekFrom::Start(at))
                .await
                .map_err(|e| unreadable(path, e))?;
            while at < end {
                let mut part = vec![0; (end - at).min(PART) as usize];
                file.read_exact(&mut part)
                    .await
                    .map_err(|e| unreadable(path, e))?;
                let n = part.len() as u64;
                whole = self
                    .calcifer
                    .put_part_for(&digest, part.into(), at, length, self.project.as_deref())
                    .await?;
                at += n;
                progress.counts.bytes_moved = progress.counts.bytes_moved.saturating_add(n);
                file_done += n;
                progress.position(file_done);
            }
        }
        Ok(whole)
    }

    /// `written` (relative to `base`, `~` this user's home) sent when it names a file here, or, `folders` and written as a path, a folder.
    async fn sent(&self, written: &str, base: &Path, folders: bool) -> Result<Option<(PathBuf, Sent)>, Error> {
        let key = path_key(written);
        if key.is_empty() || key.contains("://") || key.starts_with("sha256:") || key.contains('\n') || key.len() > 4096 {
            return Ok(None);
        }
        let path = spelled(key, base, &self.ctx.user_home);
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => Ok(Some((path.clone(), Sent::File(self.file(&path).await?)))),
            Ok(meta) if meta.is_dir() && folders && written_as_path(key) => Ok(Some((path.clone(), Sent::Tree(self.tree(&path).await?)))),
            _ => Ok(None),
        }
    }
}

#[derive(Clone, Copy)]
enum CodeScope<'a> { Independent, Project(&'a str) }

fn code_scope_refused() -> Error {
    Error::new(Kind::Forbidden, "project_source_scope", "This package source belongs to a Cozy project")
        .remedy("Run it from that project, or export a separate package copy before installing or publishing")
        .next("cozy run --help")
}

async fn source_plan(path: &Path) -> Result<api::code::SourcePlan, Error> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || api::code::plan(&path))
        .await.map_err(|error| Error::internal("stage", error.to_string()))?
}

/// Said before the code is read, whoever reads it: Calcifer, or this command.
fn warn_left_out(left: &[String]) {
    if !left.is_empty() { crate::output::warn(&format!("left out of the code it sends: {}", left.join(", "))); }
}

async fn source_scope(ctx: &Context, plan: &api::code::SourcePlan, scope: CodeScope<'_>) -> Result<(), Error> {
    let mut directories = BTreeSet::new();
    for path in plan.roots().chain(plan.files()) {
        let canonical = std::fs::canonicalize(path).map_err(|error| unreadable(path, error))?;
        let directory = if canonical.is_dir() { canonical } else {
            canonical.parent().ok_or_else(code_scope_refused)?.to_owned()
        };
        directories.insert(directory);
    }
    let client = ctx.calcifer().await?;
    for directory in directories {
        let directory = directory.to_str().ok_or_else(|| Error::new(Kind::Usage, "project_path", "The source path is not UTF-8"))?;
        let path = crate::calcifer_client::path(&["v1", "projects", directory, "address"]);
        let owner = match client.get::<Address>(&path).await {
            Ok(owner) => Some(owner),
            Err(error) if error.code == "project_not_found" => None,
            Err(error) => return Err(error),
        };
        if let Some(owner) = owner {
            match scope {
                CodeScope::Project(expected) if owner.id == expected => {},
                _ => return Err(code_scope_refused()),
            }
        }
    }
    Ok(())
}

/// The projects that a file/tree is from (by its path, an alias or any resolved source): an independent one must not
/// create a global digest memo or CAS copy from them. Tree enumeration hashes nothing.
async fn project_input(ctx: &Context, path: &Path, tree: bool) -> Result<Vec<VaultStatus>, Error> {
    let mut paths = vec![path.to_path_buf()];
    if tree {
        paths.extend(api::tree::walk(path, true)
            .map_err(|error| Error::new(Kind::Usage, "tree_unreadable", error.to_string()))?.into_values());
    }
    in_projects(ctx, paths).await
}

/// A remote build sends its source outside project storage. Even plain projects
/// require a separate checkout. Check the actual input paths before zipping.
pub(crate) async fn independent_build_sources(ctx: &Context, paths: impl Iterator<Item = PathBuf>) -> Result<(), Error> {
    if !in_projects(ctx, paths).await?.is_empty() {
        return Err(Error::new(Kind::Forbidden, "project_source_scope", "Remote build source belongs to a Cozy project")
            .remedy("Use a separate checkout outside any Cozy project"));
    }
    Ok(())
}

/// The projects that `paths` are in, as they're written and with their links followed.
async fn in_projects(ctx: &Context, paths: impl IntoIterator<Item = PathBuf>) -> Result<Vec<VaultStatus>, Error> {
    let mut directories = BTreeSet::new();
    for path in paths {
        for path in [std::path::absolute(&path).map_err(|error| unreadable(&path, error))?,
            std::fs::canonicalize(&path).map_err(|error| unreadable(&path, error))?] {
            let directory = if path.is_dir() { path } else { path.parent().ok_or_else(code_scope_refused)?.to_owned() };
            directories.insert(directory);
        }
    }
    let client = ctx.calcifer().await?;
    let mut found = vec![];
    for directory in directories {
        let directory = directory.to_str().ok_or_else(|| Error::new(Kind::Usage, "project_path", "The source path is not UTF-8"))?;
        let route = crate::calcifer_client::path(&["v1", "projects", directory, "vault"]);
        match client.get(&route).await {
            Ok(owner) => found.push(owner),
            Err(error) if error.code == "project_not_found" => {},
            Err(error) => return Err(error),
        }
    }
    Ok(found)
}

/// `raw`, when it is written as a path here: its file (a folder too, with `folders`) sent, `raw` its digest and `name` its name.
pub(crate) async fn held(ctx: &Context, raw: &mut String, name: &mut Option<String>, folders: bool) -> Result<(), Error> {
    if !written_as_path(raw) {
        return Ok(());
    }
    let cwd = std::env::current_dir().map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
    let path = spelled(raw, &cwd, &ctx.user_home);
    let sender = Sender::new(ctx).await?;
    let digest = match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() => sender.file(&path).await?,
        Ok(meta) if meta.is_dir() && folders => sender.tree(&path).await?,
        Ok(_) => return Err(Error::new(Kind::Validation, "model_file_refused", format!("{raw} is not one regular file"))),
        Err(e) => return Err(unreadable(&path, e)),
    };
    *name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    *raw = digest.to_string();
    Ok(())
}

/// The files and folders a request names by a path here, sent, by the key each is named under.
pub(crate) struct Paths<'s, 'a> {
    sender: &'s Sender<'a>,
    named: BTreeMap<String, (PathBuf, Sent)>,
}

impl<'s, 'a> Paths<'s, 'a> {
    pub(crate) fn new(sender: &'s Sender<'a>) -> Self {
        Self { sender, named: BTreeMap::new() }
    }

    /// `written`, as a request names it relative to `base`, sent when it names something here. A name that means another file
    /// than it did is refused: the request can carry one.
    pub(crate) async fn add(&mut self, written: &str, base: &Path, folders: bool, by: &str) -> Result<(), Error> {
        let key = path_key(written).to_owned();
        if api::ids::ArtifactRef::parse(&key).is_some() {
            return Ok(());
        }
        let Some((path, sent)) = self.sender.sent(written, base, folders).await? else { return Ok(()) };
        match self.named.get(&key) {
            Some((was, _)) if *was != path => Err(Error::new(
                Kind::Usage,
                "input_path_ambiguous",
                format!("{key} is {} here and {} in {by}", was.display(), path.display()),
            )
            .remedy("name one of them by a longer path")),
            _ => {
                self.named.insert(key, (path, sent));
                Ok(())
            }
        }
    }

    /// Every string in `value` that names something relative to `base`.
    pub(crate) async fn add_all(&mut self, value: &Value, base: &Path, by: &str) -> Result<(), Error> {
        let mut strings = vec![];
        collect(value, &mut strings);
        for text in strings {
            self.add(&text, base, true, by).await?;
        }
        Ok(())
    }

    pub(crate) fn file_digest(&self, written: &str) -> Option<Digest> {
        match self.named.get(path_key(written))?.1 {
            Sent::File(digest) => Some(digest),
            Sent::Tree(_) => None,
        }
    }

    pub(crate) fn sent(self) -> BTreeMap<String, Sent> {
        self.named.into_iter().map(|(key, (_, sent))| (key, sent)).collect()
    }
}

fn collect(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Array(values) => values.iter().for_each(|v| collect(v, out)),
        Value::Object(map) => map.values().for_each(|v| collect(v, out)),
        _ => {}
    }
}

fn unreadable(path: &Path, e: std::io::Error) -> Error {
    Error::new(Kind::Usage, "file_unreadable", format!("{}: {e}", path.display()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read as _, Write as _};

    /// Sent from outside any project, a package's owner reads what stays out of it, as from inside one. In a process of its own, whose
    /// stderr is what a person reads.
    #[tokio::test]
    async fn a_package_sent_from_outside_a_project_says_what_it_leaves_out() {
        let Some(dir) = std::env::var_os("COZY_LEFT_OUT_FIXTURE").map(PathBuf::from) else {
            let dir = tempfile::tempdir().unwrap();
            let ran = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "send::tests::a_package_sent_from_outside_a_project_says_what_it_leaves_out", "--nocapture"])
                .env("COZY_LEFT_OUT_FIXTURE", dir.path()).output().unwrap();
            let said = String::from_utf8_lossy(&ran.stderr);
            assert!(ran.status.success(), "{said}{}", String::from_utf8_lossy(&ran.stdout));
            assert!(said.contains("left out of the code it sends: templates/starter (a Cozy project)"), "{said}");
            return;
        };
        let package = dir.join("package");
        std::fs::create_dir_all(package.join("templates/starter")).unwrap();
        for (name, text) in [("cozy.toml", "[package]\nname = \"fixture\"\n"), ("templates/starter/project.db", "fixture"), ("templates/starter/prompt.txt", "needed")] {
            std::fs::write(package.join(name), text).unwrap();
        }
        // A Calcifer that finds no project there, and captures the source.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || for socket in listener.incoming() {
            let (mut socket, mut raw) = (socket.unwrap(), vec![0; 64 << 10]);
            let asked = socket.read(&mut raw).unwrap();
            let (status, body) = if raw[..asked].starts_with(b"POST /v1/maintenance/source ") {
                ("200 OK", serde_json::to_string(&LocalCode { tree: Digest::of(b"captured"), at: String::new() }).unwrap())
            } else {
                ("404 Not Found", serde_json::to_string(&api::error::Envelope { error: Error::new(Kind::NotFound, "project_not_found", "It isn't in a project.") }).unwrap())
            };
            write!(socket, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        });
        let loaded = api::config::Loaded { config: Default::default(), home: platform::paths::Home::under(&dir), user_home: dir.clone(), warnings: vec![] };
        let ctx = Context::new(false, false, false, loaded, crate::output::Term::detect()).with_calcifer(crate::calcifer_client::Client::for_test(&dir, address));
        assert_eq!(Sender::independent_code(&ctx, &package).await.unwrap().tree, Digest::of(b"captured"));
    }

    /// A Calcifer that knows two encrypted projects, `film` and `other`, and a plain one, `plain`, by a folder of theirs in `dir` or their
    /// id, and how many files it was sent.
    pub(crate) fn two_encrypted_and_a_plain_project(dir: &Path) -> (Context, std::sync::Arc<AtomicU64>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let sent = std::sync::Arc::new(AtomicU64::new(0));
        let puts = sent.clone();
        std::thread::spawn(move || for socket in listener.incoming() {
            let (mut socket, mut raw) = (socket.unwrap(), vec![0; 64 << 10]);
            let asked = socket.read(&mut raw).unwrap();
            let asked = String::from_utf8_lossy(&raw[..asked]).into_owned();
            let line = asked.lines().next().unwrap_or_default();
            // By a folder of it, or its id.
            let project = ["film", "plain", "other"].into_iter().find(|name| line.contains(&format!("%2F{name}/")) || line.contains(&format!("/projects/{name}/")));
            let (status, body) = match line {
                line if line.starts_with("PUT ") => { puts.fetch_add(1, Ordering::Relaxed); ("201 Created", json!({})) }
                line if line.contains("/vault ") && project.is_some() => {
                    let vault = json!({"encrypted": project != Some("plain"), "state": "unlocked", "path": "/", "idle_timeout_s": 0});
                    ("200 OK", vault)
                }
                line if line.starts_with("HEAD ") => ("404 Not Found", Value::Null),
                _ => ("404 Not Found", json!(api::error::Envelope { error: Error::new(Kind::NotFound, "project_not_found", "It isn't in a project.") })),
            };
            let body = if body.is_null() { String::new() } else { body.to_string() };
            write!(socket, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        });
        let loaded = api::config::Loaded { config: Default::default(), home: platform::paths::Home::under(dir), user_home: dir.to_owned(), warnings: vec![] };
        (Context::new(false, false, false, loaded, crate::output::Term::detect()).with_calcifer(crate::calcifer_client::Client::for_test(dir, address)), sent)
    }

    /// A file in an encrypted project goes to no place that keeps it unencrypted: not to what's kept for every project, nor to a plain
    /// project, also not through a link, or in a folder beside a plain project's.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_encrypted_projects_file_is_sent_only_where_it_stays_encrypted() {
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        for (name, link) in [("film/lora.safetensors", None), ("plain/lora.safetensors", None), ("link.safetensors", Some("film/lora.safetensors")), ("models/a/lora.safetensors", Some("film/lora.safetensors")), ("models/b/lora.safetensors", Some("plain/lora.safetensors"))] {
            std::fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
            match link {
                None => std::fs::write(dir.join(name), "weights").unwrap(),
                Some(to) => std::os::unix::fs::symlink(dir.join(to), dir.join(name)).unwrap(),
            }
        }
        let (ctx, sent) = two_encrypted_and_a_plain_project(&dir);
        for name in ["film/lora.safetensors", "link.safetensors", "film", "models"] {
            let refused = held(&ctx, &mut dir.join(name).to_str().unwrap().to_owned(), &mut None, true).await.unwrap_err();
            assert_eq!((refused.code.as_str(), sent.load(Ordering::Relaxed)), ("project_source_scope", 0), "{name}: {refused:?}");
        }
        let link = dir.join("link.safetensors");
        let refused = Sender::for_project(&ctx, "plain").await.unwrap().file(&link).await.unwrap_err();
        assert_eq!((refused.code.as_str(), sent.load(Ordering::Relaxed)), ("project_source_scope", 0), "{refused:?}");
        for project in ["film", "other"] {
            Sender::for_project(&ctx, project).await.unwrap().file(&link).await.unwrap();
        }
        let mut raw = dir.join("plain/lora.safetensors").to_str().unwrap().to_owned();
        held(&ctx, &mut raw, &mut None, true).await.unwrap();
        assert_eq!((raw, sent.load(Ordering::Relaxed)), (Digest::of(b"weights").to_string(), 3));
    }
}
