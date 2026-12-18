//! Native admission of genuinely project-independent package source.
//! A caller-supplied digest or LocalCode.at is never evidence of ownership.
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime},
};
use api::{code::LocalCode, error::{Error,Kind}, ids::Digest};
use axum::{Json, extract::State, http::HeaderMap};
use platform::{durable, paths::Home};
use rusqlite::{OptionalExtension as _,params};
use crate::api::{Api,Refusal};

pub(super) const TABLES: &str="CREATE TABLE IF NOT EXISTS maintenance_source_admissions(tree TEXT PRIMARY KEY) STRICT;";
static OWNERSHIP: std::sync::LazyLock<Arc<tokio::sync::RwLock<()>>> = std::sync::LazyLock::new(|| Arc::new(tokio::sync::RwLock::new(())));

/// Creation changes an unknown folder into a project. Serialize that boundary
/// against independent source capture before the first project marker is made:
/// a creation waits for a capture under way, and for another creation, never
/// refusing either (cl-973: two at once were refused as `source_capture_busy`).
pub(crate) async fn begin_project_creation() -> tokio::sync::OwnedRwLockWriteGuard<()> {
    Arc::clone(&OWNERSHIP).write_owned().await
}

#[derive(serde::Deserialize)]
pub(crate) struct Capture { path: PathBuf }

fn refused(code: &'static str) -> Refusal {
    Refusal(Error::new(Kind::Validation,code,"independent source admission could not verify the complete source ownership"))
}

fn independent(paths: &[PathBuf]) -> Result<(),Refusal> {
    for path in paths {
        if crate::project::source_project(path).map_err(Refusal)?.is_some() {
            return Err(refused("source_project_owned"));
        }
    }
    Ok(())
}

pub(crate) fn require(api: &Api, code: &LocalCode) -> Result<(),Error> {
    if Path::new(&code.at).is_absolute() || Path::new(&code.at).components().any(|part| !matches!(part,std::path::Component::Normal(_))) && !code.at.is_empty() {
        return Err(refused("source_scope_required").0);
    }
    let admitted=api.calcifer.maintenance_store().read(|conn| Ok(conn.query_row("SELECT tree FROM maintenance_source_admissions WHERE tree=?1",[code.tree.to_string()],|row|row.get::<_,String>(0)).optional()?.is_some()))
        .map_err(|_|refused("source_admission_unavailable").0)?;
    if !admitted { return Err(refused("source_scope_required").0); }
    Ok(())
}

/// Cache entrypoints without an Api still verify the controller's durable
/// independent-source admission before reading or materializing global code.
#[allow(dead_code)]
pub(crate) fn require_home(home:&platform::paths::Home, code:&LocalCode)->Result<(),Error> {
    if Path::new(&code.at).is_absolute() || (!code.at.is_empty() && Path::new(&code.at).components().any(|part|!matches!(part,std::path::Component::Normal(_)))) { return Err(refused("source_scope_required").0); }
    let conn=rusqlite::Connection::open_with_flags(home.calcifer().join("state.db"),rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY|rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX).map_err(|_|refused("source_admission_unavailable").0)?;
    let admitted=conn.query_row("SELECT EXISTS(SELECT 1 FROM maintenance_source_admissions WHERE tree=?1)",[code.tree.to_string()],|row|row.get::<_,bool>(0)).map_err(|_|refused("source_admission_unavailable").0)?;
    if admitted { Ok(()) } else { Err(refused("source_scope_required").0) }
}

const COPIES: usize = 64;
const UNUSED: Duration = Duration::from_secs(24 * 60 * 60);

fn copies(home: &Home) -> Result<PathBuf, Error> {
    crate::private_io::cache(
        crate::private_io::current().as_ref(),
        home.calcifer().join("code"),
        "code",
    )
}

fn hex_digest(digest: &Digest) -> String {
    digest.to_string().trim_start_matches("sha256:").to_owned()
}

fn copy_of(home: &Home, code: &LocalCode) -> Result<PathBuf, Error> {
    Ok(copies(home)?.join(hex_digest(&code.tree)))
}

fn materialize(
    home: &Home,
    tree: &Digest,
    members: &BTreeMap<String, api::tree::Member>,
    from: impl Fn(&Digest) -> Option<PathBuf>,
) -> Result<(), Error> {
    let root = copies(home)?;
    let dir = root.join(hex_digest(tree));
    let failed = |e: std::io::Error| Error::new(Kind::Validation, "code_unwritable", format!("{}: {e}", root.display()));
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let part = root.join(format!("{}.part-{}-{nanos}", hex_digest(tree), std::process::id()));
    durable::private_dir(&root)
        .map_err(|e| Error::new(Kind::Validation, "code_unwritable", format!("{}: {e}", root.display())))?;
    for (name, member) in members {
        let to = part.join("tree").join(name);
        let digest = format!("sha256:{}", member.sha256)
            .parse()
            .expect("a tree names sha256 hex");
        let source = from(&digest)
            .ok_or_else(|| Error::new(Kind::Validation, "code_unreadable", format!("Cozy no longer has the contents of {name}.")))?;
        fs::create_dir_all(to.parent().expect("a member's folder")).map_err(failed)?;
        fs::copy(source, &to).map_err(failed)?;
        mode(&to, member.executable).map_err(failed)?;
    }
    fs::create_dir_all(part.join("tree")).map_err(failed)?;
    match fs::rename(&part, &dir) {
        Ok(()) => {}
        Err(_) if dir.join("tree").is_dir() => {
            let _ = fs::remove_dir_all(&part);
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&part);
            return Err(failed(e));
        }
    }
    sweep(&root);
    Ok(())
}

#[cfg(unix)]
fn mode(path: &Path, executable: bool) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(
        path,
        fs::Permissions::from_mode(if executable { 0o700 } else { 0o600 }),
    )
}

#[cfg(not(unix))]
fn mode(_path: &Path, _executable: bool) -> std::io::Result<()> {
    Ok(())
}

fn sweep(root: &Path) {
    let mut kept: Vec<(SystemTime, PathBuf)> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    kept.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
    for (at, path) in kept.into_iter().skip(COPIES) {
        if at.elapsed().is_ok_and(|age| age > UNUSED) {
            let _ = fs::remove_dir_all(path);
        }
    }
}

pub(crate) async fn capture(State(api): State<Arc<Api>>, headers: HeaderMap, Json(ask): Json<Capture>) -> Result<Json<LocalCode>,Refusal> {
    if !crate::api::bearer(&headers).is_some_and(|token| api.admits(token)) {
        return Err(Refusal(Error::new(Kind::Credential,"native_holder_required","source capture requires this daemon's native holder")));
    }
    if !ask.path.is_absolute() { return Err(refused("source_absolute_required")); }
    let ownership = Arc::clone(&OWNERSHIP).read_owned().await;
    let path = ask.path;
    let code = tokio::task::spawn_blocking(move || -> Result<LocalCode, Refusal> {
        let _ownership = ownership;
        let plan = api::code::plan(&path).map_err(Refusal)?;
        // Check every actual package/dependency root, including empty dependencies,
        // and every file's parent before hashing, digest memo, staging or global writes.
        let mut paths: Vec<_> = plan.roots().map(Path::to_owned).collect();
        paths.extend(plan.files().map(|file| file.parent().unwrap_or(file).to_owned()));
        paths.sort();
        paths.dedup();
        independent(&paths)?;
        let staged = plan.stage(None).map_err(Refusal)?;
        let code = staged.code();
        let members = api::tree::parse(&staged.document).map_err(|_| refused("source_snapshot_changed"))?;
        let mut captured = HashMap::new();
        for file in &staged.files {
            let path = std::fs::canonicalize(&file.path).map_err(|_| refused("source_snapshot_changed"))?;
            if path != file.path { return Err(refused("source_snapshot_changed")); }
            let bytes = std::fs::read(&path).map_err(|_| refused("source_snapshot_changed"))?;
            if bytes.len() as u64 != file.length || Digest::of(&bytes) != file.digest { return Err(refused("source_snapshot_changed")); }
            captured.insert(file.digest, bytes);
        }
        independent(&paths)?;
        // Hash the captured snapshot's independent tree document again; every leaf is
        // matched to the exact captured bytes before any durable global registration.
        if Digest::of(&staged.document) != code.tree || members.values().any(|member| {
            let Ok(digest) = format!("sha256:{}", member.sha256).parse::<Digest>() else { return true; };
            captured.get(&digest).is_none_or(|bytes| bytes.len() as u64 != member.length || Digest::of(bytes) != digest)
        }) { return Err(refused("source_snapshot_changed")); }
        let home = api.machines.hubs.home();
        let temporary = tempfile::Builder::new().prefix("maintenance-source-").tempdir_in(home.calcifer()).map_err(|_| refused("source_capture_unavailable"))?;
        let mut files = HashMap::new();
        for (digest, bytes) in captured {
            let path = temporary.path().join(hex::encode(digest.bytes()));
            let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).map_err(|_| refused("source_capture_unavailable"))?;
            file.write_all(&bytes).and_then(|()| file.sync_all()).map_err(|_| refused("source_capture_unavailable"))?;
            files.insert(digest, path);
        }
        materialize(home, &code.tree, &members, |digest| files.get(digest).cloned()).map_err(Refusal)?;
        let copied = copy_of(home, &code).map_err(Refusal)?.join("tree");
        for (name, member) in &members {
            let path = copied.join(name);
            let meta = std::fs::symlink_metadata(&path).map_err(|_| refused("source_snapshot_changed"))?;
            if !meta.is_file() { return Err(refused("source_snapshot_changed")); }
            let bytes = std::fs::read(&path).map_err(|_| refused("source_snapshot_changed"))?;
            if bytes.len() as u64 != member.length || hex::encode(Digest::of(&bytes).bytes()) != member.sha256 { return Err(refused("source_snapshot_changed")); }
        }
        api.calcifer.maintenance_store().write(|tx| { tx.execute("INSERT OR IGNORE INTO maintenance_source_admissions(tree) VALUES(?1)", params![code.tree.to_string()])?; Ok(()) })
            .map_err(|_| refused("source_admission_unavailable"))?;
        Ok(code)
    })
    .await
    .map_err(|_| refused("source_capture_unavailable"))??;
    Ok(Json(code))
}
