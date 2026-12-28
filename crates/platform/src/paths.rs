//! Where things live (design §7). Locations only: the caller's config resolves the user's home
//! and hands it in, and nothing here reads the environment.
#![allow(unsafe_code)]
use crate::{Result, durable};
use std::path::{Path, PathBuf};

/// The `~/.cozy` home: `%USERPROFILE%\.cozy` on Windows, the same layout on every OS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Home {
    root: PathBuf,
    explicit_root: bool,
}

/// Alias for [`Home`], exposing Cozy's persistent, runtime (`$XDG_RUNTIME_DIR/cozy` / `run/`),
/// and cache (`~/.cache/cozy` / `cache/`) directory layout.
pub type CozyDirs = Home;

impl Home {
    /// The home at `.cozy` in `user_home`.
    pub fn under(user_home: &Path) -> Self {
        Self {
            root: user_home.join(".cozy"),
            explicit_root: false,
        }
    }

    /// A root the config or `COZY_HOME` names instead.
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            explicit_root: true,
        }
    }

    /// Whether this home was explicitly specified (`--home` / `COZY_HOME`) rather than derived
    /// from `<user_home>/.cozy`.
    pub fn is_explicit(&self) -> bool {
        self.explicit_root
    }

    /// Creates the root, private to this user: it holds keys, tokens and run payloads.
    pub fn open(&self) -> Result<()> {
        durable::private_dir(&self.root)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Whether this home is the OS login user's default `~/.cozy` and not explicitly overridden.
    /// Isolated homes (tests, CI sandboxes, explicit `--home` / `COZY_HOME`) keep runtime and
    /// cache state under `<root>/run` and `<root>/cache` for 100% isolation.
    fn uses_os_dirs(&self) -> bool {
        if self.explicit_root {
            return false;
        }
        let Some(login) = login_home() else {
            return false;
        };
        let default_root = login.join(".cozy");
        canonical_or_parent(&self.root) == canonical_or_parent(&default_root)
    }

    /// Ephemeral runtime directory for daemon locks (`calcifer*.lock`, `calcifer.lock.holder`) and
    /// live detached vault mount records/sockets (`vault-mounts/`):
    /// - Isolated / explicit `COZY_HOME`: `<root>/run`
    /// - Default Linux login home: `$XDG_RUNTIME_DIR/cozy` (0700, fallback `<root>/run` if unset or
    ///   unwritable)
    /// - Default macOS/Windows login home: `<root>/run`
    pub fn runtime_dir(&self) -> PathBuf {
        #[cfg(target_os = "linux")]
        if self.uses_os_dirs()
            && let Some(dir) = linux_xdg_runtime_dir()
        {
            return dir;
        }
        self.root.join("run")
    }

    /// Regenerable cache directory (`kept-*.json`, `update-offer.json`, `logs/`, `tmp/`, digests,
    /// clips):
    /// - Isolated / explicit `COZY_HOME`: `<root>/cache`
    /// - Default login home: `$XDG_CACHE_HOME/cozy` / `~/.cache/cozy` on Linux,
    ///   `~/Library/Caches/cozy` on macOS, `%LOCALAPPDATA%\cozy\cache` on Windows (fallback
    ///   `<root>/cache`).
    pub fn cache_dir(&self) -> PathBuf {
        if self.uses_os_dirs()
            && let Some(dir) = cache()
        {
            return dir;
        }
        self.root.join("cache")
    }

    /// Regenerable service logs directory (`<cache_dir>/logs`).
    pub fn logs_dir(&self) -> PathBuf {
        self.cache_dir().join("logs")
    }

    /// Regenerable temporary staging directory (`<cache_dir>/tmp`).
    pub fn tmp_dir(&self) -> PathBuf {
        self.cache_dir().join("tmp")
    }

    /// Cached release update-offer state (`<cache_dir>/update-offer.json`).
    pub fn update_offer(&self) -> PathBuf {
        self.cache_dir().join("update-offer.json")
    }

    /// Canonical installer binary path: `<user_home>/.local/bin/cozy` for a standard `<user_home>/.cozy`
    /// home (matching `cargo-dist`), staying inside `<COZY_HOME>/bin/cozy` when `COZY_HOME` /
    /// [`Home::at`] overrides the home root.
    pub fn binary(&self) -> PathBuf {
        if !self.explicit_root
            && let Some(user_home) = self.root.parent()
        {
            return user_home.join(".local").join("bin").join(exe("cozy"));
        }
        self.root.join("bin").join(exe("cozy"))
    }

    /// The path of the installed `cozy`, which Calcifer and the machine run, wherever its
    /// installer put it.
    pub fn installed(&self) -> PathBuf {
        self.root.join("installed")
    }

    /// The installed `cozy` as a file that is there: the one `installed` records, else the
    /// canonical installer `binary`.
    pub fn launcher(&self) -> Option<PathBuf> {
        let recorded = std::fs::read_to_string(self.installed())
            .ok()
            .map(|text| PathBuf::from(text.trim_end()))
            .filter(|path| path.is_file());
        recorded.or_else(|| {
            let canonical = self.binary();
            canonical.is_file().then_some(canonical)
        })
    }

    /// Directory reserved strictly for native GPU sidecars (`~/.cozy/sidecars`).
    pub fn sidecars(&self) -> PathBuf {
        self.root.join("sidecars")
    }

    /// Versioned directory reserved strictly for native GPU sidecars (`~/.cozy/sidecars/v<ver>`).
    pub fn sidecars_versioned(&self, version: &str) -> PathBuf {
        self.sidecars()
            .join(format!("v{}", version.trim_start_matches('v')))
    }

    /// NVIDIA's libraries, one copy for every version of Cozy here: each package in a folder named by its digest (cr-583).
    pub fn cuda_runtimes(&self) -> PathBuf {
        self.sidecars().join("cuda-runtime")
    }

    pub fn config(&self) -> PathBuf {
        self.root.join("config.toml")
    }

    pub fn keys(&self) -> PathBuf {
        self.root.join("keys")
    }

    /// Per-rental SSH known_hosts directory (`~/.cozy/ssh`).
    pub fn ssh(&self) -> PathBuf {
        self.root.join("ssh")
    }

    /// One rental's SSH known_hosts file (`~/.cozy/ssh/<rental_id>.known_hosts`).
    pub fn ssh_known_hosts(&self, rental_id: &str) -> PathBuf {
        self.ssh().join(format!("{rental_id}.known_hosts"))
    }

    /// This controller's ML-DSA-65 signer for this computer's own machine only (never leaves the computer).
    pub fn owner_key(&self) -> PathBuf {
        self.keys().join("owner.pem")
    }

    /// Public verifying half of [`Self::owner_key`] (unpadded base64url of the raw 1952-byte ML-DSA-65 public key).
    pub fn owner_public_key(&self) -> PathBuf {
        self.keys().join("owner.pub")
    }

    /// Directory of per-peer link signing keys (`~/.cozy/keys/links`).
    pub fn links_dir(&self) -> PathBuf {
        self.keys().join("links")
    }

    /// Dedicated ML-DSA-65 link key for one paired peer machine, keyed by its pinned TLS leaf SHA-256 hex.
    pub fn link_key(&self, fingerprint: &[u8; 32]) -> PathBuf {
        let mut hex = String::with_capacity(64);
        for byte in fingerprint {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
        }
        self.links_dir().join(format!("{hex}.pem"))
    }

    /// One rental's key (PKCS#8 PEM, 0600), named by the name it was asked under: a single path
    /// component.
    pub fn rental_key(&self, name: &str) -> PathBuf {
        self.keys().join(format!("rental-{name}.pem"))
    }

    /// Directory of per-(Hub, region) portable 512-bit regional volume keys (`~/.cozy/keys/volumes`,
    /// mode 0700; each file 0600, Option #1 user-held key). Kept separate from `rental-*.pem` so
    /// orphan rental key pruning can never delete persistent regional volume keys.
    pub fn volumes_dir(&self) -> PathBuf {
        self.keys().join("volumes")
    }

    pub fn calcifer(&self) -> PathBuf {
        self.root.join("calcifer")
    }

    /// The closed service-health record (`<cache_dir>/logs/health.log`); legacy mixed logs are
    /// never served as health.
    pub fn calcifer_health(&self) -> PathBuf {
        self.logs_dir().join("health.log")
    }

    pub fn calcifer_log(&self) -> PathBuf {
        self.logs_dir().join("calcifer.log")
    }

    /// Primary Calcifer instance lock (`<runtime_dir>/calcifer.lock`; holder at
    /// `<runtime_dir>/calcifer.lock.holder`).
    pub fn calcifer_lock(&self) -> PathBuf {
        self.runtime_dir().join("calcifer.lock")
    }

    /// Serializes concurrent CLI Calcifer starts (`<runtime_dir>/calcifer-start.lock`).
    pub fn calcifer_start_lock(&self) -> PathBuf {
        self.runtime_dir().join("calcifer-start.lock")
    }

    /// Serializes Calcifer port switches (`<runtime_dir>/calcifer-port.lock`).
    pub fn calcifer_port_lock(&self) -> PathBuf {
        self.runtime_dir().join("calcifer-port.lock")
    }

    /// Startup refusal handoff written when Calcifer fails to boot (`<runtime_dir>/refused.json`).
    pub fn calcifer_refused(&self) -> PathBuf {
        self.runtime_dir().join("refused.json")
    }

    /// Live detached vault mount records (socket path, birth, deadlines, auth token; no keys)
    /// under `<runtime_dir>/vault-mounts`.
    pub fn vault_mounts(&self) -> PathBuf {
        self.runtime_dir().join("vault-mounts")
    }

    /// Where open encrypted projects are readable, each in a folder of its own ([`VAULT_VIEWS`]), made private to this user. Never in
    /// a project's folder, and for this user's own `~/.cozy` not in the home folder either: a copy of one holds nothing readable.
    /// - Linux: beside `vault-mounts` under `$XDG_RUNTIME_DIR`; without one, in this user's private folder in `/tmp`.
    /// - macOS: in this user's cache folder outside the home folder. Never a temporary one, which macOS empties of what wasn't read for
    ///   some days: a view there is a volume of its own, with the project's files.
    /// - Windows, whose views are drives, and an isolated home: in `runtime_dir()`.
    ///
    /// Its path has no link in it, so that a view is called what the mount table and `/proc` call it.
    pub fn vault_views(&self) -> crate::Result<PathBuf> {
        let runtime = self.runtime_dir();
        #[cfg(unix)]
        let runtime = match self.uses_os_dirs() && runtime.starts_with(&self.root) {
            true => own_outside_home()?,
            false => runtime,
        };
        let views = runtime.join(VAULT_VIEWS);
        durable::private_dir(&views)?;
        durable::canonical(&views)
    }

    /// Engine's state, identity and logs when this computer is a machine.
    pub fn machine(&self) -> PathBuf {
        self.root.join("machine")
    }

    /// Service definitions this home installed, and on Windows the birth of each one it started.
    pub(crate) fn services(&self) -> PathBuf {
        self.root.join("services")
    }

    /// Tools cozy fetched for this computer's own use on first need, never bundled.
    pub fn tools(&self) -> PathBuf {
        self.root.join("tools")
    }

    /// Locally installed `.wasm` packages, content-addressed under `<sha256>/` with `installed.json`.
    pub fn packages(&self) -> PathBuf {
        self.root.join("packages")
    }
}

/// The folder of [`Home::vault_views`], by whose name a path in a view is known once the view is gone.
pub const VAULT_VIEWS: &str = "cozy-vault-views";

/// A folder of this user's own that isn't in the home folder and isn't emptied by age.
#[cfg(target_os = "macos")]
fn own_outside_home() -> crate::Result<PathBuf> {
    use std::os::unix::ffi::OsStringExt as _;
    let mut path = vec![0u8; libc::PATH_MAX as usize];
    // SAFETY: the call writes at most the buffer's length, NUL included, and answers the length it needs.
    let length = unsafe { libc::confstr(libc::_CS_DARWIN_USER_CACHE_DIR, path.as_mut_ptr().cast(), path.len()) };
    if length == 0 || length > path.len() {
        return Err(crate::Error::Os { op: "find this user's cache folder", source: std::io::Error::last_os_error() });
    }
    path.truncate(length - 1);
    Ok(PathBuf::from(std::ffi::OsString::from_vec(path)).join("cozy"))
}
#[cfg(all(unix, not(target_os = "macos")))]
fn own_outside_home() -> crate::Result<PathBuf> { durable::own_tmp() }

/// A program's file name on this OS.
pub fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// This OS user's own home, from the account database (never the environment): `pw_dir` on
/// Unix, the profile directory on Windows. `None` when it cannot be read.
pub fn login_home() -> Option<PathBuf> {
    login::home()
}

/// cozy's cache for this OS user, where the platform keeps regenerable files (never `/tmp`, which
/// is RAM on many systems and emptied at boot): `$XDG_CACHE_HOME/cozy` (default `~/.cache/cozy`)
/// on Linux, `~/Library/Caches/cozy` on macOS, `%LOCALAPPDATA%\\cozy\\cache` on Windows. What is in
/// it is cozy's to prune, and the OS may clear it.
pub fn cache() -> Option<PathBuf> {
    let absolute = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|path| path.is_absolute());
    if cfg!(windows) {
        return absolute("LOCALAPPDATA").map(|dir| dir.join("cozy").join("cache"));
    }
    if cfg!(target_os = "macos") {
        return login_home().map(|home| home.join("Library").join("Caches").join("cozy"));
    }
    absolute("XDG_CACHE_HOME").or_else(|| Some(login_home()?.join(".cache"))).map(|dir| dir.join("cozy"))
}

/// Canonicalizes `path`, or its parent + leaf when `path` does not exist yet.
fn canonical_or_parent(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| {
        path.parent()
            .and_then(|parent| std::fs::canonicalize(parent).ok())
            .and_then(|parent| Some(parent.join(path.file_name()?)))
            .unwrap_or_else(|| path.to_path_buf())
    })
}

/// Validates `$XDG_RUNTIME_DIR` on Linux (absolute, real directory, owned by euid, strict owner-only
/// mode `0700` with no group/other bits, writable filesystem) and returns `$XDG_RUNTIME_DIR/cozy`
/// when safe to use. Fails closed on any metadata or `statvfs` error.
#[cfg(target_os = "linux")]
fn linux_xdg_runtime_dir() -> Option<PathBuf> {
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
    let xdg = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())?;
    let euid = rustix::process::geteuid().as_raw();
    let meta = std::fs::metadata(&xdg).ok()?;
    let mode = meta.permissions().mode();
    if !meta.is_dir()
        || meta.uid() != euid
        || (mode & 0o700) != 0o700
        || (mode & 0o077) != 0
        || !rustix::fs::statvfs(&xdg)
            .is_ok_and(|stat| !stat.f_flag.contains(rustix::fs::StatVfsMountFlags::RDONLY))
    {
        return None;
    }
    let cozy = xdg.join("cozy");
    if let Ok(cozy_meta) = std::fs::symlink_metadata(&cozy) {
        let cozy_mode = cozy_meta.permissions().mode();
        if cozy_meta.file_type().is_symlink()
            || !cozy_meta.is_dir()
            || cozy_meta.uid() != euid
            || (cozy_mode & 0o700) != 0o700
            || (cozy_mode & 0o077) != 0
        {
            return None;
        }
    }
    Some(cozy)
}

/// Whether `user_home` is this OS user's own home.
pub(crate) fn is_login_home(user_home: &Path) -> bool {
    let canonical =
        |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    login_home().is_some_and(|login| canonical(&login) == canonical(user_home))
}

#[cfg(unix)]
mod login {
    use std::{ffi::CStr, os::unix::ffi::OsStrExt, path::PathBuf};

    pub(super) fn home() -> Option<PathBuf> {
        let mut buffer = vec![0u8; 16 << 10];
        // SAFETY: plain-old-data the call fills.
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let mut found: *mut libc::passwd = std::ptr::null_mut();
        let uid = rustix::process::geteuid().as_raw();
        // SAFETY: the entry, buffer and result outlive the call.
        let read = unsafe {
            libc::getpwuid_r(
                uid,
                &mut entry,
                buffer.as_mut_ptr().cast(),
                buffer.len(),
                &mut found,
            )
        };
        if read != 0 || found.is_null() || entry.pw_dir.is_null() {
            return None;
        }
        // SAFETY: a NUL-terminated string inside the buffer the call filled.
        let dir = unsafe { CStr::from_ptr(entry.pw_dir) };
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(dir.to_bytes())))
    }
}

#[cfg(windows)]
mod login {
    use std::{
        os::windows::{
            ffi::OsStringExt,
            io::{FromRawHandle, OwnedHandle},
        },
        path::PathBuf,
    };
    use windows_sys::Win32::{
        Security::TOKEN_QUERY,
        System::Threading::{GetCurrentProcess, OpenProcessToken},
        UI::Shell::GetUserProfileDirectoryW,
    };

    pub(super) fn home() -> Option<PathBuf> {
        let mut token = std::ptr::null_mut();
        // SAFETY: this process's pseudo-handle and a writable token handle.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return None;
        }
        // SAFETY: a new handle that is now ours.
        let token = unsafe { OwnedHandle::from_raw_handle(token) };
        let mut size = 0u32;
        // SAFETY: a size query: no buffer.
        unsafe {
            GetUserProfileDirectoryW(
                std::os::windows::io::AsRawHandle::as_raw_handle(&token),
                std::ptr::null_mut(),
                &mut size,
            )
        };
        let mut wide = vec![0u16; size as usize];
        // SAFETY: a buffer of `size` wide characters.
        if unsafe {
            GetUserProfileDirectoryW(
                std::os::windows::io::AsRawHandle::as_raw_handle(&token),
                wide.as_mut_ptr(),
                &mut size,
            )
        } == 0
        {
            return None;
        }
        let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
        Some(PathBuf::from(std::ffi::OsString::from_wide(&wide[..len])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cozy-platform-paths-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn isolated_home_keeps_runtime_and_cache_under_root() {
        let dir = scratch_dir("isolated");
        let home: CozyDirs = Home::under(&dir);
        assert_eq!(home.root(), dir.join(".cozy"));
        assert_eq!(home.runtime_dir(), dir.join(".cozy/run"));
        assert_eq!(home.cache_dir(), dir.join(".cozy/cache"));
        assert_eq!(home.logs_dir(), dir.join(".cozy/cache/logs"));
        assert_eq!(home.tmp_dir(), dir.join(".cozy/cache/tmp"));
        assert_eq!(home.calcifer_lock(), dir.join(".cozy/run/calcifer.lock"));
        assert_eq!(
            home.calcifer_start_lock(),
            dir.join(".cozy/run/calcifer-start.lock")
        );
        assert_eq!(
            home.calcifer_port_lock(),
            dir.join(".cozy/run/calcifer-port.lock")
        );
        assert_eq!(home.vault_mounts(), dir.join(".cozy/run/vault-mounts"));
        assert_eq!(home.vault_views().unwrap(), durable::canonical(&dir).unwrap().join(".cozy/run/cozy-vault-views"));
        assert_eq!(
            home.calcifer_health(),
            dir.join(".cozy/cache/logs/health.log")
        );
        assert_eq!(
            home.update_offer(),
            dir.join(".cozy/cache/update-offer.json")
        );
        assert_eq!(home.binary(), dir.join(".local/bin").join(exe("cozy")));
        assert_eq!(
            home.sidecars_versioned("0.29.0"),
            dir.join(".cozy/sidecars/v0.29.0")
        );
        assert_eq!(
            home.sidecars_versioned("v0.29.0"),
            dir.join(".cozy/sidecars/v0.29.0")
        );
        assert_eq!(
            home.ssh_known_hosts("r-123"),
            dir.join(".cozy/ssh/r-123.known_hosts")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn launcher_prefers_recorded_then_canonical_binary() {
        let dir = scratch_dir("launcher");
        let home = Home::under(&dir);
        let canonical = home.binary();
        std::fs::create_dir_all(canonical.parent().unwrap()).unwrap();
        std::fs::write(&canonical, b"new").unwrap();
        assert_eq!(home.launcher().as_deref(), Some(canonical.as_path()));

        // A custom recorded path (e.g. Homebrew or dev binary) is preserved as-is.
        let custom = dir.join("homebrew/bin").join(exe("cozy"));
        std::fs::create_dir_all(custom.parent().unwrap()).unwrap();
        std::fs::write(&custom, b"brew").unwrap();
        std::fs::create_dir_all(home.installed().parent().unwrap()).unwrap();
        std::fs::write(home.installed(), custom.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(home.launcher().as_deref(), Some(custom.as_path()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_cozy_home_stays_inside_root_even_when_named_dot_cozy() {
        let dir = scratch_dir("explicit-cozy-home");
        let explicit = Home::at(dir.join(".cozy"));
        assert_eq!(explicit.binary(), dir.join(".cozy/bin").join(exe("cozy")));
        assert_eq!(explicit.runtime_dir(), dir.join(".cozy/run"));
        assert_eq!(explicit.cache_dir(), dir.join(".cozy/cache"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
