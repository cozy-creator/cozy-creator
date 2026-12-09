//! TensorFS-owned default Store location.
//!
//! Core Store operations remain explicit-root. This resolver exists for user-facing entrypoints
//! and never consults another product's home or configuration.
//!
//! A root the operator NAMED — a positional argument or `TENSORFS_HOME` — is a place they asked
//! for. `$HOME/.cache/tensorfs` is a guess, so it is only ever OPENED: no command conjures a Store
//! there, and nothing creates a Store in whatever directory a process happens to be run from
//! (tfs-053). Creation stays with the verbs that say so, `tfs store init` and `tfs store ensure`,
//! over a root that was named.

use std::path::{Path, PathBuf};

use crate::err::{refuse, Code, Result};

pub(crate) const ENV: &str = "TENSORFS_HOME";

/// Where a resolved root came from. `Named` roots were asked for; `Fallback` is a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    Named,
    Fallback,
}

/// Resolve an optional caller-supplied Store root.
///
/// Precedence is explicit argument, `TENSORFS_HOME`, `$HOME/.cache/tensorfs`, then on Windows
/// `%USERPROFILE%\.cache\tensorfs` and `%LOCALAPPDATA%\tensorfs\cache`. This answers WHERE
/// a Store would live; it neither requires nor creates one. `tfs home` prints exactly this.
pub fn resolve(explicit: Option<&Path>) -> Result<PathBuf> {
    Ok(resolve_env(explicit)?.0)
}

fn resolve_env(explicit: Option<&Path>) -> Result<(PathBuf, Origin)> {
    #[cfg(windows)]
    let (user_profile, local_app_data) = (
        std::env::var_os("USERPROFILE").map(PathBuf::from),
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
    );
    #[cfg(not(windows))]
    let (user_profile, local_app_data): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    resolve_values(
        explicit,
        std::env::var_os(ENV).map(PathBuf::from).as_deref(),
        std::env::var_os("HOME").map(PathBuf::from).as_deref(),
        user_profile.as_deref(),
        local_app_data.as_deref(),
    )
}

fn resolve_values(
    explicit: Option<&Path>,
    tensorfs_home: Option<&Path>,
    user_home: Option<&Path>,
    user_profile: Option<&Path>,
    local_app_data: Option<&Path>,
) -> Result<(PathBuf, Origin)> {
    if let Some(root) = explicit {
        return Ok((nonempty("explicit TensorFS root", root)?, Origin::Named));
    }
    if let Some(root) = tensorfs_home {
        return Ok((nonempty(ENV, root)?, Origin::Named));
    }
    if let Some(root) = user_home.filter(|p| !p.as_os_str().is_empty()) {
        return Ok((root.join(".cache").join("tensorfs"), Origin::Fallback));
    }
    if let Some(root) = user_profile.filter(|p| !p.as_os_str().is_empty()) {
        return Ok((root.join(".cache").join("tensorfs"), Origin::Fallback));
    }
    if let Some(root) = local_app_data.filter(|p| !p.as_os_str().is_empty()) {
        return Ok((root.join("tensorfs").join("cache"), Origin::Fallback));
    }
    refuse(
        Code::IO_FAILED,
        "TensorFS root is absent: pass one explicitly, set TENSORFS_HOME, or set HOME/USERPROFILE/LOCALAPPDATA",
    )
}

fn nonempty(source: &str, root: &Path) -> Result<PathBuf> {
    if root.as_os_str().is_empty() {
        return refuse(Code::IO_FAILED, format!("{source} is empty"));
    }
    Ok(root.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_values_precedence_and_windows_fallbacks() {
        let p = Path::new;
        // Explicit > TENSORFS_HOME > HOME > USERPROFILE > LOCALAPPDATA.
        assert_eq!(
            resolve_values(Some(p("/explicit")), Some(p("/env")), Some(p("/home")), Some(p("/prof")), Some(p("/local"))).unwrap(),
            (PathBuf::from("/explicit"), Origin::Named)
        );
        assert_eq!(
            resolve_values(None, Some(p("/env")), Some(p("/home")), Some(p("/prof")), Some(p("/local"))).unwrap(),
            (PathBuf::from("/env"), Origin::Named)
        );
        assert_eq!(
            resolve_values(None, None, Some(p("/home")), Some(p("/prof")), Some(p("/local"))).unwrap(),
            (PathBuf::from("/home/.cache/tensorfs"), Origin::Fallback)
        );
        assert_eq!(
            resolve_values(None, None, None, Some(p("C:/Users/alice")), Some(p("C:/Users/alice/AppData/Local"))).unwrap(),
            (PathBuf::from("C:/Users/alice/.cache/tensorfs"), Origin::Fallback)
        );
        assert_eq!(
            resolve_values(None, None, Some(p("")), Some(p("")), Some(p("C:/Users/alice/AppData/Local"))).unwrap(),
            (PathBuf::from("C:/Users/alice/AppData/Local/tensorfs/cache"), Origin::Fallback)
        );
        assert!(resolve_values(None, None, None, None, None).is_err());
    }
}
