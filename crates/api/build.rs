//! `COZY_COMMIT`: the commit this build is from, which `machine show` reports. A build input
//! `COZY_COMMIT` wins (a container build without the repository), then git's HEAD, then CI's
//! `GITHUB_SHA`. `COZY_VERSION`: the version every part of cozy says (cl-976), the workspace's,
//! stamped with a monotonic SemVer RC prerelease (`0.29.0-rc.<N>+g1a2b3c4d`) when `CARGO_PKG_VERSION`
//! ends with `-dev` and `COZY_RC_NUMBER` (or an exact `v<x.y.z>-rc.<N>` git tag) is present,
//! else the open RC's dev version with its commit (`0.29.0-dev+g1a2b3c4d`).
use std::{path::Path, process::Command};

fn parse_positive_rc_number(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('0')
        || !trimmed.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn exact_git_rc_number(
    base_version: &str,
    commit: &str,
    git: &impl Fn(&[&str]) -> Option<String>,
) -> Option<u64> {
    let prefix = format!("v{base_version}-rc.");
    let target = if commit != "unknown" { commit } else { "HEAD" };
    // `git tag --points-at` lists every tag on the commit (unlike `git describe --exact-match`,
    // which may return the moving `rc-X.Y.Z` tag instead of `vX.Y.Z-rc.<N>`).
    let tags = git(&["tag", "--points-at", target])?;
    tags.lines()
        .filter_map(|line| line.trim().strip_prefix(&prefix))
        .filter_map(parse_positive_rc_number)
        .max()
}

fn main() {
    // Any owner: a container build reads a checkout mounted from another user.
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(["-c", "safe.directory=*"])
            .args(args)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    // Rebuilt when HEAD or tags move: HEAD, the branch it names, packed refs, and loose tags.
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD", "packed-refs", "refs/tags"]
        .into_iter()
        .chain(branch.as_deref())
    {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            // Packed branches have no loose ref file. A missing watched input rebuilds
            // every time, so watch its existing ancestor for a newly written ref.
            let path = Path::new(&path);
            let watched = path
                .ancestors()
                .find(|candidate| candidate.exists())
                .unwrap_or(path);
            println!("cargo:rerun-if-changed={}", watched.display());
        }
    }
    println!("cargo:rerun-if-env-changed=COZY_COMMIT");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
    println!("cargo:rerun-if-env-changed=COZY_RC_NUMBER");
    let commit = std::env::var("COZY_COMMIT")
        .ok()
        .filter(|c| !c.is_empty())
        .or_else(|| git(&["rev-parse", "HEAD"]))
        .or_else(|| std::env::var("GITHUB_SHA").ok())
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=COZY_COMMIT={commit}");
    // A release, or one dev-build.yaml stamped already (`0.25.0+dev.g1a2b3c4d`), stays as it is.
    let pkg_version = std::env::var("CARGO_PKG_VERSION").expect("cargo sets it");
    let version = if let Some(base) = pkg_version.strip_suffix("-dev") {
        let rc_number = std::env::var("COZY_RC_NUMBER")
            .ok()
            .as_deref()
            .and_then(parse_positive_rc_number)
            .or_else(|| exact_git_rc_number(base, &commit, &git));
        match rc_number {
            Some(n) => format!("{base}-rc.{n}"),
            None => pkg_version,
        }
    } else {
        pkg_version
    };
    let hex = commit.len() >= 8 && commit.bytes().all(|c| c.is_ascii_hexdigit());
    let version = match version.contains('-') && !version.contains('+') && hex {
        true => format!("{version}+g{}", &commit[..8]),
        false => version,
    };
    println!("cargo:rustc-env=COZY_VERSION={version}");
}
