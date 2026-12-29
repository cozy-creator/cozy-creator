//! Rolling RC prereleases (`rc-<x.y.z>`, cl-922) for `cozy` (`cozy-<version>-<os>-<arch>`):
//! SemVer dev/RC builds with their commit (`0.29.0-dev+g1a2b3c4d`, `0.29.0-rc.18+g1a2b3c4d`, cl-976).
//! Each keeps its newest 20 builds of a kind, its `SHA256SUMS` naming them newest first: the first
//! line that fits is the newest.

/// Each `(file, sha256)` a `SHA256SUMS` names.
fn listed(sums: &str) -> impl Iterator<Item = (&str, &str)> {
    (sums.lines())
        .filter_map(|line| line.split_once(char::is_whitespace))
        .map(|(sha256, file)| (file.trim().trim_start_matches('*'), sha256.trim()))
        .filter(|(_, sha256)| sha256.len() == 64)
}

/// `repo`'s rolling prerelease of the open RC `rc` (`0.25.0`): its newest builds are under this.
pub fn rc(repo: &str, rc: &str) -> String {
    format!("https://github.com/cozy-creator/{repo}/releases/download/rc-{rc}")
}

/// One build a `SHA256SUMS` names: its file, sha256 and version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub file: String,
    pub sha256: String,
    pub version: String,
}

/// Every build of `distribution` (`"cozy"`) for `platform` (`linux/x86_64`) listed in an RC's
/// `SHA256SUMS`, in index order (newest first).
pub fn rc_builds(sums: &str, distribution: &str, platform: &str) -> Vec<Build> {
    if distribution != "cozy" {
        return Vec::new();
    }
    let (os, arch) = platform.split_once('/').unwrap_or((platform, ""));
    // Its version may hold a `-` (`0.26.0-dev+g1a2b3c4d`).
    let suffix = format!("-{os}-{arch}");
    listed(sums)
        .filter_map(|(file, sha256)| {
            let version = file.strip_prefix("cozy-")?.strip_suffix(&suffix)?;
            (!version.is_empty()).then(|| Build {
                file: file.to_owned(),
                sha256: sha256.to_owned(),
                version: version.to_owned(),
            })
        })
        .collect()
}

/// The newest build of `distribution` (`"cozy"`) for `platform` (`linux/x86_64`) on an RC's
/// prerelease (`cozy-<version>-<os>-<arch>`).
pub fn rc_build(sums: &str, distribution: &str, platform: &str) -> Option<Build> {
    rc_builds(sums, distribution, platform).into_iter().next()
}

/// Ordering outcome when comparing a candidate `cozy` version against a currently installed version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionMove {
    /// Candidate is newer (or moves onto a promoted release over a dev/prerelease build).
    Up,
    /// Candidate is identical (or same release with no upgrade needed).
    Stay,
    /// Candidate is older than current.
    Down,
}

/// Whether `version` is a SemVer RC prerelease (`0.29.0-rc.18`, `0.29.0-rc.18+g1a2b3c4d`).
pub fn is_rc_prerelease(version: &str) -> bool {
    let Ok(parsed) = semver::Version::parse(version.trim().trim_start_matches('v')) else {
        return false;
    };
    let mut parts = parsed.pre.as_str().split('.');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some("rc"), Some(n), None)
            if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
    )
}

/// Whether `version` is a dev or rolling RC build: cozy (`0.29.0-dev+g1a2b3c4d` or
/// `0.29.0-rc.18+g1a2b3c4d`), or one built from a release's commit (`0.45.0+dev.gb976b092`).
pub fn dev(version: &str) -> bool {
    version.contains("+dev.g") || version.contains("-dev") || is_rc_prerelease(version)
}

/// How Cozy's versions `a` and `b` follow each other: as SemVer has it, but that 0.20 to 0.30 came before 0.1.0, the first release. (No
/// older one is left; 0.24 is the oldest that was still to be had.) That goes once no machine runs one. What a package asks of Cozy is
/// SemVer's alone.
pub fn order(a: &semver::Version, b: &semver::Version) -> std::cmp::Ordering {
    let before = |version: &semver::Version| version.major == 0 && (20..=30).contains(&version.minor);
    before(b).cmp(&before(a)).then_with(|| a.cmp_precedence(b))
}

/// Compares a rolling RC `candidate` build against `current`, using SemVer 2.0.0 precedence first
/// (`0.29.0-dev+g... < 0.29.0-rc.17+g... < 0.29.0-rc.18+g... < 0.29.0`) and falling back to
/// newest-first `SHA256SUMS` index order (`ordered_versions`) + `SHA256SUMS.old` downgrade guard
/// (`from_old_index`) when two builds share identical SemVer precedence and differ only by
/// `+g<sha8>` build metadata.
pub fn compare_rc_build(
    candidate: &str,
    current: &str,
    ordered_versions: &[String],
    from_old_index: bool,
) -> VersionMove {
    if candidate == current {
        return VersionMove::Stay;
    }
    let (Ok(cand), Ok(curr)) = (
        semver::Version::parse(candidate.trim().trim_start_matches('v')),
        semver::Version::parse(current.trim().trim_start_matches('v')),
    ) else {
        return if from_old_index {
            VersionMove::Down
        } else {
            VersionMove::Up
        };
    };
    match order(&cand, &curr) {
        std::cmp::Ordering::Less => VersionMove::Down,
        std::cmp::Ordering::Greater => VersionMove::Up,
        std::cmp::Ordering::Equal => {
            let cand_pos = ordered_versions.iter().position(|v| v == candidate);
            let curr_pos = ordered_versions.iter().position(|v| v == current);
            match (cand_pos, curr_pos) {
                (Some(ci), Some(ui)) if ci < ui => VersionMove::Up,
                (Some(ci), Some(ui)) if ci > ui => VersionMove::Down,
                (Some(_), Some(_)) => VersionMove::Stay,
                (_, None) if from_old_index => VersionMove::Down,
                _ => VersionMove::Up,
            }
        }
    }
}

/// Whether a machine on `current` moves onto the newest of the RC's `builds` ([`rc_builds`]): never back from a newer build. Only
/// from the release of the RC's own version it does (`0.30.0` onto `0.30.0-rc.1`), unless the index is the old one kept while
/// it's replaced.
pub fn moves_onto_rc(builds: &[Build], current: &str, from_old_index: bool) -> bool {
    let Some(newest) = builds.first() else { return false };
    let listed: Vec<String> = builds.iter().map(|build| build.version.clone()).collect();
    match compare_rc_build(&newest.version, current, &listed, from_old_index) {
        VersionMove::Up => true,
        VersionMove::Stay => false,
        VersionMove::Down => {
            let release = |version: &str| version.trim_start_matches('v').split(['-', '+']).next().map(str::to_owned);
            !dev(current) && !from_old_index && release(&newest.version) == release(current)
        }
    }
}

/// Rolling RC checksum index asset names published by `rc-dev.yaml`.
pub const RC_SUMS: &str = "SHA256SUMS";
pub const RC_SUMS_OLD: &str = "SHA256SUMS.old";

/// Checksum index Sigstore bundle asset names published beside `SHA256SUMS` by `rc-dev.yaml`.
pub const RC_SUMS_BUNDLES: &str = "SHA256SUMS.sigstore.jsonl";
pub const RC_SUMS_BUNDLES_OLD: &str = "SHA256SUMS.sigstore.jsonl.old";

/// Verified rolling RC `SHA256SUMS` snapshot resolved from `SHA256SUMS` or `SHA256SUMS.old`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedRcSums {
    pub index: String,
    pub sums: String,
    pub signer: String,
}

/// Shared rolling-RC index resolver for sync transports (`engine::machine::rc_autoupdate`):
/// fetches `SHA256SUMS` (falling back to `.old`), fetches `SHA256SUMS.sigstore.jsonl` (falling
/// back to `.old`), and verifies the bundle via `verify` (CL-9).
pub fn resolve_rc_sums_with<E, Fetch, Verify>(
    base: &str,
    rc_version: &str,
    mut fetch: Fetch,
    verify: Verify,
    missing_sums: impl FnOnce(&str) -> E,
    missing_bundles: impl FnOnce(&str) -> E,
) -> Result<ResolvedRcSums, E>
where
    Fetch: FnMut(&str) -> Result<Option<String>, E>,
    Verify: FnOnce(&str, &str, &str, &str) -> Result<String, E>,
{
    let base = base.trim_end_matches('/');
    let mut found_sums = None;
    for name in [RC_SUMS, RC_SUMS_OLD] {
        let url = format!("{base}/{name}");
        if let Some(body) = fetch(&url)? {
            found_sums = Some((name.to_owned(), body));
            break;
        }
    }
    let Some((index, sums)) = found_sums else {
        return Err(missing_sums(base));
    };
    let mut found_bundles = None;
    for name in [RC_SUMS_BUNDLES, RC_SUMS_BUNDLES_OLD] {
        let url = format!("{base}/{name}");
        if let Some(body) = fetch(&url)? {
            found_bundles = Some((url, body));
            break;
        }
    }
    let Some((bundles_url, bundles_text)) = found_bundles else {
        return Err(missing_bundles(base));
    };
    let signer = verify(rc_version, &sums, &bundles_url, &bundles_text)?;
    Ok(ResolvedRcSums {
        index,
        sums,
        signer,
    })
}

/// Shared rolling-RC index resolver for async transports (`api::update`, `calcifer::rc`):
/// fetches `SHA256SUMS` (`.old` fallback) and `SHA256SUMS.sigstore.jsonl` (`.old` fallback) via
/// `fetch`, returning `Ok(None)` when neither checksum index exists yet, and verifying via
/// [`verify_rc_sums`] (CL-9).
#[cfg(any(feature = "hub", feature = "update"))]
pub async fn fetch_verified_rc_sums<F, Fut>(
    base: &str,
    rc_version: &str,
    mut fetch: F,
) -> Result<Option<ResolvedRcSums>, crate::error::Error>
where
    F: FnMut(String) -> Fut,
    Fut: std::future::Future<Output = Result<Option<String>, crate::error::Error>>,
{
    let base = base.trim_end_matches('/');
    let mut found_sums = None;
    for name in [RC_SUMS, RC_SUMS_OLD] {
        let url = format!("{base}/{name}");
        if let Some(body) = fetch(url).await? {
            found_sums = Some((name.to_owned(), body));
            break;
        }
    }
    let Some((index, sums)) = found_sums else {
        return Ok(None);
    };
    let mut found_bundles = None;
    for name in [RC_SUMS_BUNDLES, RC_SUMS_BUNDLES_OLD] {
        let url = format!("{base}/{name}");
        if let Some(body) = fetch(url.clone()).await? {
            found_bundles = Some((url, body));
            break;
        }
    }
    let Some((bundles_url, bundles_text)) = found_bundles else {
        return Err(crate::error::Error::new(
            crate::error::Kind::Validation,
            "unattested",
            format!("{base}/{RC_SUMS_BUNDLES}: missing Sigstore bundle for RC SHA256SUMS"),
        ));
    };
    let verified = verify_rc_sums(rc_version, &sums, &bundles_url, &bundles_text)?;
    Ok(Some(ResolvedRcSums {
        index,
        sums,
        signer: verified.signer,
    }))
}

/// Per-file Sigstore bundle asset name published beside a rolling RC `cozy` binary by `rc-dev.yaml`.
pub fn rc_build_bundle_asset(file: &str) -> String {
    format!("{file}.sigstore.jsonl")
}

/// Extracts the commit hex prefix (`<sha8>`) from a rolling RC version (`0.29.0-rc.18+g1a2b3c4d`,
/// `0.29.0-dev+g1a2b3c4d`, or `0.29.0+dev.g1a2b3c4d`).
pub fn rc_build_commit_prefix(version: &str) -> Option<&str> {
    let hex = if let Some((_, rest)) = version.split_once("+dev.g") {
        rest
    } else if let Some((_, rest)) = version.split_once("+g") {
        rest
    } else {
        return None;
    };
    let prefix = hex.split(['-', '.', '+']).next().unwrap_or("");
    (prefix.len() >= 7 && prefix.bytes().all(|b| b.is_ascii_hexdigit())).then_some(prefix)
}

/// Shared Sigstore check for rolling RC `SHA256SUMS` across all RC install/update paths
/// (`cozy update --rc`, Calcifer's dev-rental push, and pod-boot self-update) (xs-248).
/// Refuses any unsigned, tampered, or wrong-branch `SHA256SUMS` with `code == "unattested"`.
#[cfg(any(feature = "hub", feature = "update"))]
pub fn verify_rc_sums(
    rc_version: &str,
    sums: &str,
    bundles_url: &str,
    bundles_text: &str,
) -> Result<platform::release::VerifiedBundle, crate::error::Error> {
    if bundles_text.trim().is_empty() {
        return Err(crate::error::Error::new(
            crate::error::Kind::Validation,
            "unattested",
            format!("rolling RC rc-{rc_version} SHA256SUMS has no Sigstore bundle at {bundles_url}"),
        ));
    }
    platform::release::rc_dev_sums(rc_version, sums, bundles_url, bundles_text).map_err(|e| {
        crate::error::Error::new(crate::error::Kind::Validation, e.code, e.message)
    })
}

/// Shared Sigstore check for a rolling RC `cozy` binary across all RC install/update paths (xs-248).
/// Verifies `<file>.sigstore.jsonl` was signed by `rc-dev.yaml` on `refs/heads/rc/<rc_version>`
/// for `build.sha256` AND that the signed commit matches the build's `+g<sha8>`.
#[cfg(any(feature = "hub", feature = "update"))]
pub fn verify_rc_build(
    rc_version: &str,
    build: &Build,
    bundles_url: &str,
    bundles_text: &str,
) -> Result<platform::release::VerifiedBundle, crate::error::Error> {
    let Some(commit_prefix) = rc_build_commit_prefix(&build.version) else {
        return Err(crate::error::Error::new(
            crate::error::Kind::Validation,
            "unattested",
            format!(
                "rolling RC build {} ({}) has no +g<sha> commit suffix to verify against Sigstore",
                build.file, build.version
            ),
        ));
    };
    if bundles_text.trim().is_empty() {
        return Err(crate::error::Error::new(
            crate::error::Kind::Validation,
            "unattested",
            format!("rolling RC build {} has no Sigstore bundle at {bundles_url}", build.file),
        ));
    }
    platform::release::rc_dev_build(
        rc_version,
        &build.sha256,
        commit_prefix,
        bundles_url,
        bundles_text,
    )
    .map_err(|e| crate::error::Error::new(crate::error::Kind::Validation, e.code, e.message))
}

/// What a dev or RC build is called in a line: a SemVer RC cozy by its prerelease (`0.29.0-rc.18`),
/// a `-dev` / `+dev.g` build by its commit (`b976b092` of `0.45.0+dev.gb976b092`, `1a2b3c4d` of
/// `0.26.0-dev+g1a2b3c4d`); a release as it is.
pub fn shown(version: &str) -> &str {
    if let Some((_, commit)) = version.split_once("+dev.g") {
        return commit;
    }
    match version.split_once('+') {
        Some((public, local)) if public.contains("-dev") => local.strip_prefix('g').unwrap_or(local),
        Some((public, _)) if dev(public) => public,
        _ => version,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rc_build_commit_prefix_parses_dev_and_semver_rc_versions_and_rejects_missing() {
        assert_eq!(rc_build_commit_prefix("0.29.0-rc.18+gdeadbeef"), Some("deadbeef"));
        assert_eq!(rc_build_commit_prefix("0.29.0-dev+gdeadbeef"), Some("deadbeef"));
        assert_eq!(rc_build_commit_prefix("0.29.0+dev.g1a2b3c4d"), Some("1a2b3c4d"));
        assert_eq!(rc_build_commit_prefix("0.29.0-rc.18"), None);
        assert_eq!(rc_build_commit_prefix("0.29.0"), None);
        assert_eq!(rc_build_commit_prefix("0.29.0-dev+g123"), None);
        assert_eq!(rc_build_commit_prefix("0.29.0-dev+gzzzzzzzz"), None);
    }

    #[test]
    fn semver_rc_builds_are_recognized_as_dev_and_shown_concisely() {
        assert!(is_rc_prerelease("0.29.0-rc.1"));
        assert!(is_rc_prerelease("0.29.0-rc.18+gdeadbeef"));
        assert!(is_rc_prerelease("v0.29.0-rc.18+gdeadbeef"));
        assert!(!is_rc_prerelease("0.29.0-dev+gdeadbeef"));
        assert!(!is_rc_prerelease("0.29.0"));
        assert!(!is_rc_prerelease("0.29.0-beta.1"));
        assert!(!is_rc_prerelease("0.29.0-rc.abc"));

        assert!(dev("0.29.0-rc.18+gdeadbeef"));
        assert!(dev("0.29.0-rc.1"));
        assert!(dev("0.29.0-dev+gdeadbeef"));
        assert!(dev("0.29.0+dev.g1a2b3c4d"));
        assert!(!dev("0.29.0"));

        assert_eq!(shown("0.29.0-rc.18+gdeadbeef"), "0.29.0-rc.18");
        assert_eq!(shown("0.29.0-dev+gdeadbeef"), "deadbeef");
        assert_eq!(shown("0.29.0+dev.g1a2b3c4d"), "1a2b3c4d");
        assert_eq!(shown("0.29.0"), "0.29.0");
    }

    #[test]
    fn a_machine_moves_onto_the_rc_but_never_back_from_a_newer_build() {
        let versions = ["0.29.0-rc.18+g22222222", "0.29.0-rc.17+g11111111", "0.29.0-dev+g00000000"];
        let sums: String = versions.iter().map(|v| format!("{}  cozy-{v}-linux-x86_64\n", "a".repeat(64))).collect();
        let moves = |from: usize, current: &str, old| moves_onto_rc(&rc_builds(&sums, "cozy", "linux/x86_64")[from..], current, old);
        assert!(moves(0, versions[2], false));
        assert!(moves(0, versions[1], false));
        assert!(!moves(0, versions[0], false));
        assert!(!moves(1, versions[0], false));
        assert!(!moves(2, versions[0], false));
        assert!(!moves(0, "0.30.0-rc.1+g33333333", false));
        // From the release of its own version, unless the list is the old one, and from no newer release.
        assert!(moves(0, "0.29.0", false));
        assert!(!moves(0, "0.29.0", true));
        assert!(!moves(0, "0.29.1", false));
        assert!(!moves(0, "0.30.0", false));
        assert!(!moves(3, versions[1], false), "no build for this platform");
        let first = rc_builds(&format!("{}  cozy-0.1.0-rc.1+g44444444-linux-x86_64\n", "b".repeat(64)), "cozy", "linux/x86_64");
        for (current, goes) in [("0.30.0-rc.768+g61fd24f7", true), ("0.29.0-dev+g0efc56fd", true), ("0.29.0", true), ("0.1.0-rc.2+g55555555", false), ("0.2.0-rc.1+g66666666", false)] {
            assert_eq!(moves_onto_rc(&first, current, false), goes, "{current}");
        }
    }

    #[test]
    fn versions_have_one_order_and_the_first_release_follows_what_came_before_it() {
        let ordered = [
            "0.24.0", "0.28.3", "0.29.0-dev+g0efc56fd", "0.29.0-rc.54+g986a4daf", "0.29.0", "0.30.0-rc.555+gf0ed759c", "0.30.0-rc.768+g61fd24f7",
            "0.1.0-dev", "0.1.0-rc.1+g11111111", "0.1.0", "0.1.1", "0.2.0-rc.1", "0.2.0", "0.19.0", "1.0.0",
        ].map(|version| semver::Version::parse(version).unwrap());
        for (i, a) in ordered.iter().enumerate() {
            for (j, b) in ordered.iter().enumerate() {
                assert_eq!(order(a, b), i.cmp(&j), "{a} and {b}");
            }
        }
    }

    #[test]
    fn compare_rc_build_orders_dev_rc_n_and_final_releases_by_semver() {
        let ordered = vec![
            "0.29.0-rc.18+g22222222".to_owned(),
            "0.29.0-rc.17+g11111111".to_owned(),
            "0.29.0-dev+g00000000".to_owned(),
        ];
        // Legacy `-dev+g<sha>` upgrades smoothly to `-rc.<N>+g<sha>`.
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+g22222222", "0.29.0-dev+g00000000", &ordered, false),
            VersionMove::Up
        );
        // Monotonic numeric SemVer RC progression (`rc.2 < rc.10 < rc.17 < rc.18`).
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+g22222222", "0.29.0-rc.17+g11111111", &ordered, false),
            VersionMove::Up
        );
        assert_eq!(
            compare_rc_build("0.29.0-rc.10+g22222222", "0.29.0-rc.2+g11111111", &ordered, false),
            VersionMove::Up
        );
        // Downgrades are refused (`rc.18 -> rc.17`, `rc.18 -> dev`, `0.29.0 -> rc.18`).
        assert_eq!(
            compare_rc_build("0.29.0-rc.17+g11111111", "0.29.0-rc.18+g22222222", &ordered, false),
            VersionMove::Down
        );
        assert_eq!(
            compare_rc_build("0.29.0-dev+g99999999", "0.29.0-rc.18+g22222222", &ordered, false),
            VersionMove::Down
        );
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+g22222222", "0.29.0", &ordered, false),
            VersionMove::Down
        );
        // Final release over RC prerelease moves up; exact match stays.
        assert_eq!(
            compare_rc_build("0.29.0", "0.29.0-rc.18+g22222222", &ordered, false),
            VersionMove::Up
        );
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+g22222222", "0.29.0-rc.18+g22222222", &ordered, false),
            VersionMove::Stay
        );
        // Same RC number with different commit hash falls back to index order / `.old` guard.
        let same_rc = vec![
            "0.29.0-rc.18+gbbbbbbbb".to_owned(),
            "0.29.0-rc.18+gaaaaaaaa".to_owned(),
        ];
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+gbbbbbbbb", "0.29.0-rc.18+gaaaaaaaa", &same_rc, false),
            VersionMove::Up
        );
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+gaaaaaaaa", "0.29.0-rc.18+gbbbbbbbb", &same_rc, false),
            VersionMove::Down
        );
        assert_eq!(
            compare_rc_build("0.29.0-rc.18+gaaaaaaaa", "0.29.0-rc.18+gcccccccc", &same_rc, true),
            VersionMove::Down
        );
    }

    #[test]
    fn rc_builds_parses_semver_rc_and_legacy_dev_entries() {
        let sha_new = "a".repeat(64);
        let sha_old = "b".repeat(64);
        let sums = format!(
            "{sha_new}  cozy-0.29.0-rc.18+g22222222-linux-x86_64\n\
             {sha_old}  cozy-0.29.0-dev+g11111111-linux-x86_64\n"
        );
        let builds = rc_builds(&sums, "cozy", "linux/x86_64");
        assert_eq!(builds.len(), 2);
        assert_eq!(builds[0].version, "0.29.0-rc.18+g22222222");
        assert_eq!(builds[0].file, "cozy-0.29.0-rc.18+g22222222-linux-x86_64");
        assert_eq!(builds[1].version, "0.29.0-dev+g11111111");
    }

    #[cfg(any(feature = "hub", feature = "update"))]
    #[test]
    fn verify_rc_sums_and_build_refuse_unsigned_or_tampered_bundles() {
        let sha = "a".repeat(64);
        let sums = format!("{sha}  cozy-0.29.0-dev+gdeadbeef-linux-x86_64\n");
        let err = verify_rc_sums("0.29.0", &sums, "https://example.invalid/SHA256SUMS.sigstore.jsonl", "").unwrap_err();
        assert_eq!(err.code, "unattested");

        let err = verify_rc_sums("0.29.0", &sums, "https://example.invalid/SHA256SUMS.sigstore.jsonl", "{not-json}\n").unwrap_err();
        assert_eq!(err.code, "unattested");

        let build = Build {
            file: "cozy-0.29.0-dev+gdeadbeef-linux-x86_64".into(),
            sha256: sha,
            version: "0.29.0-dev+gdeadbeef".into(),
        };
        let err = verify_rc_build("0.29.0", &build, "https://example.invalid/cozy.sigstore.jsonl", "").unwrap_err();
        assert_eq!(err.code, "unattested");

        let no_commit = Build {
            file: "cozy-0.29.0-linux-x86_64".into(),
            sha256: "b".repeat(64),
            version: "0.29.0".into(),
        };
        let err = verify_rc_build("0.29.0", &no_commit, "https://example.invalid/cozy.sigstore.jsonl", "{}").unwrap_err();
        assert_eq!(err.code, "unattested");
    }
}

