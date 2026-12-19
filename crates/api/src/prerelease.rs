//! Where a Runtime or TensorFS version PyPI lacks lives: a GitHub prerelease (cozy-runtime
//! `v<version>`, cozy-creator `tensorfs-v<version>`), whose `SHA256SUMS` names its wheels. The open
//! RC's newest builds (cl-922) are on its rolling prerelease `rc-<x.y.z>` in each repository, with the
//! `cozy` a machine runs (`cozy-<version>-linux-<arch>`): its Runtime as a dev release of the minor it makes
//! (`0.47.0.dev2260+g1a2b3c4d`, cl-952), so a package's floor can name the minor (`>=0.47.0.dev0`); TensorFS the same
//! (`0.27.0.dev3298+g1a2b3c4d`, xs-216), so the Runtime's floor names a build of it (`tensorfs>=0.27.0.dev3298`); cozy as the
//! dev version of that minor with its commit (`0.26.0-dev+g1a2b3c4d`, cl-976). Each keeps its newest 20 builds of a kind
//! (and any TensorFS build the RC pins), its `SHA256SUMS` naming them newest first: the first line that fits is the newest.

fn repo_and_prefix(distribution: &str) -> (&'static str, &'static str) {
    let repo = repo(distribution);
    (repo, if repo == "cozy-runtime" { "v" } else { "tensorfs-v" })
}

/// The release `version` of `distribution`: its files are under this.
pub fn base(distribution: &str, version: &str) -> String {
    let (repo, prefix) = repo_and_prefix(distribution);
    format!("https://github.com/cozy-creator/{repo}/releases/download/{prefix}{version}")
}

/// The GitHub API's list of `distribution`'s repository's releases, newest first.
pub fn releases(distribution: &str) -> String {
    let (repo, _) = repo_and_prefix(distribution);
    format!("https://api.github.com/repos/cozy-creator/{repo}/releases?per_page=100")
}

/// The version of `distribution` a release tag names, if it names one (cozy-creator's tags name
/// `cozy` too).
pub fn version_of<'a>(distribution: &str, tag: &'a str) -> Option<&'a str> {
    tag.strip_prefix(repo_and_prefix(distribution).1)
}

/// `distribution` `version`'s wheel for `platform` (`linux/x86_64`) in a release's `SHA256SUMS`, as
/// (file, sha256): the platform's own first, else the pure one.
pub fn wheel<'a>(sums: &'a str, distribution: &str, version: &str, platform: &str) -> Option<(&'a str, &'a str)> {
    let prefix = format!("{}-{version}-", distribution.replace('-', "_"));
    let wheels: Vec<(&str, &str)> = listed(sums).filter(|(file, _)| file.starts_with(&prefix) && file.ends_with(".whl")).collect();
    (wheels.iter().find(|(file, _)| native(file, platform)))
        .or_else(|| wheels.iter().find(|(file, _)| file.ends_with("-none-any.whl")))
        .copied()
}

/// Whether wheel `file` is the stable-ABI one built for `platform`: a version-specific
/// (`cp310-cp310`) wheel fits one Python only.
fn native(file: &str, platform: &str) -> bool {
    let (os, arch) = platform.split_once('/').unwrap_or((platform, ""));
    file.contains("-abi3-") && match (os, arch) {
        ("linux", arch) => file.contains("manylinux") && file.contains(arch),
        ("macos", "aarch64") => file.contains("macosx") && file.contains("arm64"),
        ("macos", arch) => file.contains("macosx") && file.contains(arch),
        ("windows", "x86_64") => file.contains("win_amd64"),
        ("windows", _) => file.contains("win_arm64"),
        _ => false,
    }
}

/// Each `(file, sha256)` a `SHA256SUMS` names.
fn listed(sums: &str) -> impl Iterator<Item = (&str, &str)> {
    (sums.lines())
        .filter_map(|line| line.split_once(char::is_whitespace))
        .map(|(sha256, file)| (file.trim().trim_start_matches('*'), sha256.trim()))
        .filter(|(_, sha256)| sha256.len() == 64)
}

/// The repository whose releases hold `distribution` (`cozy` for the machine's binary).
pub fn repo(distribution: &str) -> &'static str {
    match distribution.replace('-', "_").as_str() {
        "cozy_runtime" => "cozy-runtime",
        _ => "cozy-creator",
    }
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

/// Every build of `distribution` for `platform` (`linux/x86_64`) listed in an RC's `SHA256SUMS`,
/// in index order (newest first).
pub fn rc_builds(sums: &str, distribution: &str, platform: &str) -> Vec<Build> {
    let (os, arch) = platform.split_once('/').unwrap_or((platform, ""));
    match distribution {
        // Its version may hold a `-` (`0.26.0-dev+g1a2b3c4d`).
        "cozy" => {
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
        _ => {
            let prefix = format!("{}-", distribution.replace('-', "_"));
            listed(sums)
                .filter(|(file, _)| {
                    file.starts_with(&prefix) && file.ends_with(".whl") && native(file, platform)
                })
                .filter_map(|(file, sha256)| {
                    let version = file.split('-').nth(1).filter(|v| !v.is_empty())?;
                    Some(Build {
                        file: file.to_owned(),
                        sha256: sha256.to_owned(),
                        version: version.to_owned(),
                    })
                })
                .collect()
        }
    }
}

/// The build of `distribution` for `platform` (`linux/x86_64`) on an RC's prerelease: a native
/// wheel, never the pure one (it carries no kernels), or for `cozy` the machine's binary
/// (`cozy-<version>-<os>-<arch>`).
pub fn rc_build(sums: &str, distribution: &str, platform: &str) -> Option<Build> {
    rc_builds(sums, distribution, platform).into_iter().next()
}

/// Each native wheel of `distribution` for `platform` an RC's `SHA256SUMS` names, as it lists them (newest first): the TensorFS
/// builds a lock on an RC Runtime may take beside it (xs-216).
pub fn rc_natives<'a>(sums: &'a str, distribution: &str, platform: &'a str) -> impl Iterator<Item = Build> + 'a {
    let prefix = format!("{}-", distribution.replace('-', "_"));
    listed(sums).filter(move |(file, _)| file.starts_with(&prefix) && file.ends_with(".whl") && native(file, platform)).filter_map(|(file, sha256)| {
        let version = file.split('-').nth(1).filter(|version| !version.is_empty())?;
        Some(Build { file: file.to_owned(), sha256: sha256.to_owned(), version: version.to_owned() })
    })
}

/// The pure wheel (`-py3-none-any.whl`) of `distribution` an RC's `SHA256SUMS` names first, its newest: what a publish's floor
/// check reads, on any platform.
pub fn rc_pure(sums: &str, distribution: &str) -> Option<Build> {
    rc_pures(sums, distribution).next()
}

/// Each pure wheel of `distribution` an RC's `SHA256SUMS` names, as it lists them (newest first): the builds a lock may take.
pub fn rc_pures<'a>(sums: &'a str, distribution: &str) -> impl Iterator<Item = Build> + 'a {
    let prefix = format!("{}-", distribution.replace('-', "_"));
    listed(sums).filter(move |(file, _)| file.starts_with(&prefix) && file.ends_with("-py3-none-any.whl")).filter_map(|(file, sha256)| {
        let version = file.split('-').nth(1).filter(|version| !version.is_empty())?;
        Some(Build { file: file.to_owned(), sha256: sha256.to_owned(), version: version.to_owned() })
    })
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

/// Whether `version` is a dev or rolling RC build: the open RC's Runtime or TensorFS
/// (`0.47.0.dev2260+g1a2b3c4d`), cozy (`0.29.0-dev+g1a2b3c4d` or `0.29.0-rc.18+g1a2b3c4d`),
/// or one built from a release's commit (`0.45.0+dev.gb976b092`).
pub fn dev(version: &str) -> bool {
    version.contains("+dev.g")
        || version.contains("-dev")
        || is_rc_prerelease(version)
        || version
            .parse::<pep440_rs::Version>()
            .is_ok_and(|version| version.is_dev())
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
    match cand.cmp_precedence(&curr) {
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

/// What a dev or RC build is called in a line: the RC's Runtime, TensorFS, or SemVer RC cozy by its
/// prerelease (`0.47.0.dev2260`, `0.29.0-rc.18`), a `-dev` / `+dev.g` build by its commit
/// (`b976b092` of `0.45.0+dev.gb976b092`, `1a2b3c4d` of `0.26.0-dev+g1a2b3c4d`); a release as it is.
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

