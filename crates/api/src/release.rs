//! Which release a name resolves to: one rule for Calcifer and Engine, for packages and models (xs-183, cl-952, se-128, cl-1109).
//! A package or model asked with no release takes its newest final, as pip does (`tensorfs::format::newest_by`), on every machine:
//! a pre- or dev release (`0.13.0rc2`, `1.1.0-rc.1`) only when it is named exactly, or when there is no final at all.

use std::str::FromStr;

use pep440_rs::Version;
use tensorfs::format::{newest_by, newest_first};

/// A PEP 440 pre- or dev release. An unparsable one is no prerelease.
pub fn prerelease(release: &str) -> bool {
    Version::from_str(release).is_ok_and(|version| version.any_prerelease())
}

/// The newest of `releases` a package asked with no release takes (`newest_by`). Unparsable ones don't count.
pub fn newest<'a>(releases: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    newest_by(releases, |release| release)
}

/// The release `release` resolves to forward (xs-183): the newest of `releases` in its series and after it, when one is. A
/// named prerelease moves on to a newer one; a named final to finals only.
pub fn newest_fix<'a>(release: &str, releases: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let named = Version::from_str(release).ok()?;
    let series = &named.release()[..named.release().len().saturating_sub(1).max(1)];
    (releases.into_iter())
        .filter_map(|text| Some((Version::from_str(text).ok()?, text)))
        .filter(|(version, _)| version.release().starts_with(series) && *version > named && (named.any_prerelease() || !version.any_prerelease()))
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, text)| text)
}

/// The releases a package asked with no release may take, newest first: its finals, or with none, its
/// prereleases. Unparsable ones don't count.
pub fn candidates<'a>(releases: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let read: Vec<&str> = newest_first(releases, |release| release).into_iter().filter(|release| Version::from_str(release).is_ok()).collect();
    let finals = read.iter().any(|release| !prerelease(release));
    read.into_iter().filter(|release| !finals || !prerelease(release)).collect()
}

/// Of a model's `releases` as the Hub lists them (newest first), the one asked with no release takes
/// (`tensorfs::format::newest_by`); the first when no label parses as a version.
pub fn newest_listed<'a, R: 'a>(releases: impl IntoIterator<Item = &'a R, IntoIter: Clone>, version: impl Fn(&R) -> &str) -> Option<&'a R> {
    let releases = releases.into_iter();
    newest_by(releases.clone(), |release| version(release)).or_else(|| releases.clone().next())
}
