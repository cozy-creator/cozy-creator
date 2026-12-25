//! What a run names: a published package, `[org/]pkg[/fn][@release]` (a package with no org is
//! first-party, the root's, xs-071), or local code written as a path (`./dir[/fn]`,
//! `./script.py[/fn]`; a script is a one-file package), which `calcifer::local_code` reads.
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::error::{Error, Kind};
use crate::names::ROOT;

/// Canonical invocation target (`[org/]package/function`) for Cozy packages.
///
/// Third-party packages preserve their explicit `org/package/function` form (e.g.
/// `alice/anime-detailer/refine`), while first-party bundled packages use the silent root org
/// [`ROOT`] (`"_"`) internally and drop it on display (so both `qwen-image-2/image` and
/// `_/qwen-image-2/image` normalize to `org = "_"`, `package = "qwen-image-2"`,
/// `function = "image"`, and display as `"qwen-image-2/image"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PackageTarget {
    /// Lowercase organization/namespace (`"_"` for first-party bundled packages).
    pub org: String,
    /// Lowercase package name.
    pub package: String,
    /// Function (entrypoint) name within the package.
    pub function: String,
}

fn valid_target_segment(part: &str) -> bool {
    !part.is_empty()
        && !matches!(part, "." | "..")
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn package_target_malformed(raw: &str) -> Error {
    Error::new(
        Kind::Usage,
        "target_malformed",
        format!("{raw:?} is not [org/]package/function"),
    )
    .remedy("Use <package>/<function> for first-party packages or <org>/<package>/<function> for third-party packages.")
    .next("cozy package ls <words>")
}

impl PackageTarget {
    /// Constructs a validated canonical [`PackageTarget`], normalizing `org` and `package` to
    /// lowercase and rejecting empty, reserved, or malformed segments.
    pub fn new(org: &str, package: &str, function: &str) -> Result<Self, Error> {
        let raw = format!("{org}/{package}/{function}");
        if !valid_target_segment(org)
            || !valid_target_segment(package)
            || !valid_target_segment(function)
            || package == ROOT
        {
            return Err(package_target_malformed(&raw));
        }
        Ok(Self {
            org: org.to_ascii_lowercase(),
            package: package.to_ascii_lowercase(),
            function: function.to_owned(),
        })
    }

    /// Parses a canonical `[org/]package/function` target.
    ///
    /// - 2 segments (`pkg/fn`) normalize to first-party `org = "_"`.
    /// - 3 segments (`org/pkg/fn` or `_/pkg/fn`) preserve `org` (with `"_"` treated as first-party).
    /// - `"_/pkg"` (missing function), 1-segment names, `@release` suffixes, empty segments, and
    ///   invalid characters are rejected.
    pub fn parse(raw: &str) -> Result<Self, Error> {
        let parts: Vec<&str> = raw.split('/').collect();
        match parts.as_slice() {
            [pkg, func] => {
                if *pkg == ROOT || !valid_target_segment(pkg) || !valid_target_segment(func) {
                    return Err(package_target_malformed(raw));
                }
                Ok(Self {
                    org: ROOT.to_owned(),
                    package: pkg.to_ascii_lowercase(),
                    function: (*func).to_owned(),
                })
            }
            [org, pkg, func] => {
                if *pkg == ROOT
                    || !valid_target_segment(org)
                    || !valid_target_segment(pkg)
                    || !valid_target_segment(func)
                {
                    return Err(package_target_malformed(raw));
                }
                Ok(Self {
                    org: org.to_ascii_lowercase(),
                    package: pkg.to_ascii_lowercase(),
                    function: (*func).to_owned(),
                })
            }
            _ => Err(package_target_malformed(raw)),
        }
    }

    /// Builds a [`PackageTarget`] from a wire package identifier (`"_/qwen-image-2"`,
    /// `"alice/anime-detailer"`, or bare first-party `"qwen-image-2"`) and a function name.
    pub fn from_package_and_function(package: &str, function: &str) -> Result<Self, Error> {
        match package.split_once('/') {
            Some((org, pkg)) => Self::new(org, pkg, function),
            None => Self::new(ROOT, package, function),
        }
    }

    /// Whether this target belongs to Cozy's first-party root namespace (`"_"`).
    pub fn is_first_party(&self) -> bool {
        self.org == ROOT
    }

    /// Canonical wire/Hub package identifier (`"_/qwen-image-2"` or `"alice/anime-detailer"`).
    pub fn package_id(&self) -> String {
        format!("{}/{}", self.org, self.package)
    }

    /// User-facing package identifier with the first-party `"_/"` prefix dropped.
    pub fn display_package(&self) -> String {
        if self.is_first_party() {
            self.package.clone()
        } else {
            self.package_id()
        }
    }

    /// Full 3-segment wire identifier including the explicit root org (`"_/qwen-image-2/image"`).
    pub fn canonical_id(&self) -> String {
        format!("{}/{}/{}", self.org, self.package, self.function)
    }
}

impl fmt::Display for PackageTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_first_party() {
            write!(f, "{}/{}", self.package, self.function)
        } else {
            write!(f, "{}/{}/{}", self.org, self.package, self.function)
        }
    }
}

impl FromStr for PackageTarget {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Formats a wire package identifier (`"_/qwen-image-2"` or `"alice/anime-detailer"`) for display,
/// silently dropping the first-party `"_/"` namespace prefix.
pub fn display_package(package: &str) -> &str {
    package.strip_prefix("_/").unwrap_or(package)
}

/// Formats any target string (`[org/]pkg/fn[@release]`, special targets like `cozy/auto` or
/// `auto`, or local/git targets) in canonical user-facing display form (dropping first-party
/// `"_/"` while preserving third-party `org/package/function` and optional `@release`).
pub fn display_target(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((path, release)) = trimmed.split_once('@')
        && !release.is_empty()
        && let Ok(parsed) = PackageTarget::parse(path)
    {
        return format!("{parsed}@{release}");
    }
    if let Ok(parsed) = PackageTarget::parse(trimmed) {
        return parsed.to_string();
    }
    display_package(trimmed).to_owned()
}

/// A published target.
#[derive(Debug, PartialEq, Eq)]
pub struct Published {
    /// `org/pkg`, lowercase (names are never case-sensitive); `_/pkg` for a root package.
    pub package: String,
    pub function: Option<String>,
    /// None: the newest.
    pub release: Option<String>,
    /// `x/y`'s other reading, account x's package y, when `package` is root package x with
    /// function y. None if x is a package of Cozy's own: its name always means that package.
    pub owned: Option<String>,
}

/// Whether `text` is written as a path on this computer, never a name: `.`, `..` or `~`, alone or
/// before a separator (`./dir`, `..\dir` on Windows), or a rooted or absolute path (`/dir`,
/// `C:\dir`). The CLI's one test, for code and for input files.
pub fn written_as_path(text: &str) -> bool {
    let text = text.trim();
    let led = |lead: &str| text.strip_prefix(lead).is_some_and(|rest| rest.is_empty() || rest.starts_with(std::path::is_separator));
    led(".") || led("..") || led("~") || text.starts_with(std::path::is_separator) || Path::new(text).is_absolute()
}

/// The path `text` spells: `~` is `home`, and a relative one is under `cwd`.
pub fn spelled(text: &str, cwd: &Path, home: &Path) -> PathBuf {
    let path = Path::new(text.trim());
    match path.strip_prefix("~") {
        Ok(rest) => home.join(rest),
        Err(_) => cwd.join(path),
    }
}

/// Local code `text` names, when it is written as a path or names a `.wasm` / `.py` file here
/// (`my-pkg.wasm`, `my-pkg.wasm/fn`, `x.py`).
pub fn local(text: &str, cwd: &Path, home: &Path) -> Option<PathBuf> {
    let text = text.trim();
    let script = (text.ends_with(".py") || text.ends_with(".wasm")) && cwd.join(text).is_file();
    let wasm_with_fn = text
        .split_once(".wasm/")
        .is_some_and(|(stem, _)| cwd.join(format!("{stem}.wasm")).is_file());
    (written_as_path(text) || script || wasm_with_fn).then(|| spelled(text, cwd, home))
}

impl Published {
    /// The one package grammar, `[org/]pkg[/fn][@release]`: names and releases are letters,
    /// digits, `-`, `_` and `.`, and names are lowercase (never case-sensitive).
    pub fn parse(raw: &str) -> Result<Self, Error> {
        let (path, release) = match raw.split_once('@') {
            Some((path, release)) => (path, Some(release)),
            None => (raw, None),
        };
        let parts: Vec<&str> = path.split('/').collect();
        let malformed = || {
            Error::new(
                Kind::Usage,
                "target_malformed",
                format!("{raw:?} is not [org/]package[/function][@release]"),
            )
            .remedy("Use cozy run <package> to list functions, or cozy run ./path for local code.")
            .next("cozy package ls <words>")
        };
        if parts.len() == 4 {
            return Err(malformed().remedy(format!(
                "a release goes last: {}/{}/{}@{}",
                parts[0], parts[1], parts[3], parts[2]
            )));
        }
        let valid = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        if parts.len() > 3 || !parts.iter().all(|p| valid(p)) || !release.is_none_or(valid) {
            return Err(malformed());
        }
        // `@latest` is what naming no release means.
        let release = release.filter(|release| !release.eq_ignore_ascii_case("latest")).map(str::to_owned);
        let lower = |s: &str| s.to_ascii_lowercase();
        Ok(match parts[..] {
            [name] => Published { package: format!("{ROOT}/{}", lower(name)), function: None, release, owned: None },
            [first, second] if first == ROOT => Published {
                package: format!("{ROOT}/{}", lower(second)), function: None, release, owned: None,
            },
            [first, second] => Published {
                package: format!("{ROOT}/{}", lower(first)),
                function: Some(second.to_owned()),
                release,
                owned: (!crate::builtins::is_own(first)).then(|| format!("{}/{}", lower(first), lower(second))),
            },
            _ => Published {
                package: format!("{}/{}", lower(parts[0]), lower(parts[1])),
                function: Some(parts[2].to_owned()),
                release,
                owned: None,
            },
        })
    }

    /// A package named without a function, and its release: here `x/y` is account x's package y.
    pub fn package(raw: &str) -> Result<(String, Option<String>), Error> {
        let invalid = |message: String| Error::new(Kind::Usage, "package_ref_invalid", message).remedy("Use [org/]name[@release].").next("cozy package ls");
        match Self::parse(raw.trim()).map_err(|_| invalid(format!("Invalid package reference: {raw:?}")))? {
            Self { package, function: None, release, .. } | Self { owned: Some(package), release, .. } => Ok((package, release)),
            Self { package, .. } => Err(invalid(format!("{raw:?} is a function of the package {}.", display_package(&package)))),
        }
    }

    /// Converts this parsed target into a canonical [`PackageTarget`] when a function is named.
    pub fn package_target(&self) -> Option<PackageTarget> {
        let function = self.function.as_deref()?;
        PackageTarget::from_package_and_function(&self.package, function).ok()
    }

    /// User-facing package identifier with the first-party `"_/"` prefix dropped.
    pub fn display_package(&self) -> &str {
        display_package(&self.package)
    }
}

/// Code at a public git repository (cl-1127): `https://<host>/<repository>[@<ref>][/<path>]`, as pip and uv write it too
/// (`git+https://…`, `#subdirectory=<folder>`), and a GitHub page's `/tree/<ref>/<path>`. `path` is in the repository as
/// `./dir/fn` is here: a package's folder or script, then a function. On github.com, gitlab.com, codeberg.org and bitbucket.org
/// a repository is its owner and name; elsewhere it ends at `.git`, else at the URL's end. Over https and with no credential:
/// public repositories only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Git {
    /// `https://<host>/<repository>`, as it is fetched.
    pub url: String,
    /// A branch, tag or commit; none: the repository's default branch.
    pub reference: Option<String>,
    /// Inside the repository, `/`-separated: a package's folder or script and a function after it; empty: its root.
    pub path: String,
}

impl Git {
    /// The repository `text` names when it is a URL; none when it's no URL. One cozy doesn't fetch (ssh, a credential) is refused.
    pub fn parse(text: &str) -> Option<Result<Self, Error>> {
        let text = text.trim();
        let rest = text.strip_prefix("git+").unwrap_or(text);
        let refused = |why: &str| {
            Error::new(Kind::Usage, "git_url_unsupported", format!("{text}: {why}"))
                .remedy("Name a public repository by its https URL: https://github.com/<owner>/<repository>[@<ref>]")
        };
        let https = match rest.split_once("://") {
            Some((scheme, after)) if scheme.eq_ignore_ascii_case("https") => after,
            Some((scheme, _)) if ["http", "ssh", "git"].iter().any(|s| scheme.eq_ignore_ascii_case(s)) => {
                return Some(Err(refused("Cozy fetches repositories over https only")));
            }
            Some(_) => return None,
            None if rest.starts_with("git@") => return Some(Err(refused("Cozy fetches repositories over https only"))),
            None => return None,
        };
        let (https, fragment) = https.split_once('#').unwrap_or((https, ""));
        let https = https.split_once('?').map_or(https, |(before, _)| before);
        let (host, path) = https.split_once('/').unwrap_or((https, ""));
        if host.contains('@') {
            return Some(Err(refused("a URL with a credential isn't taken: Cozy installs public repositories")));
        }
        if host.is_empty() || !host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':')) {
            return Some(Err(refused("its host isn't a host name")));
        }
        let host = host.to_ascii_lowercase();
        let mut segments: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        let named = ["github.com", "gitlab.com", "codeberg.org", "bitbucket.org"].contains(&host.as_str());
        // Where the repository ends: a `.git` segment, else its owner and name on a known host, else the whole path; a `@ref`
        // on its last segment.
        let at = |s: &str| s.split_once('@').map_or(s, |(name, _)| name).to_owned();
        let end = (segments.iter().position(|s| at(s).ends_with(".git")))
            .or_else(|| named.then_some(1).filter(|_| segments.len() >= 2))
            .unwrap_or(segments.len().saturating_sub(1));
        if segments.is_empty() {
            return Some(Err(refused("it names no repository")));
        }
        let mut reference = None;
        if let Some((name, written)) = segments[end].split_once('@') {
            reference = Some(written.to_owned());
            segments[end] = name;
        }
        let repository = segments[..=end].join("/");
        let mut inside: Vec<&str> = segments[end + 1..].to_vec();
        // A GitHub page: `/tree/<ref>/<path>` or `/blob/<ref>/<path>`.
        if reference.is_none() && matches!(inside.first(), Some(&"tree" | &"blob")) && inside.len() >= 2 {
            reference = Some(inside[1].to_owned());
            inside.drain(..2);
        }
        let mut path = inside.join("/");
        for pair in fragment.split('&') {
            if let Some(folder) = pair.strip_prefix("subdirectory=") {
                let folder = folder.trim_matches('/');
                path = [folder, path.as_str()].iter().filter(|p| !p.is_empty()).copied().collect::<Vec<_>>().join("/");
            }
        }
        let valid = |r: &str| !r.is_empty() && !r.contains("..") && r.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/' | '+'));
        if reference.as_deref().is_some_and(|r| !valid(r)) {
            return Some(Err(refused("its ref isn't a branch, tag or commit")));
        }
        if path.split('/').any(|part| part == ".." || part == ".") {
            return Some(Err(refused("its path leaves the repository")));
        }
        Some(Ok(Self { url: format!("https://{host}/{repository}"), reference, path }))
    }

    /// The repository as it is named whatever its spelling: no `.git`, its host lowercase.
    pub fn repository(&self) -> &str {
        self.url.strip_suffix(".git").unwrap_or(&self.url)
    }
}

/// `git+<url>@<commit>[#subdirectory=<folder>]`: code at a repository's commit, as pip and uv name it (PEP 610's VCS URL).
pub fn git_origin(url: &str, commit: &str, folder: &str) -> String {
    match folder.trim_matches('/') {
        "" => format!("git+{url}@{commit}"),
        folder => format!("git+{url}@{commit}#subdirectory={folder}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_target_parses_first_party_two_segment_and_drops_org_on_display() {
        for (input, pkg, func) in [
            ("qwen-image-2/image", "qwen-image-2", "image"),
            ("flux-2/image", "flux-2", "image"),
            ("flux.3-klein/image", "flux.3-klein", "image"),
            ("face-identity/refine_faces", "face-identity", "refine_faces"),
            ("qwen4/ask", "qwen4", "ask"),
            ("Qwen-Image-2/image", "qwen-image-2", "image"),
        ] {
            let parsed = PackageTarget::parse(input).expect("valid first-party target");
            assert_eq!(parsed.org, "_");
            assert_eq!(parsed.package, pkg);
            assert_eq!(parsed.function, func);
            assert!(parsed.is_first_party());
            assert_eq!(parsed.package_id(), format!("_/{pkg}"));
            assert_eq!(parsed.display_package(), pkg);
            assert_eq!(parsed.canonical_id(), format!("_/{pkg}/{func}"));
            assert_eq!(parsed.to_string(), format!("{pkg}/{func}"));
        }
    }

    #[test]
    fn package_target_normalizes_explicit_root_org_prefix() {
        let bare = PackageTarget::parse("qwen-image-2/image").expect("bare first-party");
        let explicit = PackageTarget::parse("_/qwen-image-2/image").expect("explicit _/ target");
        assert_eq!(bare, explicit);
        assert_eq!(explicit.org, "_");
        assert_eq!(explicit.package, "qwen-image-2");
        assert_eq!(explicit.function, "image");
        assert!(explicit.is_first_party());
        assert_eq!(explicit.to_string(), "qwen-image-2/image");
        assert_eq!(explicit.canonical_id(), "_/qwen-image-2/image");
    }

    #[test]
    fn package_target_parses_third_party_three_segment_and_preserves_org() {
        let parsed = PackageTarget::parse("alice/anime-detailer/refine").expect("3-segment target");
        assert_eq!(parsed.org, "alice");
        assert_eq!(parsed.package, "anime-detailer");
        assert_eq!(parsed.function, "refine");
        assert!(!parsed.is_first_party());
        assert_eq!(parsed.package_id(), "alice/anime-detailer");
        assert_eq!(parsed.display_package(), "alice/anime-detailer");
        assert_eq!(parsed.canonical_id(), "alice/anime-detailer/refine");
        assert_eq!(parsed.to_string(), "alice/anime-detailer/refine");

        // Org and package normalize to lowercase while function retains case.
        let mixed = PackageTarget::parse("Alice/Anime-Detailer/RefineFaces").expect("mixed case");
        assert_eq!(mixed.org, "alice");
        assert_eq!(mixed.package, "anime-detailer");
        assert_eq!(mixed.function, "RefineFaces");
        assert_eq!(mixed.to_string(), "alice/anime-detailer/RefineFaces");
    }

    #[test]
    fn package_target_round_trips_display_and_from_str() {
        for raw in [
            "qwen-image-2/image",
            "flux-2/image",
            "face-identity/refine_faces",
            "qwen4/ask",
            "alice/anime-detailer/refine",
            "cozy-labs/flux.3-klein/generate_v2",
        ] {
            let parsed: PackageTarget = raw.parse().expect("FromStr succeeds");
            let formatted = parsed.to_string();
            assert_eq!(formatted, raw);
            let reparsed: PackageTarget = formatted.parse().expect("round-trip FromStr succeeds");
            assert_eq!(reparsed, parsed);
        }

        // Explicit `_/` round-trips to silent first-party display form.
        let explicit: PackageTarget = "_/qwen-image-2/image".parse().expect("explicit _/");
        assert_eq!(explicit.to_string(), "qwen-image-2/image");
        assert_eq!(
            explicit.to_string().parse::<PackageTarget>().expect("reparse"),
            explicit
        );
    }

    #[test]
    fn package_target_rejects_invalid_segments_and_chars() {
        for bad in [
            "",
            "   ",
            "qwen-image-2",
            "auto",
            "_/qwen-image-2",
            "alice/_/refine",
            "_/_/refine",
            "a/b/c/d",
            "/qwen-image-2/image",
            "qwen-image-2/",
            "qwen-image-2//image",
            "alice//refine",
            "alice/pkg/",
            "qwen-image-2/image@0.1.0",
            "alice/anime detailer/refine",
            "alice/anime:detailer/refine",
            "../evil/fn",
            "./local/fn",
            "alice/../refine",
            "alice/./refine",
            "alice/pkg/..",
            "alice/pkg/.",
            " qwen-image-2/image",
            "qwen-image-2/image ",
        ] {
            let Err(err) = PackageTarget::parse(bad) else {
                panic!("expected PackageTarget::parse({bad:?}) to fail");
            };
            assert_eq!(err.code, "target_malformed", "bad error code for {bad:?}");
        }
    }

    #[test]
    fn package_target_from_package_and_function_normalizes_wire_and_bare_ids() {
        let from_wire =
            PackageTarget::from_package_and_function("_/qwen-image-2", "image").unwrap();
        let from_bare = PackageTarget::from_package_and_function("qwen-image-2", "image").unwrap();
        assert_eq!(from_wire, from_bare);
        assert_eq!(from_wire.to_string(), "qwen-image-2/image");

        let third_party =
            PackageTarget::from_package_and_function("alice/anime-detailer", "refine").unwrap();
        assert_eq!(third_party.to_string(), "alice/anime-detailer/refine");
        assert_eq!(third_party.package_id(), "alice/anime-detailer");
    }

    #[test]
    fn preserves_special_targets_and_published_compatibility() {
        // `cozy/auto` and `_/cozy/auto` both parse cleanly and display as `cozy/auto`.
        let cozy_auto = PackageTarget::parse("cozy/auto").unwrap();
        assert_eq!(cozy_auto, PackageTarget::parse("_/cozy/auto").unwrap());
        assert_eq!(cozy_auto.to_string(), "cozy/auto");
        assert_eq!(display_target("cozy/auto"), "cozy/auto");
        assert_eq!(display_target("_/cozy/auto"), "cozy/auto");

        // Single-segment `auto` and package aliases stay intact in `Published::parse` and `display_target`.
        let pub_auto = Published::parse("auto").unwrap();
        assert_eq!(pub_auto.package, "_/auto");
        assert_eq!(pub_auto.function, None);
        assert_eq!(pub_auto.package_target(), None);
        assert_eq!(pub_auto.display_package(), "auto");
        assert_eq!(display_target("auto"), "auto");

        let pub_first_party = Published::parse("qwen-image-2/image@0.2.0").unwrap();
        assert_eq!(pub_first_party.package, "_/qwen-image-2");
        assert_eq!(pub_first_party.function.as_deref(), Some("image"));
        assert_eq!(pub_first_party.release.as_deref(), Some("0.2.0"));
        assert_eq!(
            pub_first_party.package_target(),
            Some(PackageTarget::parse("qwen-image-2/image").unwrap())
        );
        assert_eq!(
            display_target("_/qwen-image-2/image@0.2.0"),
            "qwen-image-2/image@0.2.0"
        );

        let pub_third_party = Published::parse("alice/anime-detailer/refine@1.0.0").unwrap();
        assert_eq!(pub_third_party.package, "alice/anime-detailer");
        assert_eq!(pub_third_party.function.as_deref(), Some("refine"));
        assert_eq!(pub_third_party.owned, None);
        assert_eq!(
            pub_third_party.package_target(),
            Some(PackageTarget::parse("alice/anime-detailer/refine").unwrap())
        );
        assert_eq!(
            display_target("alice/anime-detailer/refine@1.0.0"),
            "alice/anime-detailer/refine@1.0.0"
        );

        // `x/y` can be account x's package y, but the name of a package of Cozy's own is only that package's.
        assert_eq!(Published::parse("alice/pkg").unwrap().owned.as_deref(), Some("alice/pkg"));
        assert_eq!(Published::package("alice/pkg@1.0.0").unwrap(), ("alice/pkg".to_owned(), Some("1.0.0".to_owned())));
        for own in ["flux.3-klein", "FLUX-3-klein", "qwen4", "sdxl", "ideogram-4"] {
            assert_eq!(Published::parse(&format!("{own}/image@1.0.0")).unwrap().owned, None, "{own}");
            assert_eq!(Published::package(&format!("{own}/image")).unwrap_err().code, "package_ref_invalid", "{own}");
            assert_eq!(Published::package(own).unwrap().0, format!("_/{}", own.to_ascii_lowercase()));
        }

        // Local path targets pass through `display_target` untouched.
        assert_eq!(display_target("./script.py/run"), "./script.py/run");
        assert_eq!(display_package("_/qwen-image-2"), "qwen-image-2");
        assert_eq!(display_package("alice/anime-detailer"), "alice/anime-detailer");
    }
}

