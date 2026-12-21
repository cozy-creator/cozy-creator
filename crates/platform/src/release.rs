//! A `cozy` release, as `cozy update` and a machine's update fetch one: its dist-manifest.json names
//! this target's archive and its sha256, and one of the release's GitHub attestations of that digest
//! (`<archive>.sigstore.jsonl`, one Sigstore bundle per line) must verify as this repo's release
//! workflow run from that release's own tag, pinned by GitHub repository id so a rename keeps
//! verifying and a repo that takes an old name never does. Rolling RC `cozy` builds (`rc-dev.yaml`)
//! and `cozy-llama` / Strassen runtime releases (`cozy-publish.yaml`, `rc-dev.yaml`,
//! `_build-llama.yaml`, plus legacy `strassen-publish.yaml`, `strassen-rc-dev.yaml`) are verified
//! the same way (xs-248).
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read as _, Seek as _},
    path::{Component, Path, PathBuf},
};

use sigstore_verify::{
    VerificationPolicy, VerificationResult,
    trust_root::{SigstoreInstance, TrustedRoot},
    types::{Artifact, Bundle, Sha256Hash},
};

pub(crate) const RELEASES: &str = "https://github.com/cozy-creator/cozy-creator/releases";
const ISSUER: &str = "https://token.actions.githubusercontent.com";
/// cozy-creator's GitHub id, which a rename keeps.
const REPOSITORY_ID: &str = "1345607976";

/// Who may sign: one of a repository's workflows (`.github/workflows/<file>`), run from one of `refs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workflow {
    repository_id: &'static str,
    files: &'static [&'static str],
    refs: Vec<String>,
    /// Also allow release-candidate branches `refs/heads/rc/<X.Y.Z>` of the pinned repository
    /// (used only by moving `strassen-rc-dev` until `cozy-llama` is retired by D3).
    allow_rc_branches: bool,
}

impl Workflow {
    /// cozy's release workflow, from the exact tag of release `version` (`refs/tags/v<version>`).
    /// A hard cut (Paul 10-24, xs-248): releases signed by release.yml or branch refs are refused.
    pub fn cozy(version: &str) -> Self {
        Self {
            repository_id: REPOSITORY_ID,
            files: &["cozy-publish.yaml"],
            refs: vec![format!("refs/tags/v{version}")],
            allow_rc_branches: false,
        }
    }

    /// The workflow that publishes rolling RC `cozy` builds (`rc-dev.yaml`) on exact branch
    /// `refs/heads/rc/<rc_version>` in `cozy-creator/cozy-creator` (xs-248).
    pub fn rc_dev(rc_version: &str) -> Self {
        Self {
            repository_id: REPOSITORY_ID,
            files: &["rc-dev.yaml"],
            refs: vec![format!("refs/heads/rc/{rc_version}")],
            allow_rc_branches: false,
        }
    }

    /// The workflows that publish `cozy-llama` / Strassen native runtime releases (`strassen-v*` /
    /// `strassen-rc-*`) in `cozy-creator/cozy-creator` (`_build-llama.yaml`, `cozy-publish.yaml`,
    /// legacy `strassen-publish.yaml`, and `rc-dev.yaml` for `strassen-rc-*`).
    /// Versioned `strassen-v<ver>` releases verify ONLY when signed at exact `refs/tags/strassen-v<ver>`
    /// or their paired release tag `refs/tags/v<ver>` (xs-248); rolling `strassen-rc-<X.Y.Z>`
    /// releases verify at `refs/tags/<tag>` or their exact matching `refs/heads/rc/<X.Y.Z>` branch.
    pub fn strassen(tag: &str) -> Self {
        let mut refs = vec![format!("refs/tags/{tag}")];
        let files: &'static [&'static str] = if let Some(ver) = tag.strip_prefix("strassen-v") {
            if !ver.is_empty() {
                refs.push(format!("refs/tags/v{ver}"));
            }
            &["strassen-publish.yaml", "cozy-publish.yaml", "_build-llama.yaml"]
        } else if let Some(rc) = tag.strip_prefix("strassen-rc-") {
            if is_rc_branch_version(rc) {
                refs.push(format!("refs/heads/rc/{rc}"));
            }
            &[
                "strassen-publish.yaml",
                "cozy-publish.yaml",
                "rc-dev.yaml",
                "_build-llama.yaml",
            ]
        } else {
            &["strassen-publish.yaml", "cozy-publish.yaml", "_build-llama.yaml"]
        };
        Self {
            repository_id: REPOSITORY_ID,
            files,
            refs,
            allow_rc_branches: false,
        }
    }

    /// The workflows that publish moving `cozy-llama` RC-dev bundles (`strassen-rc-dev`)
    /// in `cozy-creator/cozy-creator` from an `rc/X.Y.Z` branch (`_build-llama.yaml`,
    /// `rc-dev.yaml`, and legacy `strassen-rc-dev.yaml`).
    pub fn strassen_rc_dev() -> Self {
        Self {
            repository_id: REPOSITORY_ID,
            files: &["strassen-rc-dev.yaml", "rc-dev.yaml", "_build-llama.yaml"],
            refs: vec![],
            allow_rc_branches: true,
        }
    }

    fn matches_signer(&self, repository: &str, signer: &str) -> bool {
        if repository.is_empty() {
            return false;
        }
        let exact = self.files.iter().any(|file| {
            self.refs
                .iter()
                .any(|at| signer == format!("{repository}/.github/workflows/{file}@{at}"))
        });
        let rc_branch = self.allow_rc_branches
            && self.files.iter().any(|file| {
                signer
                    .strip_prefix(&format!("{repository}/.github/workflows/{file}@refs/heads/rc/"))
                    .is_some_and(is_rc_branch_version)
            });
        exact || rc_branch
    }

    fn said(&self) -> String {
        let workflows = self.files.join(" or ");
        if self.refs.is_empty() && self.allow_rc_branches {
            return format!(
                "{workflows} of GitHub repository {} from refs/heads/rc/*",
                self.repository_id
            );
        }
        let rc = if self.allow_rc_branches { " or refs/heads/rc/*" } else { "" };
        format!(
            "{workflows} of GitHub repository {} from {}{rc}",
            self.repository_id,
            self.refs.join(" or ")
        )
    }
}

/// The dist target this build is.
pub const TARGET: &str = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    "x86_64-unknown-linux-gnu"
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    "aarch64-unknown-linux-gnu"
} else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    "aarch64-apple-darwin"
} else if cfg!(all(windows, target_arch = "x86_64")) {
    "x86_64-pc-windows-msvc"
} else if cfg!(all(windows, target_arch = "aarch64")) {
    "aarch64-pc-windows-msvc"
} else {
    "unreleased"
};

/// Why a release is refused: `code` is `release_not_found`, `release_unavailable` or `unattested`.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct Refused {
    pub code: &'static str,
    pub message: String,
}

/// One release's archive for this target.
pub struct Release {
    pub version: String,
    /// Its file name (`cozy-x86_64-unknown-linux-gnu.tar.gz`).
    pub archive: String,
    pub sha256: String,
    tag: String,
}

/// Where release `version`'s files are; `None`: the newest's.
pub fn dir(version: Option<&str>) -> Result<String, Refused> {
    let Some(v) = version else {
        return Ok(format!("{RELEASES}/latest/download"));
    };
    let valid = |c: u8| c.is_ascii_alphanumeric() || b".-+".contains(&c);
    match !v.is_empty() && v.bytes().all(valid) {
        true => Ok(format!("{RELEASES}/download/v{v}")),
        false => Err(not_found(format!("{v:?} is not a cozy release version"))),
    }
}

impl Release {
    /// This target's archive in `manifest`, the dist-manifest.json in `dir`; cozy `wanted` when named.
    pub fn read(dir: &str, manifest: &str, wanted: Option<&str>) -> Result<Self, Refused> {
        #[derive(serde::Deserialize)]
        struct Manifest {
            announcement_tag: String,
            releases: Vec<App>,
            artifacts: BTreeMap<String, Archive>,
        }
        #[derive(serde::Deserialize)]
        struct App {
            app_name: String,
            app_version: String,
        }
        #[derive(serde::Deserialize)]
        struct Archive {
            kind: String,
            #[serde(default)]
            target_triples: Vec<String>,
            #[serde(default)]
            checksums: BTreeMap<String, String>,
        }
        let manifest: Manifest = serde_json::from_str(manifest).map_err(|e| {
            refused(
                "release_unavailable",
                format!("{dir}/dist-manifest.json: {e}"),
            )
        })?;
        let version = (manifest.releases.into_iter())
            .find(|r| r.app_name == "cozy")
            .map(|r| r.app_version)
            .ok_or_else(|| not_found(format!("{dir} holds no cozy release")))?;
        if let Some(wanted) = wanted.filter(|w| *w != version) {
            return Err(not_found(format!(
                "{dir} holds cozy {version}, not {wanted}"
            )));
        }
        let (archive, sha256) = (manifest.artifacts.into_iter())
            .find(|(_, a)| {
                a.kind == "executable-zip" && a.target_triples.iter().any(|t| t == TARGET)
            })
            .and_then(|(name, mut a)| Some((name, a.checksums.remove("sha256")?)))
            .ok_or_else(|| not_found(format!("cozy {version} has no build for {TARGET}")))?;
        Ok(Self {
            version,
            archive,
            sha256,
            tag: manifest.announcement_tag,
        })
    }

    /// The archive on GitHub.
    pub fn url(&self) -> String {
        format!("{RELEASES}/download/{}/{}", self.tag, self.archive)
    }

    /// The release workflow run that signed the archive's sha256 (`attested`).
    pub fn signer(&self, bundles: &str, lines: &str) -> Result<String, Refused> {
        attested(&self.sha256, bundles, lines, &Workflow::cozy(&self.version))
    }

    /// The release's `cozy` out of its archive into `out`: dist's `.tar.gz` holds `<its stem>/cozy`,
    /// its `.zip` `cozy.exe`.
    pub fn unpack(
        &self,
        archive: impl io::Read + io::Seek,
        out: &mut impl io::Write,
    ) -> io::Result<u64> {
        let member = match self.archive.strip_suffix(".tar.gz") {
            Some(stem) => format!("{stem}/cozy"),
            None => "cozy.exe".into(),
        };
        crate::tools::unpack(archive, &member, out)
    }
}

/// Verified Sigstore signer identity and source commit SHA (`source_repository_digest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedBundle {
    pub signer: String,
    pub commit: String,
}

/// The workflow run that signed `sha256`: the first of `lines`, the bundles read from `bundles`, that attests it as
/// `workflow`'s (Sigstore public good).
pub fn attested(sha256: &str, bundles: &str, lines: &str, workflow: &Workflow) -> Result<String, Refused> {
    attested_details(sha256, bundles, lines, workflow).map(|verified| verified.signer)
}

/// Like [`attested`], also returning the Fulcio certificate's signed commit SHA (`source_repository_digest`).
pub fn attested_details(
    sha256: &str,
    bundles: &str,
    lines: &str,
    workflow: &Workflow,
) -> Result<VerifiedBundle, Refused> {
    let unattested = |why: String| refused("unattested", format!("no bundle in {bundles} verifies as {}: {why}", workflow.said()));
    let digest = Sha256Hash::from_hex(sha256).map_err(|e| unattested(e.to_string()))?;
    let root = TrustedRoot::from_embedded(SigstoreInstance::PublicGood).map_err(|e| unattested(e.to_string()))?;
    let policy = VerificationPolicy::any_identity().require_issuer(ISSUER);
    let mut seen = Vec::new();
    for line in lines.lines().filter(|line| !line.trim().is_empty()) {
        let verified = (Bundle::from_json(line).map_err(|e| e.to_string()))
            .and_then(|bundle| sigstore_verify::verify(Artifact::from_digest(digest), &bundle, &policy, &root).map_err(|e| e.to_string()))
            .and_then(|result| signed_by(&result, workflow));
        match verified {
            Ok(verified) => return Ok(verified),
            Err(e) => seen.push(e),
        }
    }
    Err(unattested(format!("[{}]", seen.join("; "))))
}

/// Verifies rolling RC `SHA256SUMS` against `SHA256SUMS.sigstore.jsonl` signed by `rc-dev.yaml`
/// on `refs/heads/rc/<rc_version>` in `cozy-creator/cozy-creator` (xs-248).
pub fn rc_dev_sums(
    rc_version: &str,
    sums: &str,
    bundles: &str,
    lines: &str,
) -> Result<VerifiedBundle, Refused> {
    use sha2::Digest as _;
    let sha256 = hex::encode(sha2::Sha256::digest(sums.as_bytes()));
    attested_details(&sha256, bundles, lines, &Workflow::rc_dev(rc_version))
}

/// Verifies a rolling RC `cozy` binary's `sha256` against its `<file>.sigstore.jsonl` bundle signed
/// by `rc-dev.yaml` on `refs/heads/rc/<rc_version>`, and checks that the certificate's signed commit
/// (`source_repository_digest`) starts with `expected_commit_prefix` (`+g<sha8>`) (xs-248).
pub fn rc_dev_build(
    rc_version: &str,
    sha256: &str,
    expected_commit_prefix: &str,
    bundles: &str,
    lines: &str,
) -> Result<VerifiedBundle, Refused> {
    if expected_commit_prefix.len() < 7
        || !expected_commit_prefix.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(refused(
            "unattested",
            format!("invalid RC build commit prefix {expected_commit_prefix:?}"),
        ));
    }
    let verified = attested_details(sha256, bundles, lines, &Workflow::rc_dev(rc_version))?;
    let expected_lower = expected_commit_prefix.to_ascii_lowercase();
    let commit_lower = verified.commit.to_ascii_lowercase();
    if commit_lower.len() != 40 || !commit_lower.starts_with(&expected_lower) {
        return Err(refused(
            "unattested",
            format!(
                "bundle in {bundles} signed commit {:?}, which does not match build commit +g{expected_lower}",
                verified.commit
            ),
        ));
    }
    Ok(verified)
}

/// The signer and commit, when the certificate is `workflow`'s repository (by id) and the signer is that workflow at one of its refs.
fn signed_by(result: &VerificationResult, workflow: &Workflow) -> Result<VerifiedBundle, String> {
    let signer = result.identity().map_or("", |id| id.as_str());
    let claims = result.certificate().map(|cert| &cert.ci_claims);
    let repository = claims.and_then(|c| c.source_repository_uri.as_deref()).unwrap_or_default();
    let id = claims.and_then(|c| c.source_repository_identifier.as_deref()).unwrap_or_default();
    let commit = claims.and_then(|c| c.source_repository_digest.as_deref()).unwrap_or_default();
    let ours = workflow.matches_signer(repository, signer);
    if result.certificate_verified() && id == workflow.repository_id && ours {
        Ok(VerifiedBundle {
            signer: signer.to_owned(),
            commit: commit.to_owned(),
        })
    } else {
        Err(format!("signed by {signer} (GitHub repository {id})"))
    }
}

fn is_rc_branch_version(rest: &str) -> bool {
    let mut parts = rest.split('.');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(a), Some(b), Some(c), None)
            if !a.is_empty() && !b.is_empty() && !c.is_empty()
            && a.bytes().all(|x| x.is_ascii_digit())
            && b.bytes().all(|x| x.is_ascii_digit())
            && c.bytes().all(|x| x.is_ascii_digit())
    )
}

/// Whether `tag` is a valid Strassen release tag (`strassen-v*` or `strassen-rc-*`).
pub fn strassen_tag_valid(tag: &str) -> bool {
    let tail = tag
        .strip_prefix("strassen-v")
        .or_else(|| tag.strip_prefix("strassen-rc-"));
    tail.is_some_and(|rest| {
        !rest.is_empty()
            && !tag.contains("..")
            && tag.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    })
}

/// Download directory URL for a Strassen release tag (`strassen-v*` or `strassen-rc-*`).
pub fn strassen_dir(tag: &str) -> Result<String, Refused> {
    match strassen_tag_valid(tag) {
        true => Ok(format!("{RELEASES}/download/{tag}")),
        false => Err(not_found(format!("{tag:?} is not a Strassen release tag (expected strassen-v* or strassen-rc-*)"))),
    }
}

/// The `strassen-runtime-<triple>.<ext>` archive name for this host target.
pub fn strassen_archive_name() -> Result<String, Refused> {
    match TARGET {
        "unreleased" => Err(not_found(format!("no Strassen runtime release exists for {TARGET}"))),
        target if cfg!(windows) => Ok(format!("strassen-runtime-{target}.zip")),
        target => Ok(format!("strassen-runtime-{target}.tar.gz")),
    }
}

/// Download directory URL for the moving Strassen RC-dev release (`strassen-rc-dev`).
pub fn strassen_rc_dev_dir() -> String {
    format!("{RELEASES}/download/strassen-rc-dev")
}

/// Verifies `STRASSEN-SHA256SUMS` against `STRASSEN-SHA256SUMS.sigstore.jsonl` signed by
/// `strassen-publish.yaml` in `cozy-creator/cozy-creator`.
pub fn strassen_sums(tag: &str, sums: &str, bundles: &str, lines: &str) -> Result<String, Refused> {
    use sha2::Digest as _;
    let sha256 = hex::encode(sha2::Sha256::digest(sums.as_bytes()));
    attested(&sha256, bundles, lines, &Workflow::strassen(tag))
}

/// Verifies `strassen-rc-dev-manifest.json` against `strassen-rc-dev-manifest.json.sigstore.jsonl`
/// signed by `strassen-rc-dev.yaml` in `cozy-creator/cozy-creator` on `refs/heads/rc/*`.
pub fn strassen_rc_dev_manifest(manifest: &str, bundles: &str, lines: &str) -> Result<String, Refused> {
    use sha2::Digest as _;
    let sha256 = hex::encode(sha2::Sha256::digest(manifest.as_bytes()));
    attested(&sha256, bundles, lines, &Workflow::strassen_rc_dev())
}

/// Extracts the 64-hex SHA-256 digest of `asset` from a `SHA256SUMS` / `STRASSEN-SHA256SUMS` file.
pub fn parse_sha256sums(sums: &str, asset: &str) -> Option<String> {
    for line in sums.lines() {
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else { continue };
        let Some(name) = parts.next() else { continue };
        let name = name.strip_prefix('*').unwrap_or(name);
        if name == asset && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Kind of file inside a Strassen runtime hot-swap update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrassenFileKind {
    /// Native executor binary (`cozy-runtime[.exe]`, `cozy-llama[.exe]`, `cozy-llm[.exe]`).
    Executable,
    /// Native shared library (`libvarena.so`/`libvarena.dylib`/`varena.dll`, or verified release
    /// `libllama*`/`libmtmd*`/`libggml*` and bundled NVIDIA CUDA/cuDNN runtime libraries).
    Library,
}

/// Exact filename of the universal Apple Silicon Metal shader library bundled in macOS
/// Strassen runtime releases (covers M1–M5 in a single ~100 KiB `.metallib`).
pub const STRASSEN_APPLE_METALLIB: &str = "strassen_kernels_apple.metallib";

/// Whether `name` refers to a protected per-SM CUDA kernel sidecar library.
/// Per-SM CUDA sidecars (`libstrassen_kernels_sm*.so`, `strassen_kernels_sm*.dll`) are NEVER
/// modified by archive-based Strassen runtime updates (dev single-file hot-swaps are validated
/// separately via [`is_exact_cuda_sidecar_filename`] + ABI `SIDECAR_SCHEMA_HASH` probing).
///
/// The exact universal Apple Silicon Metal shader library (`strassen_kernels_apple.metallib`)
/// is NOT a per-SM CUDA sidecar and is allowed as a bundled Strassen runtime library.
pub fn is_strassen_sidecar_name(name: &str) -> bool {
    if name == STRASSEN_APPLE_METALLIB {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.starts_with("libstrassen_kernels_sm")
        || lower.starts_with("strassen_kernels_sm")
        || lower.contains("strassen_kernels")
}

/// Whether `name` is an exact, single-segment precompiled per-SM CUDA kernel sidecar filename
/// (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.so` or
/// `strassen_kernels_sm{86,89,120}.dll`), with zero path separators or traversal (`cr-404`).
///
/// Used exclusively to permit dev-gated single-file `--strassen <local.so|.dll>` hot-swaps while
/// keeping untrusted `.tar.gz`/`.zip` archive extraction strictly protected against sidecars.
pub fn is_exact_cuda_sidecar_filename(name: &str) -> bool {
    matches!(
        name,
        "libstrassen_kernels_sm80.so"
            | "libstrassen_kernels_sm86.so"
            | "libstrassen_kernels_sm89.so"
            | "libstrassen_kernels_sm90.so"
            | "libstrassen_kernels_sm100.so"
            | "libstrassen_kernels_sm103.so"
            | "libstrassen_kernels_sm120.so"
            | "libstrassen_kernels_sm121.so"
            | "strassen_kernels_sm86.dll"
            | "strassen_kernels_sm89.dll"
            | "strassen_kernels_sm120.dll"
    )
}

/// Whether `name` is an allowed Strassen bundle archive filename (`.tar.gz`, `.tgz`, `.zip`).
pub fn is_strassen_archive_name(name: &str) -> bool {
    if name.contains(['/', '\\', '\0']) || name.contains("..") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let ext_ok = lower.ends_with(".tar.gz") || lower.ends_with(".tgz") || lower.ends_with(".zip");
    ext_ok
        && !lower.ends_with(".whl")
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

/// Validates and classifies a single Strassen filename against the strict allowlist.
/// Sidecars (`libstrassen_kernels_sm*.so` / `strassen_kernels_sm*.dll`) and unsafe paths are
/// explicitly refused with code `strassen_sidecar_protected`.
pub fn classify_strassen_file(name: &str, allow_llama_libs: bool) -> Result<StrassenFileKind, Refused> {
    if name.is_empty() || name.contains(['/', '\\', '\0']) || name.contains("..") {
        return Err(refused(
            "strassen_sidecar_protected",
            format!("refusing unsafe Strassen path {name:?}"),
        ));
    }
    if name == STRASSEN_APPLE_METALLIB {
        return Ok(StrassenFileKind::Library);
    }
    if is_strassen_sidecar_name(name) {
        return Err(refused(
            "strassen_sidecar_protected",
            format!("refusing to modify protected per-SM CUDA kernel sidecar `{name}`"),
        ));
    }
    match name {
        "cozy-runtime" | "cozy-runtime.exe" | "cozy-llama" | "cozy-llama.exe" | "cozy-llm" | "cozy-llm.exe" => {
            Ok(StrassenFileKind::Executable)
        }
        "libvarena.so" | "libvarena.dylib" | "varena.dll" => Ok(StrassenFileKind::Library),
        _ if allow_llama_libs && (is_llama_shared_lib(name) || is_cuda_runtime_shared_lib(name)) => {
            Ok(StrassenFileKind::Library)
        }
        _ => Err(refused(
            "strassen_file_refused",
            format!("`{name}` is not an allowed Strassen runtime binary or library"),
        )),
    }
}

fn is_llama_shared_lib(name: &str) -> bool {
    if !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-+".contains(&c)) {
        return false;
    }
    let unix_so = (name.starts_with("libllama") || name.starts_with("libmtmd") || name.starts_with("libggml"))
        && (name.ends_with(".so")
            || name
                .split_once(".so.")
                .is_some_and(|(_, ver)| !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit() || b == b'.')));
    let macos_dylib = (name.starts_with("libllama") || name.starts_with("libmtmd") || name.starts_with("libggml"))
        && name.ends_with(".dylib");
    let win_dll = (name.starts_with("llama") || name.starts_with("mtmd") || name.starts_with("ggml"))
        && name.ends_with(".dll");
    unix_so || macos_dylib || win_dll
}

/// Verified-release NVIDIA CUDA, NVRTC, and cuDNN 9 redistrib runtime shared libraries bundled
/// alongside `cozy-llama` so consumer Linux and Windows hosts with only the display driver
/// (`libcuda.so.1` / `nvcuda.dll`) run without installing the CUDA Toolkit or cuDNN separately.
fn is_cuda_runtime_shared_lib(name: &str) -> bool {
    if let Some(stem) = name.strip_suffix(".dll") {
        if let Some(ver) = stem.strip_prefix("nvrtc64_") {
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            return match ver.split_once('_') {
                Some((major, minor)) => digits(major) && digits(minor),
                None => digits(ver),
            };
        }
        let rest = [
            "cublasLt64_",
            "cublas64_",
            "cudart64_",
            "cudnn64_",
            "cudnn_ops64_",
            "cudnn_graph64_",
            "cudnn_cnn64_",
            "cudnn_engines_precompiled64_",
            "cudnn_engines_runtime_compiled64_",
            "cudnn_heuristic64_",
            "nvrtc-builtins64_",
        ]
        .iter()
        .find_map(|prefix| stem.strip_prefix(prefix));
        return rest.is_some_and(|ver| !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit()));
    }
    const LINUX_CUDA_PREFIXES: &[&str] = &[
        "libcudart",
        "libcublas",
        "libcublasLt",
        "libnvrtc",
        "libnvrtc-builtins",
        "libcudnn",
        "libcudnn_ops",
        "libcudnn_graph",
        "libcudnn_cnn",
        "libcudnn_engines_precompiled",
        "libcudnn_engines_runtime_compiled",
        "libcudnn_heuristic",
    ];
    for prefix in LINUX_CUDA_PREFIXES {
        if let Some(rest) = name.strip_prefix(prefix) {
            if rest == ".so" {
                return true;
            }
            if let Some(ver) = rest.strip_prefix(".so.") {
                return !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit() || b == b'.');
            }
        }
    }
    false
}

/// One validated entry extracted from a Strassen runtime archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedStrassenEntry {
    pub name: String,
    pub kind: StrassenFileKind,
    /// Path to the extracted file inside `out_dir` (for regular files).
    pub path: PathBuf,
    /// Relative sibling target filename when the entry is a safe symlink (e.g. `cozy-llm -> cozy-llama`).
    pub symlink_target: Option<String>,
}

/// Maximum cumulative decompressed bytes across all members of a Strassen bundle (3 GiB).
const MAX_STRASSEN_BYTES: u64 = 3 << 30;
/// Maximum total entries (including directories) in a Strassen bundle.
const MAX_STRASSEN_ENTRIES: usize = 128;
/// Slack added to the gzip decompressor cap for tar headers and 512-byte padding blocks.
const MAX_STRASSEN_TAR_STREAM_SLACK: u64 = 4 << 20;

/// Extracts a Strassen `.tar.gz` or `.zip` archive into `out_dir`, enforcing the strict allowlist,
/// cumulative decompression limits, acyclic symlink validation, and explicit sidecar/path-traversal
/// protection (`strassen_sidecar_protected`).
pub fn extract_strassen_archive(
    archive_path: &Path,
    out_dir: &Path,
    allow_llama_libs: bool,
) -> Result<Vec<ExtractedStrassenEntry>, Refused> {
    extract_strassen_archive_with_limits(
        archive_path,
        out_dir,
        allow_llama_libs,
        MAX_STRASSEN_BYTES,
        MAX_STRASSEN_ENTRIES,
    )
}

fn extract_strassen_archive_with_limits(
    archive_path: &Path,
    out_dir: &Path,
    allow_llama_libs: bool,
    max_bytes: u64,
    max_entries: usize,
) -> Result<Vec<ExtractedStrassenEntry>, Refused> {
    let io_err = |e: io::Error| refused("invalid_update", format!("reading Strassen archive: {e}"));
    fs::create_dir_all(out_dir).map_err(io_err)?;
    let mut file = fs::File::open(archive_path).map_err(io_err)?;
    let mut magic = [0u8; 2];
    file.read_exact(&mut magic).map_err(io_err)?;
    file.rewind().map_err(io_err)?;

    let mut entries = if magic == *b"PK" {
        extract_strassen_zip(file, out_dir, allow_llama_libs, max_bytes, max_entries)?
    } else if magic == [0x1f, 0x8b] {
        extract_strassen_targz(file, out_dir, allow_llama_libs, max_bytes, max_entries)?
    } else {
        return Err(refused(
            "invalid_update",
            "Strassen bundle is neither a gzip tar archive (.tar.gz) nor a zip archive (.zip)".into(),
        ));
    };

    if entries.is_empty() {
        return Err(refused(
            "invalid_update",
            "Strassen bundle contains no allowed runtime binaries or libraries".into(),
        ));
    }

    // Validate that every symlink in a verified release resolves acyclicly to a regular file
    // present in the same archive (no self-loops, cycles, or dangling links).
    let regular_files: BTreeSet<&str> = entries
        .iter()
        .filter(|e| e.symlink_target.is_none())
        .map(|e| e.name.as_str())
        .collect();
    let symlink_map: BTreeMap<&str, &str> = entries
        .iter()
        .filter_map(|e| Some((e.name.as_str(), e.symlink_target.as_deref()?)))
        .collect();
    for (&name, &target) in &symlink_map {
        let mut cur = target;
        let mut visited = BTreeSet::from([name]);
        loop {
            if regular_files.contains(cur) {
                break;
            }
            if let Some(&next) = symlink_map.get(cur) {
                if !visited.insert(cur) {
                    return Err(refused(
                        "strassen_sidecar_protected",
                        format!("symlink cycle involving `{name}` -> `{cur}` in Strassen bundle"),
                    ));
                }
                cur = next;
            } else {
                return Err(refused(
                    "strassen_sidecar_protected",
                    format!("dangling symlink `{name}` -> `{cur}` in Strassen bundle"),
                ));
            }
        }
    }

    // Regular files first, symlinks second (so symlink targets are placed first), sorted by name.
    entries.sort_by(|a, b| {
        a.symlink_target
            .is_some()
            .cmp(&b.symlink_target.is_some())
            .then_with(|| a.name.cmp(&b.name))
    });

    // Materialize validated symlinks inside `out_dir` so pre-drain executable probes resolve
    // newly staged SONAME symlinks (e.g. `libllama.so.0` / `libggml.so.0`).
    for entry in &entries {
        if let Some(target) = &entry.symlink_target {
            crate::durable::symlink(Path::new(target), &entry.path).map_err(|e| {
                refused(
                    "invalid_update",
                    format!("materializing symlink `{}` -> `{target}`: {e}", entry.name),
                )
            })?;
        }
    }

    Ok(entries)
}

fn safe_archive_member_basename(raw: &str) -> Result<Option<String>, Refused> {
    if raw.contains('\\') || raw.contains('\0') {
        return Err(refused(
            "strassen_sidecar_protected",
            format!("refusing unsafe path {raw:?} in Strassen bundle"),
        ));
    }
    let path = Path::new(raw);
    let mut normals = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let s = seg.to_str().ok_or_else(|| {
                    refused("strassen_sidecar_protected", format!("non-UTF-8 path {raw:?} in Strassen bundle"))
                })?;
                if s.contains("..") {
                    return Err(refused(
                        "strassen_sidecar_protected",
                        format!("refusing path traversal {raw:?} in Strassen bundle"),
                    ));
                }
                normals.push(s);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(refused(
                    "strassen_sidecar_protected",
                    format!("refusing path traversal {raw:?} in Strassen bundle"),
                ));
            }
        }
    }
    match normals.as_slice() {
        [] => Ok(None),
        [file] => Ok(Some((*file).to_owned())),
        [_top_dir, file] => Ok(Some((*file).to_owned())),
        _ => Err(refused(
            "strassen_sidecar_protected",
            format!("refusing nested path {raw:?} in Strassen bundle"),
        )),
    }
}

fn extract_strassen_targz(
    file: fs::File,
    out_dir: &Path,
    allow_llama_libs: bool,
    max_bytes: u64,
    max_entries: usize,
) -> Result<Vec<ExtractedStrassenEntry>, Refused> {
    let io_err = |e: io::Error| refused("invalid_update", format!("unpacking Strassen tar.gz: {e}"));
    let limited_stream = flate2::read::GzDecoder::new(file)
        .take(max_bytes.saturating_add(MAX_STRASSEN_TAR_STREAM_SLACK));
    let mut archive = tar::Archive::new(limited_stream);
    let mut seen = BTreeSet::new();
    let mut extracted = Vec::new();
    let mut entry_count: usize = 0;
    let mut total_written: u64 = 0;
    for entry in archive.entries().map_err(io_err)? {
        entry_count += 1;
        if entry_count > max_entries {
            return Err(refused(
                "invalid_update",
                format!("Strassen bundle exceeds maximum entry count ({max_entries})"),
            ));
        }
        let entry = entry.map_err(io_err)?;
        let entry_type = entry.header().entry_type();
        let raw_path = String::from_utf8(entry.path_bytes().into_owned()).map_err(|_| {
            refused("strassen_sidecar_protected", "non-UTF-8 entry path in Strassen bundle".into())
        })?;
        if entry_type.is_dir() {
            // Still validate directory entry for path traversal.
            let _ = safe_archive_member_basename(&raw_path)?;
            continue;
        }
        let Some(name) = safe_archive_member_basename(&raw_path)? else {
            continue;
        };
        let kind = classify_strassen_file(&name, allow_llama_libs)?;
        if !seen.insert(name.clone()) {
            return Err(refused("invalid_update", format!("duplicate entry `{name}` in Strassen bundle")));
        }
        if entry_type.is_symlink() {
            if !allow_llama_libs {
                return Err(refused(
                    "strassen_sidecar_protected",
                    format!("refusing symlink `{name}` in unverified Strassen bundle"),
                ));
            }
            let link = entry.link_name().map_err(io_err)?.ok_or_else(|| {
                refused("strassen_sidecar_protected", format!("symlink `{name}` has no target"))
            })?;
            let target_str = link.to_str().ok_or_else(|| {
                refused("strassen_sidecar_protected", format!("symlink `{name}` has non-UTF-8 target"))
            })?;
            if target_str == name {
                return Err(refused(
                    "strassen_sidecar_protected",
                    format!("refusing self-referential symlink `{name}` -> `{target_str}` in Strassen bundle"),
                ));
            }
            // Symlink targets must be plain sibling basenames in the same allowlist.
            let target_kind = classify_strassen_file(target_str, allow_llama_libs)?;
            if target_kind != kind {
                return Err(refused(
                    "strassen_sidecar_protected",
                    format!("symlink `{name}` -> `{target_str}` crosses executable/library boundary"),
                ));
            }
            extracted.push(ExtractedStrassenEntry {
                path: out_dir.join(&name),
                name,
                kind,
                symlink_target: Some(target_str.to_owned()),
            });
        } else if entry_type.is_file() {
            let remaining = max_bytes.saturating_sub(total_written);
            let size = entry.header().size().map_err(io_err)?;
            if size > remaining {
                return Err(refused(
                    "invalid_update",
                    format!("`{name}` exceeds cumulative Strassen bundle byte limit ({max_bytes} bytes)"),
                ));
            }
            let dest = out_dir.join(&name);
            let mut out = fs::File::create(&dest).map_err(io_err)?;
            let mut limited = entry.take(remaining.saturating_add(1));
            let written = io::copy(&mut limited, &mut out).map_err(io_err)?;
            if written > remaining {
                let _ = fs::remove_file(&dest);
                return Err(refused(
                    "invalid_update",
                    format!("`{name}` exceeds cumulative Strassen bundle byte limit ({max_bytes} bytes)"),
                ));
            }
            total_written = total_written.saturating_add(written);
            out.sync_all().map_err(io_err)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).map_err(io_err)?;
            }
            extracted.push(ExtractedStrassenEntry {
                name,
                kind,
                path: dest,
                symlink_target: None,
            });
        } else {
            return Err(refused(
                "strassen_sidecar_protected",
                format!("unsupported tar entry type for `{name}` in Strassen bundle"),
            ));
        }
    }
    Ok(extracted)
}

fn extract_strassen_zip(
    file: fs::File,
    out_dir: &Path,
    allow_llama_libs: bool,
    max_bytes: u64,
    max_entries: usize,
) -> Result<Vec<ExtractedStrassenEntry>, Refused> {
    let zip_err = |e: zip::result::ZipError| refused("invalid_update", format!("unpacking Strassen zip: {e}"));
    let io_err = |e: io::Error| refused("invalid_update", format!("unpacking Strassen zip: {e}"));
    let mut zip = zip::ZipArchive::new(file).map_err(zip_err)?;
    if zip.len() > max_entries {
        return Err(refused(
            "invalid_update",
            format!("Strassen bundle exceeds maximum entry count ({max_entries})"),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut extracted = Vec::new();
    let mut total_written: u64 = 0;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(zip_err)?;
        let raw_path = entry.name().map_err(zip_err)?.into_owned();
        if entry.is_symlink() {
            return Err(refused(
                "strassen_sidecar_protected",
                format!("refusing symlink {raw_path:?} in Strassen zip bundle"),
            ));
        }
        if entry.is_dir() {
            let _ = safe_archive_member_basename(&raw_path)?;
            continue;
        }
        let Some(name) = safe_archive_member_basename(&raw_path)? else {
            continue;
        };
        let kind = classify_strassen_file(&name, allow_llama_libs)?;
        if !seen.insert(name.clone()) {
            return Err(refused("invalid_update", format!("duplicate entry `{name}` in Strassen bundle")));
        }
        let remaining = max_bytes.saturating_sub(total_written);
        if entry.size() > remaining {
            return Err(refused(
                "invalid_update",
                format!("`{name}` exceeds cumulative Strassen bundle byte limit ({max_bytes} bytes)"),
            ));
        }
        let dest = out_dir.join(&name);
        let mut out = fs::File::create(&dest).map_err(io_err)?;
        let mut limited = entry.take(remaining.saturating_add(1));
        let written = io::copy(&mut limited, &mut out).map_err(io_err)?;
        if written > remaining {
            let _ = fs::remove_file(&dest);
            return Err(refused(
                "invalid_update",
                format!("`{name}` exceeds cumulative Strassen bundle byte limit ({max_bytes} bytes)"),
            ));
        }
        total_written = total_written.saturating_add(written);
        out.sync_all().map_err(io_err)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).map_err(io_err)?;
        }
        extracted.push(ExtractedStrassenEntry {
            name,
            kind,
            path: dest,
            symlink_target: None,
        });
    }
    Ok(extracted)
}

/// Packs allowed Strassen runtime files from `dir` into a deterministic `.tar.gz` at `out_path`,
/// explicitly excluding per-SM CUDA sidecars (`libstrassen_kernels_sm*.so` / `strassen_kernels_sm*.dll`)
/// and any non-allowlisted files. Returns the sorted list of packed filenames.
pub fn pack_strassen_dir(dir: &Path, out_path: &Path) -> io::Result<Vec<String>> {
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else { continue };
        if is_strassen_sidecar_name(&name) {
            continue;
        }
        if classify_strassen_file(&name, false).is_err() {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_file() || meta.file_type().is_symlink() {
            candidates.push((name, path));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    if candidates.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} contains no allowed Strassen runtime binaries (cozy-runtime, cozy-llama, cozy-llm, libvarena.so, libvarena.dylib)",
                dir.display()
            ),
        ));
    }
    let out_file = fs::File::create(out_path)?;
    let encoder = flate2::GzBuilder::new()
        .mtime(0)
        .write(out_file, flate2::Compression::default());
    let mut builder = tar::Builder::new(encoder);
    let mut names = Vec::with_capacity(candidates.len());
    for (name, path) in candidates {
        let mut header = tar::Header::new_gnu();
        header.set_mtime(0);
        header.set_uid(0);
        header.set_gid(0);
        header.set_mode(0o755);
        // Pack regular file bytes (following local symlinks) so dev bundles carry zero tar symlinks.
        let mut file = fs::File::open(&path)?;
        let len = file.metadata()?.len();
        header.set_entry_type(tar::EntryType::Regular);
        header.set_size(len);
        builder.append_data(&mut header, &name, &mut file)?;
        names.push(name);
    }
    let encoder = builder.into_inner()?;
    let out_file = encoder.finish()?;
    out_file.sync_all()?;
    Ok(names)
}

fn refused(code: &'static str, message: String) -> Refused {
    Refused { code, message }
}

fn not_found(message: String) -> Refused {
    refused("release_not_found", message)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "cozy-platform-release-test-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn strassen_tag_validation() {
        assert!(strassen_tag_valid("strassen-v0.29.5"));
        assert!(strassen_tag_valid("strassen-rc-0.29.0"));
        assert!(strassen_tag_valid("strassen-rc-dev"));
        assert!(strassen_tag_valid("strassen-v0.29.5-hotfix.1"));
        assert!(!strassen_tag_valid("v0.29.5"));
        assert!(!strassen_tag_valid("rc-0.29.0"));
        assert!(!strassen_tag_valid("strassen-v"));
        assert!(!strassen_tag_valid("strassen-rc-"));
        assert!(!strassen_tag_valid("strassen-v0.29.5/../evil"));
        assert!(!strassen_tag_valid("strassen-v0.29..5"));

        let wf = Workflow::strassen_rc_dev();
        assert_eq!(wf.files, &["strassen-rc-dev.yaml", "rc-dev.yaml", "_build-llama.yaml"]);
        assert!(wf.allow_rc_branches);
        assert!(wf.refs.is_empty());
        assert!(wf.said().contains("strassen-rc-dev.yaml"));
        assert!(wf.said().contains("rc-dev.yaml"));
        assert!(wf.said().contains("_build-llama.yaml"));
        assert!(wf.said().contains("refs/heads/rc/*"));
        assert_eq!(
            strassen_rc_dev_dir(),
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev"
        );
        // Empty attestation lines must refuse with `unattested`.
        let err = strassen_rc_dev_manifest("{}", "bundles.jsonl", "").unwrap_err();
        assert_eq!(err.code, "unattested");

        let repo = "https://github.com/cozy-creator/cozy-creator";
        assert!(wf.matches_signer(repo, &format!("{repo}/.github/workflows/strassen-rc-dev.yaml@refs/heads/rc/0.29.0")));
        assert!(wf.matches_signer(repo, &format!("{repo}/.github/workflows/rc-dev.yaml@refs/heads/rc/0.29.0")));
        assert!(wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/rc/0.29.0")));
        assert!(!wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/master")));
        assert!(!wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/feature")));
        assert!(!wf.matches_signer(repo, &format!("{repo}/.github/workflows/ci.yaml@refs/heads/rc/0.29.0")));

        // xs-248: versioned releases verify ONLY at their own exact tag (no master, no wildcard rc/*).
        let cozy_wf = Workflow::cozy("0.29.0");
        assert_eq!(cozy_wf.files, &["cozy-publish.yaml"]);
        assert_eq!(cozy_wf.refs, vec!["refs/tags/v0.29.0"]);
        assert!(!cozy_wf.allow_rc_branches);
        assert!(cozy_wf.matches_signer(repo, &format!("{repo}/.github/workflows/cozy-publish.yaml@refs/tags/v0.29.0")));
        assert!(!cozy_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/tags/v0.29.0")));

        let sv_wf = Workflow::strassen("strassen-v0.29.17");
        assert_eq!(sv_wf.files, &["strassen-publish.yaml", "cozy-publish.yaml", "_build-llama.yaml"]);
        assert_eq!(sv_wf.refs, vec!["refs/tags/strassen-v0.29.17", "refs/tags/v0.29.17"]);
        assert!(!sv_wf.allow_rc_branches);
        assert!(sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/strassen-publish.yaml@refs/tags/strassen-v0.29.17")));
        assert!(sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/cozy-publish.yaml@refs/tags/v0.29.17")));
        assert!(sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/tags/v0.29.17")));
        assert!(!sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/tags/v0.29.16")));
        assert!(!sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/rc/0.29.0")));
        assert!(!sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/master")));
        assert!(!sv_wf.matches_signer(repo, &format!("{repo}/.github/workflows/ci.yaml@refs/tags/v0.29.17")));

        let src_wf = Workflow::strassen("strassen-rc-0.29.0");
        assert_eq!(
            src_wf.files,
            &["strassen-publish.yaml", "cozy-publish.yaml", "rc-dev.yaml", "_build-llama.yaml"]
        );
        assert_eq!(
            src_wf.refs,
            vec!["refs/tags/strassen-rc-0.29.0", "refs/heads/rc/0.29.0"]
        );
        assert!(!src_wf.allow_rc_branches);
        assert!(src_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/rc/0.29.0")));
        assert!(src_wf.matches_signer(repo, &format!("{repo}/.github/workflows/rc-dev.yaml@refs/heads/rc/0.29.0")));
        assert!(!src_wf.matches_signer(repo, &format!("{repo}/.github/workflows/_build-llama.yaml@refs/heads/rc/0.30.0")));

        let rc_wf = Workflow::rc_dev("0.29.0");
        assert_eq!(rc_wf.files, &["rc-dev.yaml"]);
        assert_eq!(rc_wf.refs, vec!["refs/heads/rc/0.29.0"]);
        assert!(!rc_wf.allow_rc_branches);

        assert_eq!(
            rc_dev_sums("0.29.0", "deadbeef  cozy\n", "SHA256SUMS.sigstore.jsonl", "")
                .unwrap_err()
                .code,
            "unattested"
        );
        assert_eq!(
            rc_dev_build(
                "0.29.0",
                &"a".repeat(64),
                "deadbeef",
                "cozy.sigstore.jsonl",
                "{\"invalid\":true}\n"
            )
            .unwrap_err()
            .code,
            "unattested"
        );
        assert_eq!(
            rc_dev_build("0.29.0", &"a".repeat(64), "short", "cozy.sigstore.jsonl", "{}")
                .unwrap_err()
                .code,
            "unattested"
        );
    }

    #[test]
    fn strassen_allowlist_and_sidecar_protection() {
        assert_eq!(classify_strassen_file("cozy-runtime", false).unwrap(), StrassenFileKind::Executable);
        assert_eq!(classify_strassen_file("cozy-llama", false).unwrap(), StrassenFileKind::Executable);
        assert_eq!(classify_strassen_file("cozy-llm", false).unwrap(), StrassenFileKind::Executable);
        assert_eq!(classify_strassen_file("libvarena.so", false).unwrap(), StrassenFileKind::Library);
        assert_eq!(classify_strassen_file("libvarena.dylib", false).unwrap(), StrassenFileKind::Library);
        assert_eq!(classify_strassen_file("varena.dll", false).unwrap(), StrassenFileKind::Library);
        assert_eq!(
            classify_strassen_file("strassen_kernels_apple.metallib", false).unwrap(),
            StrassenFileKind::Library
        );
        assert_eq!(
            classify_strassen_file("strassen_kernels_apple.metallib", true).unwrap(),
            StrassenFileKind::Library
        );
        assert!(!is_strassen_sidecar_name("strassen_kernels_apple.metallib"));

        // Exact CUDA sidecar filenames allowed for dev-gated single-file hot-swap (`cr-404`).
        for exact in [
            "libstrassen_kernels_sm80.so",
            "libstrassen_kernels_sm86.so",
            "libstrassen_kernels_sm89.so",
            "libstrassen_kernels_sm90.so",
            "libstrassen_kernels_sm100.so",
            "libstrassen_kernels_sm103.so",
            "libstrassen_kernels_sm120.so",
            "libstrassen_kernels_sm121.so",
            "strassen_kernels_sm86.dll",
            "strassen_kernels_sm89.dll",
            "strassen_kernels_sm120.dll",
        ] {
            assert!(is_exact_cuda_sidecar_filename(exact), "expected exact match for {exact}");
        }
        for not_exact in [
            "",
            "libstrassen_kernels_sm75.so",
            "libstrassen_kernels_sm99.so",
            "libstrassen_kernels_sm89.dylib",
            "strassen_kernels_sm80.dll",
            "strassen_kernels_sm90.dll",
            "strassen_kernels_apple.metallib",
            "../libstrassen_kernels_sm89.so",
            "sub/libstrassen_kernels_sm89.so",
            "/tmp/libstrassen_kernels_sm89.so",
            "LIBSTRASSEN_KERNELS_SM89.SO",
            "libstrassen_kernels_sm89.so.bak",
            "cozy-llama",
        ] {
            assert!(!is_exact_cuda_sidecar_filename(not_exact), "expected rejection for {not_exact}");
        }

        // Llama libs allowed only for verified releases.
        assert!(classify_strassen_file("libllama.so.0", false).is_err());
        assert_eq!(classify_strassen_file("libllama.so.0", true).unwrap(), StrassenFileKind::Library);
        assert_eq!(classify_strassen_file("libmtmd.so", true).unwrap(), StrassenFileKind::Library);
        assert_eq!(classify_strassen_file("libggml-cuda.so.0", true).unwrap(), StrassenFileKind::Library);

        // macOS .dylib llama/mtmd/ggml libs allowed only for verified releases.
        for dylib in [
            "libllama.dylib",
            "libllama.0.dylib",
            "libllama.0.0.12466.dylib",
            "libmtmd.dylib",
            "libmtmd.0.dylib",
            "libggml.dylib",
            "libggml-base.dylib",
            "libggml-cpu.dylib",
            "libggml-metal.dylib",
            "libggml-metal.0.dylib",
            "libggml-blas.dylib",
        ] {
            let err = classify_strassen_file(dylib, false).unwrap_err();
            assert_eq!(err.code, "strassen_file_refused", "expected refusal for {dylib} when allow_llama_libs=false");
            assert_eq!(
                classify_strassen_file(dylib, true).unwrap(),
                StrassenFileKind::Library,
                "expected {dylib} to be allowed for verified releases"
            );
        }

        // Arbitrary .dylib and .metallib names are always refused even when allow_llama_libs=true.
        for arbitrary in [
            "libevil.dylib",
            "libSystem.B.dylib",
            "libpython3.12.dylib",
            "varena.dylib",
            "llama.dylib",
            "ggml-metal.dylib",
            "libllama.dylib.bak",
            "libllama bad.dylib",
            "evil.metallib",
            "custom_kernels.metallib",
        ] {
            let err = classify_strassen_file(arbitrary, true).unwrap_err();
            assert_eq!(err.code, "strassen_file_refused", "expected refusal for arbitrary {arbitrary}");
        }

        // Per-SM CUDA sidecars, non-canonical strassen_kernels*.metallib names, and path traversal
        // are explicitly refused with strassen_sidecar_protected.
        for bad in [
            "libstrassen_kernels_sm89.so",
            "libstrassen_kernels_sm120.so",
            "libstrassen_kernels_sm89.dylib",
            "strassen_kernels_sm86.dll",
            "strassen_kernels_other.metallib",
            "STRASSEN_KERNELS_APPLE.METALLIB",
            "../strassen_kernels_apple.metallib",
            "sub/strassen_kernels_apple.metallib",
            "../cozy-runtime",
            "../libvarena.dylib",
            "../libllama.dylib",
            "sub/libggml-metal.dylib",
            "/usr/local/lib/libllama.dylib",
            "/usr/local/bin/cozy-runtime",
        ] {
            let err = classify_strassen_file(bad, true).unwrap_err();
            assert_eq!(err.code, "strassen_sidecar_protected", "expected protected refusal for {bad}");
        }
    }

    #[test]
    fn extract_strassen_archive_accepts_macos_dylib_bundle_and_rejects_bad_dylibs() {
        let dir = TempDir::new("macos-dylib");

        // Verified macOS Metal release bundle with versioned .dylib symlinks succeeds.
        let macos_tar = dir.path().join("strassen-runtime-aarch64-apple-darwin.tar.gz");
        {
            let f = fs::File::create(&macos_tar).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            for (name, bytes) in [
                ("cozy-runtime", &b"rt"[..]),
                ("cozy-llama", &b"ll"[..]),
                ("libvarena.dylib", &b"va"[..]),
                ("strassen_kernels_apple.metallib", &b"MTLBtest"[..]),
                ("libllama.0.dylib", &b"l0"[..]),
                ("libmtmd.0.dylib", &b"m0"[..]),
                ("libggml-metal.0.dylib", &b"gm"[..]),
                ("libggml-blas.0.dylib", &b"gb"[..]),
            ] {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Regular);
                h.set_size(bytes.len() as u64);
                h.set_mode(0o755);
                tar.append_data(&mut h, name, bytes).unwrap();
            }
            for (link, target) in [
                ("cozy-llm", "cozy-llama"),
                ("libllama.dylib", "libllama.0.dylib"),
                ("libmtmd.dylib", "libmtmd.0.dylib"),
                ("libggml-metal.dylib", "libggml-metal.0.dylib"),
                ("libggml-blas.dylib", "libggml-blas.0.dylib"),
            ] {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Symlink);
                h.set_size(0);
                h.set_mode(0o755);
                tar.append_link(&mut h, link, target).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap();
        }
        let out_ok = dir.path().join("out-ok");
        let entries = extract_strassen_archive(&macos_tar, &out_ok, true).unwrap();
        assert_eq!(entries.len(), 13);
        assert!(out_ok.join("libvarena.dylib").is_file());
        assert!(out_ok.join("strassen_kernels_apple.metallib").is_file());
        assert!(out_ok.join("libllama.0.dylib").is_file());
        assert!(out_ok.join("libggml-metal.0.dylib").is_file());
        assert!(
            fs::symlink_metadata(out_ok.join("libllama.dylib"))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Unverified dev bundle with llama dylibs is refused.
        assert_eq!(
            extract_strassen_archive(&macos_tar, &dir.path().join("out-dev"), false)
                .unwrap_err()
                .code,
            "strassen_file_refused"
        );

        // Bundle containing an arbitrary .dylib is refused even for verified releases.
        let bad_dylib_tar = dir.path().join("bad-dylib.tar.gz");
        {
            let f = fs::File::create(&bad_dylib_tar).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Regular);
            h.set_size(4);
            h.set_mode(0o755);
            tar.append_data(&mut h, "libevil.dylib", &b"evil"[..]).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&bad_dylib_tar, &dir.path().join("out-evil"), true)
                .unwrap_err()
                .code,
            "strassen_file_refused"
        );

        // Bundle with path traversal on a valid dylib name is refused with strassen_sidecar_protected.
        let traversal_tar = dir.path().join("traversal-dylib.tar.gz");
        {
            let f = fs::File::create(&traversal_tar).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Regular);
            h.set_size(4);
            h.set_mode(0o755);
            tar.append_data(&mut h, "a/b/libllama.dylib", &b"evil"[..]).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&traversal_tar, &dir.path().join("out-trav"), true)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );
    }

    #[test]
    fn strassen_windows_cuda_runtime_dll_allowlist_and_zip_extraction() {
        // Verified-release Windows llama/ggml/mtmd and CUDA redistrib runtime DLLs are allowed only
        // when `allow_llama_libs=true` and refused for unverified bundles (`allow_llama_libs=false`).
        for dll in [
            "llama.dll",
            "mtmd.dll",
            "ggml.dll",
            "ggml-base.dll",
            "ggml-cpu.dll",
            "ggml-cuda.dll",
            "cublasLt64_13.dll",
            "cublas64_13.dll",
            "cudart64_13.dll",
            "cublasLt64_12.dll",
            "cublas64_12.dll",
            "cudart64_120.dll",
            "cudnn64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_engines_runtime_compiled64_9.dll",
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc-builtins64_132.dll",
        ] {
            let err = classify_strassen_file(dll, false).unwrap_err();
            assert_eq!(err.code, "strassen_file_refused", "expected refusal for {dll} when allow_llama_libs=false");
            assert_eq!(
                classify_strassen_file(dll, true).unwrap(),
                StrassenFileKind::Library,
                "expected {dll} to be allowed for verified releases"
            );
        }

        // Arbitrary, malformed, or system driver DLLs are always refused even when allow_llama_libs=true.
        for bad in [
            "cublasLt64_.dll",
            "cublas64_.dll",
            "cudart64_.dll",
            "cublasLt64_13_extra.dll",
            "cublas64_abc.dll",
            "cudart64_13.dll.bak",
            "cublasLt64_13.so",
            "nvrtc64_.dll",
            "nvrtc64_130_.dll",
            "nvrtc64__0.dll",
            "nvrtc64_130_0_extra.dll",
            "nvrtc64_abc.dll",
            "nvrtc-builtins64_.dll",
            "nvrtc-builtins64_132_extra.dll",
            "nvcuda.dll",
            "nvblas64_13.dll",
            "evil.dll",
        ] {
            let err = classify_strassen_file(bad, true).unwrap_err();
            assert_eq!(err.code, "strassen_file_refused", "expected refusal for {bad}");
        }

        // Sidecars and path traversal keep strict `strassen_sidecar_protected` refusal.
        for protected in [
            "strassen_kernels_sm86.dll",
            "strassen_kernels_sm89.dll",
            "strassen_kernels_sm120.dll",
            "../cublasLt64_13.dll",
            "sub/cudart64_13.dll",
            "a\\cublas64_13.dll",
        ] {
            let err = classify_strassen_file(protected, true).unwrap_err();
            assert_eq!(err.code, "strassen_sidecar_protected", "expected protected refusal for {protected}");
        }

        // Realistic verified Windows CUDA bundle zip extracts cleanly under allow_llama_libs=true
        // and is refused under allow_llama_libs=false.
        let dir = TempDir::new("win-cuda-zip");
        let win_zip = dir.path().join("strassen-runtime-x86_64-pc-windows-msvc.zip");
        let members = [
            "strassen-runtime-x86_64-pc-windows-msvc/cozy-runtime.exe",
            "strassen-runtime-x86_64-pc-windows-msvc/cozy-llama.exe",
            "strassen-runtime-x86_64-pc-windows-msvc/varena.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/llama.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/mtmd.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/ggml.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/ggml-base.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/ggml-cpu.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/ggml-cuda.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cublasLt64_13.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cublas64_13.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cudart64_13.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cudnn64_9.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cudnn_graph64_9.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/cudnn_engines_runtime_compiled64_9.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/nvrtc64_130_0.dll",
            "strassen-runtime-x86_64-pc-windows-msvc/nvrtc-builtins64_132.dll",
        ];
        {
            let f = fs::File::create(&win_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            for member in members {
                zw.start_file(member, zip::write::SimpleFileOptions::default()).unwrap();
                io::Write::write_all(&mut zw, b"MZ").unwrap();
            }
            zw.finish().unwrap();
        }
        let out_ok = dir.path().join("out-ok");
        let entries = extract_strassen_archive(&win_zip, &out_ok, true).unwrap();
        assert_eq!(entries.len(), members.len());
        assert!(out_ok.join("cozy-llama.exe").is_file());
        assert!(out_ok.join("ggml-cuda.dll").is_file());
        assert!(out_ok.join("cublasLt64_13.dll").is_file());
        assert!(out_ok.join("cublas64_13.dll").is_file());
        assert!(out_ok.join("cudart64_13.dll").is_file());
        assert!(out_ok.join("cudnn_engines_runtime_compiled64_9.dll").is_file());
        assert!(out_ok.join("nvrtc64_130_0.dll").is_file());
        assert!(out_ok.join("nvrtc-builtins64_132.dll").is_file());

        assert_eq!(
            extract_strassen_archive(&win_zip, &dir.path().join("out-unverified"), false)
                .unwrap_err()
                .code,
            "strassen_file_refused"
        );
    }

    #[test]
    fn strassen_linux_cuda_nvrtc_allowlist_and_tar_extraction() {
        for so in [
            "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.13.2.51",
            "libnvrtc-builtins.so", "libnvrtc-builtins.so.13.2", "libnvrtc-builtins.so.13.2.51",
            "libcudnn_graph.so.9", "libcudnn_engines_runtime_compiled.so.9",
        ] {
            assert_eq!(classify_strassen_file(so, false).unwrap_err().code, "strassen_file_refused");
            assert_eq!(classify_strassen_file(so, true).unwrap(), StrassenFileKind::Library);
        }
        for bad in ["libnvrtc.so.", "libnvrtc_static.a", "libnvrtc-builtins.so.evil", "libnvrtc.so.13.bak"] {
            assert_eq!(classify_strassen_file(bad, true).unwrap_err().code, "strassen_file_refused");
        }
        let dir = TempDir::new("linux-nvrtc-tar");
        let tar_path = dir.path().join("strassen-runtime-x86_64-unknown-linux-gnu.tar.gz");
        let members = [
            "strassen-runtime-x86_64-unknown-linux-gnu/cozy-llama",
            "strassen-runtime-x86_64-unknown-linux-gnu/libcudnn.so.9",
            "strassen-runtime-x86_64-unknown-linux-gnu/libcudnn_graph.so.9",
            "strassen-runtime-x86_64-unknown-linux-gnu/libcudnn_engines_runtime_compiled.so.9",
            "strassen-runtime-x86_64-unknown-linux-gnu/libnvrtc.so.13",
            "strassen-runtime-x86_64-unknown-linux-gnu/libnvrtc-builtins.so.13.2",
        ];
        {
            let enc = flate2::write::GzEncoder::new(fs::File::create(&tar_path).unwrap(), flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            for member in members {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Regular);
                h.set_size(4);
                h.set_mode(0o755);
                tar.append_data(&mut h, member, &b"\x7fELF"[..]).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap();
        }
        let out_ok = dir.path().join("out-ok");
        assert_eq!(extract_strassen_archive(&tar_path, &out_ok, true).unwrap().len(), members.len());
        assert!(out_ok.join("libnvrtc.so.13").is_file() && out_ok.join("libnvrtc-builtins.so.13.2").is_file());
        assert_eq!(
            extract_strassen_archive(&tar_path, &dir.path().join("out-unverified"), false).unwrap_err().code,
            "strassen_file_refused"
        );
    }

    #[test]
    fn pack_and_extract_strassen_dir_excludes_sidecars_and_is_deterministic() {
        let dir = TempDir::new("pack");
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("cozy-runtime"), b"runtime-bytes").unwrap();
        fs::write(src.join("libvarena.so"), b"varena-bytes").unwrap();
        fs::write(src.join("libstrassen_kernels_sm89.so"), b"sidecar-must-not-pack").unwrap();
        fs::write(src.join("random.txt"), b"ignore-me").unwrap();

        let tar1 = dir.path().join("bundle1.tar.gz");
        let tar2 = dir.path().join("bundle2.tar.gz");
        let names1 = pack_strassen_dir(&src, &tar1).unwrap();
        let names2 = pack_strassen_dir(&src, &tar2).unwrap();
        assert_eq!(names1, vec!["cozy-runtime", "libvarena.so"]);
        assert_eq!(names1, names2);
        assert_eq!(fs::read(&tar1).unwrap(), fs::read(&tar2).unwrap(), "packed tar.gz must be deterministic");

        let out = dir.path().join("out");
        let extracted = extract_strassen_archive(&tar1, &out, false).unwrap();
        let extracted_names: Vec<_> = extracted.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(extracted_names, vec!["cozy-runtime", "libvarena.so"]);
    }

    #[test]
    fn extract_strassen_archive_refuses_sidecars_and_traversal() {
        let dir = TempDir::new("refuse");
        let bad_sidecar = dir.path().join("sidecar.tar.gz");
        {
            let f = fs::File::create(&bad_sidecar).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_size(4);
            h.set_mode(0o755);
            tar.append_data(&mut h, "libstrassen_kernels_sm120.so", &b"evil"[..]).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let err = extract_strassen_archive(&bad_sidecar, &dir.path().join("out1"), true).unwrap_err();
        assert_eq!(err.code, "strassen_sidecar_protected");

        let bad_zip = dir.path().join("traversal.zip");
        {
            let f = fs::File::create(&bad_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("../cozy-runtime", zip::write::SimpleFileOptions::default()).unwrap();
            io::Write::write_all(&mut zw, b"evil").unwrap();
            zw.finish().unwrap();
        }
        let err = extract_strassen_archive(&bad_zip, &dir.path().join("out2"), true).unwrap_err();
        assert_eq!(err.code, "strassen_sidecar_protected");
    }

    #[test]
    fn extract_strassen_archive_enforces_symlink_hardlink_and_soname_materialization() {
        let dir = TempDir::new("symlinks");

        // 1. Self-loop symlink refused.
        let self_loop = dir.path().join("self-loop.tar.gz");
        {
            let f = fs::File::create(&self_loop).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_size(0);
            h.set_mode(0o755);
            tar.append_link(&mut h, "cozy-llm", "cozy-llm").unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&self_loop, &dir.path().join("out-loop"), true)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );

        // 2. Dangling symlink (target missing from archive) refused even in verified releases.
        let dangling = dir.path().join("dangling.tar.gz");
        {
            let f = fs::File::create(&dangling).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_size(0);
            h.set_mode(0o755);
            tar.append_link(&mut h, "cozy-llm", "cozy-llama").unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&dangling, &dir.path().join("out-dangling"), true)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );

        // 3. Valid release SONAME symlink (`libllama.so -> libllama.so.0 -> libllama.so.0.1`)
        //    is refused for untrusted dev bundles (`allow_llama_libs=false`), accepted and
        //    materialized inside `out_dir` for verified releases (`allow_llama_libs=true`).
        let release_tar = dir.path().join("release.tar.gz");
        {
            let f = fs::File::create(&release_tar).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h1 = tar::Header::new_gnu();
            h1.set_entry_type(tar::EntryType::Regular);
            h1.set_size(6);
            h1.set_mode(0o755);
            tar.append_data(&mut h1, "cozy-llama", &b"binbin"[..]).unwrap();
            let mut h2 = tar::Header::new_gnu();
            h2.set_entry_type(tar::EntryType::Symlink);
            h2.set_size(0);
            h2.set_mode(0o755);
            tar.append_link(&mut h2, "cozy-llm", "cozy-llama").unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&release_tar, &dir.path().join("out-dev"), false)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );
        let out_rel = dir.path().join("out-rel");
        let entries = extract_strassen_archive(&release_tar, &out_rel, true).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(out_rel.join("cozy-llama").is_file());
        assert!(
            fs::symlink_metadata(out_rel.join("cozy-llm"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "validated release symlink must be materialized in staging dir"
        );

        // 4. Hardlink refused with strassen_sidecar_protected.
        let hardlink = dir.path().join("hardlink.tar.gz");
        {
            let f = fs::File::create(&hardlink).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h1 = tar::Header::new_gnu();
            h1.set_entry_type(tar::EntryType::Regular);
            h1.set_size(4);
            h1.set_mode(0o755);
            tar.append_data(&mut h1, "cozy-llama", &b"bin1"[..]).unwrap();
            let mut h2 = tar::Header::new_gnu();
            h2.set_entry_type(tar::EntryType::Link);
            h2.set_size(0);
            h2.set_mode(0o755);
            tar.append_link(&mut h2, "cozy-llm", "cozy-llama").unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&hardlink, &dir.path().join("out-hardlink"), true)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );

        // 5. Zip symlink refused with strassen_sidecar_protected.
        let zip_sym = dir.path().join("sym.zip");
        {
            let f = fs::File::create(&zip_sym).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.add_symlink(
                "cozy-llm",
                "cozy-llama",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
            zw.finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive(&zip_sym, &dir.path().join("out-zipsym"), true)
                .unwrap_err()
                .code,
            "strassen_sidecar_protected"
        );
    }

    #[test]
    fn extract_strassen_archive_enforces_cumulative_byte_and_entry_limits() {
        let dir = TempDir::new("limits");

        // Cumulative byte cap across multiple members (each member is 40 bytes, total 80 > cap 64).
        let tar_bomb = dir.path().join("cumul.tar.gz");
        {
            let f = fs::File::create(&tar_bomb).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            for name in ["cozy-runtime", "cozy-llama"] {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Regular);
                h.set_size(40);
                h.set_mode(0o755);
                tar.append_data(&mut h, name, &[b'x'; 40][..]).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap();
        }
        let err = extract_strassen_archive_with_limits(
            &tar_bomb,
            &dir.path().join("out-tar-bytes"),
            false,
            64,
            16,
        )
        .unwrap_err();
        assert_eq!(err.code, "invalid_update");
        assert!(err.message.contains("cumulative"));

        // Entry count cap including directory entries (3 dirs + 1 file = 4 > cap 3).
        let tar_many = dir.path().join("many.tar.gz");
        {
            let f = fs::File::create(&tar_many).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            for d in ["a/", "b/", "c/"] {
                let mut h = tar::Header::new_gnu();
                h.set_entry_type(tar::EntryType::Directory);
                h.set_size(0);
                h.set_mode(0o755);
                tar.append_data(&mut h, d, &[][..]).unwrap();
            }
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Regular);
            h.set_size(4);
            h.set_mode(0o755);
            tar.append_data(&mut h, "cozy-runtime", &b"abcd"[..]).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let err = extract_strassen_archive_with_limits(
            &tar_many,
            &dir.path().join("out-tar-entries"),
            false,
            1024,
            3,
        )
        .unwrap_err();
        assert_eq!(err.code, "invalid_update");
        assert!(err.message.contains("maximum entry count"));

        // Zip cumulative byte cap and entry count cap.
        let zip_bomb = dir.path().join("cumul.zip");
        {
            let f = fs::File::create(&zip_bomb).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            for name in ["cozy-runtime", "cozy-llama"] {
                zw.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
                io::Write::write_all(&mut zw, &[b'y'; 40]).unwrap();
            }
            zw.finish().unwrap();
        }
        assert_eq!(
            extract_strassen_archive_with_limits(
                &zip_bomb,
                &dir.path().join("out-zip-bytes"),
                false,
                64,
                16,
            )
            .unwrap_err()
            .code,
            "invalid_update"
        );
        assert_eq!(
            extract_strassen_archive_with_limits(
                &zip_bomb,
                &dir.path().join("out-zip-entries"),
                false,
                1024,
                1,
            )
            .unwrap_err()
            .code,
            "invalid_update"
        );
    }
}
