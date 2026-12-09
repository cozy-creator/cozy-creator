//! A `cozy` release the machine fetches itself (`cozy machine update --engine <version>`), verified
//! as `cozy update` verifies one (`platform::release`): the archive lands through the machine's
//! store held to the manifest's sha256, as a published wheel does (`pypi`).
use std::{
    fs, io,
    path::{Path, PathBuf},
};

use platform::release::{self, Release};

use super::update::Coded;
use crate::{origin::Machine, stop::Stop};

/// cozy `version`'s binary for this machine, unpacked into `dir`.
pub(crate) fn cozy(version: &str, dir: &Path, machine: &Machine, stop: &Stop) -> io::Result<PathBuf> {
    let refused = |e: release::Refused| io::Error::other(Coded { code: e.code, message: e.message });
    let base = release::dir(Some(version)).map_err(refused)?;
    let manifest = text(machine, stop, format!("{base}/dist-manifest.json"))?;
    let release = Release::read(&base, &manifest, Some(version)).map_err(refused)?;
    let url = release.url();
    let bundles = format!("{url}.sigstore.jsonl");
    let signer = release.signer(&bundles, &text(machine, stop, bundles.clone())?).map_err(refused)?;
    let archive = super::pypi::object_at(machine, &url, &release.sha256, None, None, crate::origin::priority::SOFTWARE, stop).map_err(|e| io::Error::other(format!("{url}: {e}")))?;
    fs::create_dir_all(dir)?;
    let binary = dir.join(format!("cozy-{version}"));
    release.unpack(fs::File::open(archive)?, &mut fs::File::create(&binary)?)?;
    tracing::info!("cozy {version}: {url} sha256 {}, signed by {signer}", release.sha256);
    Ok(binary)
}

/// Fetches a signed `strassen-v*` / `strassen-rc-*` runtime archive (`strassen-runtime-<triple>`)
/// for this host target, verifying `STRASSEN-SHA256SUMS` against `STRASSEN-SHA256SUMS.sigstore.jsonl`
/// signed by `strassen-publish.yaml` in `cozy-creator/cozy-creator`. Returns `(archive_path, sha256)`.
/// Never fetches or touches per-SM CUDA sidecar libraries (`libstrassen_kernels_sm*.so`).
pub(crate) fn strassen(tag: &str, dir: &Path, machine: &Machine, stop: &Stop) -> io::Result<(PathBuf, String)> {
    let refused = |e: release::Refused| io::Error::other(Coded { code: e.code, message: e.message });
    let base = release::strassen_dir(tag).map_err(refused)?;
    let archive_name = release::strassen_archive_name().map_err(refused)?;
    let sums_url = format!("{base}/STRASSEN-SHA256SUMS");
    let sums = text(machine, stop, sums_url)?;
    let bundles_url = format!("{base}/STRASSEN-SHA256SUMS.sigstore.jsonl");
    let bundles = text(machine, stop, bundles_url.clone())?;
    let signer = release::strassen_sums(tag, &sums, &bundles_url, &bundles).map_err(refused)?;
    let sha256 = release::parse_sha256sums(&sums, &archive_name).ok_or_else(|| {
        io::Error::other(Coded {
            code: "release_not_found",
            message: format!("Strassen release {tag} has no `{archive_name}` entry in STRASSEN-SHA256SUMS"),
        })
    })?;
    let url = format!("{base}/{archive_name}");
    let cached = super::pypi::object_at(
        machine,
        &url,
        &sha256,
        None,
        None,
        crate::origin::priority::SOFTWARE,
        stop,
    )
    .map_err(|e| io::Error::other(format!("{url}: {e}")))?;
    fs::create_dir_all(dir)?;
    let out = dir.join(format!("{tag}-{archive_name}"));
    fs::copy(&cached, &out)?;
    tracing::info!("strassen {tag}: {url} sha256 {sha256}, signed by {signer}");
    Ok((out, sha256))
}

/// A release's text file through `pypi::text`'s retry rule; its signature judges it.
fn text(machine: &Machine, stop: &Stop, url: String) -> io::Result<String> {
    super::pypi::text(machine, stop, url).map_err(|e| io::Error::other(e.to_string()))
}
