//! The `cozy` binary this machine runs from (design §5). `cozy update` renames a new binary over
//! the launch path and keeps the one it replaces beside it as `.cozy-previous`; an UPDATE run then
//! activates it: the service drains and exits `EXEC_EXIT`, and the stable parent execs the launch
//! path with the same arguments. A binary that never proves readiness is renamed back. Windows
//! has no exec: its stable parent starts each service from the launch path, so the next service
//! is the activated (or restored) binary.
#[cfg(unix)]
use std::os::unix::process::CommandExt as _;
use std::{
    io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// The service's exit status asking its parent to exec the binary at the launch path.
pub(crate) const EXEC_EXIT: i32 = 76;

/// Where this process was started from, and that file's identity then (`platform::exe`).
pub(crate) use platform::exe::{Launch, launch};

/// The binary a rollback restores, beside the launch path: the one `cozy update` replaced, or the
/// image this machine ran when something else replaced it (`keep_running`).
pub(crate) fn previous(launch: &Path) -> PathBuf {
    launch.with_file_name(".cozy-previous")
}

/// Writes this running image at `previous`, whole or not at all. Linux reads it through
/// `/proc/self/exe` even once its file left the launch path.
pub(crate) fn keep_running(previous: &Path) -> io::Result<()> {
    let temp = previous.with_file_name(".cozy-keep");
    std::fs::copy(platform::exe::running()?, &temp)?;
    std::fs::rename(&temp, previous).inspect_err(|_| drop(std::fs::remove_file(&temp)))
}

/// The release a dev binary (`cozy machine update --engine <path>`) first replaced, beside the launch path.
pub(crate) fn release(launch: &Path) -> PathBuf {
    launch.with_file_name(".cozy-release")
}

/// Keeps the binary at the launch path for a rollback, and as the release when a dev binary
/// first replaces it.
pub(crate) fn keep(launch: &Path, release: bool) -> io::Result<()> {
    let copies = [Some(previous(launch)), release.then(|| self::release(launch))];
    for copy in copies.into_iter().flatten() {
        match std::fs::remove_file(&copy) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        std::fs::hard_link(launch, &copy).or_else(|_| std::fs::copy(launch, &copy).map(drop))?;
    }
    Ok(())
}

/// Puts `staged` at the launch path, by the path and never `current_exe`, which names
/// `<path> (deleted)` once something replaced the launch path.
pub(crate) fn swap(launch: &Path, staged: &Path) -> io::Result<()> {
    platform::durable::replace_program(launch, staged)
}

/// The release `path` says it is, once this machine can run it: its header's OS and arch are
/// this machine's, its loader finds the glibc it needs, and it answers `--version`. Err names
/// the mismatch.
pub(crate) fn check(path: &Path) -> Result<String, String> {
    check_native_header(path)?;
    version(path).map_err(|e| match glibc_needed(path) {
        Some((need, have)) => format!("requires glibc {need}, but this machine only has {have}"),
        None => format!("failed --version check: {e}"),
    })
}

/// Verifies that `path` is a native executable or shared library matching this machine's OS/arch
/// (checked before `drain()` holds admission).
pub(crate) fn check_native_header(path: &Path) -> Result<(), String> {
    use std::io::Read as _;
    let mut head = vec![0u8; 512];
    let n = std::fs::File::open(path)
        .and_then(|mut file| file.read(&mut head))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let here = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
    match built_for(&head[..n]) {
        None => return Err("not a valid executable or shared library for this platform (unrecognized binary header)".into()),
        Some(built) if built != here => return Err(format!("built for {built}, but this machine is {here}")),
        Some(_) => {}
    }
    Ok(())
}

/// Verifies that `path` has a valid Apple Metal shader library (`MTLB`) header.
pub(crate) fn check_metallib_header(path: &Path) -> Result<(), String> {
    use std::io::Read as _;
    let mut head = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut head))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if &head != b"MTLB" {
        return Err("not an Apple Metal shader library: missing MTLB header".into());
    }
    Ok(())
}

/// Verifies a staged Strassen executable (`cozy-llama`) before drain:
/// host OS/arch + glibc compatibility, then `<staged> --version` supervised on OS liveness
/// evidence via [`platform::liveness::supervise_progressing`] (cl-1376: never a magic 5/20 s clock).
/// `lib_dirs` are prepended to the dynamic loader path so single-binary updates can resolve
/// already-installed sibling libraries (e.g. `libllama.so`, `libggml.so`).
pub(crate) fn check_strassen_executable(path: &Path, lib_dirs: &[&Path]) -> Result<String, String> {
    check_native_header(path)?;
    probe_command_progressing(path, &[std::ffi::OsStr::new("--version")], lib_dirs).map_err(|e| {
        match glibc_needed(path) {
            Some((need, have)) => format!("requires glibc {need}, but this machine only has {have}"),
            None => format!("{} failed --version check: {e}", path.display()),
        }
    })
}

fn is_unsupported_self_check_error(err: &io::Error) -> bool {
    let msg = err.to_string();
    msg.contains("--self-check")
        && (msg.contains("unexpected argument")
            || msg.contains("wasn't expected")
            || msg.contains("unrecognized")
            || msg.contains("unknown option"))
}

fn stderr_reports_visible_cuda_devices(lower: &str) -> bool {
    let mut rest = lower;
    while let Some(pos) = rest.find("found ") {
        let after = &rest[pos + "found ".len()..];
        let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits_len > 0
            && after[..digits_len].parse::<u32>().is_ok_and(|count| count > 0)
            && after[digits_len..].starts_with(" cuda device")
        {
            return true;
        }
        rest = after;
    }
    false
}

/// Returns `true` when `cozy-llama --self-check --require-gpu` failed solely due to a transient
/// CUDA VRAM allocation OOM on a busy GPU (`cr-422`), rather than a broken binary, missing shared
/// library, driver mismatch, SM/PTX fault, or missing GPU.
fn is_transient_cuda_oom_self_check_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::TimedOut {
        return false;
    }
    let lower = err.to_string().to_ascii_lowercase();
    lower.contains("cudamalloc failed: out of memory")
        || (lower.contains("out of memory") && stderr_reports_visible_cuda_devices(&lower))
}

/// Result of probing a `cozy-llama` binary's `--self-check` capability (`cl-1433`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CozyLlamaCheck {
    /// Binary explicitly supports and passed `--self-check`.
    SelfCheck(String),
    /// Binary predates `--self-check` (exited with unrecognized-argument error) and only passed `--version`.
    LegacyVersionOnly(String),
}

impl CozyLlamaCheck {
    pub(crate) fn output(&self) -> &str {
        match self {
            Self::SelfCheck(out) | Self::LegacyVersionOnly(out) => out,
        }
    }
}

/// Failure classification when verifying a candidate `cozy-llama` replacement (`cl-1433`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LlamaCheckError {
    /// Candidate would downgrade an already-installed `--self-check`-capable `cozy-llama`.
    DowngradeRefused(String),
    /// Candidate failed header, glibc, dynamic linking, or `--self-check` verification.
    Incompatible(String),
}

impl LlamaCheckError {
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::DowngradeRefused(_) => "llama_downgrade_refused",
            Self::Incompatible(_) => "binary_incompatible",
        }
    }

    pub(crate) fn message(&self) -> &str {
        match self {
            Self::DowngradeRefused(msg) | Self::Incompatible(msg) => msg,
        }
    }
}

/// Probes a `cozy-llama` binary with `--self-check` (plus `--require-gpu` when `require_gpu` is
/// true), distinguishing modern `--self-check`-capable binaries from legacy `--version`-only builds.
///
/// Fails closed on missing shared libs, glibc mismatch, stub builds, or real `--self-check`
/// failures (`cr-361`), retrying non-GPU `--self-check` on transient busy-GPU CUDA OOM (`cr-422`).
pub(crate) fn probe_cozy_llama_self_check(
    path: &Path,
    lib_dirs: &[&Path],
    require_gpu: bool,
) -> Result<CozyLlamaCheck, String> {
    check_native_header(path)?;
    probe_cozy_llama_self_check_with(path, require_gpu, |args| probe_command_progressing(path, args, lib_dirs))
}

fn probe_cozy_llama_self_check_with(
    path: &Path,
    require_gpu: bool,
    mut run_probe: impl FnMut(&[&std::ffi::OsStr]) -> io::Result<String>,
) -> Result<CozyLlamaCheck, String> {
    let mut args = vec![std::ffi::OsStr::new("--self-check")];
    if require_gpu {
        args.push(std::ffi::OsStr::new("--require-gpu"));
    }
    match run_probe(&args) {
        Ok(out) => Ok(CozyLlamaCheck::SelfCheck(out)),
        Err(e) => {
            if let Some((need, have)) = glibc_needed(path) {
                return Err(format!(
                    "requires glibc {need}, but this machine only has {have}"
                ));
            }
            if require_gpu && is_transient_cuda_oom_self_check_error(&e) {
                tracing::warn!(target: crate::config::MACHINE, path = %path.display(), error = %e, "cozy-llama --self-check --require-gpu hit transient CUDA OOM on busy GPU; retrying --self-check without --require-gpu");
                return run_probe(&[std::ffi::OsStr::new("--self-check")]).map(CozyLlamaCheck::SelfCheck).map_err(|fb_err| match glibc_needed(path) {
                    Some((need, have)) => format!("requires glibc {need}, but this machine only has {have}"),
                    None => format!("{} failed self-check after transient GPU OOM fallback: {fb_err}", path.display()),
                });
            }
            if is_unsupported_self_check_error(&e) {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    path = %path.display(),
                    "cozy-llama binary predates --self-check; falling back to --version verification"
                );
                return run_probe(&[std::ffi::OsStr::new("--version")])
                .map(CozyLlamaCheck::LegacyVersionOnly)
                .map_err(|ver_err| match glibc_needed(path) {
                    Some((need, have)) => {
                        format!("requires glibc {need}, but this machine only has {have}")
                    }
                    None => format!(
                        "{} failed --version verification: {ver_err}",
                        path.display()
                    ),
                });
            }
            Err(format!("{} failed self-check: {e}", path.display()))
        }
    }
}

/// Verifies a `cozy-llama` binary by running `<path> --self-check` (plus `--require-gpu` when
/// `require_gpu` is true) with `lib_dirs` on the loader search path.
pub(crate) fn check_cozy_llama_self_check(
    path: &Path,
    lib_dirs: &[&Path],
    require_gpu: bool,
) -> Result<String, String> {
    probe_cozy_llama_self_check(path, lib_dirs, require_gpu).map(|ok| ok.output().to_owned())
}

/// Pure anti-downgrade decision helper for `cozy-llama` replacements (`cl-1433`):
/// - Candidate MUST pass `probe_candidate`.
/// - If candidate only passed legacy `--version` (predating `--self-check`), and `existing_target`
///   already exists on disk and passes `--self-check`, REFUSE the downgrade with
///   [`LlamaCheckError::DowngradeRefused`].
pub(crate) fn check_cozy_llama_replacement_with<F, E>(
    staged: &Path,
    existing_target: Option<&Path>,
    probe_candidate: F,
    probe_existing: E,
) -> Result<CozyLlamaCheck, LlamaCheckError>
where
    F: FnOnce(&Path) -> Result<CozyLlamaCheck, String>,
    E: FnOnce(&Path) -> Result<CozyLlamaCheck, String>,
{
    let candidate = probe_candidate(staged).map_err(LlamaCheckError::Incompatible)?;
    if matches!(candidate, CozyLlamaCheck::LegacyVersionOnly(_)) {
        if let Some(existing) = existing_target.filter(|p| p.is_file()) {
            if matches!(probe_existing(existing), Ok(CozyLlamaCheck::SelfCheck(_))) {
                return Err(LlamaCheckError::DowngradeRefused(format!(
                    "refusing to downgrade cozy-llama: installed {} supports --self-check, but candidate {} predates --self-check",
                    existing.display(),
                    staged.display()
                )));
            }
        }
    }
    Ok(candidate)
}

/// Validates a staged `cozy-llama` candidate before replacing `existing_target` (`cl-1433`).
///
/// Refuses both broken/incompatible candidates and silent downgrades from an already-installed
/// `--self-check`-capable `cozy-llama` to an older pre-`--self-check` build.
pub(crate) fn check_cozy_llama_replacement(
    staged: &Path,
    existing_target: Option<&Path>,
    lib_dirs: &[&Path],
    require_gpu: bool,
) -> Result<CozyLlamaCheck, LlamaCheckError> {
    let staged_parent = staged.parent();
    let existing_lib_dirs: Vec<&Path> = lib_dirs
        .iter()
        .copied()
        .filter(|dir| staged_parent != Some(*dir))
        .collect();
    check_cozy_llama_replacement_with(
        staged,
        existing_target,
        |p| probe_cozy_llama_self_check(p, lib_dirs, require_gpu),
        |p| probe_cozy_llama_self_check(p, &existing_lib_dirs, false),
    )
}

/// Verifies a per-SM CUDA kernel sidecar (`libstrassen_kernels_sm*.so` /
/// `strassen_kernels_sm*.dll`) using the specified `cozy` executable's crash-isolated
/// `__cozy_runtime --check-sidecar-abi <path>` probe with `lib_dirs` on the loader search path.
///
/// Fails closed if `kernel_table()` is missing, if `abi_version != SIDECAR_ABI_VERSION`, if
/// `struct_size` mismatches `size_of::<RawKernelTable>()`, if `schema_hash != SIDECAR_SCHEMA_HASH`,
/// if the library cannot be loaded, or if the probe stalls.
pub(crate) fn check_strassen_sidecar_abi_with_exe(
    cozy_exe: &Path,
    path: &Path,
    lib_dirs: &[&Path],
) -> Result<(), String> {
    probe_command_progressing(
        cozy_exe,
        &[
            std::ffi::OsStr::new(crate::native_executor::RUNTIME_SUBCOMMAND),
            std::ffi::OsStr::new("--check-sidecar-abi"),
            path.as_os_str(),
        ],
        lib_dirs,
    )
    .map(drop)
    .map_err(|e| format!("sidecar ABI check failed for {}: {e}", path.display()))
}

/// Probes a per-SM CUDA kernel sidecar via `<current_cozy> __cozy_runtime --check-sidecar-abi`
/// and returns its runtime-verified `schema_hash` (`0x...`) from stdout.
pub(crate) fn probe_strassen_sidecar_schema_hash(
    path: &Path,
    lib_dirs: &[&Path],
) -> Result<Option<String>, String> {
    let exe = platform::exe::running()
        .or_else(|_| std::env::current_exe())
        .map_err(|e| format!("cannot locate current cozy executable for ABI probe: {e}"))?;
    let out = probe_command_progressing(
        &exe,
        &[
            std::ffi::OsStr::new(crate::native_executor::RUNTIME_SUBCOMMAND),
            std::ffi::OsStr::new("--check-sidecar-abi"),
            path.as_os_str(),
        ],
        lib_dirs,
    )
    .map_err(|e| format!("sidecar ABI check failed for {}: {e}", path.display()))?;
    Ok(out
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("schema_hash="))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned))
}

/// Verifies a staged per-SM CUDA kernel sidecar (`libstrassen_kernels_sm*.so` /
/// `strassen_kernels_sm*.dll`) against `abi_version`, `struct_size`, and `SIDECAR_SCHEMA_HASH`
/// using the current multi-call `cozy` executable.
pub(crate) fn check_strassen_sidecar_abi(path: &Path, lib_dirs: &[&Path]) -> Result<(), String> {
    let exe = platform::exe::running()
        .or_else(|_| std::env::current_exe())
        .map_err(|e| format!("cannot locate current cozy executable for ABI probe: {e}"))?;
    check_strassen_sidecar_abi_with_exe(&exe, path, lib_dirs)
}

/// Queries the compiled-in content-addressed kernel sidecar pins carried by `cozy_exe` via
/// `<cozy_exe> __cozy_runtime --print-kernel-pins` (`cr-404`).
pub(crate) fn probe_cozy_kernel_pins(
    cozy_exe: &Path,
) -> Result<strassen_kernels::pins::KernelPinsReport, String> {
    let out = probe_command_progressing(
        cozy_exe,
        &[
            std::ffi::OsStr::new(crate::native_executor::RUNTIME_SUBCOMMAND),
            std::ffi::OsStr::new("--print-kernel-pins"),
        ],
        &[],
    )
    .map_err(|e| {
        format!(
            "failed to query kernel pins from {}: {e}",
            cozy_exe.display()
        )
    })?;
    serde_json::from_str(&out).map_err(|e| {
        format!(
            "invalid kernel pins JSON from {}: {e}",
            cozy_exe.display()
        )
    })
}

fn probe_command_progressing(
    path: &Path,
    args: &[&std::ffi::OsStr],
    lib_dirs: &[&Path],
) -> io::Result<String> {
    use std::io::Read as _;
    let mut cmd = Command::new(path);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if !lib_dirs.is_empty() {
        #[cfg(target_os = "linux")]
        let var = "LD_LIBRARY_PATH";
        #[cfg(target_os = "macos")]
        let var = "DYLD_LIBRARY_PATH";
        #[cfg(windows)]
        let var = "PATH";
        #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
        let var = "LD_LIBRARY_PATH";

        let mut paths: Vec<PathBuf> = lib_dirs.iter().map(|p| (*p).to_path_buf()).collect();
        if let Some(existing) = std::env::var_os(var) {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env(var, joined);
        }
    }
    let mut child = platform::process::spawn_staged_command(&mut cmd)?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let (status, stdout, stderr) = std::thread::scope(|scope| -> io::Result<_> {
        let out_t = scope.spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut pipe) = stdout_pipe {
                let _ = pipe.take(64 * 1024).read_to_end(&mut buf);
            }
            buf
        });
        let err_t = scope.spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut pipe) = stderr_pipe {
                let _ = pipe.take(64 * 1024).read_to_end(&mut buf);
            }
            buf
        });
        let status = match platform::liveness::supervise_progressing(
            &mut child,
            None,
            None,
            platform::liveness::DEFAULT_FLOOR,
        )? {
            platform::liveness::Supervised::Exited(status) => status,
            platform::liveness::Supervised::Stalled(report) => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("probe stalled ({})", report.summary()),
                ));
            }
            platform::liveness::Supervised::Canceled => {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "probe canceled"));
            }
        };
        Ok((
            status,
            out_t.join().unwrap_or_default(),
            err_t.join().unwrap_or_default(),
        ))
    })?;
    let out_text = String::from_utf8_lossy(&stdout);
    let first_line = out_text.lines().next().map(str::trim).unwrap_or_default();
    if status.success() && !first_line.is_empty() {
        return Ok(first_line.to_owned());
    }
    let err_text = String::from_utf8_lossy(&stderr);
    Err(io::Error::other(format!(
        "exited {} (stdout={:?}, stderr={:?})",
        status,
        out_text.trim(),
        err_text.trim()
    )))
}

/// `<os> <arch>` from an executable's header, as `std::env::consts` spells them.
fn built_for(head: &[u8]) -> Option<String> {
    let u16le = |at: usize| head.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u32le = |at: usize| head.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let (os, arch) = if head.starts_with(b"\x7fELF") {
        ("linux", u32::from(u16le(18)?))
    } else if head.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]) {
        ("macos", u32le(4)?)
    } else if head.starts_with(b"MZ") {
        ("windows", u32::from(u16le(u32le(0x3c)? as usize + 4)?))
    } else {
        return None;
    };
    let arch = match (os, arch) {
        ("linux", 0x3e) | ("macos", 0x0100_0007) | ("windows", 0x8664) => "x86_64".into(),
        ("linux", 0xb7) | ("macos", 0x0100_000c) | ("windows", 0xaa64) => "aarch64".into(),
        (_, other) => format!("machine type {other:#x}"),
    };
    Some(format!("{os} {arch}"))
}

/// The newest glibc `path` asks for and this machine's, when this machine's is older.
/// Used only as a post-failure diagnostic hint; bounded so huge shared libraries are never slurped
/// whole into RAM.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn glibc_needed(path: &Path) -> Option<(String, String)> {
    use std::io::Read as _;
    const MAX_GLIBC_SCAN_BYTES: u64 = 16 * 1024 * 1024;
    let parse = |text: &[u8]| -> Option<(u32, u32)> {
        let text = std::str::from_utf8(text).ok()?;
        let (major, minor) = text.split_once('.')?;
        Some((major.parse().ok()?, minor.parse().ok()?))
    };
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(MAX_GLIBC_SCAN_BYTES)
        .read_to_end(&mut bytes)
        .ok()?;
    let need = bytes
        .windows(6)
        .enumerate()
        .filter(|(_, window)| *window == b"GLIBC_")
        .filter_map(|(at, _)| {
            let tail = &bytes[at + 6..];
            let end = tail.iter().position(|b| !(b.is_ascii_digit() || *b == b'.')).unwrap_or(tail.len());
            parse(&tail[..end])
        })
        .max()?;
    let have = platform::process::glibc_version();
    (parse(have.as_bytes())? < need).then(|| (format!("{}.{}", need.0, need.1), have))
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn glibc_needed(_: &Path) -> Option<(String, String)> {
    None
}

/// The release a `cozy` binary says it is (`cozy 0.10.1`): it also proves the file runs here.
pub(crate) fn version(path: &Path) -> io::Result<String> {
    let out = platform::process::run_staged_command(
        Command::new(path).arg("--version").stdin(Stdio::null()),
    )?;
    let text = String::from_utf8_lossy(&out.stdout);
    match (out.status.success(), text.trim().strip_prefix("cozy ")) {
        (true, Some(version)) if !version.is_empty() => Ok(version.to_owned()),
        _ => Err(io::Error::other(format!(
            "{} --version answered {:?} ({})",
            path.display(),
            text.trim(),
            out.status
        ))),
    }
}

/// Replaces this process with the binary at `path`, with this process's arguments; a rental's
/// provider credential is handed on as at its first start. Returns only on failure.
#[cfg(unix)]
pub(crate) fn exec(path: &Path, provider: Option<&super::provider::ProviderSelf>) -> io::Error {
    if provider.is_some_and(|own| !super::provider::hand_on(own)) {
        return io::Error::other("Failed to pass the machine provider credential to the restarted process.");
    }
    let mut args = std::env::args_os();
    let mut command = Command::new(path);
    if let Some(name) = args.next() {
        command.arg0(name);
    }
    command.args(args).exec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_self_check_classifier_only_matches_missing_flag() {
        assert!(is_unsupported_self_check_error(&io::Error::other(
            "exited exit status: 2 (stdout=\"\", stderr=\"error: unexpected argument '--self-check' found\")"
        )));
        assert!(is_unsupported_self_check_error(&io::Error::other(
            "Found argument '--self-check' which wasn't expected"
        )));
        assert!(!is_unsupported_self_check_error(&io::Error::other(
            "error while loading shared libraries: libllama.so: cannot open shared object file"
        )));
        assert!(!is_unsupported_self_check_error(&io::Error::other(
            "exited exit status: 1 (stdout=\"\", stderr=\"self-check failed: no CUDA GPUs visible\")"
        )));
        assert!(!is_unsupported_self_check_error(&io::Error::new(
            io::ErrorKind::TimedOut,
            "probe stalled"
        )));
    }

    #[test]
    fn cozy_llama_replacement_refuses_downgrade_from_self_check_to_legacy() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("cozy-llama");
        let staged = dir.path().join("cozy-llama.staged");
        std::fs::write(&existing, b"newer-self-check-binary").unwrap();
        std::fs::write(&staged, b"older-legacy-binary").unwrap();

        // 1. Existing passes `--self-check`, candidate only passes legacy `--version` -> REFUSED.
        let err = check_cozy_llama_replacement_with(
            &staged,
            Some(&existing),
            |_| Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into())),
            |_| Ok(CozyLlamaCheck::SelfCheck("ok".into())),
        )
        .unwrap_err();
        assert_eq!(err.code(), "llama_downgrade_refused");
        assert!(err.message().contains("refusing to downgrade cozy-llama"));

        // 2. Existing passes `--self-check`, candidate fails `--self-check` -> REFUSED.
        let err = check_cozy_llama_replacement_with(
            &staged,
            Some(&existing),
            |_| Err("libllama.so.1.0.0: cannot open shared object file".into()),
            |_| Ok(CozyLlamaCheck::SelfCheck("ok".into())),
        )
        .unwrap_err();
        assert_eq!(err.code(), "binary_incompatible");

        // 3. Existing passes `--self-check`, candidate ALSO passes `--self-check` -> ALLOWED
        //    (without even needing to probe `existing`).
        let ok = check_cozy_llama_replacement_with(
            &staged,
            Some(&existing),
            |_| Ok(CozyLlamaCheck::SelfCheck("ok-v2".into())),
            |_| panic!("existing binary should not be probed when candidate passes --self-check"),
        )
        .unwrap();
        assert_eq!(ok, CozyLlamaCheck::SelfCheck("ok-v2".into()));

        // 4. Existing is broken/missing, legacy candidate passes `--version` -> ALLOWED.
        let ok = check_cozy_llama_replacement_with(
            &staged,
            Some(&existing),
            |_| Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into())),
            |_| Err("corrupt existing binary".into()),
        )
        .unwrap();
        assert_eq!(
            ok,
            CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into())
        );

        let missing = dir.path().join("nonexistent-cozy-llama");
        let ok = check_cozy_llama_replacement_with(
            &staged,
            Some(&missing),
            |_| Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into())),
            |_| panic!("missing existing binary should not be probed"),
        )
        .unwrap();
        assert_eq!(
            ok,
            CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into())
        );
    }

    #[test]
    fn cr422_self_check_transient_cuda_oom_falls_back_while_real_failures_fail_closed() {
        let fake = Path::new("/nonexistent/cozy-llama");
        for oom_stderr in [
            "exited exit status: 1 (stdout=\"\", stderr=\"ggml_cuda_init: found 4 CUDA devices:\\ncudaMalloc failed: out of memory\")",
            "exited exit status: 1 (stdout=\"\", stderr=\"ggml_cuda_init: found 1 CUDA devices:\\nCUDA error: out of memory\")",
        ] {
            let mut seen: Vec<Vec<String>> = Vec::new();
            let ok = probe_cozy_llama_self_check_with(fake, true, |args| {
                seen.push(args.iter().map(|a| a.to_string_lossy().into_owned()).collect());
                if args.iter().any(|a| *a == "--require-gpu") { Err(io::Error::other(oom_stderr)) } else { Ok("cozy-llama 0.30.0 self-check ok".into()) }
            }).expect("transient CUDA OOM must fall back to non-GPU --self-check");
            assert_eq!(ok, CozyLlamaCheck::SelfCheck("cozy-llama 0.30.0 self-check ok".into()));
            assert_eq!(seen, vec![vec!["--self-check".to_owned(), "--require-gpu".to_owned()], vec!["--self-check".to_owned()]]);
        }
        // Failed non-GPU fallback still fails closed.
        let err_fb = probe_cozy_llama_self_check_with(fake, true, |args| {
            Err(io::Error::other(if args.iter().any(|a| *a == "--require-gpu") { "cudaMalloc failed: out of memory" } else { "self-check failed: stub build" }))
        }).expect_err("failed non-GPU fallback must fail closed");
        assert!(err_fb.contains("transient GPU OOM fallback"));
        // Real binary/driver/missing-GPU/timeout failures MUST NOT retry and MUST fail closed.
        for (kind, msg) in [
            (io::ErrorKind::Other, "error while loading shared libraries: libllama.so: cannot open shared object file"),
            (io::ErrorKind::Other, "exited exit status: 1 (stdout=\"\", stderr=\"ggml_cuda_init: found 0 CUDA devices:\\nself-check failed: no CUDA GPUs visible\")"),
            (io::ErrorKind::Other, "exited exit status: 1 (stdout=\"\", stderr=\"ggml_cuda_init: found 0 CUDA devices:\\nout of memory\")"),
            (io::ErrorKind::Other, "exited exit status: 1 (stdout=\"\", stderr=\"ggml_cuda_init: found 1 CUDA devices:\\nggml GPU kernel self-check failed (check CUDA SM/PTX compatibility)\")"),
            (io::ErrorKind::Other, "exited exit status: 1 (stdout=\"\", stderr=\"self-check failed: CUDA driver version is insufficient\")"),
            (io::ErrorKind::Other, "exited exit status: 1 (stdout=\"\", stderr=\"out of memory\")"),
            (io::ErrorKind::TimedOut, "probe stalled (cudaMalloc failed: out of memory)"),
        ] {
            let mut calls = 0usize;
            let err = probe_cozy_llama_self_check_with(fake, true, |_| { calls += 1; Err(io::Error::new(kind, msg)) }).expect_err("real failure must fail closed");
            assert_eq!(calls, 1, "real failure must not retry fallback: {err}");
        }
    }
}
