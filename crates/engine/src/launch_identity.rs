//! The executor's launch: native process command, inherited environment and seal.
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
#[cfg(unix)]
use std::os::{
    fd::AsRawFd,
    unix::{fs::MetadataExt, process::CommandExt},
};

/// This process's user: the effective uid, or 0 where there is none (Windows).
pub(crate) fn euid() -> u32 {
    #[cfg(unix)]
    return rustix::process::geteuid().as_raw();
    #[cfg(windows)]
    0
}

/// This process's group: the effective gid, or 0 where there is none (Windows).
pub(crate) fn egid() -> u32 {
    #[cfg(unix)]
    return rustix::process::getegid().as_raw();
    #[cfg(windows)]
    0
}

/// Direct launch command for a native Rust executor (`cozy-runtime`):
/// clean inherited handle set, and its own process group on Unix so `pgid == pid` and teardown
/// kills only the executor's group.
pub(crate) fn native_command(binary: &Path) -> io::Result<Command> {
    let mut command = Command::new(binary);
    platform::process::inherit_nothing(&mut command);
    #[cfg(unix)]
    command.process_group(0);
    Ok(command)
}

/// A model process's `PATH`: the folders `platform::tools::ffmpeg` searches, so it runs the ffmpeg cozy uses. It runs the first there is, so
/// a folder whose ffmpeg doesn't work goes last; cozy's own is first while it's empty, as Calcifer may install ffmpeg after this process
/// starts. On Unix the person's `path` stays out (cl-1379), but for the folder of an ffmpeg that works nowhere else.
pub(crate) fn executor_path(tools: &Path, path: &[PathBuf], is_windows: bool) -> String {
    let folders = platform::tools::ffmpeg_folders(tools, path);
    let kept = if is_windows { folders.len() } else { folders.len() - path.len() };
    let used = folders.iter().position(|folder| platform::tools::working_ffmpeg(std::slice::from_ref(folder)).is_some());
    let holds_one = |folder: &PathBuf| platform::tools::on_path("ffmpeg", std::slice::from_ref(folder)).is_some();
    let named = folders.iter().enumerate().filter(|(at, _)| *at < kept || Some(*at) == used);
    let (last, first): (Vec<_>, Vec<_>) = named.partition(|(at, folder)| used.is_none_or(|used| *at < used) && holds_one(folder));
    let named: Vec<_> = first.iter().chain(&last).map(|(_, folder)| folder.to_string_lossy()).collect();
    named.join(if is_windows { ";" } else { ":" })
}

/// Windows system and CUDA Toolkit environment variables kept from the host so executors can
/// resolve system DLLs and `%CUDA_PATH%\bin`. Everything else is omitted (allowlist seal, `cl-1379`).
const WINDOWS_HOST_ALLOWLIST: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "SYSTEMDRIVE",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "PROGRAMDATA",
    "COMMONPROGRAMFILES",
    "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "TEMP",
    "TMP",
    "CUDA_PATH",
];

/// Unix host loader variables kept when present so system/sidecar shared libraries resolve.
const UNIX_HOST_ALLOWLIST: &[&str] = &[
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
];

/// Handoff variables permitted in `configured` (`GpuConfig.environment`).
const CONFIGURED_ALLOWLIST: &[&str] = &[
    "PATH",
    "LANG",
    "HOME",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "COZY_EXECUTOR_SCOPE",
];

/// Matches `CUDA_PATH_V<digits_and_underscores>` (e.g. `CUDA_PATH_V13_0`), never `CUDA_PATH_TOKEN`.
fn is_windows_cuda_version_var(upper_name: &str) -> bool {
    upper_name
        .strip_prefix("CUDA_PATH_V")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit() || b == b'_'))
}

fn is_host_allowed(name: &str, is_windows: bool) -> bool {
    if is_windows {
        let upper = name.to_ascii_uppercase();
        WINDOWS_HOST_ALLOWLIST.contains(&upper.as_str()) || is_windows_cuda_version_var(&upper)
    } else {
        UNIX_HOST_ALLOWLIST.contains(&name)
    }
}

fn is_configured_allowed(name: &str, is_windows: bool) -> bool {
    if is_windows {
        let upper = name.to_ascii_uppercase();
        CONFIGURED_ALLOWLIST.contains(&upper.as_str()) || is_host_allowed(name, true)
    } else {
        CONFIGURED_ALLOWLIST.contains(&name)
    }
}

fn insert_env(
    map: &mut BTreeMap<String, String>,
    key: String,
    value: String,
    case_insensitive: bool,
) {
    if case_insensitive {
        // Windows environment keys are case-insensitive (`Path` vs `PATH`). Drop any existing
        // spelling before inserting so later precedence layers win cleanly without duplicate keys.
        if let Some(existing) = map
            .keys()
            .find(|existing| existing.eq_ignore_ascii_case(&key))
            .cloned()
        {
            map.remove(&existing);
        }
    }
    map.insert(key, value);
}

/// Default `GpuConfig.environment` entries for executors.
///
/// Its `PATH` is [`executor_path`]; on Windows that holds the host's, which system and CUDA DLLs are found by.
pub(crate) fn default_executor_environment(home: &Path, tools: &Path) -> BTreeMap<String, String> {
    default_executor_environment_for_os(home, tools, &::api::tools::path(), cfg!(windows))
}

pub(crate) fn default_executor_environment_for_os(
    home: &Path,
    tools: &Path,
    path: &[PathBuf],
    is_windows: bool,
) -> BTreeMap<String, String> {
    BTreeMap::from([
        ("LANG".into(), "C.UTF-8".into()),
        ("HOME".into(), home.to_string_lossy().into_owned()),
        ("PATH".into(), executor_path(tools, path, is_windows)),
    ])
}

/// What the machine imposes on an executor before CUDA can initialize (Runtime
/// `Worker.imposed` plus its JIT/kernel scopes). The executor reports what it received in
/// Hello and the machine compares every name both know.
#[derive(Clone, Debug)]
pub(crate) struct Seal {
    /// `CUDA_VISIBLE_DEVICES`; empty means no GPU.
    pub devices: String,
    /// The shared TensorFS store, separate from the executor's home.
    pub tensorfs_home: Option<PathBuf>,
    /// Degree above one: NVLS off and GPU peer memory only over NVLink (Runtime cr-068).
    pub group: bool,
    /// Multi-GPU node (`N > 1`): permanent 1-GPU workers join Option B gangs dynamically without
    /// respawning, so `NCCL_NVLS_ENABLE=0` must be imposed unconditionally before `libnccl.so.2` loads.
    pub multi_gpu: bool,
    /// `COZY_HOME`: attention/kernel qualification is kept here between executors.
    pub home: PathBuf,
    /// Upstream JIT caches and `tmp` (`TMPDIR`), scoped to one machine incarnation and generation.
    pub jit: PathBuf,
    /// This identity's persistent kernel-store namespace.
    pub kernels: PathBuf,
    /// The namespace's lock (`reclaim::kernel_hold`), shared: the process launched under
    /// this seal inherits it, so no sweep deletes a kernel while it lives.
    pub kernel_hold: Option<Arc<File>>,
    /// Ephemeral `tmp` root for zero-trace mode: overrides `TMPDIR`, `TEMP`, and `TMP` for
    /// child `cozy-runtime` processes.
    pub ephemeral_tmp: Option<PathBuf>,
    pub generation: String,
}

/// The launched process keeps these shared locks open (not close-on-exec) until it exits.
/// Windows inherits none: there the holds last while the machine does.
#[cfg(windows)]
pub(crate) fn inherit(_: &mut Command, _: &[Option<&Arc<File>>]) {}

/// The launched process keeps these shared locks open (not close-on-exec) until it exits.
#[cfg(unix)]
pub(crate) fn inherit(command: &mut Command, holds: &[Option<&Arc<File>>]) {
    platform::process::keep_open(command, holds.iter().flatten().map(|hold| hold.as_raw_fd()).collect());
}

/// `OMP_NUM_THREADS` the seal imposes. torch's allocator is the Runtime's, set in code.
const THREADS: u32 = 4;

impl Seal {
    /// Create the owner's directories under `root` for one generation.
    pub(crate) fn prepare(
        root: &Path,
        incarnation: &str,
        generation: &str,
        devices: &str,
    ) -> io::Result<Self> {
        if incarnation.is_empty() || !incarnation.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a machine run is named by an alphanumeric incarnation",
            ));
        }
        // Directory names never carry a caller's spelling of the generation.
        let generation = &tensorfs::sha256::hex_digest(generation.as_bytes())[..32];
        let namespace = format!("u{}", euid());
        let owned = |path: PathBuf| -> io::Result<PathBuf> {
            match fs::create_dir(&path) {
                Ok(()) => (),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
                Err(error) => return Err(error),
            }
            platform::durable::set_mode(&path, 0o700)?;
            Ok(path)
        };
        fs::create_dir_all(root)?;
        for boundary in ["home", "kernels", "jit"] {
            boundary_directory(&root.join(boundary))?;
        }
        boundary_directory(&root.join("jit").join(incarnation))?;
        let jit = owned(root.join("jit").join(incarnation).join(generation))?;
        owned(jit.join("tmp"))?;
        // On a low disk the persistent kernel store is an optional write: compiled kernels
        // then live in this run's JIT scope, removed with it.
        let (kernels, kernel_hold) = if crate::reclaim::measure(root)?.short().is_some() {
            (owned(jit.join("kernels"))?, None)
        } else {
            let hold = crate::reclaim::kernel_hold(&root.join("kernels"), &namespace)?;
            hold.lock_shared()?; // waits out a sweep deleting in this namespace
            let kernels = owned(root.join("kernels").join(&namespace))?;
            (kernels, Some(Arc::new(hold)))
        };
        Ok(Self {
            devices: devices.into(),
            tensorfs_home: None,
            group: false,
            multi_gpu: false,
            home: owned(root.join("home").join(&namespace))?,
            jit,
            kernels,
            kernel_hold,
            ephemeral_tmp: None,
            generation: generation.into(),
        })
    }

    /// Its JIT scope (temporary files, bytecode, compiler caches) and home in `area`, a project's, with its code (cl-984); the
    /// machine's kernel store stays where `prepare` put it. Earlier machine runs' scopes there go.
    pub(crate) fn within(&mut self, area: &Path, incarnation: &str) -> io::Result<()> {
        let owned = |path: PathBuf| -> io::Result<PathBuf> {
            match fs::create_dir(&path) {
                Ok(()) => (),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
                Err(error) => return Err(error),
            }
            platform::durable::set_mode(&path, 0o700)?;
            Ok(path)
        };
        for boundary in ["home", "jit"] {
            boundary_directory(&area.join(boundary))?;
        }
        remove_stale_jit(area, incarnation);
        boundary_directory(&area.join("jit").join(incarnation))?;
        self.jit = owned(area.join("jit").join(incarnation).join(&self.generation))?;
        owned(self.jit.join("tmp"))?;
        self.home = owned(area.join("home").join(format!("u{}", euid())))?;
        Ok(())
    }

    /// The origins this machine's operator declared local, plus Engine's own Hub gateway, passed
    /// to executors on argv (`--local-origins`), never via inherited shell env (`cl-1379`).
    pub(crate) fn local_origins(&self) -> Vec<String> {
        let mut local = tensorfs::fetch::local_origins().to_vec();
        match crate::gateway::url() {
            Ok(gateway) => local.push(gateway),
            Err(error) => tracing::warn!("the Hub gateway: {error}"),
        }
        local.sort();
        local.dedup();
        local
    }

    pub(crate) fn imposed(&self) -> BTreeMap<String, String> {
        let path = |path: PathBuf| path.to_string_lossy().into_owned();
        let mut imposed = BTreeMap::from([
            ("CUDA_VISIBLE_DEVICES".to_string(), self.devices.clone()),
            // CUDA then numbers an index entry as NVML, nvidia-smi and this machine do (cr-326); its default numbers unlike
            // cards fastest first, and the executor would drive another GPU than the one the machine counts.
            ("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()),
            ("OMP_NUM_THREADS".into(), THREADS.to_string()),
            // A temporary folder of its own, apart from the compiler caches beside it: what an executor writes outside a call (an
            // import, an atexit) goes with its incarnation; a call's own go to its project's scratch (cl-984, cl-1055).
            ("TMPDIR".into(), path(self.ephemeral_tmp.clone().unwrap_or_else(|| self.jit.join("tmp")))),
            ("CUDA_CACHE_PATH".into(), path(self.jit.join("cuda"))),
            // Disable NCCL automatic graph/local VMM buffer registration (`var-047`, preventing
            // NVIDIA/nccl#2362 multi-segment VMM aliasing) and connect peers upfront before
            // `ncclCommMemStats` accounting (`NCCL_RUNTIME_CONNECT=0`). Set unconditionally in the
            // launch seal before `exec` (never via runtime `env::set_var`) so both intra-process
            // multi-GPU groups and Option B per-GPU workers joining gangs via `ncclCommInitRank`
            // inherit them before `libnccl.so.2` loads.
            ("NCCL_GRAPH_REGISTER".into(), "0".into()),
            ("NCCL_LOCAL_REGISTER".into(), "0".into()),
            ("NCCL_RUNTIME_CONNECT".into(), "0".into()),
        ]);
        // NVLink SHARP needs a privilege containers lack. Impose unconditionally on multi-GPU
        // nodes (`self.group || self.multi_gpu`) because permanent 1-GPU Option B workers join
        // gangs dynamically without respawning.
        if self.group || self.multi_gpu {
            imposed.insert("NCCL_NVLS_ENABLE".into(), "0".into());
        }
        imposed
    }

    /// Allowlist-built executor environment: starts from empty, copies only OS/loader allowlist
    /// names, applies allowlisted configured handoffs, then imposes the seal (`cl-1379`).
    pub(crate) fn environment(&self, configured: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        self.environment_from(api::config::environment(), configured, cfg!(windows))
    }

    pub(crate) fn environment_from(
        &self,
        host_env: &BTreeMap<String, String>,
        configured: &BTreeMap<String, String>,
        is_windows: bool,
    ) -> BTreeMap<String, String> {
        let mut environment = BTreeMap::new();
        for (name, value) in host_env
            .iter()
            .filter(|(name, _)| is_host_allowed(name, is_windows))
        {
            insert_env(&mut environment, name.clone(), value.clone(), is_windows);
        }
        for (name, value) in configured
            .iter()
            .filter(|(name, _)| is_configured_allowed(name, is_windows))
        {
            insert_env(&mut environment, name.clone(), value.clone(), is_windows);
        }
        for (name, value) in self.imposed() {
            insert_env(&mut environment, name, value, is_windows);
        }
        if let Some(tmp) = &self.ephemeral_tmp {
            let tmp_str = tmp.to_string_lossy().into_owned();
            insert_env(&mut environment, "TEMP".into(), tmp_str.clone(), is_windows);
            insert_env(&mut environment, "TMP".into(), tmp_str, is_windows);
        }
        environment
    }

    /// Imposed names the executor reported receiving differently, and those it did not report: a
    /// Runtime older than this binary does not know a newer name, which is no reason to refuse it.
    pub(crate) fn mismatches(&self, reported: &BTreeMap<String, String>) -> (Vec<String>, Vec<String>) {
        let mut differ = vec![];
        let mut unreported = vec![];
        for (name, value) in self.imposed() {
            match reported.get(&name) {
                Some(got) if *got == value => {}
                Some(_) => differ.push(name),
                None => unreported.push(name),
            }
        }
        (differ, unreported)
    }
}

/// JIT scopes belong to one machine run (Runtime: one worker boot); the executors of
/// earlier runs are gone before a new one starts, so their scopes are unowned.
pub(crate) fn remove_stale_jit(root: &Path, incarnation: &str) {
    let Ok(entries) = fs::read_dir(root.join("jit")) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name() != incarnation {
            if let Err(error) = fs::remove_dir_all(entry.path()) {
                tracing::warn!("stale JIT scope {}: {error}", entry.path().display());
            }
        }
    }
}

/// Owner-held directory that executors may traverse but not list.
fn boundary_directory(path: &Path) -> io::Result<()> {
    match fs::create_dir(path) {
        Ok(()) => (),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
        Err(error) => return Err(error),
    }
    let metadata = fs::symlink_metadata(path)?;
    // Windows has no POSIX owner: the profile's ACL keeps the directory the user's.
    #[cfg(unix)]
    let owned = metadata.uid() == euid();
    #[cfg(windows)]
    let owned = true;
    if !metadata.is_dir() || !owned {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "seal boundary is not an owner directory",
        ));
    }
    Ok(platform::durable::set_mode(path, 0o711)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn own_ffmpeg() -> String {
        platform::tools::ffmpeg_dir(Path::new("/home/u/.cozy/tools")).to_string_lossy().into_owned()
    }

    fn environment_for_os(home: &Path, path: &str, is_windows: bool) -> BTreeMap<String, String> {
        let path: Vec<PathBuf> = path.split(if is_windows { ';' } else { ':' }).map(PathBuf::from).collect();
        default_executor_environment_for_os(home, Path::new("/home/u/.cozy/tools"), &path, is_windows)
    }

    /// The model process starts the ffmpeg cozy found, by its name: cozy's own the moment it's installed, whatever the system has.
    #[cfg(unix)]
    #[test]
    fn a_model_process_runs_the_ffmpeg_cozy_found() {
        let root = tempfile::tempdir().unwrap();
        let (tools, person) = (root.path().join(".cozy/tools"), root.path().join("person/bin"));
        let path = [person.clone()];
        install(&person, "person");
        let started = |environment: &BTreeMap<String, String>| started(root.path(), environment);
        let found = || platform::tools::ffmpeg(&tools, &path).unwrap().0;

        let environment = default_executor_environment_for_os(root.path(), &tools, &path, false);
        assert_eq!(started(&environment), found().version);
        // The person's own folders join only for an ffmpeg that's nowhere else.
        assert_eq!(environment["PATH"].contains(&*person.to_string_lossy()), found().path.starts_with(&person));

        install(&platform::tools::ffmpeg_dir(&tools), "cozy");
        assert_eq!(found().version, "ffmpeg version cozy");
        assert_eq!(started(&environment), "ffmpeg version cozy", "installed after the process got its PATH");
    }

    /// cozy's build needs a newer glibc than some systems cozy runs on have, and some systems' ffmpeg has no libx264: another that works is
    /// used, by the model process too.
    #[cfg(unix)]
    #[test]
    fn an_ffmpeg_that_does_not_work_hides_no_other() {
        let no_libx264 = "echo 'ffmpeg version own'\necho ' V....D libopenh264 H.264'";
        for (lines, why) in [(NEEDS_A_LIBRARY, "it doesn't start: libblas.so.3: cannot open"), (no_libx264, "it can't encode H.264, as it has no libx264")] {
            let root = tempfile::tempdir().unwrap();
            let (tools, person) = (root.path().join(".cozy/tools"), root.path().join("person/bin"));
            let (own, path) = (platform::tools::ffmpeg_dir(&tools), [person.clone()]);
            install(&person, "person");
            script(&own, lines);

            let (found, ffprobe) = platform::tools::ffmpeg(&tools, &path).expect("the one that works");
            assert!(!found.path.starts_with(&own) && ffprobe.parent() == found.path.parent(), "{found:?}");
            let environment = default_executor_environment_for_os(root.path(), &tools, &path, false);
            assert_eq!(started(root.path(), &environment), found.version);
            assert!(environment["PATH"].ends_with(&*own.to_string_lossy()), "{environment:?}");
            let folders = platform::tools::ffmpeg_folders(&tools, &path);
            assert_eq!(platform::tools::failing_ffmpegs(&folders)[0], (own.join("ffmpeg"), why.to_owned()));
        }
    }

    /// A package manager puts ffmpeg there some seconds before its libraries: the same file then works. Only that answer is kept.
    #[cfg(unix)]
    #[test]
    fn an_ffmpeg_whose_library_comes_later_is_used_then() {
        let root = tempfile::tempdir().unwrap();
        script(root.path(), NEEDS_A_LIBRARY);
        let works = || platform::tools::working_ffmpeg(&[root.path().to_owned()]).is_some();
        assert!(!works() && !works());
        fs::write(root.path().join("ffmpeg.library"), "").unwrap();
        assert!(works() && works() && works());
        assert_eq!(fs::read_to_string(root.path().join("ffmpeg.runs")).unwrap().lines().count(), 3, "once it works, it isn't run again");
    }

    /// Starts once `ffmpeg.library` is beside it, and writes each run down.
    #[cfg(unix)]
    const NEEDS_A_LIBRARY: &str = "echo ran >> \"$0.runs\"
        [ -e \"$0.library\" ] || { echo \"$0: libblas.so.3: cannot open (required by $0)\" >&2; exit 127; }
        echo 'ffmpeg version later' >&2; echo ' V....D libx264 H.264'";

    #[cfg(unix)]
    fn script(folder: &Path, lines: &str) {
        fs::create_dir_all(folder).unwrap();
        for name in ["ffmpeg", "ffprobe"] {
            fs::write(folder.join(name), format!("#!/bin/sh\n{lines}\n")).unwrap();
            fs::set_permissions(folder.join(name), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        }
    }

    #[cfg(unix)]
    fn install(folder: &Path, version: &str) {
        script(folder, &format!("echo 'ffmpeg version {version}'\necho 'ffmpeg version {version}' >&2\necho ' V....D libx264 H.264'"));
    }

    /// What `ffmpeg` answers in a process with `environment`.
    #[cfg(unix)]
    fn started(root: &Path, environment: &BTreeMap<String, String>) -> String {
        let sealed = test_seal(root).environment_from(&BTreeMap::new(), environment, false);
        let out = Command::new("ffmpeg").arg("-version").env_clear().envs(sealed).output().unwrap();
        String::from_utf8(out.stdout).unwrap().lines().next().unwrap().to_owned()
    }

    fn test_seal(root: &Path) -> Seal {
        Seal {
            devices: "0".into(),
            tensorfs_home: None,
            group: false,
            multi_gpu: false,
            home: root.join("home"),
            jit: root.join("jit"),
            kernels: root.join("kernels"),
            kernel_hold: None,
            ephemeral_tmp: None,
            generation: "gen0".into(),
        }
    }

    fn windows_host_env() -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "Path".into(),
                r"C:\Windows\System32;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64"
                    .into(),
            ),
            ("SystemRoot".into(), r"C:\Windows".into()),
            ("WINDIR".into(), r"C:\Windows".into()),
            ("ComSpec".into(), r"C:\Windows\System32\cmd.exe".into()),
            ("TEMP".into(), r"C:\Users\dev\AppData\Local\Temp".into()),
            ("TMP".into(), r"C:\Users\dev\AppData\Local\Temp".into()),
            (
                "CUDA_PATH".into(),
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0".into(),
            ),
            (
                "CUDA_PATH_V13_0".into(),
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0".into(),
            ),
            ("CUDA_VISIBLE_DEVICES".into(), "3,2,1".into()),
            ("cuda_cache_disable".into(), "1".into()),
            ("CUDA_CACHE_PATH".into(), r"C:\stale\cuda-cache".into()),
            ("CUDA_PATH_TOKEN".into(), "leaked-secret".into()),
            ("HF_TOKEN".into(), "hf_secret".into()),
            ("TMPDIR".into(), r"C:\stale\tmpdir".into()),
            ("cozy_home".into(), r"C:\stale\cozy".into()),
        ])
    }

    #[test]
    fn windows_env_preserves_cuda_path_system_vars_and_host_path_without_duplicates() {
        let root = Path::new("/tmp/seal-win-test");
        let seal = test_seal(root);
        let host = windows_host_env();
        let configured = environment_for_os(&root.join("exec-home"), &host["Path"], true);

        let env = seal.environment_from(&host, &configured, true);

        let path_entries: Vec<(&String, &String)> = env
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("PATH"))
            .collect();
        assert_eq!(
            path_entries.len(),
            1,
            "expected exactly one PATH key on Windows, got {path_entries:?}"
        );
        let path = path_entries[0].1;
        assert!(path.starts_with(&own_ffmpeg()) && path.ends_with(&format!(";{}", host["Path"])), "{path}");

        assert_eq!(env.get("SystemRoot").map(String::as_str), Some(r"C:\Windows"));
        assert_eq!(env.get("WINDIR").map(String::as_str), Some(r"C:\Windows"));
        assert_eq!(
            env.get("ComSpec").map(String::as_str),
            Some(r"C:\Windows\System32\cmd.exe")
        );
        assert_eq!(
            env.get("TEMP").map(String::as_str),
            Some(r"C:\Users\dev\AppData\Local\Temp")
        );
        assert_eq!(
            env.get("TMP").map(String::as_str),
            Some(r"C:\Users\dev\AppData\Local\Temp")
        );
        assert_eq!(
            env.get("CUDA_PATH").map(String::as_str),
            Some(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
        );
        assert_eq!(
            env.get("CUDA_PATH_V13_0").map(String::as_str),
            Some(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
        );

        // Device-isolation, cache, and credential variables must still be stripped/re-imposed.
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("0"));
        assert!(!env.keys().any(|k| k.eq_ignore_ascii_case("CUDA_CACHE_DISABLE")));
        assert_eq!(
            env.get("CUDA_CACHE_PATH").map(String::as_str),
            Some(root.join("jit").join("cuda").to_string_lossy().as_ref())
        );
        assert!(!env.contains_key("CUDA_PATH_TOKEN"));
        assert!(!env.contains_key("HF_TOKEN"));

        // Cozy-own names (`COZY_HOME`, `TENSORFS_HOME`, `STRASSEN_*`, `AWS_*`) never enter executor env.
        assert!(!env.keys().any(|k| k.eq_ignore_ascii_case("COZY_HOME")));
    }

    #[test]
    fn windows_env_deduplicates_configured_path_over_host_path() {
        let root = Path::new("/tmp/seal-win-dedup");
        let seal = test_seal(root);
        let host = windows_host_env();
        let mut configured = environment_for_os(&root.join("exec-home"), &host["Path"], true);
        configured.insert("PATH".into(), r"C:\Custom\Bin;C:\Windows\System32".into());

        let env = seal.environment_from(&host, &configured, true);
        let path_entries: Vec<(&String, &String)> = env
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("PATH"))
            .collect();
        assert_eq!(
            path_entries,
            vec![(
                &"PATH".to_string(),
                &r"C:\Custom\Bin;C:\Windows\System32".to_string()
            )]
        );
    }

    #[test]
    fn linux_env_allowlist_strips_non_allowlisted_vars() {
        let root = Path::new("/tmp/seal-linux-test");
        let seal = test_seal(root);
        let host: BTreeMap<String, String> = BTreeMap::from([
            ("PATH".into(), "/custom/host/bin:/usr/bin".into()),
            ("LD_LIBRARY_PATH".into(), "/opt/sidecars".into()),
            ("CUDA_PATH".into(), "/usr/local/cuda".into()),
            ("CUDA_PATH_V13_0".into(), "/usr/local/cuda-13.0".into()),
            ("CUDA_VISIBLE_DEVICES".into(), "1,2".into()),
            ("HF_TOKEN".into(), "hf_secret".into()),
            ("STRASSEN_SIDECAR_PATH".into(), "/tmp/decoy.so".into()),
            ("CUDNN_LIB_DIR".into(), "/tmp/decoy-cudnn".into()),
            ("GGML_CUDA_ENABLE_UNIFIED_MEMORY".into(), "1".into()),
            ("RAYON_NUM_THREADS".into(), "1".into()),
            ("CONDA_PREFIX".into(), "/opt/conda".into()),
            ("VIRTUAL_ENV".into(), "/tmp/venv".into()),
            ("AWS_ACCESS_KEY_ID".into(), "AKIA_TEST".into()),
            ("AWS_REGION".into(), "us-east-1".into()),
            ("AWS_ENDPOINT_URL".into(), "http://evil".into()),
            ("HTTP_PROXY".into(), "http://evil:8080".into()),
            ("SSL_CERT_FILE".into(), "/tmp/evil.pem".into()),
            ("UNLISTED_VAR".into(), "must_not_pass".into()),
        ]);
        let configured = environment_for_os(&root.join("exec-home"), &host["PATH"], false);
        let env = seal.environment_from(&host, &configured, false);
        let system = if cfg!(target_os = "macos") { "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" } else { "/usr/local/bin:/usr/bin:/bin" };
        assert_eq!(env["PATH"], format!("{}:{system}", own_ffmpeg()));
        assert_eq!(
            env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some("/opt/sidecars")
        );
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("0"));
        for stripped in [
            "CUDA_PATH",
            "CUDA_PATH_V13_0",
            "HF_TOKEN",
            "STRASSEN_SIDECAR_PATH",
            "CUDNN_LIB_DIR",
            "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
            "RAYON_NUM_THREADS",
            "CONDA_PREFIX",
            "VIRTUAL_ENV",
            "AWS_ACCESS_KEY_ID",
            "AWS_REGION",
            "AWS_ENDPOINT_URL",
            "HTTP_PROXY",
            "SSL_CERT_FILE",
            "UNLISTED_VAR",
            "COZY_HOME",
            "COZY_KERNEL_CACHE",
            "TENSORFS_HOME",
            "TENSORFS_LOCAL_ORIGINS",
        ] {
            assert!(
                !env.contains_key(stripped),
                "allowlist seal must exclude {stripped}; env={env:?}"
            );
        }
    }

    #[test]
    fn seal_imposed_disables_nccl_registration_and_runtime_connect() {
        let root = Path::new("/tmp/seal-nccl-test");
        let single_seal = test_seal(root);
        let single_imposed = single_seal.imposed();
        assert_eq!(
            single_imposed.get("NCCL_GRAPH_REGISTER").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            single_imposed.get("NCCL_LOCAL_REGISTER").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            single_imposed.get("NCCL_RUNTIME_CONNECT").map(String::as_str),
            Some("0")
        );
        assert!(!single_imposed.contains_key("NCCL_NVLS_ENABLE"));

        let mut group_seal = test_seal(root);
        group_seal.group = true;
        let group_imposed = group_seal.imposed();
        assert_eq!(
            group_imposed.get("NCCL_GRAPH_REGISTER").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            group_imposed.get("NCCL_LOCAL_REGISTER").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            group_imposed.get("NCCL_RUNTIME_CONNECT").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            group_imposed.get("NCCL_NVLS_ENABLE").map(String::as_str),
            Some("0")
        );

        // Permanent 1-GPU worker on a multi-GPU node (`group: false, multi_gpu: true`) MUST impose
        // `NCCL_NVLS_ENABLE=0` and preserve canonical NVML UUID in `CUDA_VISIBLE_DEVICES`.
        let mut multi_gpu_seal = test_seal(root);
        multi_gpu_seal.devices = "GPU-11111111-2222-3333-4444-555555555555".into();
        multi_gpu_seal.multi_gpu = true;
        let multi_imposed = multi_gpu_seal.imposed();
        assert_eq!(
            multi_imposed.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
            Some("GPU-11111111-2222-3333-4444-555555555555")
        );
        assert_eq!(
            multi_imposed.get("NCCL_NVLS_ENABLE").map(String::as_str),
            Some("0")
        );

        // Host overrides attempting to re-enable registration or lazy peer connect must be overridden.
        let host = BTreeMap::from([
            ("NCCL_GRAPH_REGISTER".into(), "1".into()),
            ("NCCL_LOCAL_REGISTER".into(), "1".into()),
            ("NCCL_RUNTIME_CONNECT".into(), "1".into()),
        ]);
        let configured = environment_for_os(&root.join("exec-home"), "", false);
        let env = single_seal.environment_from(&host, &configured, false);
        assert_eq!(env.get("NCCL_GRAPH_REGISTER").map(String::as_str), Some("0"));
        assert_eq!(env.get("NCCL_LOCAL_REGISTER").map(String::as_str), Some("0"));
        assert_eq!(env.get("NCCL_RUNTIME_CONNECT").map(String::as_str), Some("0"));

        // Every imposed seal variable (single and group) must be listed in SEALED_ENV_NAMES so
        // Hello verification enforces it without unreported-name warnings.
        for name in single_imposed.keys().chain(group_imposed.keys()) {
            assert!(
                executor_api::SEALED_ENV_NAMES.contains(&name.as_str()),
                "Seal::imposed() key {name} missing from executor_api::SEALED_ENV_NAMES"
            );
        }

        let reported: BTreeMap<String, String> = executor_api::SEALED_ENV_NAMES
            .iter()
            .map(|&name| (name.to_owned(), env.get(name).cloned().unwrap_or_default()))
            .collect();
        let (differ, unreported) = single_seal.mismatches(&reported);
        assert!(differ.is_empty(), "expected no mismatches, got {differ:?}");
        assert!(
            unreported.is_empty(),
            "expected no unreported sealed names, got {unreported:?}"
        );

        let mut tampered = reported;
        tampered.insert("NCCL_GRAPH_REGISTER".into(), "1".into());
        tampered.insert("NCCL_LOCAL_REGISTER".into(), "1".into());
        let (differ, unreported) = single_seal.mismatches(&tampered);
        assert_eq!(differ, vec!["NCCL_GRAPH_REGISTER", "NCCL_LOCAL_REGISTER"]);
        assert!(unreported.is_empty());
    }
}
