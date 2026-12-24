//! The tools cozy uses when present and never bundles: where each is found, whether a run or a
//! command needs it, what its absence costs, and how it is installed. `cozy doctor` lists them; a
//! missing optional tool is said there and the work goes on without it; a missing
//! essential one is a refusal naming its install. Probes read no environment: the caller hands in
//! PATH.
use std::{
    path::{Path, PathBuf},
    process::Command,
};

use crate::paths::exe;

/// Where a tool matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// This computer: the CLI's own features.
    Computer,
    /// A machine: its runs.
    Machine,
}

/// Whether the work can go on without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Its feature cannot work without it: guaranteed where cozy can fetch it, else refused with
    /// its install named.
    Essential,
    /// A slower or smaller path serves without it, after one warning.
    Optional,
}

/// How a missing tool is installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Install {
    /// cozy fetches its pinned build: `cozy doctor --fix`, or Calcifer as it starts.
    Fetched,
    /// The OS package that carries it (`system_install` spells the command).
    System(&'static str),
    /// No package installs it alone: what to install, in words.
    Note(&'static str),
}

/// One tool: where it matters, whether work needs it, what its absence costs, how it is found.
pub struct Tool {
    pub name: &'static str,
    pub side: Side,
    pub class: Class,
    /// What its absence costs, as doctor and a warning say it.
    pub cost: &'static str,
    pub install: Install,
    /// Finds it in `tools` (cozy's own install), else on `path`.
    pub probe: fn(tools: &Path, path: &[PathBuf]) -> Option<Found>,
}

/// A tool a probe found: its path and version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub path: PathBuf,
    /// The first line of its own version output; empty for a tool that is only looked for.
    pub version: String,
}

macro_rules! looked_for {
    ($name:literal) => {
        |_, path| on_path($name, path)
    };
}

/// Every tool cozy uses, in the order `cozy doctor` lists them.
pub const TOOLS: &[Tool] = &[
    Tool {
        name: "git",
        side: Side::Computer,
        class: Class::Essential,
        cost: "a package's git dependencies can't be built",
        install: Install::System("git"),
        probe: looked_for!("git"),
    },
    Tool {
        name: "ffmpeg",
        side: Side::Computer,
        class: Class::Optional,
        cost: "no video renders, cuts or thumbnails, and uploads go untrimmed",
        install: Install::Fetched,
        probe: |tools, path| ffmpeg(tools, path).map(|(ffmpeg, _)| ffmpeg),
    },
    Tool {
        name: "fuse3",
        side: Side::Computer,
        class: Class::Optional,
        cost: "encrypted projects can't be created or opened (no fusermount3)",
        install: Install::System("fuse3"),
        probe: |_, path| on_path("fusermount3", path).or_else(|| on_path("fusermount3", &system_bin())),
    },
    Tool {
        name: "winfsp",
        side: Side::Computer,
        class: Class::Optional,
        cost: "encrypted projects can't be created or opened",
        install: Install::System("winfsp"),
        probe: |_, _| winfsp(),
    },
    Tool {
        name: "vcruntime",
        side: Side::Computer,
        class: Class::Optional,
        cost: "encrypted projects can't be created or opened (no Visual C++ runtime)",
        install: Install::System("vcruntime"),
        probe: |_, _| vcruntime(),
    },
    Tool {
        name: "systemctl",
        side: Side::Computer,
        class: Class::Optional,
        cost: "Calcifer doesn't start at login; the next command starts it",
        install: Install::Note("a systemd user session"),
        probe: looked_for!("systemctl"),
    },
    Tool {
        name: "sshd",
        side: Side::Machine,
        class: Class::Optional,
        cost: "no SSH into this dev machine",
        install: Install::System("openssh-server"),
        probe: looked_for!("sshd"),
    },
    Tool {
        name: "unshare",
        side: Side::Machine,
        class: Class::Optional,
        cost: "ingest runs without network isolation",
        install: Install::System("util-linux"),
        probe: looked_for!("unshare"),
    },
    Tool {
        name: "nvcc",
        side: Side::Machine,
        class: Class::Optional,
        cost: "cards without a prebuilt kernel use the slower SDPA/kitchen path",
        install: Install::Note("the CUDA toolkit"),
        probe: looked_for!("nvcc"),
    },
    Tool {
        name: "cc",
        side: Side::Machine,
        class: Class::Optional,
        cost: "JIT-compiled kernels and package extensions can't build; those ops use slower fallbacks",
        install: Install::System("gcc"),
        probe: looked_for!("cc"),
    },
    Tool {
        name: "ninja",
        side: Side::Machine,
        class: Class::Optional,
        cost: "kernel builds compile one file at a time",
        install: Install::System("ninja"),
        probe: looked_for!("ninja"),
    },
];

/// Whether this OS uses `tool`: macOS and Windows start Calcifer at login with their own built-ins,
/// so systemctl is Linux's alone; encrypted projects mount through FUSE on Linux, WinFsp on Windows
/// and hdiutil, built in, on macOS.
pub fn used_here(tool: &Tool) -> bool {
    match tool.name {
        "systemctl" | "fuse3" => cfg!(target_os = "linux"),
        "winfsp" | "vcruntime" => cfg!(windows),
        _ => true,
    }
}

/// The table's entry for `name`.
pub fn tool(name: &str) -> &'static Tool {
    TOOLS
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("{name} is not in the tool table"))
}

/// `name` on `path`, the first match in order; only looked for, never run.
pub fn on_path(name: &str, path: &[PathBuf]) -> Option<Found> {
    path.iter()
        .map(|dir| dir.join(exe(name)))
        .find(|file| executable(file))
        .map(|path| Found {
            path,
            version: String::new(),
        })
}

/// A pinned archive, held to its sha256: nothing else is trusted at download.
pub struct Archive {
    pub url: &'static str,
    pub sha256: &'static str,
    /// Archive member → the file it becomes in the tool's directory.
    pub members: &'static [(&'static str, &'static str)],
}

/// Copies `member`, a path inside a `.zip` or `.tar.gz` `archive`, into `out`.
#[cfg(feature = "fetch")]
pub(crate) fn unpack(
    mut archive: impl std::io::Read + std::io::Seek,
    member: &str,
    out: &mut impl std::io::Write,
) -> std::io::Result<u64> {
    let mut magic = [0; 2];
    archive.read_exact(&mut magic)?;
    archive.rewind()?;
    if magic == *b"PK" {
        let mut zip = zip::ZipArchive::new(archive)?;
        let mut entry = zip.by_name(member).map_err(|error| match error {
            zip::result::ZipError::FileNotFound => std::io::Error::new(std::io::ErrorKind::NotFound, format!("the archive holds no {member}")),
            other => std::io::Error::other(other),
        })?;
        return std::io::copy(&mut entry, out);
    }
    for entry in tar::Archive::new(flate2::read::GzDecoder::new(archive)).entries()? {
        let mut entry = entry?;
        if *entry.path_bytes() == *member.as_bytes() {
            return std::io::copy(&mut entry, out);
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("the archive holds no {member}"),
    ))
}

/// `archive`'s members, out of its downloaded bytes, into `dir`, runnable: the CLI's and the
/// machine's one way to install a pinned tool.
#[cfg(feature = "fetch")]
pub fn extract(archive: &Archive, bytes: &mut (impl std::io::Read + std::io::Seek), dir: &Path) -> std::io::Result<()> {
    for (member, name) in archive.members {
        bytes.rewind()?;
        let out = dir.join(name);
        unpack(&mut *bytes, member, &mut std::fs::File::create(&out)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755))?;
        }
    }
    Ok(())
}

/// ffmpeg's pinned static build, one per OS/CPU: each archive held to its sha256, nothing else
/// trusted at download. Every one has libx264 and the native aac encoder, and ships ffprobe.
pub(crate) const FFMPEG_VERSION: &str = "9.0.2";

/// This OS/CPU's archives, or none where no build is pinned.
pub fn ffmpeg_build() -> &'static [Archive] {
    macro_rules! riedl {
        ($dir:literal, $ffmpeg:literal, $ffprobe:literal) => {
            &[
                Archive {
                    url: concat!(
                        "https://ffmpeg.martin-riedl.de/download/",
                        $dir,
                        "/ffmpeg.zip"
                    ),
                    sha256: $ffmpeg,
                    members: &[("ffmpeg", "ffmpeg")],
                },
                Archive {
                    url: concat!(
                        "https://ffmpeg.martin-riedl.de/download/",
                        $dir,
                        "/ffprobe.zip"
                    ),
                    sha256: $ffprobe,
                    members: &[("ffprobe", "ffprobe")],
                },
            ]
        };
    }
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => riedl!(
            "linux/amd64/1789931100_9.0.2",
            "fa8ecf4abbd290d98f7d188b8649cc6b391ae209a98452be955a15aab1909d7f",
            "3f428c49070be3d24ec338602b76d412e401ffcb8a5641ef0e729181a232fc32"
        ),
        ("linux", "aarch64") => riedl!(
            "linux/arm64/1789931697_9.0.2",
            "93a76ae90db5474eecdf951a729857c64f3de23567228d6a7d5e6e8e3cd1021b",
            "bcbe80fb741c180083327afaf5434812e006b33cacde2016b9aeaf6936128330"
        ),
        ("macos", "aarch64") => riedl!(
            "macos/arm64/1789931890_9.0.2",
            "c8ed4c4e6978a03c485edbfe4e0a5dc2380f8a30bba5150531b31b094492d924",
            "fcbe839537485eaee7a7a8bc5cbc0f90d53617e80943e8a5b2e31cb851197ea6"
        ),
        // Windows 11 ARM64 runs these pinned x64 media tools under emulation; Cozy stays native.
        ("windows", "x86_64" | "aarch64") => &[Archive {
            url: "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-essentials_build.zip",
            sha256: "60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba",
            members: &[
                ("ffmpeg-9.0.2-essentials_build/bin/ffmpeg.exe", "ffmpeg.exe"),
                (
                    "ffmpeg-9.0.2-essentials_build/bin/ffprobe.exe",
                    "ffprobe.exe",
                ),
            ],
        }],
        _ => &[],
    }
}

/// The pinned build's directory under `tools`.
pub fn ffmpeg_dir(tools: &Path) -> PathBuf {
    tools.join("ffmpeg").join(FFMPEG_VERSION)
}

/// The system folders cozy runs programs from. A model process gets these and never the person's own `PATH` (cl-1379), except on
/// Windows, where it needs the host's to find its DLLs.
const SYSTEM_FOLDERS: &[&str] = if cfg!(windows) {
    &[]
} else if cfg!(target_os = "macos") {
    &["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
} else {
    &["/usr/local/bin", "/usr/bin", "/bin"]
};

/// Where cozy looks for ffmpeg, first to last: its own build in `tools`, the system's folders, then `path`.
pub fn ffmpeg_folders(tools: &Path, path: &[PathBuf]) -> Vec<PathBuf> {
    let system = SYSTEM_FOLDERS.iter().map(PathBuf::from);
    std::iter::once(ffmpeg_dir(tools)).chain(system).chain(path.iter().cloned()).collect()
}

/// The ffmpeg all of cozy uses, with its ffprobe: the first in `ffmpeg_folders` that works.
pub fn ffmpeg(tools: &Path, path: &[PathBuf]) -> Option<(Found, PathBuf)> {
    working_ffmpeg(&ffmpeg_folders(tools, path))
}

/// The first ffmpeg in `folders` that works, with its ffprobe.
pub fn working_ffmpeg(folders: &[PathBuf]) -> Option<(Found, PathBuf)> {
    folders.iter().find_map(|folder| ffmpeg_in(folder)?.1.ok())
}

/// The ffmpegs that come before the first that works, and why each doesn't: all there are when none does.
pub fn failing_ffmpegs(folders: &[PathBuf]) -> Vec<(PathBuf, String)> {
    let mut failing: Vec<(PathBuf, String)> = Vec::new();
    for (ffmpeg, works) in folders.iter().filter_map(|folder| ffmpeg_in(folder)) {
        match works {
            Ok(_) => break,
            // /bin is often /usr/bin.
            Err(_) if failing.iter().any(|(other, _)| other.canonicalize().ok() == ffmpeg.canonicalize().ok()) => {}
            Err(why) => failing.push((ffmpeg, why)),
        }
    }
    failing
}

/// The ffmpeg in `folder`, if there is one: with its ffprobe when it runs, encodes H.264 and has ffprobe beside it, else why not.
fn ffmpeg_in(folder: &PathBuf) -> Option<(PathBuf, Result<(Found, PathBuf), String>)> {
    let ffmpeg = on_path("ffmpeg", std::slice::from_ref(folder))?.path;
    let ffprobe = ffmpeg.with_file_name(exe("ffprobe"));
    let works = match executable(&ffprobe) {
        true => ffmpeg_version(&ffmpeg).map(|version| (Found { path: ffmpeg.clone(), version }, ffprobe)),
        false => Err("it has no ffprobe beside it".into()),
    };
    Some((ffmpeg, works))
}

/// The words that install `tool` here.
pub fn install_hint(tool: &Tool, path: &[PathBuf]) -> String {
    match tool.install {
        Install::Fetched => "cozy doctor --fix".into(),
        Install::System(package) => system_install(package, path)
            .unwrap_or_else(|| format!("install {package} with this computer's package manager")),
        Install::Note(text) => format!("install {text}"),
    }
}

/// The OS package manager's command for `package`, when this computer has one: `sudo` named where
/// it needs it, for the person to run.
pub fn system_install(package: &str, path: &[PathBuf]) -> Option<String> {
    let managers: &[(&str, &str)] = match std::env::consts::OS {
        "linux" => &[
            ("apt-get", "sudo apt-get install -y"),
            ("dnf", "sudo dnf install -y"),
            ("pacman", "sudo pacman -S --noconfirm"),
            ("zypper", "sudo zypper --non-interactive install"),
        ],
        "macos" => &[("brew", "brew install")],
        "windows" => &[("winget", "winget install --exact --id")],
        _ => &[],
    };
    let (manager, command) = managers
        .iter()
        .find(|(program, _)| on_path(program, path).is_some())?;
    Some(format!("{command} {}", package_name(manager, package)))
}

/// What `manager` calls `package`.
pub fn package_name<'a>(manager: &str, package: &'a str) -> &'a str {
    match (manager, package) {
        ("winget", "ffmpeg") => "Gyan.FFmpeg",
        ("winget", "git") => "Git.Git",
        ("winget", "winfsp") => "WinFsp.WinFsp",
        ("winget", "vcruntime") => "Microsoft.VCRedist.2015+.x64",
        ("apt-get" | "dnf", "ninja") => "ninja-build",
        _ => package,
    }
}

/// The first package manager this computer has, of those cozy installs through.
pub fn package_manager(path: &[PathBuf]) -> Option<&'static str> {
    let managers: &[&str] = match std::env::consts::OS {
        "linux" => &["apt-get", "dnf", "pacman", "zypper"],
        "windows" => &["winget"],
        _ => &[],
    };
    managers.iter().copied().find(|program| on_path(program, path).or_else(|| on_path(program, &system_bin())).is_some())
}

/// The system's own program directories, which a service's PATH may lack.
fn system_bin() -> Vec<PathBuf> {
    ["/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin"].iter().map(PathBuf::from).collect()
}

/// WinFsp's driver library, where its installer puts it.
fn winfsp() -> Option<Found> {
    let base = std::env::var_os("ProgramFiles(x86)").or_else(|| std::env::var_os("ProgramFiles"))?;
    let dll = if std::env::consts::ARCH == "aarch64" { "winfsp-a64.dll" } else { "winfsp-x64.dll" };
    let path = PathBuf::from(base).join("WinFsp").join("bin").join(dll);
    path.is_file().then_some(Found { path, version: String::new() })
}

/// The Visual C++ runtime a Visual C++ program loads from System32.
fn vcruntime() -> Option<Found> {
    let system = PathBuf::from(std::env::var_os("SystemRoot")?).join("System32");
    ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"]
        .iter()
        .all(|dll| system.join(dll).is_file())
        .then(|| Found { path: system.join("vcruntime140.dll"), version: String::new() })
}

/// WinFsp's installer, pinned, for a Windows with no winget.
pub const WINFSP_MSI: (&str, &str) = (WINFSP_URL, WINFSP_SHA256);
const WINFSP_URL: &str = "https://github.com/winfsp/winfsp/releases/download/v2.1/winfsp-2.1.25156.msi";
const WINFSP_SHA256: &str = "073a70e00f77423e34bed98b86e600def93393ba5822204fac57a29324db9f7a";

/// A file this process may run.
fn executable(file: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(file).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        file.is_file()
    }
}

/// The version line of an ffmpeg that runs and encodes H.264, else why it can't be used. One that works is kept for each build of it: a
/// lookup is asked for every file measured and every thumbnail, and starting a 100 MB static binary took seconds of an approval on
/// Windows (e2e 44022988318). One that doesn't is asked again each time: what it lacks is often another file, as while a package
/// manager is still installing its libraries.
fn ffmpeg_version(ffmpeg: &Path) -> Result<String, String> {
    use std::{collections::HashMap, sync::Mutex};
    type Build = (u64, Option<std::time::SystemTime>);
    static WORKS: Mutex<Option<HashMap<PathBuf, (Build, String)>>> = Mutex::new(None);
    let meta = std::fs::metadata(ffmpeg).map_err(|error| error.to_string())?;
    let build = (meta.len(), meta.modified().ok());
    if let Some((was, version)) = WORKS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(ffmpeg)
        && *was == build
    {
        return Ok(version.clone());
    }
    let version = ask_ffmpeg(ffmpeg)?;
    WORKS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(ffmpeg.to_owned(), (build, version.clone()));
    Ok(version)
}

/// Runs `ffmpeg -encoders`, which lists them on stdout and says its version on stderr.
fn ask_ffmpeg(ffmpeg: &Path) -> Result<String, String> {
    let out = Command::new(ffmpeg).arg("-encoders").output().map_err(|error| format!("it doesn't start: {error}"))?;
    let (encoders, said) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        // As the loader says it, less the program's own path: "ffmpeg: libc.so.6: version `GLIBC_2.35' not found (required by ffmpeg)".
        let own = ffmpeg.to_string_lossy();
        let why = said.lines().map(str::trim).find(|line| !line.is_empty()).map_or_else(|| out.status.to_string(), str::to_owned);
        let why = why.trim_start_matches(&format!("{own}: ")).trim_end_matches(&format!(" (required by {own})"));
        return Err(format!("it doesn't start: {why}"));
    }
    if !encoders.lines().any(|line| line.split_whitespace().nth(1) == Some("libx264")) {
        return Err("it can't encode H.264, as it has no libx264".into());
    }
    Ok(said.lines().find(|line| line.starts_with("ffmpeg version")).unwrap_or_default().trim().to_owned())
}
