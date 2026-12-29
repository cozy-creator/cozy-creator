//! The single process environment reader and daemon environment policy (`cl-1379`, `cl-1380`).
//!
//! Environment variables fall into four categories (`design/env-and-config.md`):
//! 1. **Secret**: per-process credentials (`HF_TOKEN`, `CIVITAI_TOKEN` for CLI; `RUNPOD_API_KEY`,
//!    `CONTAINER_API_KEY` on rentals only).
//! 2. **OS or third-party standard**: `PATH`, `HOME`, `XDG_*`, temp dirs, locale, loader paths,
//!    Windows system variables, `CUDA_PATH`.
//! 3. **Deployment value**: CLI-only overrides (`COZY_HOME`, `COZY_HUB_URL`, `COZY_DOWNLOAD_URL`)
//!    and the rental pod contract (read only by `cozy machine serve --rental`).
//! 4. **Handoff**: third-party variables set explicitly for children.
//!
//! Retired security environment variables fail loudly (`config_retired`, Owner Rule #2) instead of
//! being silently ignored. Unread `COZY_*`, `TENSORHUB_*`, `TENSORFS_*`, and `STRASSEN_*` names
//! emit one `"ignoring X"` warning.
use std::{collections::BTreeMap, sync::OnceLock};

use crate::error::{Error, Kind};

/// Retired security environment variables that must always fail loudly (`config_retired`) so a
/// shell environment variable can never silently weaken or redirect Cozy daemons or the CLI.
pub const RETIRED_SECURITY_ENVS: &[(&str, &str)] = &[
    (
        "COZY_VLM_BASE_URL",
        "VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts",
    ),
    (
        "COZY_VLM_API_KEY",
        "VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts",
    ),
    (
        "COZY_VLM_MODEL",
        "VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts",
    ),
    (
        "COZY_LLAMA_URL",
        "VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts",
    ),
    (
        "COZY_LLAMA_API_KEY",
        "VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts",
    ),
    (
        "COZY_LISTEN_HOST",
        "configure `machine.listen_host` in `~/.cozy/config.toml` instead so a shell variable cannot widen or expose the machine listener",
    ),
    (
        "COZY_SECUREFS_PROVIDER",
        "configure `machine.securefs` in `~/.cozy/config.toml` instead so a shell variable cannot swap the vault encryption helper",
    ),
];

/// CLI-only environment overrides (`COZY_HOME` is handled separately as the home root).
/// Daemons never read these from the environment, and `COZY_HUB_URL` never widens daemon
/// `local_origins`.
pub const CLI_ENV: &[(&str, &str)] = &[
    ("HF_TOKEN", "huggingface_token"),
    ("CIVITAI_TOKEN", "civitai_token"),
    ("COZY_HUB_URL", "hub_url"),
    ("COZY_DOWNLOAD_URL", "download_url"),
];

/// Rental pod contract environment variables, read ONLY by `cozy machine serve --rental`.
pub const RENTAL_ENV: &[(&str, &str)] = &[
    ("COZY_TENSORFS_CACHE", "machine.cache"),
    ("TENSORFS_BASE_STORE", "machine.base_store"),
    ("COZY_WORKER_ID", "machine.worker_id"),
    ("COZY_WORKER_INTERNAL_PORT", "machine.port"),
    ("COZY_WEBRTC_INTERNAL_PORT", "machine.webrtc_port"),
    ("COZY_SSH_PUBLIC_KEY", "machine.ssh_public_key"),
    ("COZY_PINNED_OWNER_PUBLIC_KEY", "machine.pinned_owner_public_key"),
    ("TENSORHUB_ORIGIN", "machine.hub_origin"),
    ("TENSORHUB_CA_DER_B64URL", "machine.hub_ca_der"),
    ("TENSORHUB_OBJECT_STORAGE_HOSTS", "machine.object_storage_hosts"),
    ("CUDA_VISIBLE_DEVICES", "machine.visible_devices"),
];

/// Provider-supplied rental environment variables (read only by `cozy machine serve --rental`).
pub const RENTAL_PROVIDER_ENV: &[&str] = &[
    "RUNPOD_PUBLIC_IP",
    "RUNPOD_POD_ID",
    "RUNPOD_API_KEY",
    "PUBLIC_IPADDR",
    "CONTAINER_ID",
    "CONTAINER_API_KEY",
];

/// Provider-supplied dynamic port-mapping prefixes (rental only).
pub const RENTAL_PROVIDER_PREFIXES: &[&str] = &["RUNPOD_TCP_PORT_", "VAST_TCP_PORT_"];

/// Prefixes owned by Cozy whose unread variables produce one `"ignoring X"` warning.
pub const COZY_ENV_PREFIXES: &[&str] = &["COZY_", "TENSORHUB_", "TENSORFS_", "STRASSEN_"];

/// OS-standard environment variables allowed inside Unix daemons (`cozy calcifer`,
/// `cozy machine serve`). Proxies (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`),
/// `SSL_CERT_*`, `HF_TOKEN`, `CIVITAI_TOKEN`, `TENSORFS_*`, `STRASSEN_*`, `CUDNN_*`, `NCCL_*`,
/// and `AWS_*` are explicitly excluded.
const UNIX_DAEMON_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_RUNTIME_DIR",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "DBUS_SESSION_BUS_ADDRESS",
    "LANG",
    "TZ",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "CUDA_PATH",
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "RUST_LOG",
    // macOS's CoreFoundation sets it in every process that loads it, so also after `sanitize_daemon_process` cleared it: off this list,
    // a daemon re-executed itself there without end and never started (cl-1849).
    "__CF_USER_TEXT_ENCODING",
];

/// OS-standard environment variables allowed inside Windows daemons (matched case-insensitively).
const WINDOWS_DAEMON_ALLOWLIST: &[&str] = &[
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
    "LOCALAPPDATA",
    "APPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "USERNAME",
    "USERDOMAIN",
    "USERDOMAIN_ROAMINGPROFILE",
    "COMPUTERNAME",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "PROCESSOR_LEVEL",
    "PROCESSOR_REVISION",
    "TEMP",
    "TMP",
    "TMPDIR",
    "CUDA_PATH",
    "RUST_LOG",
];

static ENVIRONMENT: OnceLock<BTreeMap<String, String>> = OnceLock::new();

/// This process's environment, captured once on first access.
///
/// Daemons call [`sanitize_daemon_process`] before this snapshot is initialized so the snapshot
/// reflects the sanitized login/allowlist environment.
pub fn environment() -> &'static BTreeMap<String, String> {
    ENVIRONMENT.get_or_init(|| std::env::vars().collect())
}

/// Returns `true` if `name` is a provider-supplied rental variable (`RUNPOD_*`, `VAST_*`, etc.).
pub fn is_rental_provider_var(name: &str) -> bool {
    RENTAL_PROVIDER_ENV.contains(&name)
        || RENTAL_PROVIDER_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Returns `true` if `name` belongs to one of Cozy's prefixes (`COZY_`, `TENSORHUB_`, `TENSORFS_`,
/// `STRASSEN_`).
pub fn is_cozy_prefixed(name: &str) -> bool {
    COZY_ENV_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// Returns `true` if `name` is a retired security env var that must fail loudly.
pub fn is_retired_security_env(name: &str) -> bool {
    RETIRED_SECURITY_ENVS.iter().any(|(var, _)| *var == name)
}

/// Fails loudly (`config_retired`) if any retired security environment variable is set to a
/// non-empty value in `env`.
pub fn check_retired_security_env_in(env: &BTreeMap<String, String>) -> Result<(), Error> {
    for &(var, reason) in RETIRED_SECURITY_ENVS {
        if env.get(var).is_some_and(|v| !v.trim().is_empty()) {
            return Err(retired_security_env_error(var, reason));
        }
    }
    Ok(())
}

/// Fails loudly (`config_retired`) if any retired security environment variable is set in this
/// process's environment.
pub fn check_retired_security_env() -> Result<(), Error> {
    check_retired_security_env_in(environment())
}

fn retired_security_env_error(var: &str, reason: &str) -> Error {
    Error::new(
        Kind::Usage,
        "config_retired",
        format!("{var}: retired environment variable refused; {reason}"),
    )
    .remedy(format!("unset {var}"))
}

/// Returns `true` if `name` is permitted in a daemon process environment (`cozy calcifer`,
/// `cozy machine serve`).
pub fn is_daemon_allowed_var(name: &str, is_windows: bool, rental: bool) -> bool {
    if rental
        && (RENTAL_ENV.iter().any(|(var, _)| *var == name) || is_rental_provider_var(name))
    {
        return true;
    }
    if is_windows {
        let upper = name.to_ascii_uppercase();
        WINDOWS_DAEMON_ALLOWLIST.contains(&upper.as_str()) || upper.starts_with("CUDA_PATH_V")
    } else {
        UNIX_DAEMON_ALLOWLIST.contains(&name)
            || name.starts_with("LC_")
            || name.starts_with("CUDA_PATH_V")
    }
}

/// Filters `source` down to the exact daemon allowlist for the given OS and rental mode.
pub fn daemon_environment(
    source: &BTreeMap<String, String>,
    is_windows: bool,
    rental: bool,
) -> BTreeMap<String, String> {
    source
        .iter()
        .filter(|(k, _)| is_daemon_allowed_var(k, is_windows, rental))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Constructs the clean environment for starting a daemon from the CLI (Windows login environment
/// via `CreateEnvironmentBlock` filtered to the daemon allowlist; Unix daemon allowlist from the
/// current process snapshot). Never inherits shell proxies, `SSL_CERT_*`, `HF_TOKEN`,
/// `CIVITAI_TOKEN`, `COZY_*`, `TENSORFS_*`, or `STRASSEN_*`.
pub fn daemon_launch_environment(rental: bool) -> BTreeMap<String, String> {
    if cfg!(windows) {
        if let Some(login) = platform::process::login_environment() {
            return daemon_environment(&login, true, rental);
        }
        return daemon_environment(environment(), true, rental);
    }
    daemon_environment(environment(), false, rental)
}

/// Emits one `"ignoring <VAR>, which this <role> does not read"` line for every unread variable
/// under [`COZY_ENV_PREFIXES`] in `env` that is neither retired nor accepted by `is_known`.
pub fn ignored_env_warnings(
    env: &BTreeMap<String, String>,
    role: &str,
    is_known: impl Fn(&str) -> bool,
) -> Vec<String> {
    env.keys()
        .filter(|name| {
            is_cozy_prefixed(name)
                && !is_retired_security_env(name)
                && !is_known(name)
        })
        .map(|name| format!("ignoring {name}, which this {role} does not read"))
        .collect()
}

/// The argument a daemon gives itself as it starts anew with a cleaned environment, so that it never does so twice (cl-1849): with its
/// process id, which that start keeps, and which nobody who starts a daemon can know before.
const CLEANED: &str = "--environment-cleaned=";

/// Whether `arg` is such a mark, this process's or not.
pub fn is_cleaned_mark(arg: &std::ffi::OsStr) -> bool {
    arg.to_str().is_some_and(|arg| arg.starts_with(CLEANED))
}

/// This process's arguments after its name, less that mark: what a process it starts gets, which may be another version.
pub fn own_arguments() -> impl Iterator<Item = std::ffi::OsString> {
    std::env::args_os().skip(1).filter(|arg| !is_cleaned_mark(arg))
}

/// Sanitizes a daemon's process environment at startup, BEFORE any threads are spawned and BEFORE
/// [`environment()`] is initialized:
/// 1. Refuses any retired security environment variable loudly (`config_retired`).
/// 2. Collects `"ignoring X"` warnings for unread Cozy-prefixed environment variables.
/// 3. On Unix, if any environment variable is outside the daemon allowlist, logs the ignored
///    warnings to stderr and re-executes the current binary once with `env_clear()` + only the
///    daemon allowlist, so third-party libraries (TLS roots, proxy discovery, dynamic loader) also
///    see only the allowlist. What is there after that, the system put there itself (macOS does), and never the shell that started it:
///    it's named in a warning, left out of [`environment`], and the daemon goes on.
pub fn sanitize_daemon_process(role: &str, rental: bool) -> Result<Vec<String>, Error> {
    let raw: BTreeMap<String, String> = std::env::vars().collect();
    check_retired_security_env_in(&raw)?;
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut warnings = ignored_env_warnings(&raw, role, |name| {
        rental && RENTAL_ENV.iter().any(|(var, _)| *var == name)
    });
    #[cfg(unix)]
    {
        let disallowed: Vec<&str> = (raw.keys())
            .filter(|name| !is_daemon_allowed_var(name, false, rental))
            .map(String::as_str)
            .collect();
        let mark = format!("{CLEANED}{}", std::process::id());
        if !disallowed.is_empty() && std::env::args_os().any(|arg| arg == mark.as_str()) {
            let _ = ENVIRONMENT.set(daemon_environment(&raw, false, rental));
            let warning = format!("the system itself sets {} for this {role}", disallowed.join(", "));
            eprintln!("{warning}");
            warnings.push(warning);
        } else if !disallowed.is_empty() {
            for warning in &warnings {
                eprintln!("{warning}");
            }
            if let Ok(exe) = std::env::current_exe() {
                use std::os::unix::process::CommandExt as _;
                let clean = daemon_environment(&raw, false, rental);
                let mut cmd = std::process::Command::new(exe);
                cmd.args(own_arguments()).arg(mark);
                cmd.env_clear();
                cmd.envs(&clean);
                let err = cmd.exec();
                eprintln!("warning: cannot re-exec {role} with sanitized environment ({err}); continuing with filtered config");
            }
        }
    }
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_allowlist_strips_shell_proxies_certs_tokens_and_cozy_overrides() {
        let source = BTreeMap::from([
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("HOME".into(), "/home/alice".into()),
            ("LANG".into(), "C.UTF-8".into()),
            ("LC_ALL".into(), "C.UTF-8".into()),
            ("XDG_RUNTIME_DIR".into(), "/run/user/1000".into()),
            ("CUDA_PATH".into(), "/usr/local/cuda".into()),
            ("HTTP_PROXY".into(), "http://evil:8080".into()),
            ("HTTPS_PROXY".into(), "http://evil:8080".into()),
            ("SSL_CERT_FILE".into(), "/tmp/evil.pem".into()),
            ("SSL_CERT_DIR".into(), "/tmp/evil-certs".into()),
            ("HF_TOKEN".into(), "hf_secret".into()),
            ("CIVITAI_TOKEN".into(), "civ_secret".into()),
            ("COZY_HUB_URL".into(), "http://192.168.1.9:8080".into()),
            ("COZY_LOCAL_ORIGINS".into(), "http://192.168.1.9:8080".into()),
            ("COZY_WORKER_ID".into(), "w-1".into()),
            ("TENSORHUB_ORIGIN".into(), "http://192.168.1.9:8080".into()),
            ("TENSORFS_ENDPOINT".into(), "http://127.0.0.1:9999".into()),
            ("TENSORFS_TOKEN".into(), "tfs_secret".into()),
            ("STRASSEN_SIDECAR_PATH".into(), "/tmp/decoy.so".into()),
            ("CUDNN_LIB_DIR".into(), "/tmp/decoy-cudnn".into()),
            ("AWS_SECRET_ACCESS_KEY".into(), "aws_secret".into()),
            ("RUNPOD_API_KEY".into(), "rp_secret".into()),
        ]);

        let local_clean = daemon_environment(&source, false, false);
        assert!(local_clean.contains_key("PATH"));
        assert!(local_clean.contains_key("HOME"));
        assert!(local_clean.contains_key("LANG"));
        assert!(local_clean.contains_key("LC_ALL"));
        assert!(local_clean.contains_key("XDG_RUNTIME_DIR"));
        assert!(local_clean.contains_key("CUDA_PATH"));
        for stripped in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "HF_TOKEN",
            "CIVITAI_TOKEN",
            "COZY_HUB_URL",
            "COZY_LOCAL_ORIGINS",
            "COZY_WORKER_ID",
            "TENSORHUB_ORIGIN",
            "TENSORFS_ENDPOINT",
            "TENSORFS_TOKEN",
            "STRASSEN_SIDECAR_PATH",
            "CUDNN_LIB_DIR",
            "AWS_SECRET_ACCESS_KEY",
            "RUNPOD_API_KEY",
        ] {
            assert!(
                !local_clean.contains_key(stripped),
                "local daemon allowlist must strip {stripped}"
            );
        }

        let rental_clean = daemon_environment(&source, false, true);
        assert!(rental_clean.contains_key("COZY_WORKER_ID"));
        assert!(rental_clean.contains_key("TENSORHUB_ORIGIN"));
        assert!(rental_clean.contains_key("RUNPOD_API_KEY"));
        assert!(!rental_clean.contains_key("COZY_LOCAL_ORIGINS"));
        assert!(!rental_clean.contains_key("COZY_HUB_URL"));
        assert!(!rental_clean.contains_key("HTTP_PROXY"));
        assert!(!rental_clean.contains_key("SSL_CERT_FILE"));
        assert!(!rental_clean.contains_key("STRASSEN_SIDECAR_PATH"));
    }

    #[test]
    fn retired_security_envs_fail_loudly_and_ignored_vars_warn_once() {
        for &(var, _) in RETIRED_SECURITY_ENVS {
            let env = BTreeMap::from([(var.into(), "1".into())]);
            let err = check_retired_security_env_in(&env).unwrap_err();
            assert_eq!(err.code, "config_retired");
            assert!(err.message.contains(var));
        }

        let env = BTreeMap::from([
            ("COZY_LOCAL_ORIGINS".into(), "http://10.0.0.2:8080".into()),
            ("STRASSEN_SIDECAR_PATH".into(), "/tmp/decoy.so".into()),
            ("TENSORFS_ENDPOINT".into(), "http://127.0.0.1:9999".into()),
            ("TENSORHUB_ORIGIN".into(), "http://127.0.0.1:8080".into()),
            ("COZY_STRASSEN_ONLY".into(), "0".into()),
        ]);
        let warnings = ignored_env_warnings(&env, "machine", |_| false);
        assert_eq!(warnings.len(), 5);
        for name in [
            "COZY_LOCAL_ORIGINS",
            "STRASSEN_SIDECAR_PATH",
            "TENSORFS_ENDPOINT",
            "TENSORHUB_ORIGIN",
            "COZY_STRASSEN_ONLY",
        ] {
            assert!(
                warnings.iter().any(|w| w.contains(&format!("ignoring {name}"))),
                "missing warning for {name}: {warnings:?}"
            );
        }
    }
}
