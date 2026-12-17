//! `~/.cozy/config.toml`, loaded once per process and shared by the CLI,
//! Calcifer and the machine (Engine). Sources, each over the last: the file, the environment
//! (credentials and locations only: two model-source tokens, the Hub and where releases come
//! from, and a pod's machine contract). The home is always `<user home>/.cozy`. A key this
//! build does not read is named once and ignored, so a file another version wrote never disables
//! a command; retired keys fail loudly (`config_retired`).
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

use platform::paths::Home;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use url::Url;

use crate::{
    calcifer::{ConfigEntry, ConfigSource},
    env::{self, CLI_ENV, RENTAL_ENV},
    error::{Error, Kind},
};

pub(crate) const DEFAULT_HUB_URL: &str = "https://tensorhub.com";
pub const DEFAULT_CALCIFER_PORT: u16 = 8818;
/// Environment variable overriding Cozy's home directory (`~/.cozy`) for CLI commands only.
/// Daemons take `--home` on argv instead (`cl-1379`, `cl-1380`).
pub const HOME_ENV: &str = "COZY_HOME";
/// Retired VLM endpoint/model environment variables (cl-1378).
///
/// Setting any of these variables is explicitly refused (`config_retired`) rather than silently
/// ignored so a shell variable can never silently redirect an encrypted project's prompts or
/// images to another host.
pub const RETIRED_VLM_ENVS: [&str; 5] = [
    "COZY_VLM_BASE_URL",
    "COZY_VLM_API_KEY",
    "COZY_VLM_MODEL",
    "COZY_LLAMA_URL",
    "COZY_LLAMA_API_KEY",
];

/// Which role is loading configuration (`cl-1379`, `cl-1380`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadMode {
    /// Interactive CLI (`cozy ...`): honors `COZY_HOME`, `COZY_HUB_URL`, `COZY_DOWNLOAD_URL`,
    /// `HF_TOKEN`, `CIVITAI_TOKEN`. Never reads rental contract or daemon security env vars.
    Cli,
    /// Local daemon (`cozy calcifer`, `cozy machine serve` without `--rental`): reads `config.toml`
    /// only. Home comes from `--home` argv (or `<user_home>/.cozy`); never reads shell overrides.
    Daemon,
    /// Rental pod (`cozy machine serve --rental`): reads `config.toml` plus the rental contract
    /// environment variables (`RENTAL_ENV`).
    Rental,
}

/// The variables whose empty value is a value: `CUDA_VISIBLE_DEVICES=` is CUDA's "no GPUs". Every
/// other one empty is unset.
const EMPTY_IS_A_VALUE: [&str; 1] = ["CUDA_VISIBLE_DEVICES"];

/// The loaded config: the Hub, `[calcifer]`, `[machine]`, model-source tokens and where releases come from.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The Hub: [`DEFAULT_HUB_URL`] unless set.
    pub hub_url: Origin,
    /// Origins (`scheme://host:port`) this computer's operator declares local (`a,b` in the
    /// environment): with the Hub and `download_url`, the only ones fetched at a loopback or private
    /// address or over plaintext http. A URL a run, a package or a Hub answer names never is.
    /// Development and CI: a test Hub's object store on loopback.
    #[serde(deserialize_with = "list")]
    pub local_origins: Vec<String>,
    pub calcifer: CalciferConfig,
    pub machine: MachineConfig,
    pub huggingface_token: Option<Secret>,
    pub civitai_token: Option<Secret>,
    /// The directory holding one release's files (dist-manifest.json, the archives); absent: GitHub
    /// Releases.
    pub download_url: Option<Url>,
    /// Shows the CLI's dev-only options and subcommands (crates/cli/DEV.md): a top-level `dev = true`.
    pub dev: bool,
}

/// `[calcifer]`: Calcifer's own settings.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct CalciferConfig {
    /// Calcifer's loopback port, and only that one. Absent: 8818, else the next free one; its lock
    /// record says which.
    #[serde(deserialize_with = "calcifer_port")]
    pub port: Option<u16>,
    /// Dev mode's local Vite, read only with `dev = true`: Calcifer serves its page code and hot reload as its own page, and the
    /// browser talks to Calcifer alone.
    #[serde(deserialize_with = "development_web")]
    pub development_web: Option<std::net::SocketAddr>,
    /// Tests only: a shorter window than the fixed 3 hours in which Undo can bring a deleted box back, after which its files leave
    /// its project (cl-919).
    pub undo_seconds: Option<u32>,
    /// Tests only: Calcifer's warnings and errors, project detail included, also in `calcifer/diagnostics.log`.
    pub diagnostics: bool,
    /// Anonymous performance data (cl-1006): each run's function, package, versions, GPU, size and times go to the Hub, never
    /// its inputs or outputs and nothing naming who ran it. Absent: on. `false`: nothing is sent.
    pub send_performance_data: Option<bool>,
    /// Tests only: a shorter wait than the fixed 10 minutes from a run's report to its sending.
    pub report_seconds: Option<u32>,
    /// Automatically attach the local default SSH public key to every rental; requires top-level `dev = true`.
    #[serde(default)]
    pub use_ssh: bool,
}

/// `[machine]`: this computer's machine (Engine, `cozy machine serve`), which judges these. A
/// pod's launcher gives the same settings through the environment ([`ENV`]).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct MachineConfig {
    /// The machine API's port. On this computer, absent or 0: a free port, kept across restarts.
    #[serde(deserialize_with = "port")]
    pub port: Option<u16>,
    /// The WebRTC player's port, kept across restarts the same way.
    #[serde(deserialize_with = "port")]
    pub webrtc_port: Option<u16>,
    /// The TensorFS store it fills; absent: a pod's `var/lib/tensorfs` under its root, this
    /// computer's shared TensorFS cache (`~/.cache/tensorfs`).
    pub store: Option<PathBuf>,
    /// Tests only: a shorter idle window than the fixed 15 minutes after which a rental releases
    /// itself and this computer's machine exits (its executors at a third of it).
    pub idle_seconds: Option<u32>,
    /// The image layout's root: `/` on a pod, `~/.cozy/machine` on this computer ([`Self::root`]).
    pub root: Option<PathBuf>,
    /// The datacenter cache volume's mount.
    pub cache: Option<PathBuf>,
    /// Bind address (e.g. a Tailscale or LAN IP) used only when an authorized peer or pairing
    /// offer opens the remote listener; never opens a listener on its own.
    pub listen_host: Option<String>,
    /// Explicit path to a user-rebuilt `securefs` helper executable (replaces `COZY_SECUREFS_PROVIDER`,
    /// satisfying LGPL relinking without allowing shell env overrides).
    pub securefs: Option<PathBuf>,
    /// Dev-only loopback origin for an e2e stand-in provider API (replaces `COZY_PROVIDER_API_ORIGIN`).
    /// Read only when top-level `dev = true`.
    #[serde(deserialize_with = "provider_api_origin")]
    pub provider_api_origin: Option<String>,
    /// Dev-only flag enabling executor CUDA-graph replay auditing (read only when `dev = true`).
    #[serde(default)]
    pub cuda_graph_replay_audit: bool,
    pub worker_id: Option<String>,
    /// A development rental's SSH key.
    pub ssh_public_key: Option<String>,
    pub hub_origin: Option<String>,
    pub hub_ca_der: Option<String>,
    /// Exact hosts, or `.suffix` for subdomains (`a,b` in the environment).
    #[serde(deserialize_with = "list")]
    pub object_storage_hosts: Vec<String>,
    /// CUDA_VISIBLE_DEVICES: indices or UUIDs; empty is no GPU.
    pub visible_devices: Option<String>,
    /// The most memory each GPU offers, below its own (`8GiB` or bytes): a larger card stands in
    /// for a smaller one (`cozy machine update --gpu-memory-limit`).
    #[serde(deserialize_with = "size")]
    pub gpu_memory_limit: Option<u64>,
    /// `shared` (a guest: memory goes back to the computer's other work, one environment is
    /// imported ahead of a request) or `dedicated` (the machine's alone). Absent: a rental is
    /// dedicated, anything else shared.
    pub mode: Option<MachineMode>,
    /// A shared machine's calls on a GPU that also drives the display pause for it, so the
    /// desktop stays smooth: `[machine.display_pace]` `work_ms` (80) and `pause_ms` (16, 0: never).
    pub display_pace: Option<executor_api::DisplayPace>,
    /// Tests only: recorded GPU readings (JSON lines of `platform::gpu::Sample`) every call reads in place of its GPUs' own,
    /// so a throttling host's go through the real path (cl-913). The Hub is never told of them.
    pub gpu_samples: Option<PathBuf>,
    /// Whether this local machine stores zero-knowledge encrypted project vaults synced from
    /// `VaultPeer` devices (`machine.vault_enabled`). Always disabled on ephemeral rentals.
    pub vault_enabled: bool,
    /// Maximum ciphertext bytes stored under `<engine_root>/vaults/` (`machine.vault_quota_bytes`,
    /// e.g. `100GiB` or bytes). Absent: 100 GiB.
    #[serde(deserialize_with = "size")]
    pub vault_quota_bytes: Option<u64>,
    /// Whether worker run objects and results are encrypted at rest (`off` or `ephemeral`).
    /// Absent: `off` on a local machine, `ephemeral` on a rental (`--rental`).
    pub encrypt_objects: Option<EncryptObjects>,
}

/// How a machine encrypts its worker object store at rest (`machine.encrypt_objects`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "lowercase")]
pub enum EncryptObjects {
    Off,
    Ephemeral,
}

impl EncryptObjects {
    pub fn name(self) -> &'static str {
        match self {
            EncryptObjects::Off => "off",
            EncryptObjects::Ephemeral => "ephemeral",
        }
    }
}

/// How a machine shares its computer (`machine.mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "lowercase")]
pub enum MachineMode {
    Shared,
    Dedicated,
}

impl MachineMode {
    pub fn name(self) -> &'static str {
        match self {
            MachineMode::Shared => "shared",
            MachineMode::Dedicated => "dedicated",
        }
    }
}

impl MachineConfig {
    /// This computer's machine root: `root`, else a worker image's `/` once a machine booted
    /// there (on a pod, a shell's `cozy` reaches the machine the image started, whatever its
    /// environment), else `~/.cozy/machine`. Its API's endpoint is
    /// `<root>/var/lib/cozy/engine/api-ready.json`.
    pub fn root(&self, home: &Home) -> PathBuf {
        self.root.clone().unwrap_or_else(|| match image_machine() {
            true => PathBuf::from("/"),
            false => home.machine(),
        })
    }
}

/// Whether a worker image's machine (rooted at `/`, a pod's) booted on this computer: its boot id.
pub fn image_machine() -> bool {
    cfg!(target_os = "linux") && std::path::Path::new("/var/lib/cozy/machine/boot-id").is_file()
}

/// A list as a TOML array, or as one comma-separated string (how the environment spells it).
fn list<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum List {
        Spelled(String),
        Items(Vec<String>),
    }
    Ok(match List::deserialize(d)? {
        List::Spelled(text) => split(&text),
        List::Items(items) => items,
    })
}

/// A port as TOML writes it, or as the environment spells it.
fn port<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u16>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Port {
        Number(u16),
        Spelled(String),
    }
    match Option::<Port>::deserialize(d)? {
        None => Ok(None),
        Some(Port::Number(n)) => Ok(Some(n)),
        Some(Port::Spelled(text)) => {
            text.trim().parse().map(Some).map_err(|_| serde::de::Error::custom(format!("{text:?} is not a port")))
        }
    }
}

fn calcifer_port<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u16>, D::Error> {
    match port(d)? {
        Some(0) => Err(serde::de::Error::custom("Calcifer's port must be between 1 and 65535")),
        port => Ok(port),
    }
}

fn development_web<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<std::net::SocketAddr>, D::Error> {
    let address = Option::<std::net::SocketAddr>::deserialize(d)?;
    match address {
        Some(address) if !address.ip().is_loopback() || address.port() == 0 => Err(serde::de::Error::custom("calcifer.development_web must be a nonzero loopback socket address")),
        address => Ok(address),
    }
}

fn provider_api_origin<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let raw = Option::<String>::deserialize(d)?;
    let Some(text) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let url = Url::parse(text).map_err(|_| {
        serde::de::Error::custom("machine.provider_api_origin must be an http(s) loopback URL")
    })?;
    let is_loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "::1" | "[::1]"))
        || url
            .host_str()
            .and_then(|h| h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().ok())
            .is_some_and(|ip| ip.is_loopback());
    if !matches!(url.scheme(), "http" | "https")
        || !is_loopback
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(serde::de::Error::custom(
            "machine.provider_api_origin must be a loopback http(s) origin without credentials, query or fragment",
        ));
    }
    Ok(Some(url.as_str().trim_end_matches('/').to_owned()))
}

/// Persist a loopback port, or remove the explicit choice. Returns the previous setting.
/// Other settings, unknown fields and authored comments stay in the config file.
pub fn set_calcifer_port(home: &Home, port: Option<u16>) -> Result<Option<u16>, Error> {
    if port == Some(0) {
        return Err(Error::new(Kind::Usage, "calcifer_port", "Calcifer's port must be between 1 and 65535"));
    }
    set_calcifer(home, "port", port.map(|port| toml_edit::value(i64::from(port))), |config| config.calcifer.port)
}

/// Enforces that `calcifer.use_ssh = true` is only allowed when top-level `dev = true`.
pub fn validate_dev_ssh(dev: bool, use_ssh: bool) -> Result<(), Error> {
    if use_ssh && !dev {
        return Err(Error::new(
            Kind::Usage,
            "use_ssh_requires_dev_mode",
            "calcifer.use_ssh requires dev = true in ~/.cozy/config.toml",
        )
        .remedy("Enable `dev = true` first (`cozy config set dev true`), or set `calcifer.use_ssh = false`"));
    }
    Ok(())
}

/// Reads and validates an OpenSSH `.pub` public key file (single non-empty line, not a private key).
pub fn read_ssh_public_key_file(file: &Path) -> Result<String, Error> {
    let text = std::fs::read_to_string(file).map_err(|e| {
        Error::new(Kind::Usage, "ssh_key_unreadable", format!("{}: {e}", file.display()))
    })?;
    let key = text.trim();
    let one_line = !key.is_empty() && !key.contains(['\n', '\r', '\0']) && key.len() <= 8192;
    if !one_line || key.contains("PRIVATE KEY") {
        return Err(Error::new(
            Kind::Usage,
            "ssh_key_invalid",
            format!("{} must contain one OpenSSH public key, not a private key", file.display()),
        )
        .remedy("Provide an OpenSSH .pub public key file"));
    }
    Ok(key.to_owned())
}

/// Locates and validates the user's default OpenSSH public key (`~/.ssh/id_ed25519.pub`, falling
/// back to `~/.ssh/id_ecdsa.pub` and `~/.ssh/id_rsa.pub`).
pub fn read_default_ssh_public_key(user_home: &Path) -> Result<(PathBuf, String), Error> {
    let file = ["id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"]
        .iter()
        .map(|name| user_home.join(".ssh").join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            Error::new(
                Kind::Usage,
                "ssh_key_missing",
                format!("no SSH public key found in {}", user_home.join(".ssh").display()),
            )
            .remedy("Create a key with `ssh-keygen -t ed25519`, or set `use_ssh = false` (`cozy config set use_ssh false`)")
        })?;
    let key = read_ssh_public_key_file(&file)?;
    Ok((file, key))
}

/// Persist whether anonymous performance data is sent (`calcifer.send_performance_data`). Returns the previous setting.
pub fn set_send_performance_data(home: &Home, send: bool) -> Result<Option<bool>, Error> {
    set_calcifer(home, "send_performance_data", Some(toml_edit::value(send)), |config| config.calcifer.send_performance_data)
}

/// Atomically persist `dev` and `[calcifer]` settings (`send_performance_data`, `use_ssh`) while
/// preserving comments, unknown fields, and other sections. Enforces `use_ssh => dev`.
pub fn set_calcifer_settings(
    home: &Home,
    send_performance_data: bool,
    dev: bool,
    use_ssh: bool,
) -> Result<(), Error> {
    validate_dev_ssh(dev, use_ssh)?;
    let path = home.config();
    let shown = path.display().to_string();
    let io = |error: platform::Error| Error::new(Kind::Unavailable, "config_write", error.to_string());
    home.open().map_err(io)?;
    let _held = platform::lock::LockFile::new(path.with_extension("lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(io)?;
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(invalid(&shown, "", &error.to_string())),
    };
    let prev = Config::parse(&text, &shown)?.0;
    let mut document: toml_edit::DocumentMut =
        text.parse().map_err(|error| invalid(&shown, "", &format!("{error}")))?;
    let send_changed = prev.calcifer.send_performance_data != Some(send_performance_data);
    let dev_changed = prev.dev != dev;
    let ssh_changed = prev.calcifer.use_ssh != use_ssh;
    if !send_changed && !dev_changed && !ssh_changed {
        return Ok(());
    }
    let has_legacy_dev = document.contains_key("dev_mode")
        || document
            .get("calcifer")
            .and_then(toml_edit::Item::as_table_like)
            .is_some_and(|t| t.contains_key("dev_mode"));
    if dev_changed || has_legacy_dev {
        document.insert("dev", toml_edit::value(dev));
        document.remove("dev_mode");
        if let Some(calcifer) = document
            .get_mut("calcifer")
            .and_then(toml_edit::Item::as_table_like_mut)
        {
            calcifer.remove("dev_mode");
        }
    }
    if send_changed || ssh_changed {
        if !document.contains_key("calcifer") {
            document["calcifer"] = toml_edit::table();
        }
        let calcifer = document["calcifer"].as_table_like_mut().expect("validated Calcifer table");
        if send_changed {
            calcifer.insert("send_performance_data", toml_edit::value(send_performance_data));
        }
        if ssh_changed {
            calcifer.insert("use_ssh", toml_edit::value(use_ssh));
        }
    }
    let updated = document.to_string();
    let _ = Config::parse(&updated, &shown)?;
    platform::durable::replace(&path, updated.as_bytes(), 0o600).map_err(io)?;
    Ok(())
}

/// Writes one `[calcifer]` key (`None`: removes it), unless it already reads as asked, and answers what it read before. Other
/// settings, unknown fields and authored comments stay in the config file.
fn set_calcifer<T: PartialEq>(home: &Home, key: &str, value: Option<toml_edit::Item>, read: impl Fn(&Config) -> Option<T>) -> Result<Option<T>, Error> {
    let path = home.config();
    let shown = path.display().to_string();
    let io = |error: platform::Error| Error::new(Kind::Unavailable, "config_write", error.to_string());
    home.open().map_err(io)?;
    let _held = platform::lock::LockFile::new(path.with_extension("lock"))
        .lock(platform::lock::Kind::Exclusive).map_err(io)?;
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(invalid(&shown, "", &error.to_string())),
    };
    let previous = read(&Config::parse(&text, &shown)?.0);
    let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| invalid(&shown, "", &format!("{error}")))?;
    match value {
        Some(value) => {
            if !document.contains_key("calcifer") {
                document["calcifer"] = toml_edit::table();
            }
            document["calcifer"].as_table_like_mut().expect("validated Calcifer table").insert(key, value);
        }
        None => {
            if let Some(table) = document.get_mut("calcifer").and_then(toml_edit::Item::as_table_like_mut) {
                table.remove(key);
            }
        }
    }
    let text = document.to_string();
    if read(&Config::parse(&text, &shown)?.0) == previous {
        return Ok(previous);
    }
    platform::durable::replace(&path, text.as_bytes(), 0o600).map_err(io)?;
    Ok(previous)
}

fn size<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Size {
        Bytes(u64),
        Spelled(String),
    }
    match Option::<Size>::deserialize(d)? {
        None => Ok(None),
        Some(Size::Bytes(n)) => Ok(Some(n)),
        Some(Size::Spelled(text)) => parse_size(&text).map(Some).map_err(serde::de::Error::custom),
    }
}

/// A size as people write it: bytes, or a number of `KiB`, `MiB`, `GiB`, `TiB` (binary) or
/// `KB`, `MB`, `GB`, `TB` (decimal) in any case, with or without a space: `8GiB`, `8GB`, `1.5 GiB`, `512MB`.
pub fn parse_size(text: &str) -> Result<u64, String> {
    let text = text.trim();
    let digits = text.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(text.len());
    let (number, unit) = text.split_at(digits);
    let multiplier: u64 = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kib" => 1u64 << 10,
        "mib" => 1u64 << 20,
        "gib" => 1u64 << 30,
        "tib" => 1u64 << 40,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        _ => return Err(format!("{text:?} is not a size: write bytes or KB/KiB, MB/MiB, GB/GiB, TB/TiB (e.g. 8GiB, 8GB)")),
    };
    if !number.contains('.') {
        let value: u64 = number.parse().map_err(|e: std::num::ParseIntError| match e.kind() {
            std::num::IntErrorKind::PosOverflow => format!("{text:?} overflows the maximum size"),
            _ => format!("{text:?} is not a size: no number"),
        })?;
        return value
            .checked_mul(multiplier)
            .ok_or_else(|| format!("{text:?} overflows the maximum size"));
    }
    let value: f64 = number.parse().map_err(|_| format!("{text:?} is not a size: no number"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{text:?} is not a valid size"));
    }
    let scaled = value * multiplier as f64;
    if !scaled.is_finite() || scaled >= 18_446_744_073_709_551_616.0_f64 {
        return Err(format!("{text:?} overflows the maximum size"));
    }
    Ok(scaled as u64)
}

fn split(text: &str) -> Vec<String> {
    text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

/// A credential: never printed.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(…)")
    }
}

/// A Tensorhub base URL in its one spelling: lowercase scheme and host, no default port, no
/// trailing slash. Every record and credential is keyed by it, so `https://tensorhub.com:443/`
/// and `https://tensorhub.com` are one Hub.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Origin(String);

impl Default for Origin {
    fn default() -> Self {
        Self(DEFAULT_HUB_URL.into())
    }
}

impl<'de> Deserialize<'de> for Origin {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::parse(&String::deserialize(d)?).map_err(|e| serde::de::Error::custom(&e.message))
    }
}

impl Origin {
    /// `text` in its one spelling; refuses all but an http or https URL without credentials, query or fragment.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let text = text.trim();
        let url = Url::parse(text).ok().filter(|u| {
            matches!(u.scheme(), "http" | "https")
                && u.host_str().is_some()
                && u.username().is_empty()
                && u.password().is_none()
                && u.query().is_none()
                && u.fragment().is_none()
        });
        match url {
            Some(url) => Ok(Self(url.as_str().trim_end_matches('/').to_owned())),
            None => Err(Error::new(
                Kind::Usage,
                "hub_invalid",
                format!(
                    "{text:?} is not an http or https URL without credentials, query or fragment"
                ),
            )),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// This computer's device key at this Hub (`hub::DeviceKey`), mode 0600.
    pub fn device_key(&self, home: &Home) -> PathBuf {
        home.keys().join(format!("device-{}.json", self.key_name()))
    }

    /// The short Bearer that device key last minted, kept for the next process.
    pub fn bearer(&self, home: &Home) -> PathBuf {
        home.keys().join(format!("device-{}.bearer.json", self.key_name()))
    }

    fn key_name(&self) -> String {
        hex::encode(Sha256::digest(self.0.as_bytes()))
    }
}

impl std::ops::Deref for Origin {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<Origin> for String {
    fn from(origin: Origin) -> String {
        origin.0
    }
}

impl PartialEq<str> for Origin {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Origin {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for Origin {
    fn eq(&self, other: &String) -> bool {
        &self.0 == other
    }
}

/// One process's configuration and where it came from.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub config: Config,
    pub home: Home,
    /// The user's home directory, which services and `~` are relative to.
    pub user_home: PathBuf,
    /// What the load ignored, for the caller to show once.
    pub warnings: Vec<String>,
}

/// The one read of the environment and the config file for the CLI ([`LoadMode::Cli`]).
pub fn load() -> Result<Loaded, Error> {
    load_for(LoadMode::Cli, None)
}

/// Loads configuration for a local daemon (`cozy calcifer`, `cozy machine serve`) from `config.toml`
/// only, taking an optional explicit `--home` from argv instead of `COZY_HOME`.
pub fn load_daemon(explicit_home: Option<&Path>) -> Result<Loaded, Error> {
    load_for(LoadMode::Daemon, explicit_home)
}

/// Loads configuration for a rental pod (`cozy machine serve --rental`) from `config.toml` plus
/// the rental contract environment variables (`RENTAL_ENV`).
pub fn load_rental(explicit_home: Option<&Path>) -> Result<Loaded, Error> {
    load_for(LoadMode::Rental, explicit_home)
}

/// Loads configuration for `mode` using the single process environment snapshot (`api::env::environment`).
pub fn load_for(mode: LoadMode, explicit_home: Option<&Path>) -> Result<Loaded, Error> {
    let user_home = std::env::home_dir()
        .ok_or_else(|| Error::new(Kind::Internal, "no_home", "this user has no home directory"))?;
    load_from_mode(environment(), user_home, mode, explicit_home)
}

/// The load over a given environment and user home in CLI mode (what tests drive).
#[cfg(test)]
pub(crate) fn load_from(environment: &BTreeMap<String, String>, user_home: PathBuf) -> Result<Loaded, Error> {
    load_from_mode(environment, user_home, LoadMode::Cli, None)
}

/// The load over a given environment, user home, role mode, and optional explicit `--home` path.
pub fn load_from_mode(
    environment: &BTreeMap<String, String>,
    user_home: PathBuf,
    mode: LoadMode,
    explicit_home: Option<&Path>,
) -> Result<Loaded, Error> {
    env::check_retired_security_env_in(environment)?;
    let home = if let Some(path) = explicit_home.filter(|p| !p.as_os_str().is_empty()) {
        Home::at(path)
    } else if mode == LoadMode::Cli {
        environment
            .get(HOME_ENV)
            .filter(|value| !value.is_empty())
            .map(Home::at)
            .unwrap_or_else(|| Home::under(&user_home))
    } else {
        Home::under(&user_home)
    };
    let path = home.config();
    let file = path.display().to_string();
    let mut table = match std::fs::read_to_string(&path) {
        Ok(text) => parse_table(&text, &file)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
        Err(error) => return Err(invalid(&file, "", &error.to_string())),
    };
    let env_map: &[(&str, &str)] = match mode {
        LoadMode::Cli => CLI_ENV,
        LoadMode::Daemon => &[],
        LoadMode::Rental => RENTAL_ENV,
    };
    // As spelled: a value is a string until its setting's type reads it (`"0"` stays a device).
    let mut set = vec![];
    for &(var, key) in env_map {
        let given = |v: &&String| !v.is_empty() || EMPTY_IS_A_VALUE.contains(&var);
        if let Some(value) = environment.get(var).filter(given) {
            set.push((var, key));
            let (tables, name) = key.rsplit_once('.').map_or((None, key), |(t, n)| (Some(t), n));
            let mut at = &mut table;
            for part in tables.into_iter().flat_map(|t| t.split('.')) {
                let entry = at.entry(part).or_insert_with(|| toml::Table::new().into());
                if !entry.is_table() {
                    *entry = toml::Table::new().into();
                }
                at = entry.as_table_mut().expect("a table");
            }
            at.insert(name.into(), value.clone().into());
        }
    }
    #[cfg(windows)]
    let (mut config, mut warnings) = extract(table, &file, &set)?;
    #[cfg(not(windows))]
    let (config, mut warnings) = extract(table, &file, &set)?;
    // On Windows daemons, resolve relative config paths to absolute paths on the loaded struct
    // (never via `std::env::set_var`, `cl-1380`).
    #[cfg(windows)]
    if matches!(mode, LoadMode::Daemon | LoadMode::Rental) {
        let abs = |p: &mut Option<PathBuf>| -> Result<(), Error> {
            if let Some(path) = p {
                let target = if path.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    path.as_path()
                };
                *path = std::path::absolute(target).map_err(|e| {
                    Error::new(Kind::Internal, "config_path", e.to_string())
                })?;
            }
            Ok(())
        };
        abs(&mut config.machine.root)?;
        abs(&mut config.machine.store)?;
        abs(&mut config.machine.cache)?;
        abs(&mut config.machine.securefs)?;
    }
    // Emit one `"ignoring X"` warning for unread Cozy-prefixed env vars.
    let role = match mode {
        LoadMode::Cli => "cozy",
        LoadMode::Daemon => "daemon",
        LoadMode::Rental => "machine",
    };
    warnings.extend(env::ignored_env_warnings(environment, role, |name| {
        (mode == LoadMode::Cli && name == HOME_ENV)
            || env_map.iter().any(|(var, _)| *var == name)
    }));
    Ok(Loaded {
        config,
        home,
        user_home,
        warnings,
    })
}

impl Config {
    /// A config file's text as the load would read it: how an edit proves it still loads.
    pub fn parse(text: &str, name: &str) -> Result<(Config, Vec<String>), Error> {
        extract(parse_table(text, name)?, name, &[])
    }

    /// `cozy login`, spelled for `hub`: a Hub other than the configured one is named by the
    /// environment for that one command.
    pub fn login(&self, hub: &str) -> String {
        match self.hub_url == hub {
            true => "cozy login <email>".into(),
            false => format!("COZY_HUB_URL={hub} cozy login <email>"),
        }
    }

    /// Declares what this process fetches at a loopback or private address: `local_origins`, the Hub,
    /// a rental machine's configured Hub origin, and where releases come from. Once, before any fetch.
    #[cfg(feature = "hub")]
    pub fn declare_local(&self) -> Result<(), Error> {
        let configured = [
            Some(self.hub_url.as_str()),
            self.download_url.as_ref().map(Url::as_str),
            self.machine.hub_origin.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        ];
        let origins = self.local_origins.iter().map(String::as_str).chain(configured.into_iter().flatten());
        tensorfs::fetch::declare_local(origins)
            .map_err(|e| Error::new(Kind::Usage, "config_invalid", format!("`local_origins`: {}", e.detail)))
    }

    /// Drops blank secrets.
    fn normalize(&mut self) {
        for secret in [&mut self.huggingface_token, &mut self.civitai_token] {
            if secret.as_ref().is_some_and(|s| s.0.trim().is_empty()) {
                *secret = None;
            }
        }
    }
}

/// This process's environment, read once: the load's source, and what the processes it starts
/// inherit (each filters it further).
pub fn environment() -> &'static BTreeMap<String, String> {
    env::environment()
}

/// Fails loudly (`config_retired`) if any retired security environment variable (including the
/// five VLM endpoint/model variables, `COZY_LISTEN_HOST`, and `COZY_SECUREFS_PROVIDER`) is set
/// in the current process environment.
pub fn check_retired_vlm_env() -> Result<(), Error> {
    env::check_retired_security_env()
}

/// Retired `config.toml` keys that must fail loudly (`config_retired`, Owner Rule #2) instead of
/// being silently ignored.
const RETIRED_CONFIG_KEYS: &[(&str, &str, &str)] = &[
    (
        "calcifer.packages",
        "legacy Python package checkouts (`pyproject.toml`/`uv.lock`) are retired; cozy-creator runs native Strassen runtimes and installed `.wasm` packages instead",
        "remove `packages` from `[calcifer]`",
    ),
];

/// Deprecated `config.toml` keys that are accepted on boot with a loud warning (so existing
/// upgraded machines never crash on boot), while `cozy config set` still refuses writing them
/// loudly (`config_retired`).
const DEPRECATED_CONFIG_KEYS: &[(&str, &str, &str)] = &[
    (
        "calcifer.dev_mode",
        "`calcifer.dev_mode` is retired; use top-level `dev = true` instead",
        "run `cozy config set dev true` (or replace `[calcifer] dev_mode` with top-level `dev = true`)",
    ),
    (
        "dev_mode",
        "`dev_mode` is retired; use top-level `dev = true` instead",
        "run `cozy config set dev true` (or replace `dev_mode` with top-level `dev = true`)",
    ),
    (
        "machine.exit_wait_s",
        "`machine.exit_wait_s` is retired; process teardown wait is fixed in code",
        "remove `exit_wait_s` from `[machine]`",
    ),
];

/// Returns a `config_retired` refusal if `key` is a retired or deprecated config key that may not
/// be set via `cozy config`.
pub fn retired_key_error(key: &str) -> Option<Error> {
    let trimmed = key.trim();
    RETIRED_CONFIG_KEYS
        .iter()
        .chain(DEPRECATED_CONFIG_KEYS.iter())
        .find(|(k, _, _)| *k == trimmed)
        .map(|&(retired, reason, remedy)| {
            Error::new(
                Kind::Usage,
                "config_retired",
                format!("`{retired}`: {reason}"),
            )
            .remedy(remedy)
        })
}

/// Metadata for every key known to `cozy config` (`cl-1380`).
#[derive(Clone, Copy, Debug)]
pub struct KeySpec {
    pub key: &'static str,
    pub secret: bool,
    pub dev_only: bool,
    pub applies_live: bool,
    pub kind: KeyKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyKind {
    String,
    Bool,
    U16,
    U32,
    Size,
    StringList,
    Secret,
}

/// Every user-configurable key in `config.toml` that this build reads (`cl-1380`).
pub const CONFIG_KEYS: &[KeySpec] = &[
    KeySpec { key: "hub_url", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "local_origins", secret: false, dev_only: false, applies_live: false, kind: KeyKind::StringList },
    KeySpec { key: "download_url", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "dev", secret: false, dev_only: false, applies_live: true, kind: KeyKind::Bool },
    KeySpec { key: "huggingface_token", secret: true, dev_only: false, applies_live: false, kind: KeyKind::Secret },
    KeySpec { key: "civitai_token", secret: true, dev_only: false, applies_live: false, kind: KeyKind::Secret },
    KeySpec { key: "calcifer.port", secret: false, dev_only: false, applies_live: false, kind: KeyKind::U16 },
    KeySpec { key: "calcifer.send_performance_data", secret: false, dev_only: false, applies_live: true, kind: KeyKind::Bool },
    KeySpec { key: "calcifer.use_ssh", secret: false, dev_only: true, applies_live: true, kind: KeyKind::Bool },
    KeySpec { key: "calcifer.development_web", secret: false, dev_only: true, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "calcifer.diagnostics", secret: false, dev_only: true, applies_live: false, kind: KeyKind::Bool },
    KeySpec { key: "calcifer.undo_seconds", secret: false, dev_only: true, applies_live: false, kind: KeyKind::U32 },
    KeySpec { key: "calcifer.report_seconds", secret: false, dev_only: true, applies_live: false, kind: KeyKind::U32 },
    KeySpec { key: "machine.port", secret: false, dev_only: false, applies_live: false, kind: KeyKind::U16 },
    KeySpec { key: "machine.webrtc_port", secret: false, dev_only: false, applies_live: false, kind: KeyKind::U16 },
    KeySpec { key: "machine.store", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.root", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.cache", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.listen_host", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.securefs", secret: false, dev_only: false, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.gpu_memory_limit", secret: false, dev_only: false, applies_live: true, kind: KeyKind::Size },
    KeySpec { key: "machine.mode", secret: false, dev_only: false, applies_live: true, kind: KeyKind::String },
    KeySpec { key: "machine.vault_enabled", secret: false, dev_only: false, applies_live: true, kind: KeyKind::Bool },
    KeySpec { key: "machine.vault_quota_bytes", secret: false, dev_only: false, applies_live: true, kind: KeyKind::Size },
    KeySpec { key: "machine.encrypt_objects", secret: false, dev_only: false, applies_live: true, kind: KeyKind::String },
    KeySpec { key: "machine.idle_seconds", secret: false, dev_only: true, applies_live: false, kind: KeyKind::U32 },
    KeySpec { key: "machine.gpu_samples", secret: false, dev_only: true, applies_live: true, kind: KeyKind::String },
    KeySpec { key: "machine.provider_api_origin", secret: false, dev_only: true, applies_live: false, kind: KeyKind::String },
    KeySpec { key: "machine.cuda_graph_replay_audit", secret: false, dev_only: true, applies_live: true, kind: KeyKind::Bool },
];

/// Resolves a dotted key name (plus CLI shorthands `send_performance_data` and `use_ssh`) to its
/// canonical [`KeySpec`].
pub fn key_spec(key: &str) -> Option<&'static KeySpec> {
    let canonical = match key.trim() {
        "send_performance_data" => "calcifer.send_performance_data",
        "use_ssh" => "calcifer.use_ssh",
        other => other,
    };
    CONFIG_KEYS.iter().find(|spec| spec.key == canonical)
}

fn table_contains_dotted(table: &toml::Table, key: &str) -> bool {
    let mut parts = key.split('.');
    let Some(first) = parts.next() else { return false };
    let mut current = match table.get(first) {
        Some(v) => v,
        None => return false,
    };
    for part in parts {
        match current.as_table().and_then(|t| t.get(part)) {
            Some(v) => current = v,
            None => return false,
        }
    }
    true
}

fn format_config_value(config: &Config, key: &str) -> String {
    match key {
        "hub_url" => config.hub_url.as_str().to_owned(),
        "local_origins" => config.local_origins.join(","),
        "download_url" => config.download_url.as_ref().map_or_else(String::new, |u| u.as_str().to_owned()),
        "dev" => config.dev.to_string(),
        "huggingface_token" => if config.huggingface_token.is_some() { "set".into() } else { "unset".into() },
        "civitai_token" => if config.civitai_token.is_some() { "set".into() } else { "unset".into() },
        "calcifer.port" => config.calcifer.port.map_or_else(|| DEFAULT_CALCIFER_PORT.to_string(), |p| p.to_string()),
        "calcifer.send_performance_data" => config.calcifer.send_performance_data.unwrap_or(true).to_string(),
        "calcifer.use_ssh" => config.calcifer.use_ssh.to_string(),
        "calcifer.development_web" => config.calcifer.development_web.map_or_else(String::new, |a| a.to_string()),
        "calcifer.diagnostics" => config.calcifer.diagnostics.to_string(),
        "calcifer.undo_seconds" => config.calcifer.undo_seconds.map_or_else(String::new, |s| s.to_string()),
        "calcifer.report_seconds" => config.calcifer.report_seconds.map_or_else(String::new, |s| s.to_string()),
        "machine.port" => config.machine.port.map_or_else(String::new, |p| p.to_string()),
        "machine.webrtc_port" => config.machine.webrtc_port.map_or_else(String::new, |p| p.to_string()),
        "machine.store" => config.machine.store.as_ref().map_or_else(String::new, |p| p.display().to_string()),
        "machine.root" => config.machine.root.as_ref().map_or_else(String::new, |p| p.display().to_string()),
        "machine.cache" => config.machine.cache.as_ref().map_or_else(String::new, |p| p.display().to_string()),
        "machine.listen_host" => config.machine.listen_host.clone().unwrap_or_default(),
        "machine.securefs" => config.machine.securefs.as_ref().map_or_else(String::new, |p| p.display().to_string()),
        "machine.gpu_memory_limit" => config.machine.gpu_memory_limit.map_or_else(String::new, |b| b.to_string()),
        "machine.mode" => config.machine.mode.map_or_else(String::new, |m| m.name().to_owned()),
        "machine.vault_enabled" => config.machine.vault_enabled.to_string(),
        "machine.vault_quota_bytes" => config.machine.vault_quota_bytes.map_or_else(String::new, |b| b.to_string()),
        "machine.encrypt_objects" => config.machine.encrypt_objects.map_or_else(String::new, |e| e.name().to_owned()),
        "machine.idle_seconds" => config.machine.idle_seconds.map_or_else(String::new, |s| s.to_string()),
        "machine.gpu_samples" => config.machine.gpu_samples.as_ref().map_or_else(String::new, |p| p.display().to_string()),
        "machine.provider_api_origin" => config.machine.provider_api_origin.clone().unwrap_or_default(),
        "machine.cuda_graph_replay_audit" => config.machine.cuda_graph_replay_audit.to_string(),
        _ => String::new(),
    }
}

/// Lists every configuration key this build reads, with its effective value and source (`default`,
/// `config.toml`, or `rental_contract`). Dev-only keys are hidden unless `config.dev` is true.
pub fn list_entries(home: &Home, config: &Config, is_rental: bool) -> Vec<ConfigEntry> {
    let file_table = std::fs::read_to_string(home.config())
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
        .unwrap_or_default();
    let rental_keys: Vec<&str> = if is_rental {
        RENTAL_ENV.iter().map(|(_, k)| *k).collect()
    } else {
        Vec::new()
    };
    CONFIG_KEYS
        .iter()
        .filter(|spec| !spec.dev_only || config.dev)
        .map(|spec| {
            let source = if is_rental && rental_keys.contains(&spec.key) {
                ConfigSource::RentalContract
            } else if table_contains_dotted(&file_table, spec.key)
                || (spec.key == "dev"
                    && (table_contains_dotted(&file_table, "calcifer.dev_mode")
                        || table_contains_dotted(&file_table, "dev_mode")))
            {
                ConfigSource::ConfigToml
            } else {
                ConfigSource::Default
            };
            ConfigEntry {
                key: spec.key.to_owned(),
                value: format_config_value(config, spec.key),
                source,
                secret: spec.secret,
                dev_only: spec.dev_only,
                applies_live: spec.applies_live,
            }
        })
        .collect()
}

fn parse_toml_item(spec: &KeySpec, raw: &str) -> Result<toml_edit::Item, Error> {
    let bad = |detail: &str| {
        Error::new(
            Kind::Usage,
            "config_invalid",
            format!("`{}`: {detail}", spec.key),
        )
    };
    match spec.kind {
        KeyKind::Bool => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" => Ok(toml_edit::value(true)),
            "false" | "off" | "no" => Ok(toml_edit::value(false)),
            _ => Err(bad("expected true or false")),
        },
        KeyKind::U16 => {
            let n: u16 = raw.trim().parse().map_err(|_| bad("expected a port/number (0..=65535)"))?;
            Ok(toml_edit::value(i64::from(n)))
        }
        KeyKind::U32 => {
            let n: u32 = raw.trim().parse().map_err(|_| bad("expected a non-negative integer"))?;
            Ok(toml_edit::value(i64::from(n)))
        }
        KeyKind::Size => {
            let bytes = parse_size(raw).map_err(|e| bad(&e))?;
            Ok(toml_edit::value(bytes.to_string()))
        }
        KeyKind::StringList => {
            let mut arr = toml_edit::Array::new();
            for item in split(raw) {
                arr.push(item);
            }
            Ok(toml_edit::Item::Value(toml_edit::Value::Array(arr)))
        }
        KeyKind::String | KeyKind::Secret => Ok(toml_edit::value(raw.trim())),
    }
}

/// Atomically sets or unsets one key in `<home>/config.toml`, validating the resulting document
/// with [`Config::parse`] while preserving authored comments and unknown keys (`cl-1380`).
pub fn set_key(home: &Home, key: &str, value: Option<&str>) -> Result<(Config, ConfigEntry), Error> {
    if let Some(err) = retired_key_error(key) {
        return Err(err);
    }
    let Some(spec) = key_spec(key) else {
        return Err(Error::new(
            Kind::Usage,
            "config_unknown_key",
            format!("`{key}` is not a setting this cozy reads"),
        )
        .remedy("Run `cozy config list` to see available keys"));
    };
    let path = home.config();
    let shown = path.display().to_string();
    let io = |error: platform::Error| Error::new(Kind::Unavailable, "config_write", error.to_string());
    home.open().map_err(io)?;
    let _held = platform::lock::LockFile::new(path.with_extension("lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(io)?;
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(invalid(&shown, "", &error.to_string())),
    };
    let mut document: toml_edit::DocumentMut =
        text.parse().map_err(|error| invalid(&shown, "", &format!("{error}")))?;
    let item = match value {
        Some(raw) => Some(parse_toml_item(spec, raw)?),
        None => None,
    };
    if let Some((section, leaf)) = spec.key.split_once('.') {
        match item {
            Some(val) => {
                if !document.contains_key(section) {
                    document[section] = toml_edit::table();
                }
                document[section]
                    .as_table_like_mut()
                    .ok_or_else(|| invalid(&shown, section, "expected a TOML table"))?
                    .insert(leaf, val);
            }
            None => {
                if let Some(table) = document.get_mut(section).and_then(toml_edit::Item::as_table_like_mut) {
                    table.remove(leaf);
                }
            }
        }
    } else {
        match item {
            Some(val) => {
                document.insert(spec.key, val);
            }
            None => {
                document.remove(spec.key);
            }
        }
        if spec.key == "dev" {
            document.remove("dev_mode");
            if let Some(calcifer) = document
                .get_mut("calcifer")
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                calcifer.remove("dev_mode");
            }
        }
    }
    let updated = document.to_string();
    let (parsed, _) = Config::parse(&updated, &shown)?;
    platform::durable::replace(&path, updated.as_bytes(), 0o600).map_err(io)?;
    let entry = ConfigEntry {
        key: spec.key.to_owned(),
        value: format_config_value(&parsed, spec.key),
        source: if value.is_some() { ConfigSource::ConfigToml } else { ConfigSource::Default },
        secret: spec.secret,
        dev_only: spec.dev_only,
        applies_live: spec.applies_live,
    };
    Ok((parsed, entry))
}

fn invalid(file: &str, key: &str, detail: &str) -> Error {
    let at = if key.is_empty() || key == "." { String::new() } else { format!(" `{key}`") };
    Error::new(Kind::Usage, "config_invalid", format!("{file}{at}: {detail}"))
        .remedy(format!("correct or remove it in {file}"))
}

fn parse_table(text: &str, file: &str) -> Result<toml::Table, Error> {
    text.parse().map_err(|e: toml::de::Error| invalid(file, "", e.message()))
}

/// The table as a Config, naming each key this build does not read. A value `env` set is refused
/// by its variable's name.
fn extract(mut table: toml::Table, file: &str, env: &[(&str, &str)]) -> Result<(Config, Vec<String>), Error> {
    for &(retired, reason, remedy) in RETIRED_CONFIG_KEYS {
        if table_contains_dotted(&table, retired) {
            return Err(Error::new(
                Kind::Usage,
                "config_retired",
                format!("{file} `{retired}`: {reason}"),
            )
            .remedy(format!("{remedy} in {file}")));
        }
    }
    let mut warnings = vec![];
    // Deprecated `dev_mode` / `[calcifer] dev_mode` aliases: honor when unambiguous with a loud
    // deprecation warning, and refuse loudly (`config_conflict`) if contradictory.
    let explicit_dev = match table.get("dev") {
        Some(toml::Value::Boolean(b)) => Some(*b),
        _ => None,
    };
    let legacy_top_dev = match table.remove("dev_mode") {
        Some(toml::Value::Boolean(b)) => {
            warnings.push(format!(
                "{file}: config key dev_mode is deprecated; use top-level dev = true"
            ));
            Some(("dev_mode", b))
        }
        Some(_) => return Err(invalid(file, "dev_mode", "expected a boolean")),
        None => None,
    };
    let legacy_calcifer_dev = match table
        .get_mut("calcifer")
        .and_then(toml::Value::as_table_mut)
        .and_then(|t| t.remove("dev_mode"))
    {
        Some(toml::Value::Boolean(b)) => {
            warnings.push(format!(
                "{file}: config key calcifer.dev_mode is deprecated; use top-level dev = true"
            ));
            Some(("calcifer.dev_mode", b))
        }
        Some(_) => return Err(invalid(file, "calcifer.dev_mode", "expected a boolean")),
        None => None,
    };
    if let Some(d) = explicit_dev {
        for (legacy_key, legacy_val) in [legacy_top_dev, legacy_calcifer_dev].into_iter().flatten() {
            if legacy_val != d {
                return Err(Error::new(
                    Kind::Usage,
                    "config_conflict",
                    format!(
                        "{file}: `dev = {d}` conflicts with deprecated `{legacy_key} = {legacy_val}`"
                    ),
                )
                .remedy(format!(
                    "remove `{legacy_key}` from {file} or run `cozy config set dev {d}`"
                )));
            }
        }
    } else if let (Some((_, top_val)), Some((_, calcifer_val))) = (legacy_top_dev, legacy_calcifer_dev)
        && top_val != calcifer_val
    {
        return Err(Error::new(
            Kind::Usage,
            "config_conflict",
            format!(
                "{file}: deprecated `dev_mode = {top_val}` conflicts with `calcifer.dev_mode = {calcifer_val}`"
            ),
        )
        .remedy(format!(
            "remove `dev_mode` and `calcifer.dev_mode` from {file} and set top-level `dev`"
        )));
    } else if table.get("dev").is_none()
        && let Some((_, legacy_val)) = legacy_calcifer_dev.or(legacy_top_dev)
    {
        table.insert("dev".into(), toml::Value::Boolean(legacy_val));
    }
    if table
        .get_mut("machine")
        .and_then(toml::Value::as_table_mut)
        .and_then(|t| t.remove("exit_wait_s"))
        .is_some()
    {
        warnings.push(format!(
            "{file}: config key machine.exit_wait_s is deprecated and ignored; process teardown wait is fixed in code (remove `exit_wait_s` from `[machine]`)"
        ));
    }
    let mut ignored = |path: serde_ignored::Path<'_>| {
        warnings.push(format!("{file}: `{path}` is not a setting this cozy reads; ignored"))
    };
    let value = toml::Value::Table(table);
    let mut config: Config = serde_path_to_error::deserialize(serde_ignored::Deserializer::new(value, &mut ignored))
        .map_err(|e| {
            let key = e.path().to_string();
            match env.iter().find(|(_, k)| *k == key) {
                Some((var, _)) => Error::new(Kind::Usage, "config_invalid", format!("{var}: {}", e.inner().message()))
                    .remedy(format!("correct or unset {var}")),
                None => invalid(file, &key, &e.inner().to_string()),
            }
        })?;
    config.normalize();
    validate_dev_ssh(config.dev, config.calcifer.use_ssh)?;
    Ok((config, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calcifer_ports_are_nonzero_and_machine_zero_is_unchanged() {
        assert_eq!(DEFAULT_CALCIFER_PORT, 8818);
        assert!(Config::parse("[calcifer]\nport = 0\n", "test").is_err());
        assert!(Config::parse("[calcifer]\nport = 65536\n", "test").is_err());
        assert_eq!(Config::parse("[calcifer]\nport = 65535\n", "test").unwrap().0.calcifer.port, Some(65535));
        assert_eq!(Config::parse("[machine]\nport = 0\n", "test").unwrap().0.machine.port, Some(0));
    }

    #[test]
    fn machine_encrypt_objects_config_parses_off_ephemeral_and_rejects_unknown() {
        assert_eq!(
            Config::parse("", "test").unwrap().0.machine.encrypt_objects,
            None
        );
        assert_eq!(
            Config::parse("[machine]\nencrypt_objects = \"off\"\n", "test")
                .unwrap()
                .0
                .machine
                .encrypt_objects,
            Some(EncryptObjects::Off)
        );
        assert_eq!(
            Config::parse("[machine]\nencrypt_objects = \"ephemeral\"\n", "test")
                .unwrap()
                .0
                .machine
                .encrypt_objects,
            Some(EncryptObjects::Ephemeral)
        );
        assert!(Config::parse("[machine]\nencrypt_objects = \"bogus\"\n", "test").is_err());
    }

    #[test]
    fn saving_calcifer_port_preserves_other_settings_and_comments() {
        let directory = tempfile::tempdir().unwrap();
        let home = Home::under(directory.path());
        home.open().unwrap();
        let original = "# My local config\ndev = true\nunknown = 'keep me'\n\n[machine]\nport = 0 # automatic\n";
        std::fs::write(home.config(), original).unwrap();
        assert_eq!(set_calcifer_port(&home, Some(9900)).unwrap(), None);
        let saved = std::fs::read_to_string(home.config()).unwrap();
        assert!(saved.starts_with(original));
        assert_eq!(Config::parse(&saved, "test").unwrap().0.calcifer.port, Some(9900));
        assert_eq!(set_calcifer_port(&home, Some(9900)).unwrap(), Some(9900));
        assert_eq!(std::fs::read_to_string(home.config()).unwrap(), saved);
        assert_eq!(set_calcifer_port(&home, None).unwrap(), Some(9900));
        let restored = std::fs::read_to_string(home.config()).unwrap();
        assert_eq!(Config::parse(&restored, "test").unwrap().0.calcifer.port, None);
        assert!(restored.starts_with(original));
    }

    #[test]
    fn inline_calcifer_table_is_updated_without_losing_its_fields() {
        let directory = tempfile::tempdir().unwrap();
        let home = Home::under(directory.path());
        home.open().unwrap();
        std::fs::write(home.config(), "calcifer = { port = 8818, future = true } # keep\n").unwrap();
        assert_eq!(set_calcifer_port(&home, Some(8819)).unwrap(), Some(8818));
        let saved = std::fs::read_to_string(home.config()).unwrap();
        assert!(saved.contains("future = true"));
        assert!(saved.contains("# keep"));
        assert_eq!(Config::parse(&saved, "test").unwrap().0.calcifer.port, Some(8819));
    }

    #[test]
    fn parse_size_accepts_decimal_and_binary_units_and_rejects_overflow() {
        assert_eq!(parse_size("8GB").unwrap(), 8_000_000_000);
        assert_eq!(parse_size("8 GiB").unwrap(), 8 * (1u64 << 30));
        assert_eq!(parse_size("512MB").unwrap(), 512_000_000);
        assert_eq!(parse_size("1.5 GB").unwrap(), 1_500_000_000);
        assert_eq!(parse_size("256kb").unwrap(), 256_000);
        assert_eq!(parse_size("2TB").unwrap(), 2_000_000_000_000);
        assert_eq!(parse_size("18446744073709551615").unwrap(), u64::MAX);
        assert!(parse_size("18446744073709551616").is_err());
        assert!(parse_size("999999999999TiB").is_err());
        assert!(parse_size("999999999999.5TiB").is_err());
        assert!(parse_size("8XB").is_err());
        assert!(parse_size("GB").is_err());
    }

    #[test]
    fn unknown_keys_are_ignored_with_warning() {
        let (_, warnings) = Config::parse("unknown_future_key = true\n", "config.toml").unwrap();
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn retired_config_keys_fail_loudly() {
        let err = Config::parse("[calcifer]\npackages = \"/tmp/packages\"\n", "config.toml").unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "config_retired");
        assert!(
            err.message.contains("calcifer.packages"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn deprecated_dev_mode_aliases_warn_honor_dev_refuse_conflicts_and_self_heal() {
        for (raw, expected_warning) in [
            ("[calcifer]\ndev_mode = true\n", "config key calcifer.dev_mode is deprecated; use top-level dev = true"),
            ("dev = true\n[calcifer]\ndev_mode = true\n", "config key calcifer.dev_mode is deprecated; use top-level dev = true"),
            ("dev_mode = true\n", "config key dev_mode is deprecated; use top-level dev = true"),
            ("dev = true\ndev_mode = true\n", "config key dev_mode is deprecated; use top-level dev = true"),
        ] {
            let (cfg, warnings) = Config::parse(raw, "config.toml").unwrap();
            assert!(cfg.dev, "raw={raw}");
            assert!(
                warnings.iter().any(|w| w.contains(expected_warning)),
                "raw={raw} expected deprecation warning, got {warnings:?}"
            );
        }

        // Existing machines with `[machine] exit_wait_s` boot with a loud warning rather than crashing.
        let (_, exit_warnings) = Config::parse("[machine]\nexit_wait_s = 10\n", "config.toml").unwrap();
        assert!(
            exit_warnings.iter().any(|w| w.contains("machine.exit_wait_s")),
            "expected deprecation warning for machine.exit_wait_s, got {exit_warnings:?}"
        );

        // Contradictory `dev` vs legacy `dev_mode` fails loudly (`config_conflict`).
        for raw in [
            "dev = false\n[calcifer]\ndev_mode = true\n",
            "dev = true\n[calcifer]\ndev_mode = false\n",
            "dev = false\ndev_mode = true\n",
            "dev_mode = true\n[calcifer]\ndev_mode = false\n",
        ] {
            let err = Config::parse(raw, "config.toml").unwrap_err();
            assert_eq!(err.kind, Kind::Usage, "raw={raw}");
            assert_eq!(err.code, "config_conflict", "raw={raw}");
        }

        // `cozy config set` still refuses writing deprecated/retired keys, while `set_key("dev", ...)`
        // cleans up legacy `dev_mode` entries cleanly.
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        std::fs::write(home.config(), "dev_mode = true\n[calcifer]\ndev_mode = true\nport = 8818\n").unwrap();

        for retired in ["calcifer.dev_mode", "dev_mode", "machine.exit_wait_s", "calcifer.packages"] {
            let err = set_key(&home, retired, Some("true")).unwrap_err();
            assert_eq!(err.code, "config_retired", "key={retired}");
        }

        let (cfg, entry) = set_key(&home, "dev", Some("true")).unwrap();
        assert!(cfg.dev);
        assert_eq!(entry.key, "dev");
        let saved = std::fs::read_to_string(home.config()).unwrap();
        assert!(!saved.contains("dev_mode"), "legacy dev_mode should be removed: {saved:?}");
        let (reparsed, warnings) = Config::parse(&saved, "config.toml").unwrap();
        assert!(reparsed.dev);
        assert!(warnings.is_empty(), "self-healed config should emit zero warnings: {warnings:?}");

        // `set_calcifer_settings` also cleans up legacy `dev_mode` without conflict when toggling `dev`.
        std::fs::write(home.config(), "[calcifer]\ndev_mode = true\n").unwrap();
        set_calcifer_settings(&home, true, false, false).unwrap();
        let after_toggle = std::fs::read_to_string(home.config()).unwrap();
        assert!(!after_toggle.contains("dev_mode"), "legacy dev_mode should be cleaned: {after_toggle:?}");
        let (parsed_off, warnings_off) = Config::parse(&after_toggle, "config.toml").unwrap();
        assert!(!parsed_off.dev);
        assert!(warnings_off.is_empty());
    }

    #[test]
    fn retired_security_env_vars_fail_loudly_in_all_modes() {
        let dir = tempfile::tempdir().unwrap();
        for &(var, _) in env::RETIRED_SECURITY_ENVS {
            for mode in [LoadMode::Cli, LoadMode::Daemon, LoadMode::Rental] {
                let mut map = BTreeMap::new();
                map.insert(HOME_ENV.into(), dir.path().display().to_string());
                map.insert(var.into(), "http://127.0.0.1:9999/v1".into());
                let err = load_from_mode(&map, dir.path().to_path_buf(), mode, Some(dir.path())).unwrap_err();
                assert_eq!(err.kind, Kind::Usage, "var={var} mode={mode:?}");
                assert_eq!(err.code, "config_retired", "var={var} mode={mode:?}");
                assert!(err.message.contains(var), "var={var} message={}", err.message);
                assert!(err.remedy.as_deref().is_some_and(|r| r.contains(var)), "var={var}");
            }
        }
        // Empty / whitespace values are treated as unset.
        let mut blank_env = BTreeMap::new();
        blank_env.insert(HOME_ENV.into(), dir.path().display().to_string());
        blank_env.insert("COZY_VLM_BASE_URL".into(), "   ".into());
        blank_env.insert("COZY_LISTEN_HOST".into(), "  ".into());
        blank_env.insert("COZY_SECUREFS_PROVIDER".into(), "".into());
        assert!(load_from(&blank_env, dir.path().to_path_buf()).is_ok());
    }

    #[test]
    fn daemon_mode_ignores_cli_and_rental_env_vars_and_warns_once() {
        let dir = tempfile::tempdir().unwrap();
        let map = BTreeMap::from([
            ("COZY_HUB_URL".into(), "http://10.0.0.5:8080".into()),
            ("COZY_DOWNLOAD_URL".into(), "http://10.0.0.5:8080/dl".into()),
            ("COZY_LOCAL_ORIGINS".into(), "http://10.0.0.5:8080".into()),
            ("COZY_MACHINE_ROOT".into(), "/tmp/evil-root".into()),
            ("COZY_TENSORFS_ROOT".into(), "/tmp/evil-store".into()),
            ("COZY_WORKER_ID".into(), "w-evil".into()),
            ("TENSORHUB_ORIGIN".into(), "http://10.0.0.5:8080".into()),
            ("HF_TOKEN".into(), "hf_shell_secret".into()),
            ("CIVITAI_TOKEN".into(), "civ_shell_secret".into()),
        ]);
        let loaded = load_from_mode(&map, dir.path().to_path_buf(), LoadMode::Daemon, Some(dir.path())).unwrap();
        assert_eq!(loaded.config.hub_url.as_str(), DEFAULT_HUB_URL);
        assert_eq!(loaded.config.download_url, None);
        assert!(loaded.config.local_origins.is_empty());
        assert_eq!(loaded.config.machine.root, None);
        assert_eq!(loaded.config.machine.store, None);
        assert_eq!(loaded.config.machine.worker_id, None);
        assert_eq!(loaded.config.machine.hub_origin, None);
        assert_eq!(loaded.config.huggingface_token, None);
        assert_eq!(loaded.config.civitai_token, None);
        for var in ["COZY_HUB_URL", "COZY_LOCAL_ORIGINS", "COZY_WORKER_ID", "TENSORHUB_ORIGIN"] {
            assert!(
                loaded.warnings.iter().any(|w| w.contains(&format!("ignoring {var}"))),
                "expected warning for {var}, got {:?}",
                loaded.warnings
            );
        }
    }

    #[test]
    fn rental_mode_reads_rental_contract_only() {
        let dir = tempfile::tempdir().unwrap();
        let map = BTreeMap::from([
            ("COZY_WORKER_ID".into(), "w-123".into()),
            ("COZY_WORKER_INTERNAL_PORT".into(), "8443".into()),
            ("TENSORHUB_ORIGIN".into(), "https://hub.example".into()),
            ("CUDA_VISIBLE_DEVICES".into(), "".into()),
            ("COZY_HUB_URL".into(), "http://10.0.0.5:8080".into()),
            ("COZY_LOCAL_ORIGINS".into(), "http://10.0.0.5:8080".into()),
        ]);
        let loaded = load_from_mode(&map, dir.path().to_path_buf(), LoadMode::Rental, Some(dir.path())).unwrap();
        assert_eq!(loaded.config.machine.worker_id.as_deref(), Some("w-123"));
        assert_eq!(loaded.config.machine.port, Some(8443));
        assert_eq!(loaded.config.machine.hub_origin.as_deref(), Some("https://hub.example"));
        assert_eq!(loaded.config.machine.visible_devices.as_deref(), Some(""));
        assert_eq!(loaded.config.hub_url.as_str(), DEFAULT_HUB_URL);
        assert!(loaded.config.local_origins.is_empty());
    }

    #[test]
    fn provider_api_origin_requires_loopback() {
        assert!(Config::parse("[machine]\nprovider_api_origin = \"http://127.0.0.1:9191\"\n", "config.toml").is_ok());
        assert!(Config::parse("[machine]\nprovider_api_origin = \"http://localhost:9191\"\n", "config.toml").is_ok());
        assert!(Config::parse("[machine]\nprovider_api_origin = \"https://evil.example\"\n", "config.toml").is_err());
        assert!(Config::parse("[machine]\nprovider_api_origin = \"http://192.168.1.2:9191\"\n", "config.toml").is_err());
    }

    #[test]
    fn machine_vault_config_parses_enabled_and_quota() {
        let (default_cfg, _) = Config::parse("", "config.toml").unwrap();
        assert!(!default_cfg.machine.vault_enabled);
        assert_eq!(default_cfg.machine.vault_quota_bytes, None);

        let (cfg, warnings) = Config::parse(
            "[machine]\nvault_enabled = true\nvault_quota_bytes = \"25GiB\"\n",
            "config.toml",
        )
        .unwrap();
        assert!(warnings.is_empty());
        assert!(cfg.machine.vault_enabled);
        assert_eq!(cfg.machine.vault_quota_bytes, Some(25u64 << 30));
    }

    #[test]
    fn dev_and_use_ssh_defaults_and_strict_invariant() {
        let (default_cfg, warnings) = Config::parse("", "config.toml").unwrap();
        assert!(warnings.is_empty());
        assert!(!default_cfg.dev);
        assert!(!default_cfg.calcifer.use_ssh);

        // `calcifer.use_ssh = true` without top-level `dev = true` fails loudly.
        for raw in ["[calcifer]\nuse_ssh = true\n", "dev = false\n[calcifer]\nuse_ssh = true\n"] {
            let err = Config::parse(raw, "config.toml").unwrap_err();
            assert_eq!(err.kind, Kind::Usage);
            assert_eq!(err.code, "use_ssh_requires_dev_mode");
            assert!(err.message.contains("dev = true"), "unexpected: {}", err.message);
        }

        // Top-level `dev = true` + `[calcifer] use_ssh = true` accepted cleanly with zero warnings.
        let (cfg, warnings) = Config::parse("dev = true\n[calcifer]\nuse_ssh = true\n", "config.toml").unwrap();
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert!(cfg.dev);
        assert!(cfg.calcifer.use_ssh);

        // Persisting settings enforces invariant and round-trips through `~/.cozy/config.toml`.
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        assert_eq!(
            set_calcifer_settings(&home, true, false, true).unwrap_err().code,
            "use_ssh_requires_dev_mode"
        );
        set_calcifer_settings(&home, true, true, true).unwrap();
        let saved = std::fs::read_to_string(home.config()).unwrap();
        let (parsed, warnings) = Config::parse(&saved, "config.toml").unwrap();
        assert!(warnings.is_empty());
        assert!(parsed.dev);
        assert!(parsed.calcifer.use_ssh);
        // Disabling `dev` while keeping `use_ssh = true` is rejected.
        assert_eq!(
            set_calcifer_settings(&home, true, false, true).unwrap_err().code,
            "use_ssh_requires_dev_mode"
        );
        set_calcifer_settings(&home, true, false, false).unwrap();
        let (parsed_off, _) = Config::parse(&std::fs::read_to_string(home.config()).unwrap(), "config.toml").unwrap();
        assert!(!parsed_off.dev);
        assert!(!parsed_off.calcifer.use_ssh);
    }

    #[test]
    fn set_key_and_list_entries_round_trip_preserving_comments_and_hiding_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        std::fs::write(home.config(), "# operator comment\n").unwrap();

        let (cfg, entry) = set_key(&home, "machine.gpu_memory_limit", Some("8GiB")).unwrap();
        assert_eq!(cfg.machine.gpu_memory_limit, Some(8 * (1u64 << 30)));
        assert_eq!(entry.key, "machine.gpu_memory_limit");
        assert!(entry.applies_live);

        let (cfg, sec_entry) = set_key(&home, "huggingface_token", Some("hf_secret_123")).unwrap();
        assert_eq!(sec_entry.value, "set");
        assert!(sec_entry.secret);
        let entries = list_entries(&home, &cfg, false);
        assert!(entries.iter().any(|e| e.key == "huggingface_token" && e.value == "set" && e.source == ConfigSource::ConfigToml));
        assert!(!entries.iter().any(|e| e.value.contains("hf_secret_123")));
        // Dev keys hidden while dev = false
        assert!(!entries.iter().any(|e| e.key == "machine.provider_api_origin"));

        let saved = std::fs::read_to_string(home.config()).unwrap();
        assert!(saved.contains("# operator comment"), "saved config must keep authored comment: {saved:?}");

        // Unsetting clears the key back to default while keeping comments intact.
        let (cfg, unset_entry) = set_key(&home, "machine.gpu_memory_limit", None).unwrap();
        assert_eq!(cfg.machine.gpu_memory_limit, None);
        assert_eq!(unset_entry.source, ConfigSource::Default);
        let saved_after = std::fs::read_to_string(home.config()).unwrap();
        assert!(saved_after.contains("# operator comment"));
    }

    #[test]
    fn cozy_home_env_isolates_root_runtime_and_cache() {
        let dir = tempfile::tempdir().unwrap();
        let custom = dir.path().join("sandbox-cozy");
        let mut env = BTreeMap::new();
        env.insert("COZY_HOME".to_owned(), custom.to_string_lossy().into_owned());
        let loaded = load_from(&env, dir.path().to_path_buf()).unwrap();
        assert_eq!(loaded.home.root(), custom);
        assert_eq!(loaded.home.runtime_dir(), custom.join("run"));
        assert_eq!(loaded.home.cache_dir(), custom.join("cache"));
    }
}
