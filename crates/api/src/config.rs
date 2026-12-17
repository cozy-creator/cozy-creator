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
    sync::OnceLock,
};

use platform::paths::Home;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use url::Url;

use crate::error::{Error, Kind};

pub(crate) const DEFAULT_HUB_URL: &str = "https://tensorhub.com";
pub const DEFAULT_CALCIFER_PORT: u16 = 8818;
/// Environment variable overriding Cozy's home directory (`~/.cozy`).
pub const HOME_ENV: &str = "COZY_HOME";
/// Environment variable providing a default worker container image override for rentals when
/// `--image` / `NewMachine::Rent::image` is omitted.
pub const ENV_RENTAL_IMAGE: &str = "COZY_RENTAL_IMAGE";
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

/// Every environment variable the load reads, with its key: credentials for model sources, by the
/// names their own tools use; the Hub (dev and CI point one command elsewhere with it) and the
/// origins declared local beside it; where releases are downloaded from (dist's installers read the
/// same one); and the machine's settings
/// a pod's launcher gives (Tensorhub `podenv`, plus the devices the container may use). A pod's
/// environment is public: none of its names is a credential.
pub const ENV: [(&str, &str); 17] = [
    ("HF_TOKEN", "huggingface_token"),
    ("CIVITAI_TOKEN", "civitai_token"),
    ("COZY_HUB_URL", "hub_url"),
    ("COZY_LOCAL_ORIGINS", "local_origins"),
    ("COZY_DOWNLOAD_URL", "download_url"),
    ("COZY_MACHINE_ROOT", "machine.root"),
    ("COZY_TENSORFS_ROOT", "machine.store"),
    ("COZY_TENSORFS_CACHE", "machine.cache"),
    ("COZY_LISTEN_HOST", "machine.listen_host"),
    ("COZY_WORKER_ID", "machine.worker_id"),
    ("COZY_WORKER_INTERNAL_PORT", "machine.port"),
    ("COZY_WEBRTC_INTERNAL_PORT", "machine.webrtc_port"),
    ("COZY_SSH_PUBLIC_KEY", "machine.ssh_public_key"),
    ("TENSORHUB_ORIGIN", "machine.hub_origin"),
    ("TENSORHUB_CA_DER_B64URL", "machine.hub_ca_der"),
    ("TENSORHUB_OBJECT_STORAGE_HOSTS", "machine.object_storage_hosts"),
    ("CUDA_VISIBLE_DEVICES", "machine.visible_devices"),
];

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
    /// Developer mode: unlocks dev-only features such as `use_ssh`.
    #[serde(default)]
    pub dev_mode: bool,
    /// Automatically attach the local default SSH public key to every rental; requires `dev_mode = true`.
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
    /// computer's shared TensorFS cache (`TENSORFS_HOME`, else `~/.cache/tensorfs`).
    pub store: Option<PathBuf>,
    /// Tests only: a shorter idle window than the fixed 15 minutes after which a rental releases
    /// itself and this computer's machine exits (its executors at a third of it).
    pub idle_seconds: Option<u32>,
    /// The image layout's root: `/` on a pod, `~/.cozy/machine` on this computer ([`Self::root`]).
    pub root: Option<PathBuf>,
    /// The datacenter cache volume's mount.
    pub cache: Option<PathBuf>,
    /// `0.0.0.0` or `127.0.0.1`.
    pub listen_host: Option<String>,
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

/// Persist a loopback port, or remove the explicit choice. Returns the previous setting.
/// Other settings, unknown fields and authored comments stay in the config file.
pub fn set_calcifer_port(home: &Home, port: Option<u16>) -> Result<Option<u16>, Error> {
    if port == Some(0) {
        return Err(Error::new(Kind::Usage, "calcifer_port", "Calcifer's port must be between 1 and 65535"));
    }
    set_calcifer(home, "port", port.map(|port| toml_edit::value(i64::from(port))), |config| config.calcifer.port)
}

/// Enforces that `use_ssh = true` is only allowed when `dev_mode = true`.
pub fn validate_dev_ssh(dev_mode: bool, use_ssh: bool) -> Result<(), Error> {
    if use_ssh && !dev_mode {
        return Err(Error::new(
            Kind::Usage,
            "use_ssh_requires_dev_mode",
            "use_ssh requires dev_mode = true in ~/.cozy/config.toml",
        )
        .remedy("Enable `dev_mode = true` first (`cozy config set dev_mode true`), or set `use_ssh = false`"));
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

/// Atomically persist `[calcifer]` settings (`send_performance_data`, `dev_mode`, `use_ssh`) while
/// preserving comments, unknown fields, and other sections. Enforces `use_ssh => dev_mode`.
pub fn set_calcifer_settings(
    home: &Home,
    send_performance_data: bool,
    dev_mode: bool,
    use_ssh: bool,
) -> Result<(), Error> {
    validate_dev_ssh(dev_mode, use_ssh)?;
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
    let dev_changed = prev.calcifer.dev_mode != dev_mode;
    let ssh_changed = prev.calcifer.use_ssh != use_ssh;
    if !send_changed && !dev_changed && !ssh_changed {
        return Ok(());
    }
    if !document.contains_key("calcifer") {
        document["calcifer"] = toml_edit::table();
    }
    let calcifer = document["calcifer"].as_table_like_mut().expect("validated Calcifer table");
    if send_changed {
        calcifer.insert("send_performance_data", toml_edit::value(send_performance_data));
    }
    if dev_changed {
        calcifer.insert("dev_mode", toml_edit::value(dev_mode));
    }
    if ssh_changed {
        calcifer.insert("use_ssh", toml_edit::value(use_ssh));
    }
    if dev_changed {
        document.remove("dev_mode");
    }
    if ssh_changed {
        document.remove("use_ssh");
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

/// The one read of the environment and the config file.
pub fn load() -> Result<Loaded, Error> {
    let user_home = std::env::home_dir()
        .ok_or_else(|| Error::new(Kind::Internal, "no_home", "this user has no home directory"))?;
    load_from(environment(), user_home)
}

/// The load over a given environment and user home (what tests drive).
pub(crate) fn load_from(environment: &BTreeMap<String, String>, user_home: PathBuf) -> Result<Loaded, Error> {
    check_retired_vlm_env_in(environment)?;
    let home = environment
        .get(HOME_ENV)
        .filter(|value| !value.is_empty())
        .map(Home::at)
        .unwrap_or_else(|| Home::under(&user_home));
    let path = home.config();
    let file = path.display().to_string();
    let mut table = match std::fs::read_to_string(&path) {
        Ok(text) => parse_table(&text, &file)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
        Err(error) => return Err(invalid(&file, "", &error.to_string())),
    };
    // As spelled: a value is a string until its setting's type reads it (`"0"` stays a device).
    let mut set = vec![];
    for (var, key) in ENV {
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
    let (config, warnings) = extract(table, &file, &set)?;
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
    static ENVIRONMENT: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    ENVIRONMENT.get_or_init(|| std::env::vars().collect())
}

/// Reads environment variable `name` live, returning `Some(trimmed)` only when set and non-empty.
pub fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Optional worker container image override from [`ENV_RENTAL_IMAGE`].
pub fn rental_image() -> Option<String> {
    env_non_empty(ENV_RENTAL_IMAGE)
}

fn retired_vlm_env_error(var: &str) -> Error {
    Error::new(
        Kind::Usage,
        "config_retired",
        format!(
            "{var}: retired environment variable refused; VLM requests route only through ready Cozy GPU machines so shell variables cannot redirect encrypted project prompts"
        ),
    )
    .remedy(format!("unset {var}"))
}

fn check_retired_vlm_env_in(environment: &BTreeMap<String, String>) -> Result<(), Error> {
    for var in RETIRED_VLM_ENVS {
        if environment.get(var).is_some_and(|v| !v.trim().is_empty()) {
            return Err(retired_vlm_env_error(var));
        }
    }
    Ok(())
}

/// Fails loudly (`config_retired`) if any retired VLM endpoint/model environment variable is set
/// in the current process environment (cl-1378).
pub fn check_retired_vlm_env() -> Result<(), Error> {
    for var in RETIRED_VLM_ENVS {
        if env_non_empty(var).is_some() {
            return Err(retired_vlm_env_error(var));
        }
    }
    Ok(())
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
    for key in ["dev_mode", "use_ssh"] {
        if let Some(val) = table.remove(key) {
            let calcifer = table
                .entry("calcifer")
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            if let Some(calcifer_table) = calcifer.as_table_mut() {
                calcifer_table.entry(key).or_insert(val);
            }
        }
    }
    if table
        .get("calcifer")
        .and_then(toml::Value::as_table)
        .is_some_and(|calcifer| calcifer.contains_key("packages"))
    {
        return Err(Error::new(
            Kind::Usage,
            "config_retired",
            format!(
                "{file} `calcifer.packages`: legacy Python package checkouts (`pyproject.toml`/`uv.lock`) are retired; cozy-creator runs native Strassen runtimes and installed `.wasm` packages instead"
            ),
        )
        .remedy(format!("remove `packages` from `[calcifer]` in {file}")));
    }
    let mut warnings = vec![];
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
    validate_dev_ssh(config.calcifer.dev_mode, config.calcifer.use_ssh)?;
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
    fn retired_calcifer_packages_key_fails_loudly() {
        let err = Config::parse("[calcifer]\npackages = \"/tmp/packages\"\n", "config.toml").unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "config_retired");
        assert!(err.message.contains("calcifer.packages"), "unexpected message: {}", err.message);
        assert!(err.remedy.as_deref().is_some_and(|r| r.contains("[calcifer]")));
    }

    #[test]
    fn retired_vlm_env_vars_fail_loudly() {
        let dir = tempfile::tempdir().unwrap();
        for var in RETIRED_VLM_ENVS {
            let mut env = BTreeMap::new();
            env.insert(HOME_ENV.into(), dir.path().display().to_string());
            env.insert(var.into(), "http://127.0.0.1:9999/v1".into());
            let err = load_from(&env, dir.path().to_path_buf()).unwrap_err();
            assert_eq!(err.kind, Kind::Usage, "var={var}");
            assert_eq!(err.code, "config_retired", "var={var}");
            assert!(err.message.contains(var), "var={var} message={}", err.message);
            assert!(err.remedy.as_deref().is_some_and(|r| r.contains(var)), "var={var}");
        }
        // Empty / whitespace values are treated as unset.
        let mut blank_env = BTreeMap::new();
        blank_env.insert(HOME_ENV.into(), dir.path().display().to_string());
        blank_env.insert("COZY_VLM_BASE_URL".into(), "   ".into());
        assert!(load_from(&blank_env, dir.path().to_path_buf()).is_ok());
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
    fn dev_mode_and_use_ssh_defaults_and_strict_invariant() {
        let (default_cfg, warnings) = Config::parse("", "config.toml").unwrap();
        assert!(warnings.is_empty());
        assert!(!default_cfg.calcifer.dev_mode);
        assert!(!default_cfg.calcifer.use_ssh);

        // `use_ssh = true` without `dev_mode = true` fails loudly (both under `[calcifer]` and top-level).
        for raw in ["[calcifer]\nuse_ssh = true\n", "use_ssh = true\n", "[calcifer]\ndev_mode = false\nuse_ssh = true\n"] {
            let err = Config::parse(raw, "config.toml").unwrap_err();
            assert_eq!(err.kind, Kind::Usage);
            assert_eq!(err.code, "use_ssh_requires_dev_mode");
            assert!(err.message.contains("use_ssh requires dev_mode = true"), "unexpected: {}", err.message);
        }

        // `dev_mode = true` + `use_ssh = true` accepted cleanly with zero warnings (both placements).
        for raw in ["[calcifer]\ndev_mode = true\nuse_ssh = true\n", "dev_mode = true\nuse_ssh = true\n"] {
            let (cfg, warnings) = Config::parse(raw, "config.toml").unwrap();
            assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
            assert!(cfg.calcifer.dev_mode);
            assert!(cfg.calcifer.use_ssh);
        }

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
        assert!(parsed.calcifer.dev_mode);
        assert!(parsed.calcifer.use_ssh);
        // Disabling `dev_mode` while keeping `use_ssh = true` is rejected.
        assert_eq!(
            set_calcifer_settings(&home, true, false, true).unwrap_err().code,
            "use_ssh_requires_dev_mode"
        );
        set_calcifer_settings(&home, true, false, false).unwrap();
        let (parsed_off, _) = Config::parse(&std::fs::read_to_string(home.config()).unwrap(), "config.toml").unwrap();
        assert!(!parsed_off.calcifer.dev_mode);
        assert!(!parsed_off.calcifer.use_ssh);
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
