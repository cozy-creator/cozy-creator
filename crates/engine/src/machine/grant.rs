//! The machine's launch grant: what a Hub (rental) or this computer's home (local) gives
//! it, judged once from [`crate::config`]'s load.
use api::{
    config::MachineConfig,
    machine::{
        capability::{ML_DSA_65_ALG, MlDsa65Keypair, MlDsa65VerifyingKey},
        pair::{decode_public_key, encode_public_key},
        PeerTier,
    },
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use platform::paths::Home;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    io,
    net::IpAddr,
    path::{Path, PathBuf},
};

/// One structured peer authorization entry persisted in `~/.cozy/keys/peers.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[allow(dead_code)]
pub(crate) struct PeerEntry {
    pub(crate) public_key: String,
    /// Signing algorithm (`"ml-dsa-65"` for FIPS 204 ML-DSA-65 peers; omitted defaults to `"ml-dsa-65"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) alg: Option<String>,
    #[serde(default)]
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) tier: PeerTier,
    #[serde(default)]
    pub(crate) added_at_ms: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// A provider allocation: Hub lease of keys, readiness receipt, idle release.
    Rental,
    /// This computer's machine: no Hub lifecycle; it exits after its idle window.
    Local,
}

/// One Hub's worker registration of this machine. Public facts only: the machine's credential is
/// its leaf's key, which the Hub pins when it first reaches the machine at its provider's address.
#[derive(Clone, Debug)]
pub(crate) struct HubGrant {
    pub origin: String,
    pub worker_id: String,
    pub ca_der: Option<Vec<u8>>,
    pub object_hosts: Vec<String>,
}

pub(crate) struct Grant {
    pub lifetime: Lifetime,
    pub layout: Layout,
    pub listen_host: IpAddr,
    /// Optional explicit listen address (`machine.listen_host`); picks WHICH interface to bind
    /// once a listener is needed, never opens one by itself.
    pub configured_listen_host: Option<IpAddr>,
    /// Hub-assigned worker id on a rental; `None` on a home machine (whose id is its leaf's fingerprint).
    pub worker_id: Option<String>,
    /// The API's port; None on this computer: any free port, kept across restarts.
    pub worker_port: Option<u16>,
    pub webrtc_port: Option<u16>,
    /// Where browsers reach the WebRTC listener ([`super::player::reach`]).
    pub webrtc_reach: super::player::Reach,
    pub hub: Option<HubGrant>,
    /// A development rental's SSH key (`COZY_SSH_PUBLIC_KEY`, which the Hub sends only then):
    /// serve SSH maintenance.
    pub developer_key: Option<String>,
    /// Host-injected FIPS 204 `ML-DSA-65` owner public key (`COZY_PINNED_OWNER_PUBLIC_KEY`)
    /// restricting rental leased keys to only that verified creator key.
    pub pinned_owner_public_key: Option<String>,
    /// The pod's own provider credential, which ends it when the Hub cannot. Never read from the
    /// environment here: [`super::provider::ProviderSelf::take`] keeps it from everything else.
    pub provider: Option<super::provider::ProviderSelf>,
    /// Where the provider's own files are looked for, wherever this machine keeps its: `/`, unless `machine.root` is set.
    pub system_root: PathBuf,
    /// How long the machine stays with no job before it releases itself (a rental) or exits
    /// (this computer's): 15 minutes.
    pub idle_ms: i64,
    /// The user's cozy home, whose `keys/` this machine admits too.
    pub home: Home,
}

/// A machine root's own TensorFS store.
const STORE: &str = "var/lib/tensorfs";

/// The image's filesystem, rooted: "/" on a pod, a directory on an owned machine. The paths
/// preserve the machine's identity across software updates.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub root: PathBuf,
    pub bootstrap: PathBuf,
    pub state: PathBuf,
    /// The TensorFS store this machine reads and fills: the one `COZY_TENSORFS_ROOT` names (a
    /// worker image sets it), else a rental's `var/lib/tensorfs` under its root and this
    /// computer's shared TensorFS cache (`TENSORFS_HOME`, else `~/.cache/tensorfs`).
    pub store: PathBuf,
    /// The datacenter volume the Hub mounted (`COZY_TENSORFS_CACHE`): the machine's one Fetcher
    /// reads it before the Hub when it is a mount point.
    pub cache: Option<PathBuf>,
    /// The TensorFS store of models that others keep and this machine only reads (`machine.base_store`), before the Hub and in place of
    /// `cache`.
    pub base_store: Option<PathBuf>,
}
impl Layout {
    pub(crate) fn new(root: &Path, store: Option<PathBuf>) -> Self {
        Self {
            root: root.into(),
            bootstrap: root.join("run/cozy/bootstrap"),
            state: root.join("var/lib/cozy/machine"),
            store: store.unwrap_or_else(|| root.join(STORE)),
            cache: None,
            base_store: None,
        }
    }
    /// This service's execution journal and package generations.
    pub(crate) fn engine(&self) -> PathBuf {
        self.root.join("var/lib/cozy/engine")
    }
}

/// Whether a machine should bind a non-loopback listener: always on rentals, and on home
/// machines whenever a peer is admitted or a pairing offer is open.
pub(crate) fn should_bind_remote(rental: bool, home: &Home, offer_open: bool) -> bool {
    rental || authorized(home) || offer_open
}

/// Bind address when a non-loopback listener is open: the explicit `machine.listen_host` if set,
/// otherwise `0.0.0.0`.
pub(crate) fn remote_listen_host(configured_listen_host: Option<IpAddr>) -> IpAddr {
    configured_listen_host.unwrap_or(IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED))
}

/// Fails unless `path` is a directory that this process can write to. Nothing is written on Unix.
pub(crate) fn check_dir_writable(path: &Path) -> io::Result<()> {
    let meta = fs::metadata(path)?;
    if !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("{} is not a directory", path.display()),
        ));
    }
    #[cfg(unix)]
    {
        let stat = rustix::fs::statvfs(path).map_err(io::Error::from)?;
        if stat.f_flag.contains(rustix::fs::StatVfsMountFlags::RDONLY) {
            return Err(io::Error::from(rustix::io::Errno::ROFS));
        }
        rustix::fs::access(
            path,
            rustix::fs::Access::WRITE_OK | rustix::fs::Access::EXEC_OK,
        )
        .map_err(io::Error::from)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        // On Windows, `FILE_ATTRIBUTE_READONLY` on a directory is a shell customization hint rather
        // than an access restriction; probe actual write permission via an auto-deleted temp file.
        tempfile::tempfile_in(path).map(|_| ())
    }
}

/// Walks up from `path` to its nearest existing ancestor, refusing to walk past dangling symlinks.
fn nearest_existing_ancestor(path: &Path) -> io::Result<Option<&Path>> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        match fs::symlink_metadata(p) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    // Follow the symlink: a dangling/inaccessible target fails closed instead of
                    // walking past the symlink to a writable parent directory.
                    fs::metadata(p)?;
                }
                return Ok(Some(p));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => cur = p.parent(),
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

/// Returns whether all layout directories that would be created under `root` are writable by this
/// process (rejecting `--read-only` rootfs mounts and unwritable system directories).
fn layout_root_writable(root: &Path, store_override: Option<&Path>) -> bool {
    if !root.is_absolute() {
        return false;
    }
    let layout = Layout::new(root, store_override.map(Path::to_path_buf));
    let engine = layout.engine();
    let mut targets = vec![
        layout.bootstrap.as_path(),
        layout.state.as_path(),
        engine.as_path(),
    ];
    if store_override.is_none() {
        targets.push(layout.store.as_path());
    }
    targets.into_iter().all(|target| {
        matches!(
            nearest_existing_ancestor(target),
            Ok(Some(ancestor)) if check_dir_writable(ancestor).is_ok()
        )
    })
}

/// Where a machine keeps its folders: `machine.root` if it's set. A rental without it uses `/` if it can write there, and otherwise
/// `--home` or, without that, the user's home.
fn resolve_root(
    raw: &MachineConfig,
    rental: bool,
    home: &Home,
    root_writable: impl FnOnce() -> bool,
) -> PathBuf {
    match (&raw.root, rental) {
        (Some(_), _) | (None, false) => raw.root(home),
        (None, true) => {
            if root_writable() {
                PathBuf::from("/")
            } else if home.is_explicit() {
                home.root().components().collect()
            } else {
                home.machine()
            }
        }
    }
}

impl Grant {
    pub(crate) fn new(lifetime: Lifetime, raw: &MachineConfig, webrtc_reach: super::player::Reach, home: &Home, dev: bool) -> io::Result<Self> {
        fn get(text: &Option<String>) -> Option<&str> {
            text.as_deref().filter(|v| !v.is_empty())
        }
        let rental = lifetime == Lifetime::Rental;
        let root = resolve_root(raw, rental, home, || {
            layout_root_writable(Path::new("/"), raw.store.as_deref())
        });
        clean_absolute(&root, "machine.root")?;
        for (path, name) in [(&raw.store, "machine.store"), (&raw.cache, "machine.cache"), (&raw.base_store, "machine.base_store")] {
            if let Some(path) = path {
                clean_absolute(path, name)?;
            }
        }
        // `listen_host` picks an address when a listener is open; it never opens one by itself.
        // A home machine binds beyond loopback only while a peer is admitted (or an offer is open).
        let configured_listen_host: Option<IpAddr> = match get(&raw.listen_host) {
            Some(text) => Some(
                text.parse()
                    .map_err(|_| invalid("machine.listen_host must be an IP address"))?,
            ),
            None => None,
        };
        let open = should_bind_remote(rental, home, false);
        let listen_host: IpAddr = if open {
            remote_listen_host(configured_listen_host)
        } else {
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
        };
        let worker_id = if rental {
            let id = get(&raw.worker_id).unwrap_or("").to_owned();
            if id.is_empty() || id.len() > 256 || id.trim() != id {
                return Err(invalid("COZY_WORKER_ID must be one identifier of at most 256 bytes"));
            }
            Some(id)
        } else {
            // Home machines derive their id from their persisted TLS leaf fingerprint (`sha256:…`).
            None
        };
        let worker_port = raw.port.filter(|p| *p > 0);
        if rental && worker_port.is_none() {
            return Err(invalid("COZY_WORKER_INTERNAL_PORT is required"));
        }
        let webrtc_port = raw.webrtc_port.filter(|p| *p > 0);
        let hub = match lifetime {
            Lifetime::Local => None,
            Lifetime::Rental => {
                let ca_der = match get(&raw.hub_ca_der) {
                    None => None,
                    Some(text) => Some(
                        URL_SAFE_NO_PAD
                            .decode(text)
                            .map_err(|_| invalid("TENSORHUB_CA_DER_B64URL must be unpadded base64url DER"))?,
                    ),
                };
                Some(HubGrant {
                    origin: origin(get(&raw.hub_origin), "TENSORHUB_ORIGIN")?
                        .ok_or_else(|| invalid("TENSORHUB_ORIGIN is required for a rental"))?,
                    worker_id: worker_id.clone().expect("rental requires worker_id"),
                    ca_der,
                    object_hosts: raw.object_storage_hosts.clone(),
                })
            }
        };
        let store = match (&raw.store, rental) {
            (None, false) => {
                let user_home = std::env::home_dir()
                    .ok_or_else(|| invalid("cannot determine user home directory for TensorFS store"))?;
                Some(user_home.join(".cache").join("tensorfs"))
            }
            (named, _) => named.clone(),
        };
        let idle_ms = match raw.idle_seconds.filter(|_| dev) {
            None => super::lifecycle::IDLE_GRACE_MS,
            Some(seconds) if seconds > 0 => i64::from(seconds) * 1000,
            Some(_) => return Err(invalid("idle_seconds must be a positive number of seconds")),
        };
        Ok(Self {
            lifetime,
            layout: Layout { cache: raw.cache.clone(), base_store: raw.base_store.clone(), ..Layout::new(&root, store) },
            listen_host,
            configured_listen_host,
            worker_id,
            worker_port,
            webrtc_port,
            webrtc_reach,
            hub,
            developer_key: rental.then(|| get(&raw.ssh_public_key).map(str::to_owned)).flatten(),
            pinned_owner_public_key: rental
                .then(|| get(&raw.pinned_owner_public_key).map(str::to_owned))
                .flatten(),
            provider: None,
            system_root: raw.root.clone().unwrap_or_else(|| "/".into()),
            idle_ms,
            home: home.clone(),
        })
    }

    /// The keys this machine admits: on a rental the Hub's lease (`leased`, as last kept, replaced
    /// at each answer) and its home's, read again when a signer is unknown: a pod's own shell and
    /// the controllers it authorizes use it as a laptop's do. When `COZY_PINNED_OWNER_PUBLIC_KEY`
    /// is set on a rental, leased keys are restricted strictly to that verified `ML-DSA-65` key
    /// (failing closed with zero leased keys if malformed).
    pub(crate) fn keys(&self, leased: Vec<MlDsa65VerifyingKey>) -> io::Result<crate::api::auth::Keys> {
        let (home, stamped) = (self.home.clone(), self.home.clone());
        let owner = self.home.clone();
        let pinned_owner = self.pinned_owner_public_key.clone().or_else(|| {
            (self.lifetime == Lifetime::Rental)
                .then(|| std::env::var("COZY_PINNED_OWNER_PUBLIC_KEY").ok())
                .flatten()
        });
        let keys = crate::api::auth::Keys::read(
            leased,
            move || home_keys_with_tiers(&home),
            move || home_stamp(&stamped),
        )?;
        Ok(keys
            .with_home_owner(move || home_owner(&owner).ok().flatten())
            .with_pinned_owner_key(pinned_owner.as_deref()))
    }
}

/// Path to the structured peer ACL file (`~/.cozy/keys/peers.json`).
pub(crate) fn peers_file(home: &Home) -> PathBuf {
    home.keys().join("peers.json")
}

/// When the home's key files last changed (size + mtime): a removed or updated key takes effect
/// on its next call without restarting the engine.
fn home_stamp(home: &Home) -> crate::api::auth::Stamp {
    let at = |path: PathBuf| {
        fs::metadata(path)
            .map(|meta| (meta.len(), meta.modified().ok()))
            .unwrap_or((0, None))
    };
    [
        at(home.keys().join("owner.pem")),
        at(peers_file(home)),
    ]
}

/// The controllers the home admits, besides a rental's lease, together with peer trust tiers:
/// - `keys/owner.pem` (this computer's own Calcifer): admitted as the machine's owner role
///   (checked via [`crate::api::auth::Keys::owns`], NOT counted as a `PeerTier::VaultPeer`)
/// - `keys/peers.json`: structured `PeerEntry` records with explicit `PeerTier`
pub(crate) fn home_keys_with_tiers(home: &Home) -> io::Result<crate::api::auth::HomeKeys> {
    let mut keys: Vec<MlDsa65VerifyingKey> = Vec::new();
    let mut tiers: HashMap<String, PeerTier> = HashMap::new();

    for entry in peer_entries(home)? {
        let vk = parse_peer_entry(&entry)?;
        let encoded = encode_public_key(&vk);
        tiers.insert(encoded, entry.tier);
        if !keys.contains(&vk) {
            keys.push(vk);
        }
    }

    // Owner is its own role (checked by `Keys::owns`), never a peer entry in `tiers`.
    if let Some(owner) = home_owner(home)? {
        let owner_encoded = encode_public_key(&owner);
        tiers.remove(&owner_encoded);
        if !keys.contains(&owner) {
            keys.push(owner);
        }
    }

    Ok(crate::api::auth::HomeKeys { keys, tiers })
}

/// The public half of the home's owner key (`keys/owner.pem`, ML-DSA-65 PKCS#8 PEM), when it has one.
fn home_owner(home: &Home) -> io::Result<Option<MlDsa65VerifyingKey>> {
    let owner = home.keys().join("owner.pem");
    match fs::read_to_string(&owner) {
        Ok(pem) => Ok(Some(
            MlDsa65Keypair::from_pkcs8_pem(&pem)
                .map_err(|e| invalid(&format!("{}: {e}", owner.display())))?
                .verifying_key(),
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Structured peer entries from `keys/peers.json`. Missing file returns an empty list.
pub(crate) fn peer_entries(home: &Home) -> io::Result<Vec<PeerEntry>> {
    let path = peers_file(home);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e),
    };
    if text.trim().is_empty() {
        return Ok(vec![]);
    }
    let entries: Vec<PeerEntry> = serde_json::from_str(&text)
        .map_err(|e| invalid(&format!("{}: {e}", path.display())))?;
    for entry in &entries {
        let _ = parse_peer_entry(entry)?;
    }
    Ok(entries)
}

/// Atomically writes structured peer entries to `keys/peers.json` with mode 0600.
#[allow(dead_code)]
pub(crate) fn write_peer_entries(home: &Home, entries: &[PeerEntry]) -> io::Result<()> {
    let path = peers_file(home);
    if let Some(dir) = path.parent() {
        platform::durable::private_dir(dir).map_err(io::Error::other)?;
    }
    let bytes = serde_json::to_vec_pretty(entries).map_err(io::Error::other)?;
    platform::durable::replace(&path, &bytes, 0o600).map_err(io::Error::other)
}

/// Whether another computer's peer is admitted to use this computer's machine
/// (via `keys/peers.json`), which then stays up when idle. An unreadable file authorizes nobody.
pub(crate) fn authorized(home: &Home) -> bool {
    peer_entries(home).is_ok_and(|entries| !entries.is_empty())
}

/// Whether nobody is admitted. An unreadable file doesn't say so, and the listener paired computers use stays open.
pub(crate) fn unshared(home: &Home) -> bool {
    peer_entries(home).is_ok_and(|entries| entries.is_empty())
}

pub(crate) fn parse_peer_entry(entry: &PeerEntry) -> io::Result<MlDsa65VerifyingKey> {
    let spelled = entry.public_key.trim();
    match entry.alg.as_deref() {
        None | Some(ML_DSA_65_ALG) => decode_public_key(spelled).map_err(|e| invalid(&e.to_string())),
        Some(other) => Err(invalid(&format!("unsupported peer signing algorithm {other:?}"))),
    }
}

fn origin(text: Option<&str>, name: &str) -> io::Result<Option<String>> {
    let Some(text) = text else { return Ok(None) };
    match text.strip_prefix("https://") {
        Some(rest) if !rest.is_empty() && !rest.contains(['/', '?', '#', '@']) => {
            Ok(Some(text.to_owned()))
        }
        _ => Err(invalid(&format!("{name} must be https://host[:port]"))),
    }
}

fn clean_absolute(path: &Path, name: &str) -> io::Result<()> {
    let clean: PathBuf = path.components().collect();
    if !path.is_absolute()
        || clean != path
        || path
            .to_str()
            .is_some_and(|p| p.len() > 1 && p.ends_with('/'))
    {
        return Err(invalid(&format!(
            "{name} must be one clean absolute directory"
        )));
    }
    Ok(())
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_pair(seed: u8) -> (MlDsa65VerifyingKey, String) {
        let vk = MlDsa65Keypair::from_seed(&[seed; 32])
            .expect("ml-dsa-65 key")
            .verifying_key();
        let encoded = encode_public_key(&vk);
        (vk, encoded)
    }

    #[test]
    fn peers_json_loads_with_expected_tiers_and_ignores_legacy_authorized() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        fs::create_dir_all(home.keys()).unwrap();

        let (vk_legacy, key_legacy) = key_pair(1);
        let (vk_vault, key_vault) = key_pair(2);
        let (vk_compute, key_compute) = key_pair(3);
        let (_vk_unknown, key_unknown) = key_pair(4);

        // Retired legacy `authorized` file is never read or trusted.
        fs::write(
            home.keys().join("authorized"),
            format!("# legacy controller\n{key_legacy}\n"),
        )
        .unwrap();
        assert!(!authorized(&home));

        // Structured `peers.json` is the sole peer allowlist.
        write_peer_entries(
            &home,
            &[
                PeerEntry {
                    public_key: key_vault.clone(),
                    alg: None,
                    name: "macbook".into(),
                    tier: PeerTier::VaultPeer,
                    added_at_ms: 1_700_000_000_000,
                },
                PeerEntry {
                    public_key: key_compute.clone(),
                    alg: None,
                    name: "render-box".into(),
                    tier: PeerTier::Compute,
                    added_at_ms: 1_700_000_001_000,
                },
            ],
        )
        .unwrap();
        assert!(authorized(&home));

        let home_for_source = home.clone();
        let home_for_stamp = home.clone();
        let keys = crate::api::auth::Keys::read(
            vec![],
            move || home_keys_with_tiers(&home_for_source),
            move || home_stamp(&home_for_stamp),
        )
        .unwrap();

        let admitted = keys.admitted();
        assert_eq!(admitted.len(), 2);
        assert!(!admitted.contains(&vk_legacy));
        assert!(admitted.contains(&vk_vault));
        assert!(admitted.contains(&vk_compute));

        assert_eq!(keys.tier_for(&key_legacy), None);
        assert_eq!(keys.tier_for(&key_vault), Some(PeerTier::VaultPeer));
        assert_eq!(keys.tier_for(&key_compute), Some(PeerTier::Compute));
        assert_eq!(keys.tier_for(&key_unknown), None);

        // Hot-reload: remove `key_compute` from `peers.json` and add `key_legacy` as `VaultPeer`.
        write_peer_entries(
            &home,
            &[
                PeerEntry {
                    public_key: key_vault.clone(),
                    alg: None,
                    name: "macbook".into(),
                    tier: PeerTier::VaultPeer,
                    added_at_ms: 1_700_000_000_000,
                },
                PeerEntry {
                    public_key: key_legacy.clone(),
                    alg: None,
                    name: "studio-laptop".into(),
                    tier: PeerTier::VaultPeer,
                    added_at_ms: 1_700_000_002_000,
                },
            ],
        )
        .unwrap();

        assert_eq!(keys.tier_for(&key_legacy), Some(PeerTier::VaultPeer));
        assert_eq!(keys.tier_for(&key_compute), None);
        assert_eq!(keys.tier_for(&key_vault), Some(PeerTier::VaultPeer));
    }

    #[test]
    fn authorized_returns_true_when_only_peers_json_is_present() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        fs::create_dir_all(home.keys()).unwrap();
        assert!(!authorized(&home));

        let (_, key_peer) = key_pair(9);
        write_peer_entries(
            &home,
            &[PeerEntry {
                public_key: key_peer,
                alg: None,
                name: "desktop".into(),
                tier: PeerTier::VaultPeer,
                added_at_ms: 1_700_000_000_000,
            }],
        )
        .unwrap();
        assert!(authorized(&home));
    }

    #[test]
    fn rental_root_resolution_handles_explicit_home_and_readonly_rootfs() {
        let dir = tempfile::tempdir().unwrap();
        let implicit_home = Home::under(dir.path());
        let expected_root = dir.path().join("var").join("lib").join("cozy");
        let explicit_home = Home::at(expected_root.clone());
        let explicit_trailing = Home::at(format!("{}/", expected_root.display()));

        // 1. Explicit `machine.root` always wins regardless of `--home` or `/` writability.
        let explicit_cfg = MachineConfig {
            root: Some(dir.path().join("custom-root")),
            ..MachineConfig::default()
        };
        assert_eq!(
            resolve_root(&explicit_cfg, true, &explicit_home, || false),
            dir.path().join("custom-root")
        );

        // 2. A rental that can write to `/` keeps it, also with `--home`.
        let default_cfg = MachineConfig::default();
        assert_eq!(
            resolve_root(&default_cfg, true, &explicit_home, || true),
            PathBuf::from("/")
        );
        assert_eq!(
            resolve_root(&default_cfg, true, &explicit_trailing, || true),
            PathBuf::from("/")
        );
        assert_eq!(
            resolve_root(&default_cfg, true, &implicit_home, || true),
            PathBuf::from("/")
        );

        // 3. When `/` is read-only / unwritable, rentals fall back to `home.root()` if `--home`
        //    was explicitly passed (normalizing trailing slashes), else `home.machine()`.
        assert_eq!(
            resolve_root(&default_cfg, true, &explicit_home, || false),
            expected_root
        );
        assert_eq!(
            resolve_root(&default_cfg, true, &explicit_trailing, || false),
            expected_root
        );
        assert_eq!(
            resolve_root(&default_cfg, true, &implicit_home, || false),
            implicit_home.machine()
        );

        // 4. Local machine preserves `raw.root(home)`.
        assert_eq!(
            resolve_root(&default_cfg, false, &implicit_home, || false),
            default_cfg.root(&implicit_home)
        );

        // 5. End-to-end `Grant::new` with `--rental` + explicit `--home`: on non-root / read-only
        //    `/` hosts all layout dirs root under the explicit home volume; on writable `/` hosts
        //    they stay rooted at `/`.
        let rental_cfg = MachineConfig {
            worker_id: Some("w-container".into()),
            port: Some(8080),
            hub_origin: Some("https://hub.example".into()),
            ..MachineConfig::default()
        };
        let grant = Grant::new(
            Lifetime::Rental,
            &rental_cfg,
            super::super::player::Reach::Interfaces,
            &explicit_home,
            false,
        )
        .expect("rental Grant::new with explicit --home succeeds without machine.root");
        // The provider's files are where they are, wherever this machine's own went.
        assert_eq!(grant.system_root, Path::new("/"));
        let unnamed = Grant::new(Lifetime::Rental, &rental_cfg, super::super::player::Reach::Interfaces, &implicit_home, false).unwrap();
        assert_eq!(unnamed.system_root, Path::new("/"));
        let named = MachineConfig { root: Some(expected_root.clone()), ..rental_cfg.clone() };
        let named = Grant::new(Lifetime::Rental, &named, super::super::player::Reach::Interfaces, &explicit_home, false).unwrap();
        assert_eq!(named.system_root, expected_root);
        assert!(!layout_root_writable(Path::new("relative"), None));
        let root_is_writable = layout_root_writable(Path::new("/"), None);
        #[cfg(not(unix))]
        assert!(!root_is_writable, "non-absolute `/` must never be accepted on non-Unix");
        #[cfg(unix)]
        if rustix::process::geteuid().as_raw() != 0 {
            assert!(!root_is_writable, "non-root process should not have writable rental layout at /");
        }
        let expected_grant_root = if root_is_writable {
            PathBuf::from("/")
        } else {
            expected_root
        };
        assert_eq!(grant.layout.root, expected_grant_root);
        assert_eq!(grant.layout.bootstrap, expected_grant_root.join("run/cozy/bootstrap"));
        assert_eq!(grant.layout.state, expected_grant_root.join("var/lib/cozy/machine"));
        assert_eq!(grant.layout.engine(), expected_grant_root.join("var/lib/cozy/engine"));
        assert_eq!(grant.layout.store, expected_grant_root.join("var/lib/tensorfs"));
    }

    #[cfg(unix)]
    #[test]
    fn layout_root_writable_detects_readonly_directory() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};

        let dir = tempfile::tempdir().unwrap();
        let writable_root = dir.path().join("rw");
        fs::create_dir_all(&writable_root).unwrap();
        assert!(layout_root_writable(&writable_root, None));

        // Regular file blocking a required directory ancestor must fail `check_dir_writable`.
        let blocked_root = dir.path().join("blocked");
        fs::create_dir_all(blocked_root.join("run")).unwrap();
        fs::write(blocked_root.join("run/cozy"), b"not-a-dir").unwrap();
        assert!(!layout_root_writable(&blocked_root, None));

        // Dangling symlink at a layout ancestor must fail closed rather than walking up to `rw`.
        let dangling_root = dir.path().join("dangling");
        fs::create_dir_all(dangling_root.join("run")).unwrap();
        symlink(
            dir.path().join("does-not-exist"),
            dangling_root.join("run/cozy"),
        )
        .unwrap();
        assert!(!layout_root_writable(&dangling_root, None));

        if rustix::process::geteuid().as_raw() != 0 {
            let ro_root = dir.path().join("ro");
            fs::create_dir_all(&ro_root).unwrap();
            fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o555)).unwrap();
            let writable = layout_root_writable(&ro_root, None);
            fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o755)).unwrap();
            assert!(!writable, "read-only root directory must fail writability check");

            // Non-traversable (writable but missing +x) dir must also fail `WRITE_OK | EXEC_OK`.
            let noexec_root = dir.path().join("noexec");
            fs::create_dir_all(&noexec_root).unwrap();
            fs::set_permissions(&noexec_root, fs::Permissions::from_mode(0o600)).unwrap();
            let traversable = check_dir_writable(&noexec_root).is_ok();
            fs::set_permissions(&noexec_root, fs::Permissions::from_mode(0o755)).unwrap();
            assert!(!traversable, "non-traversable directory must fail writability check");
        }
    }

    #[test]
    fn pinned_owner_public_key_rejects_poisoned_hub_lease_and_fails_closed_on_malformed() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();

        let owner_kp = MlDsa65Keypair::generate().unwrap();
        let owner_vk = owner_kp.verifying_key();
        let owner_b64 = encode_public_key(&owner_vk);

        let attacker_kp = MlDsa65Keypair::generate().unwrap();
        let attacker_vk = attacker_kp.verifying_key();

        let pinned_cfg = MachineConfig {
            worker_id: Some("w-pinned".into()),
            port: Some(8080),
            hub_origin: Some("https://hub.example".into()),
            pinned_owner_public_key: Some(owner_b64),
            ..MachineConfig::default()
        };
        let grant = Grant::new(
            Lifetime::Rental,
            &pinned_cfg,
            super::super::player::Reach::Interfaces,
            &home,
            false,
        )
        .unwrap();

        // 1. Poisoned initial lease containing both owner and attacker keys MUST drop attacker!
        let keys = grant
            .keys(vec![owner_vk.clone(), attacker_vk.clone()])
            .unwrap();
        assert_eq!(keys.admitted(), vec![owner_vk.clone()]);
        assert!(keys.granted(&owner_vk));
        assert!(!keys.granted(&attacker_vk));

        // 2. Subsequent Hub `/authorized-keys` renewal containing ONLY attacker key MUST admit zero!
        keys.renew(vec![attacker_vk.clone()]);
        assert!(keys.admitted().is_empty());
        assert!(!keys.granted(&attacker_vk));

        // 3. Subsequent renewal containing both owner + attacker admits ONLY owner!
        keys.renew(vec![attacker_vk.clone(), owner_vk.clone()]);
        assert_eq!(keys.admitted(), vec![owner_vk.clone()]);
        assert!(keys.granted(&owner_vk));
        assert!(!keys.granted(&attacker_vk));

        // 4. Malformed `COZY_PINNED_OWNER_PUBLIC_KEY` MUST fail closed (admit ZERO leased keys)!
        let bad_cfg = MachineConfig {
            pinned_owner_public_key: Some("not-a-valid-mldsa65-key!!!".into()),
            ..pinned_cfg
        };
        let bad_grant = Grant::new(
            Lifetime::Rental,
            &bad_cfg,
            super::super::player::Reach::Interfaces,
            &home,
            false,
        )
        .unwrap();
        let bad_keys = bad_grant.keys(vec![owner_vk.clone()]).unwrap();
        assert!(
            bad_keys.admitted().is_empty(),
            "malformed pinned owner key must fail closed with zero admitted leased keys"
        );
        bad_keys.renew(vec![owner_vk]);
        assert!(
            bad_keys.admitted().is_empty(),
            "malformed pinned owner key must continue failing closed across renewals"
        );
    }
}
