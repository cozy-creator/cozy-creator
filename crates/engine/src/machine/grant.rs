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
    /// The pod's own provider credential, which ends it when the Hub cannot. Never read from the
    /// environment here: [`super::provider::ProviderSelf::take`] keeps it from everything else.
    pub provider: Option<super::provider::ProviderSelf>,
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
}
impl Layout {
    pub(crate) fn new(root: &Path, store: Option<PathBuf>) -> Self {
        Self {
            root: root.into(),
            bootstrap: root.join("run/cozy/bootstrap"),
            state: root.join("var/lib/cozy/machine"),
            store: store.unwrap_or_else(|| root.join(STORE)),
            cache: None,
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

impl Grant {
    pub(crate) fn new(lifetime: Lifetime, raw: &MachineConfig, webrtc_reach: super::player::Reach, home: &Home, dev: bool) -> io::Result<Self> {
        fn get(text: &Option<String>) -> Option<&str> {
            text.as_deref().filter(|v| !v.is_empty())
        }
        let rental = lifetime == Lifetime::Rental;
        let root = match (&raw.root, rental) {
            (None, true) => PathBuf::from("/"),
            _ => raw.root(home),
        };
        clean_absolute(&root, "machine.root")?;
        for (path, name) in [(&raw.store, "machine.store"), (&raw.cache, "machine.cache")] {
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
            layout: Layout { cache: raw.cache.clone(), ..Layout::new(&root, store) },
            listen_host,
            configured_listen_host,
            worker_id,
            worker_port,
            webrtc_port,
            webrtc_reach,
            hub,
            developer_key: rental.then(|| get(&raw.ssh_public_key).map(str::to_owned)).flatten(),
            provider: None,
            idle_ms,
            home: home.clone(),
        })
    }

    /// The keys this machine admits: on a rental the Hub's lease (`leased`, as last kept, replaced
    /// at each answer) and its home's, read again when a signer is unknown: a pod's own shell and
    /// the controllers it authorizes use it as a laptop's do.
    pub(crate) fn keys(&self, leased: Vec<MlDsa65VerifyingKey>) -> io::Result<crate::api::auth::Keys> {
        let (home, stamped) = (self.home.clone(), self.home.clone());
        let owner = self.home.clone();
        let keys = crate::api::auth::Keys::read(
            leased,
            move || home_keys_with_tiers(&home),
            move || home_stamp(&stamped),
        )?;
        Ok(keys.with_home_owner(move || home_owner(&owner).ok().flatten()))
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
}
