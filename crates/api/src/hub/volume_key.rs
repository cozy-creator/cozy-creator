//! User-held 512-bit regional volume keys for portable Cozy encrypted volumes (Option #1).
//!
//! Owner decision (2026-12-27): Portable user-keyed regional volumes on Nebius Shared Filesystem
//! (Option #1 only). One per-(Hub, region) `volume_id` (`vol-<16 hex chars>`) and 512-bit
//! (64-byte) random symmetric key for `dm-crypt` `aes-xts-plain64` are generated using OS CSPRNG
//! (`aws-lc-rs`, zero ECC) and stored atomically at mode `0o600` under `~/.cozy/keys/volumes/`.
//!
//! Security invariants:
//! - Key bytes are zeroized on drop (`Zeroize`, `ZeroizeOnDrop`, `Zeroizing`).
//! - `fmt::Debug` unconditionally prints `"[REDACTED]"` for key material.
//! - Validation matches `cozy-hostd` byte-for-byte (`^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$` for
//!   `volume_id`; strictly 128 ASCII hex chars for the 512-bit key) and never echoes key bytes
//!   in error messages.
use std::fmt;
use std::io::Write as _;
use std::path::Path;

use aws_lc_rs::rand::{SecureRandom as _, SystemRandom};
use platform::paths::Home;
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::config::Origin;
use crate::error::{Error as Refusal, Kind};
use crate::hub::Error;

/// Byte length of the 512-bit `aes-xts-plain64` `dm-crypt` volume key.
pub const VOLUME_KEY_BYTES: usize = 64;
/// ASCII hex length of the 512-bit volume key.
pub const VOLUME_KEY_HEX_LEN: usize = VOLUME_KEY_BYTES * 2;
/// Default regional volume scope when no explicit region is requested.
pub const DEFAULT_VOLUME_REGION: &str = "default";

const VOLUME_KEY_FILE_VERSION: u32 = 1;

/// Validates a portable volume ID strictly against `cozy-hostd`'s
/// `^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$` contract.
pub fn validate_volume_id(vol_id: &str) -> Result<(), Refusal> {
    let bytes = vol_id.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= 63
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_');
    if !valid {
        return Err(Refusal::new(
            Kind::Validation,
            "volume_id_invalid",
            format!("Invalid volume_id {vol_id:?}: expected 1-63 ASCII alphanumeric, '-' or '_' characters starting with a letter or digit."),
        ));
    }
    Ok(())
}

/// Normalizes and validates an optional regional volume scope (empty / `None` -> `"default"`).
pub fn normalize_volume_region(region: Option<&str>) -> Result<String, Refusal> {
    let Some(raw) = region.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_VOLUME_REGION.to_owned());
    };
    let lower = raw.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let valid = bytes.len() <= 63
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_');
    if !valid {
        return Err(Refusal::new(
            Kind::Validation,
            "volume_region_invalid",
            format!("Invalid volume region {raw:?}: expected 1-63 ASCII letters, digits, '-' or '_'."),
        ));
    }
    Ok(lower)
}

/// Decodes a 128-character ASCII hex 512-bit volume key into zeroized memory.
/// NEVER echoes any portion of `key_hex` in returned errors.
pub fn decode_volume_key_hex(key_hex: &str) -> Result<Zeroizing<[u8; VOLUME_KEY_BYTES]>, Refusal> {
    let trimmed = key_hex.trim();
    if trimmed.len() != VOLUME_KEY_HEX_LEN {
        return Err(Refusal::new(
            Kind::Validation,
            "invalid_volume_key",
            format!(
                "Expected {VOLUME_KEY_HEX_LEN} hex characters (512-bit volume key), got {} characters.",
                trimmed.len()
            ),
        ));
    }
    let mut key = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
    hex::decode_to_slice(trimmed, &mut *key).map_err(|_| {
        Refusal::new(
            Kind::Validation,
            "invalid_volume_key",
            "Volume key must contain strictly valid ASCII hex characters.",
        )
    })?;
    Ok(key)
}

/// A persisted per-(Hub, region) user-held 512-bit regional volume key.
/// Zeroized in memory on drop and redacted in `Debug`.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct VolumeKey {
    #[zeroize(skip)]
    hub: String,
    #[zeroize(skip)]
    region: String,
    #[zeroize(skip)]
    volume_id: String,
    key: [u8; VOLUME_KEY_BYTES],
}

impl fmt::Debug for VolumeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VolumeKey")
            .field("hub", &self.hub)
            .field("region", &self.region)
            .field("volume_id", &self.volume_id)
            .field("key", &"[REDACTED]")
            .finish()
    }
}

#[derive(Deserialize, Serialize)]
struct KeptVolumeKey {
    version: u32,
    hub: String,
    region: String,
    volume_id: String,
    key_hex: String,
}

impl VolumeKey {
    /// Generates a fresh `(volume_id, 512-bit key)` pair using OS CSPRNG (`aws-lc-rs`).
    pub fn generate(hub: &Origin, region: Option<&str>) -> Result<Self, Error> {
        let region = normalize_volume_region(region)
            .map_err(|e| Error::Credential(e.into_inner().message))?;
        let rng = SystemRandom::new();
        let mut id_bytes = [0u8; 8];
        rng.fill(&mut id_bytes)
            .map_err(|_| Error::Credential("OS CSPRNG unavailable for volume_id".into()))?;
        let mut key = [0u8; VOLUME_KEY_BYTES];
        rng.fill(&mut key)
            .map_err(|_| Error::Credential("OS CSPRNG unavailable for volume key".into()))?;
        let volume_id = format!("vol-{}", hex::encode(id_bytes));
        Ok(Self {
            hub: hub.as_str().to_owned(),
            region,
            volume_id,
            key,
        })
    }

    pub fn hub(&self) -> &str {
        &self.hub
    }

    pub fn region(&self) -> &str {
        &self.region
    }

    pub fn volume_id(&self) -> &str {
        &self.volume_id
    }

    /// Encodes the 512-bit key as 128 lowercase ASCII hex chars wrapped in `Zeroizing`.
    pub fn key_hex(&self) -> Zeroizing<String> {
        Zeroizing::new(hex::encode(self.key))
    }

    /// Loads the persisted per-(Hub, region) volume key if present, or atomically creates and
    /// persists a new `0o600` key file without ever clobbering a concurrent creator's file.
    pub fn load_or_create(home: &Home, hub: &Origin, region: Option<&str>) -> Result<Self, Error> {
        let region = normalize_volume_region(region)
            .map_err(|e| Error::Credential(e.into_inner().message))?;
        let path = hub.volume_key(home, &region);
        match Self::load_if_exists(&path, hub, Some(&region))? {
            Some(existing) => Ok(existing),
            None => {
                let fresh = Self::generate(hub, Some(&region))?;
                match fresh.save_new(&path)? {
                    true => Ok(fresh),
                    // A concurrent caller created the file first; load the authoritative winner.
                    false => Self::load(&path, hub, Some(&region)),
                }
            }
        }
    }

    /// Loads an existing per-(Hub, region) volume key from disk without creating one.
    pub fn load_for_hub_region(
        home: &Home,
        hub: &Origin,
        region: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        let region = normalize_volume_region(region)
            .map_err(|e| Error::Credential(e.into_inner().message))?;
        let path = hub.volume_key(home, &region);
        Self::load_if_exists(&path, hub, Some(&region))
    }

    /// Scans `~/.cozy/keys/volumes/` to locate the persisted key matching `(hub, volume_id)`.
    pub fn find_by_volume_id(
        home: &Home,
        hub: &Origin,
        volume_id: &str,
    ) -> Result<Option<Self>, Error> {
        validate_volume_id(volume_id).map_err(|e| Error::Credential(e.into_inner().message))?;
        let dir = home.volumes_dir();
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Credential(format!("{}: {e}", dir.display()))),
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Ok(loaded) = Self::load(&path, hub, None)
                && loaded.volume_id == volume_id
            {
                return Ok(Some(loaded));
            }
        }
        Ok(None)
    }

    fn load_if_exists(
        path: &Path,
        expected_hub: &Origin,
        expected_region: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        let raw = match std::fs::read(path) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Credential(format!("{}: {e}", path.display()))),
        };
        Self::parse_bytes(&raw, &path.display().to_string(), expected_hub, expected_region)
            .map(Some)
    }

    fn load(
        path: &Path,
        expected_hub: &Origin,
        expected_region: Option<&str>,
    ) -> Result<Self, Error> {
        let raw = Zeroizing::new(
            std::fs::read(path)
                .map_err(|e| Error::Credential(format!("{}: {e}", path.display())))?,
        );
        Self::parse_bytes(&raw, &path.display().to_string(), expected_hub, expected_region)
    }

    fn parse_bytes(
        raw: &[u8],
        what: &str,
        expected_hub: &Origin,
        expected_region: Option<&str>,
    ) -> Result<Self, Error> {
        let mut kept: KeptVolumeKey = serde_json::from_slice(raw)
            .map_err(|e| Error::Credential(format!("{what}: invalid volume key file ({e})")))?;
        let decoded = decode_volume_key_hex(&kept.key_hex);
        kept.key_hex.zeroize();
        let key = decoded.map_err(|e| Error::Credential(format!("{what}: {}", e.message)))?;
        if kept.version != VOLUME_KEY_FILE_VERSION {
            return Err(Error::Credential(format!(
                "{what}: unsupported volume key file version {}",
                kept.version
            )));
        }
        if kept.hub != expected_hub.as_str() {
            return Err(Error::Credential(format!(
                "{what}: volume key belongs to another Hub"
            )));
        }
        let region = normalize_volume_region(Some(&kept.region))
            .map_err(|e| Error::Credential(format!("{what}: {}", e.message)))?;
        if let Some(want_region) = expected_region
            && region != want_region
        {
            return Err(Error::Credential(format!(
                "{what}: volume key region {region:?} does not match expected {want_region:?}"
            )));
        }
        validate_volume_id(&kept.volume_id)
            .map_err(|e| Error::Credential(format!("{what}: {}", e.message)))?;
        Ok(Self {
            hub: kept.hub,
            region,
            volume_id: kept.volume_id,
            key: *key,
        })
    }

    fn document(&self) -> Zeroizing<Vec<u8>> {
        let mut kept = KeptVolumeKey {
            version: VOLUME_KEY_FILE_VERSION,
            hub: self.hub.clone(),
            region: self.region.clone(),
            volume_id: self.volume_id.clone(),
            key_hex: hex::encode(self.key),
        };
        let bytes = Zeroizing::new(serde_json::to_vec(&kept).expect("volume key serializes"));
        kept.key_hex.zeroize();
        bytes
    }

    /// Atomically persists this key at `path` (mode `0o600`) ONLY if `path` does not already exist.
    /// Returns `Ok(true)` if written, or `Ok(false)` if another writer already created `path`.
    fn save_new(&self, path: &Path) -> Result<bool, Error> {
        let fail = |e: &dyn fmt::Display| Error::Credential(format!("{}: {e}", path.display()));
        let dir = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        platform::durable::private_dir(dir).map_err(|e| fail(&e))?;

        let mut nonce = [0u8; 16];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| Error::Credential("OS CSPRNG unavailable".into()))?;
        let staged = dir.join(format!(".vol-{}.tmp", hex::encode(nonce)));

        struct RemoveOnDrop<'a>(&'a Path);
        impl Drop for RemoveOnDrop<'_> {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(self.0);
            }
        }
        let _cleanup = RemoveOnDrop(&staged);

        let doc = self.document();
        let mut file = platform::durable::create_private_new(&staged).map_err(|e| fail(&e))?;
        file.write_all(&doc).map_err(|e| fail(&e))?;
        file.sync_all().map_err(|e| fail(&e))?;
        drop(file);

        match std::fs::hard_link(&staged, path) {
            Ok(()) => {
                platform::durable::sync_dir(dir).map_err(|e| fail(&e))?;
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(_) => {
                // Fallback for filesystems without hard links: exclusive 0600 create directly.
                match platform::durable::create_private_new(path) {
                    Ok(mut direct) => {
                        direct.write_all(&doc).map_err(|e| fail(&e))?;
                        direct.sync_all().map_err(|e| fail(&e))?;
                        platform::durable::sync_dir(dir).map_err(|e| fail(&e))?;
                        Ok(true)
                    }
                    Err(
                        platform::Error::Io { source, .. } | platform::Error::Os { source, .. },
                    ) if source.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
                    Err(e) => Err(fail(&e)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_key_persists_0600_reloads_idempotently_and_isolates_hub_region() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::at(dir.path());
        let hub_a = Origin::parse("https://hub-a.example.test").unwrap();
        let hub_b = Origin::parse("https://hub-b.example.test").unwrap();

        let k1 = VolumeKey::load_or_create(&home, &hub_a, Some("US-Central1")).unwrap();
        assert!(k1.volume_id().starts_with("vol-"));
        assert_eq!(k1.volume_id().len(), 4 + 16);
        assert_eq!(k1.region(), "us-central1");
        assert_eq!(k1.key_hex().len(), VOLUME_KEY_HEX_LEN);
        validate_volume_id(k1.volume_id()).unwrap();

        // Reload returns exact same volume_id + 64-byte key.
        let k1_again = VolumeKey::load_or_create(&home, &hub_a, Some("us-central1")).unwrap();
        assert_eq!(k1.volume_id(), k1_again.volume_id());
        assert_eq!(*k1.key_hex(), *k1_again.key_hex());

        // File permissions strictly 0600 on Unix.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let path = hub_a.volume_key(&home, "us-central1");
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "volume key file must be mode 0600, got {mode:o}");
        }

        // Different region & different Hub produce distinct keys & volume IDs.
        let k_eu = VolumeKey::load_or_create(&home, &hub_a, Some("eu-north1")).unwrap();
        assert_ne!(k1.volume_id(), k_eu.volume_id());
        assert_ne!(*k1.key_hex(), *k_eu.key_hex());

        let k_hub_b = VolumeKey::load_or_create(&home, &hub_b, Some("us-central1")).unwrap();
        assert_ne!(k1.volume_id(), k_hub_b.volume_id());
        assert_ne!(*k1.key_hex(), *k_hub_b.key_hex());

        // Lookup by volume_id locates the exact matching regional key.
        let found = VolumeKey::find_by_volume_id(&home, &hub_a, k_eu.volume_id())
            .unwrap()
            .expect("must find eu-north1 key by volume_id");
        assert_eq!(found.region(), "eu-north1");
        assert_eq!(*found.key_hex(), *k_eu.key_hex());
        assert!(
            VolumeKey::find_by_volume_id(&home, &hub_b, k_eu.volume_id())
                .unwrap()
                .is_none(),
            "key for hub_a must not be returned for hub_b"
        );
    }

    #[test]
    fn volume_key_debug_redacts_and_validation_rejects_without_echoing_secret() {
        let hub = Origin::parse("https://hub.example.test").unwrap();
        let key = VolumeKey::generate(&hub, None).unwrap();
        let hex = key.key_hex();
        let dbg = format!("{key:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&hex[..16]), "Debug output leaked volume key prefix!");

        let secret_fragment = "deadbeefcafebabe0123456789abcdef";
        for bad in [
            "",
            secret_fragment,
            &format!("{secret_fragment}{}", "z".repeat(128 - secret_fragment.len())),
            &"a".repeat(127),
            &"a".repeat(129),
        ] {
            let err = decode_volume_key_hex(bad).unwrap_err();
            assert_eq!(err.code, "invalid_volume_key");
            assert!(
                !err.message.contains(secret_fragment),
                "error leaked secret fragment: {}",
                err.message
            );
        }

        for bad_id in ["", "-bad", "_bad", "../escape", "a/b", "with space", &"a".repeat(64)] {
            assert!(validate_volume_id(bad_id).is_err(), "must reject {bad_id:?}");
        }
    }
}
