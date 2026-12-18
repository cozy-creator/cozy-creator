//! In-memory single-use, TTL-bounded home-farm pairing store (`POST /v1/pair/offer` and
//! `POST /v1/pair/claim`).
//!
//! Offers live strictly in memory (never written to disk), expire by monotonic [`Instant`],
//! use constant-time secret comparison, invalidate after [`MAX_FAILED_ATTEMPTS`] failed claim
//! attempts, and are consumed atomically upon valid ML-DSA-65 proof of possession.
use std::{
    collections::VecDeque,
    io,
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use api::{
    error::Error,
    ids::Digest,
    machine::{
        capability::ML_DSA_65_ALG,
        order_peer_addresses,
        pair::{
            decode_secret, encode_public_key, encode_secret, verify_claim, DEFAULT_TTL_SECS,
            MAX_TTL_SECS,
        },
        PairClaimRequest, PairOfferRequest, PairOfferResponse, PairingToken, PeerTier,
    },
};
use platform::paths::Home;
use sha2::{Digest as _, Sha256};

use crate::{
    api::auth::Keys,
    machine::grant::{parse_peer_entry, peer_entries, write_peer_entries, PeerEntry},
};

/// Maximum number of concurrent active pairing offers held in memory.
pub(crate) const MAX_ACTIVE_OFFERS: usize = 16;

/// Failed claim attempts before an active offer is invalidated.
pub(crate) const MAX_FAILED_ATTEMPTS: u32 = 5;

/// Bounded history of recently expired offer secret hashes so expired claims answer `410 pair_expired`.
const RECENT_EXPIRED_LIMIT: usize = 64;

struct PairingOffer {
    secret: [u8; 32],
    tier: PeerTier,
    expires_at: Instant,
    expires_at_ms: i64,
    failed_attempts: u32,
}

#[derive(Default)]
struct StoreState {
    active: Vec<PairingOffer>,
    expired: VecDeque<[u8; 32]>,
}

impl StoreState {
    fn prune(&mut self, now: Instant) {
        let mut kept = Vec::with_capacity(self.active.len());
        for offer in self.active.drain(..) {
            if offer.expires_at <= now {
                let hash: [u8; 32] = Sha256::digest(offer.secret).into();
                self.expired.push_back(hash);
                while self.expired.len() > RECENT_EXPIRED_LIMIT {
                    self.expired.pop_front();
                }
            } else if offer.failed_attempts < MAX_FAILED_ATTEMPTS {
                kept.push(offer);
            }
        }
        self.active = kept;
    }
}

/// Why a `POST /v1/pair/claim` request was refused.
#[derive(Debug)]
pub(crate) enum ClaimError {
    /// Unknown/mismatched secret, malformed input, invalid ML-DSA-65 signature, or invalidated offer.
    Invalid,
    /// The secret matched a recently expired offer (`410 pair_expired`).
    Expired,
    /// Persisting the authorized peer into `keys/peers.json` failed.
    Io(io::Error),
}

/// Thread-safe in-memory pairing offer registry and `peers.json` write serializer.
#[derive(Default)]
pub(crate) struct PairingStore {
    state: Mutex<StoreState>,
    peers_lock: Mutex<()>,
}

/// Validates a pairing offer request's tier and TTL, returning the effective TTL in seconds.
pub(crate) fn validate_offer_request(req: &PairOfferRequest) -> Result<u64, Error> {
    if !req.tier.is_known() {
        return Err(Error::validation(
            "pair_tier_invalid",
            "peer trust tier must be compute or vault_peer",
        ));
    }
    let ttl = req.ttl_secs.unwrap_or(DEFAULT_TTL_SECS);
    if ttl == 0 || ttl > MAX_TTL_SECS {
        return Err(Error::validation(
            "pair_ttl_invalid",
            format!("pairing TTL must be between 1 and {MAX_TTL_SECS} seconds"),
        ));
    }
    Ok(ttl)
}

impl PairingStore {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Whether at least one unexpired pairing offer is currently active.
    pub(crate) fn has_active(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.prune(Instant::now());
        !state.active.is_empty()
    }

    /// Unix timestamp in ms when the latest currently active pairing offer expires, if any.
    pub(crate) fn open_until_ms(&self) -> Option<i64> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.prune(Instant::now());
        state.active.iter().map(|offer| offer.expires_at_ms).max()
    }

    /// Removes the peer matching `public_key` (`VerifiedActor::public_key`, 32-byte SHA-256
    /// actor key of its FIPS 204 `ML-DSA-65` verifying key) from `keys/peers.json` and reloads `keys`.
    pub(crate) fn remove_peer_by_key(
        &self,
        public_key: &[u8; 32],
        home: &Home,
        keys: &Keys,
    ) -> io::Result<bool> {
        let target = base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, public_key);
        let _guard = self.peers_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut entries = peer_entries(home)?;
        let before = entries.len();
        entries.retain(|entry| {
            entry.public_key.trim() != target
                && parse_peer_entry(entry)
                    .ok()
                    .map(|v| v.actor_bytes())
                    != Some(*public_key)
        });
        let changed = entries.len() != before;
        if changed {
            write_peer_entries(home, &entries)?;
            keys.reload();
        }
        Ok(changed)
    }

    /// Removes any peer matching `target` (by name, case-insensitively, or by base64url public key)
    /// from `keys/peers.json` and reloads `keys` so open streams terminate immediately.
    pub(crate) fn remove_peer_by_name_or_key(
        &self,
        target: &str,
        home: &Home,
        keys: &Keys,
    ) -> io::Result<bool> {
        let wanted = target.trim();
        let _guard = self.peers_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut entries = peer_entries(home)?;
        let before = entries.len();
        entries.retain(|entry| {
            !entry.name.eq_ignore_ascii_case(wanted) && entry.public_key.trim() != wanted
        });
        let changed = entries.len() != before;
        if changed {
            write_peer_entries(home, &entries)?;
            keys.reload();
        }
        Ok(changed)
    }

    /// Mints a new single-use pairing offer and returns the encoded `cozy-pair://v1/...` response.
    pub(crate) fn create_offer(
        &self,
        req: &PairOfferRequest,
        worker_id: &str,
        fingerprint: &Digest,
        addresses: Vec<String>,
    ) -> Result<PairOfferResponse, Error> {
        self.create_offer_at(req, worker_id, fingerprint, addresses, Instant::now())
    }

    pub(crate) fn create_offer_at(
        &self,
        req: &PairOfferRequest,
        worker_id: &str,
        fingerprint: &Digest,
        addresses: Vec<String>,
        now: Instant,
    ) -> Result<PairOfferResponse, Error> {
        let ttl_secs = validate_offer_request(req)?;
        let addresses = order_peer_addresses(addresses);
        if addresses.is_empty() {
            return Err(Error::unavailable(
                "pair_no_reach_address",
                "this machine has no reachable LAN or Tailscale address to share",
            ));
        }

        let mut secret = [0u8; 32];
        getrandom::fill(&mut secret).map_err(|e| {
            Error::internal(
                "pair_random_failed",
                format!("OS randomness unavailable: {e}"),
            )
        })?;

        let expires_at = now + Duration::from_secs(ttl_secs);
        let expires_at_ms = unix_now_ms().saturating_add((ttl_secs as i64).saturating_mul(1000));
        let suggested_name = req
            .machine_name
            .as_deref()
            .map(sanitize_device_name)
            .filter(|name| !name.is_empty())
            .or_else(fallback_host_name);

        let token_payload = PairingToken {
            addrs: addresses.clone(),
            fp: *fingerprint,
            worker_id: worker_id.to_owned(),
            secret: encode_secret(&secret),
            tier: req.tier,
            name: suggested_name,
            expires_at_ms,
        };
        let token = token_payload
            .encode()
            .map_err(|e| Error::internal("pair_token_encode_failed", e.to_string()))?;

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.prune(now);
        if state.active.len() >= MAX_ACTIVE_OFFERS {
            return Err(Error::conflict(
                "pair_offers_full",
                format!("at most {MAX_ACTIVE_OFFERS} active pairing offers may exist at once"),
            ));
        }
        state.active.push(PairingOffer {
            secret,
            tier: req.tier,
            expires_at,
            expires_at_ms,
            failed_attempts: 0,
        });

        Ok(PairOfferResponse {
            token,
            expires_at_ms,
            tier: req.tier,
            addresses,
            fingerprint: *fingerprint,
            worker_id: worker_id.to_owned(),
        })
    }

    /// Redeems a single-use pairing offer, verifies ML-DSA-65 proof of key possession bound to
    /// `worker_id`, `fingerprint`, and `secret`, atomically persists the peer to
    /// `~/.cozy/keys/peers.json`, and reloads `keys`.
    pub(crate) fn claim(
        &self,
        req: &PairClaimRequest,
        worker_id: &str,
        fingerprint: &Digest,
        home: &Home,
        keys: &Keys,
    ) -> Result<PeerTier, ClaimError> {
        self.claim_at(req, worker_id, fingerprint, home, keys, Instant::now())
    }

    pub(crate) fn claim_at(
        &self,
        req: &PairClaimRequest,
        worker_id: &str,
        fingerprint: &Digest,
        home: &Home,
        keys: &Keys,
        now: Instant,
    ) -> Result<PeerTier, ClaimError> {
        let secret_bytes = match decode_secret(&req.secret) {
            Ok(bytes) => bytes,
            Err(_) => return Err(ClaimError::Invalid),
        };

        // Lock peers_lock before state so persisting `peers.json` happens BEFORE the offer leaves
        // `state.active`. That eliminates any window where neither `authorized(home)` nor
        // `pairing.has_active()` holds (which could otherwise race with listener teardown).
        let _peers_guard = self.peers_lock.lock().unwrap_or_else(|e| e.into_inner());
        let offer_tier = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.prune(now);

            let mut matched_idx: Option<usize> = None;
            for (idx, offer) in state.active.iter().enumerate() {
                if ct_eq_32(&offer.secret, &secret_bytes) {
                    matched_idx = Some(idx);
                }
            }

            let idx = match matched_idx {
                Some(idx) => idx,
                None => {
                    let secret_hash: [u8; 32] = Sha256::digest(secret_bytes).into();
                    let mut was_expired = false;
                    for expired_hash in &state.expired {
                        if ct_eq_32(expired_hash, &secret_hash) {
                            was_expired = true;
                        }
                    }
                    if was_expired {
                        return Err(ClaimError::Expired);
                    }
                    return Err(ClaimError::Invalid);
                }
            };

            let verifier = match verify_claim(
                &req.public_key,
                &req.signature,
                worker_id,
                fingerprint,
                &secret_bytes,
            ) {
                Ok(v) => v,
                Err(_) => {
                    state.active[idx].failed_attempts =
                        state.active[idx].failed_attempts.saturating_add(1);
                    if state.active[idx].failed_attempts >= MAX_FAILED_ATTEMPTS {
                        state.active.remove(idx);
                    }
                    return Err(ClaimError::Invalid);
                }
            };

            let offer_tier = state.active[idx].tier;
            let canonical_key = encode_public_key(&verifier);
            let device_name = sanitize_device_name(&req.device_name);
            let added_at_ms = unix_now_ms();

            let mut entries = peer_entries(home).map_err(ClaimError::Io)?;
            let new_entry = PeerEntry {
                public_key: canonical_key.clone(),
                alg: Some(ML_DSA_65_ALG.to_owned()),
                name: device_name,
                tier: offer_tier,
                added_at_ms,
            };
            let existing = entries.iter_mut().find(|entry| {
                entry.public_key.trim() == canonical_key
                    || parse_peer_entry(entry).ok().as_ref() == Some(&verifier)
            });
            match existing {
                Some(entry) => *entry = new_entry,
                None => entries.push(new_entry),
            }
            write_peer_entries(home, &entries).map_err(ClaimError::Io)?;
            // Single-use: consume the offer only after `peers.json` is durably on disk.
            state.active.remove(idx);
            keys.reload();
            offer_tier
        };

        Ok(offer_tier)
    }
}

/// Constant-time 32-byte equality comparison (never short-circuits).
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter()
        .zip(b.iter())
        .fold(0u8, |diff, (&x, &y)| diff | (x ^ y))
        == 0
}

fn sanitize_device_name(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(64)
        .collect()
}

fn fallback_host_name() -> Option<String> {
    for path in ["/proc/sys/kernel/hostname", "/etc/hostname"] {
        if let Ok(text) = std::fs::read_to_string(path) {
            let cleaned = sanitize_device_name(&text);
            if !cleaned.is_empty() {
                return Some(cleaned);
            }
        }
    }
    for var in ["HOSTNAME", "COMPUTERNAME"] {
        if let Ok(val) = std::env::var(var) {
            let cleaned = sanitize_device_name(&val);
            if !cleaned.is_empty() {
                return Some(cleaned);
            }
        }
    }
    None
}

fn unix_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::grant::{home_keys_with_tiers, peers_file};
    use api::machine::{
        capability::MlDsa65Keypair,
        pair::{encode_public_key, sign_claim},
    };
    use std::fs;

    fn test_home_and_keys() -> (tempfile::TempDir, Home, Keys) {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        fs::create_dir_all(home.keys()).unwrap();
        let home_source = home.clone();
        let home_stamp = home.clone();
        let keys = Keys::read(
            vec![],
            move || home_keys_with_tiers(&home_source),
            move || {
                let at = |path: std::path::PathBuf| {
                    fs::metadata(path)
                        .map(|meta| (meta.len(), meta.modified().ok()))
                        .unwrap_or((0, None))
                };
                [
                    at(home_stamp.keys().join("owner.pem")),
                    at(peers_file(&home_stamp)),
                ]
            },
        )
        .unwrap();
        (dir, home, keys)
    }

    #[test]
    fn single_use_offer_claim_persists_peers_json_and_reloads_keys() {
        let (_dir, home, keys) = test_home_and_keys();
        let store = PairingStore::new();
        let fp = Digest::of(b"test-machine-cert");
        let now = Instant::now();

        let offer = store
            .create_offer_at(
                &PairOfferRequest {
                    tier: PeerTier::VaultPeer,
                    ttl_secs: Some(300),
                    machine_name: Some("workstation".into()),
                },
                "local",
                &fp,
                vec!["192.168.1.50:8443".into(), "100.88.12.34:8443".into()],
                now,
            )
            .unwrap();
        assert!(store.has_active());

        let parsed = PairingToken::decode(&offer.token).unwrap();
        let secret_bytes = parsed.secret_bytes().unwrap();
        assert_eq!(parsed.fp, fp);
        assert_eq!(parsed.tier, PeerTier::VaultPeer);
        assert_eq!(parsed.name.as_deref(), Some("workstation"));

        let peer_key = MlDsa65Keypair::from_seed(&[11u8; 32]).unwrap();
        let peer_pub = encode_public_key(&peer_key.verifying_key());
        let sig = sign_claim(&peer_key, "local", &fp, &secret_bytes);

        let claim = PairClaimRequest {
            secret: parsed.secret.clone(),
            public_key: peer_pub.clone(),
            device_name: "macbook-pro".into(),
            signature: sig,
        };

        // First claim succeeds, consumes the offer, persists peers.json, and reloads Keys.
        let tier = store
            .claim_at(
                &claim,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(tier, PeerTier::VaultPeer);
        assert!(!store.has_active());
        assert_eq!(keys.tier_for(&peer_pub), Some(PeerTier::VaultPeer));
        assert!(keys.admitted().contains(&peer_key.verifying_key()));

        let persisted = peer_entries(&home).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].public_key, peer_pub);
        assert_eq!(persisted[0].name, "macbook-pro");
        assert_eq!(persisted[0].tier, PeerTier::VaultPeer);

        // Replay of the exact same claim must fail closed (`Invalid`).
        assert!(matches!(
            store.claim_at(
                &claim,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(6)
            ),
            Err(ClaimError::Invalid)
        ));
    }

    #[test]
    fn expired_offer_returns_expired_and_never_persists_peer() {
        let (_dir, home, keys) = test_home_and_keys();
        let store = PairingStore::new();
        let fp = Digest::of(b"cert-exp");
        let now = Instant::now();

        let offer = store
            .create_offer_at(
                &PairOfferRequest {
                    tier: PeerTier::Compute,
                    ttl_secs: Some(60),
                    machine_name: None,
                },
                "local",
                &fp,
                vec!["192.168.1.20:8443".into()],
                now,
            )
            .unwrap();
        let parsed = PairingToken::decode(&offer.token).unwrap();
        let secret_bytes = parsed.secret_bytes().unwrap();

        let peer_key = MlDsa65Keypair::from_seed(&[12u8; 32]).unwrap();
        let peer_pub = encode_public_key(&peer_key.verifying_key());
        let claim = PairClaimRequest {
            secret: parsed.secret,
            public_key: peer_pub.clone(),
            device_name: "late-laptop".into(),
            signature: sign_claim(&peer_key, "local", &fp, &secret_bytes),
        };

        assert!(matches!(
            store.claim_at(
                &claim,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(61)
            ),
            Err(ClaimError::Expired)
        ));
        assert_eq!(keys.tier_for(&peer_pub), None);
        assert!(peer_entries(&home).unwrap().is_empty());
    }

    #[test]
    fn unknown_secrets_do_not_dos_active_offers_and_five_bad_sigs_invalidate_only_matched_offer() {
        let (_dir, home, keys) = test_home_and_keys();
        let store = PairingStore::new();
        let fp = Digest::of(b"cert-real");
        let wrong_fp = Digest::of(b"cert-mitm");
        let now = Instant::now();

        let offer_a = store
            .create_offer_at(
                &PairOfferRequest {
                    tier: PeerTier::Compute,
                    ttl_secs: Some(300),
                    machine_name: None,
                },
                "local",
                &fp,
                vec!["192.168.1.30:8443".into()],
                now,
            )
            .unwrap();
        let offer_b = store
            .create_offer_at(
                &PairOfferRequest {
                    tier: PeerTier::VaultPeer,
                    ttl_secs: Some(300),
                    machine_name: None,
                },
                "local",
                &fp,
                vec!["192.168.1.30:8443".into()],
                now,
            )
            .unwrap();
        let parsed_a = PairingToken::decode(&offer_a.token).unwrap();
        let secret_a = parsed_a.secret_bytes().unwrap();
        let parsed_b = PairingToken::decode(&offer_b.token).unwrap();
        let secret_b = parsed_b.secret_bytes().unwrap();

        let peer_key = MlDsa65Keypair::from_seed(&[13u8; 32]).unwrap();
        let peer_pub = encode_public_key(&peer_key.verifying_key());

        // Sending >= 5 malformed or unknown secrets must NOT invalidate active offers.
        let malformed_claim = PairClaimRequest {
            secret: "not-valid-secret!!!".into(),
            public_key: peer_pub.clone(),
            device_name: "dos-probe".into(),
            signature: "bad".into(),
        };
        let unknown_secret_claim = PairClaimRequest {
            secret: encode_secret(&[0xFFu8; 32]),
            public_key: peer_pub.clone(),
            device_name: "dos-probe".into(),
            signature: sign_claim(&peer_key, "local", &fp, &[0xFFu8; 32]),
        };
        for _ in 0..6 {
            assert!(matches!(
                store.claim_at(
                    &malformed_claim,
                    "local",
                    &fp,
                    &home,
                    &keys,
                    now + Duration::from_secs(1)
                ),
                Err(ClaimError::Invalid)
            ));
            assert!(matches!(
                store.claim_at(
                    &unknown_secret_claim,
                    "local",
                    &fp,
                    &home,
                    &keys,
                    now + Duration::from_secs(1)
                ),
                Err(ClaimError::Invalid)
            ));
        }
        assert!(store.has_active());

        // 5 bad-signature attempts matching offer A's secret invalidate offer A only.
        let bad_fp_claim = PairClaimRequest {
            secret: parsed_a.secret.clone(),
            public_key: peer_pub.clone(),
            device_name: "attacker".into(),
            signature: sign_claim(&peer_key, "local", &wrong_fp, &secret_a),
        };
        for _ in 0..MAX_FAILED_ATTEMPTS {
            assert!(matches!(
                store.claim_at(
                    &bad_fp_claim,
                    "local",
                    &fp,
                    &home,
                    &keys,
                    now + Duration::from_secs(2)
                ),
                Err(ClaimError::Invalid)
            ));
        }

        // Even a valid claim for offer A now fails because offer A was invalidated after 5 bad sigs.
        let valid_claim_a = PairClaimRequest {
            secret: parsed_a.secret,
            public_key: peer_pub.clone(),
            device_name: "legit-a".into(),
            signature: sign_claim(&peer_key, "local", &fp, &secret_a),
        };
        assert!(matches!(
            store.claim_at(
                &valid_claim_a,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(3)
            ),
            Err(ClaimError::Invalid)
        ));
        assert_eq!(keys.tier_for(&peer_pub), None);

        // Offer B was unaffected by either the unknown-secret probes or offer A's bad signatures.
        let valid_claim_b = PairClaimRequest {
            secret: parsed_b.secret,
            public_key: peer_pub.clone(),
            device_name: "legit-b".into(),
            signature: sign_claim(&peer_key, "local", &fp, &secret_b),
        };
        let tier = store
            .claim_at(
                &valid_claim_b,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(4),
            )
            .unwrap();
        assert_eq!(tier, PeerTier::VaultPeer);
        assert_eq!(keys.tier_for(&peer_pub), Some(PeerTier::VaultPeer));
    }

    #[test]
    fn max_active_offers_cap_is_enforced() {
        let store = PairingStore::new();
        let fp = Digest::of(b"cert-cap");
        let now = Instant::now();
        let req = PairOfferRequest {
            tier: PeerTier::Compute,
            ttl_secs: Some(300),
            machine_name: None,
        };
        for _ in 0..MAX_ACTIVE_OFFERS {
            store
                .create_offer_at(&req, "local", &fp, vec!["192.168.1.40:8443".into()], now)
                .unwrap();
        }
        let err = store
            .create_offer_at(&req, "local", &fp, vec!["192.168.1.40:8443".into()], now)
            .unwrap_err();
        assert_eq!(err.code, "pair_offers_full");
    }

    #[test]
    fn mldsa65_pair_claim_persists_alg_mldsa65_and_admits_verifier() {
        let (_dir, home, keys) = test_home_and_keys();
        let store = PairingStore::new();
        let fp = Digest::of(b"test-machine-cert-pq");
        let now = Instant::now();

        let offer = store
            .create_offer_at(
                &PairOfferRequest {
                    tier: PeerTier::VaultPeer,
                    ttl_secs: Some(300),
                    machine_name: Some("pq-box".into()),
                },
                "local",
                &fp,
                vec!["192.168.1.60:8443".into()],
                now,
            )
            .unwrap();
        let parsed = PairingToken::decode(&offer.token).unwrap();
        let secret_bytes = parsed.secret_bytes().unwrap();

        let kp = MlDsa65Keypair::from_seed(&[0x61u8; 32]).unwrap();
        let peer_pub = encode_public_key(&kp.verifying_key());
        let sig = sign_claim(&kp, "local", &fp, &secret_bytes);

        let claim = PairClaimRequest {
            secret: parsed.secret.clone(),
            public_key: peer_pub.clone(),
            device_name: "pq-laptop".into(),
            signature: sig,
        };

        let tier = store
            .claim_at(
                &claim,
                "local",
                &fp,
                &home,
                &keys,
                now + Duration::from_secs(2),
            )
            .unwrap();
        assert_eq!(tier, PeerTier::VaultPeer);
        assert_eq!(keys.tier_for(&peer_pub), Some(PeerTier::VaultPeer));
        assert_eq!(
            keys.tier_for_actor(&kp.verifying_key().actor_bytes()),
            Some(PeerTier::VaultPeer)
        );
        assert!(keys.admitted().contains(&kp.verifying_key()));

        let persisted = peer_entries(&home).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].alg.as_deref(), Some(ML_DSA_65_ALG));
        assert_eq!(persisted[0].public_key, peer_pub);
        assert_eq!(persisted[0].name, "pq-laptop");
        assert_eq!(persisted[0].tier, PeerTier::VaultPeer);

        // Self-leave by actor_bytes removes the ML-DSA-65 peer cleanly.
        assert!(store
            .remove_peer_by_key(&kp.verifying_key().actor_bytes(), &home, &keys)
            .unwrap());
        assert!(peer_entries(&home).unwrap().is_empty());
        assert_eq!(keys.tier_for(&peer_pub), None);
    }
}
