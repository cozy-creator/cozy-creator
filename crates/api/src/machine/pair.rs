//! One-command home-farm pairing wire contract: single-use `cozy-pair://v1/...` tokens,
//! offer/claim request & response envelopes, and pure FIPS 204 `ML-DSA-65` claim proof of
//! possession bound to `worker_id`, pinned TLS leaf `fingerprint`, and the pairing `secret`.
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};

use super::capability::{
    ML_DSA_65_PUBLIC_KEY_BYTES, ML_DSA_65_SIGNATURE_BYTES, MlDsa65Keypair, MlDsa65VerifyingKey,
};
use crate::{ids::Digest, node_status::PeerTier};

/// URI prefix for single-use pairing tokens (`cozy-pair://v1/<base64url JSON>`).
pub const PAIR_TOKEN_PREFIX: &str = "cozy-pair://v1/";

/// Domain separation prefix for NIST FIPS 204 `ML-DSA-65` claim signatures:
/// `"cozy-pair-claim-mldsa65/1\0" || worker_id || "\0" || fingerprint || "\0" || secret_bytes`.
pub const PAIR_CLAIM_DOMAIN: &[u8] = b"cozy-pair-claim-mldsa65/1\0";

/// Default pairing offer time-to-live (5 minutes).
pub const DEFAULT_TTL_SECS: u64 = 300;

/// Maximum pairing offer time-to-live (15 minutes).
pub const MAX_TTL_SECS: u64 = 900;

/// Maximum serialized token length accepted by [`PairingToken::decode`].
pub const MAX_TOKEN_BYTES: usize = 8192;

/// Why a pairing token or `ML-DSA-65` claim proof was rejected.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PairError {
    #[error("invalid pairing token: {0}")]
    InvalidToken(String),
    #[error("pairing secret must be 32 bytes of unpadded base64url")]
    InvalidSecret,
    #[error("public key must be {ML_DSA_65_PUBLIC_KEY_BYTES} bytes of unpadded base64url ML-DSA-65")]
    InvalidPublicKey,
    #[error("pairing claim signature is invalid")]
    InvalidSignature,
}

/// Decoded payload of a `cozy-pair://v1/<base64url JSON>` pairing token.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairingToken {
    /// Candidate `host:port` endpoints for the host machine (ordered LAN, Tailscale/CGNAT, public).
    pub addrs: Vec<String>,
    /// Pinned TLS leaf SHA-256 fingerprint (`sha256:<64 hex>`).
    pub fp: Digest,
    /// Host machine's worker identifier.
    pub worker_id: String,
    /// Unpadded base64url 32-byte single-use pairing secret.
    pub secret: String,
    /// Trust tier granted to the joining peer (`compute` or `vault_peer`).
    #[serde(default)]
    pub tier: PeerTier,
    /// Optional suggested machine name (host name hint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Informational Unix timestamp in milliseconds when the offer expires.
    #[serde(default)]
    pub expires_at_ms: i64,
}

impl PairingToken {
    /// Validates and encodes this payload as `cozy-pair://v1/<base64url JSON>`.
    pub fn encode(&self) -> Result<String, PairError> {
        let mut normalized = self.clone();
        normalized.addrs = super::order_peer_addresses(normalized.addrs);
        normalized.validate()?;
        let json =
            serde_json::to_vec(&normalized).map_err(|e| PairError::InvalidToken(e.to_string()))?;
        let token = format!("{PAIR_TOKEN_PREFIX}{}", URL_SAFE_NO_PAD.encode(json));
        if token.len() > MAX_TOKEN_BYTES {
            return Err(PairError::InvalidToken(
                "token exceeds maximum length".into(),
            ));
        }
        Ok(token)
    }

    /// Parses and validates a `cozy-pair://v1/<base64url JSON>` token.
    pub fn decode(raw: &str) -> Result<Self, PairError> {
        let trimmed = raw.trim();
        if trimmed.len() > MAX_TOKEN_BYTES {
            return Err(PairError::InvalidToken(
                "token exceeds maximum length".into(),
            ));
        }
        let encoded = trimmed.strip_prefix(PAIR_TOKEN_PREFIX).ok_or_else(|| {
            PairError::InvalidToken(format!("token must start with {PAIR_TOKEN_PREFIX}"))
        })?;
        let json = URL_SAFE_NO_PAD.decode(encoded).map_err(|_| {
            PairError::InvalidToken("payload is not valid unpadded base64url".into())
        })?;
        let mut token: Self = serde_json::from_slice(&json)
            .map_err(|e| PairError::InvalidToken(format!("payload JSON is invalid: {e}")))?;
        token.addrs = super::order_peer_addresses(token.addrs);
        token.validate()?;
        Ok(token)
    }

    /// Decodes the 32-byte pairing secret carried by this token.
    pub fn secret_bytes(&self) -> Result<[u8; 32], PairError> {
        decode_secret(&self.secret)
    }

    fn validate(&self) -> Result<(), PairError> {
        if self.addrs.is_empty() {
            return Err(PairError::InvalidToken(
                "token carries no reachable addresses".into(),
            ));
        }
        if self.worker_id.trim().is_empty() {
            return Err(PairError::InvalidToken("token carries no worker_id".into()));
        }
        if !self.tier.is_known() {
            return Err(PairError::InvalidToken(
                "token names an unknown peer trust tier".into(),
            ));
        }
        let _ = decode_secret(&self.secret)?;
        Ok(())
    }
}

/// `POST /v1/pair/offer`: owner-only request to create a single-use pairing offer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PairOfferRequest {
    /// Trust tier granted to the claiming peer (defaults to `compute`).
    pub tier: PeerTier,
    /// Requested offer lifetime in seconds (default 300, max 900).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
    /// Optional suggested machine name embedded into the pairing token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_name: Option<String>,
}

/// Answer to `POST /v1/pair/offer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairOfferResponse {
    pub token: String,
    pub expires_at_ms: i64,
    pub tier: PeerTier,
    pub addresses: Vec<String>,
    pub fingerprint: Digest,
    pub worker_id: String,
}

/// `POST /v1/pair/claim`: unauthenticated over pinned PQ TLS, verified by single-use secret +
/// FIPS 204 `ML-DSA-65` proof of possession.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairClaimRequest {
    /// Unpadded base64url 32-byte secret from the pairing token.
    pub secret: String,
    /// Unpadded base64url 1952-byte FIPS 204 `ML-DSA-65` verifying key of the joining controller.
    pub public_key: String,
    /// Human-readable device name persisted in `peers.json`.
    #[serde(default)]
    pub device_name: String,
    /// Unpadded base64url 3309-byte `ML-DSA-65` signature over [`claim_signing_payload`].
    pub signature: String,
}

/// Answer to `POST /v1/pair/claim`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairClaimResponse {
    pub worker_id: String,
    pub tier: PeerTier,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub addresses: Vec<String>,
}

/// Decodes an unpadded base64url 32-byte pairing secret.
pub fn decode_secret(encoded: &str) -> Result<[u8; 32], PairError> {
    let raw = URL_SAFE_NO_PAD
        .decode(encoded.trim())
        .map_err(|_| PairError::InvalidSecret)?;
    <[u8; 32]>::try_from(raw).map_err(|_| PairError::InvalidSecret)
}

/// Encodes a 32-byte pairing secret as unpadded base64url.
pub fn encode_secret(secret: &[u8; 32]) -> String {
    URL_SAFE_NO_PAD.encode(secret)
}

/// Decodes an unpadded base64url 1952-byte FIPS 204 `ML-DSA-65` verifying key.
pub fn decode_public_key(encoded: &str) -> Result<MlDsa65VerifyingKey, PairError> {
    let raw = URL_SAFE_NO_PAD
        .decode(encoded.trim())
        .map_err(|_| PairError::InvalidPublicKey)?;
    MlDsa65VerifyingKey::from_bytes(&raw).map_err(|_| PairError::InvalidPublicKey)
}

/// Encodes a FIPS 204 `ML-DSA-65` verifying key as unpadded base64url.
pub fn encode_public_key(key: &MlDsa65VerifyingKey) -> String {
    URL_SAFE_NO_PAD.encode(key.as_bytes())
}

/// Builds the canonical FIPS 204 `ML-DSA-65` claim signing message:
/// `"cozy-pair-claim-mldsa65/1\0" || worker_id || "\0" || fingerprint || "\0" || secret_bytes`.
pub fn claim_signing_payload(
    worker_id: &str,
    fingerprint: &Digest,
    secret_bytes: &[u8; 32],
) -> Vec<u8> {
    let fp = fingerprint.to_string();
    let mut msg = Vec::with_capacity(
        PAIR_CLAIM_DOMAIN.len() + worker_id.len() + 1 + fp.len() + 1 + secret_bytes.len(),
    );
    msg.extend_from_slice(PAIR_CLAIM_DOMAIN);
    msg.extend_from_slice(worker_id.as_bytes());
    msg.push(0);
    msg.extend_from_slice(fp.as_bytes());
    msg.push(0);
    msg.extend_from_slice(secret_bytes);
    msg
}

/// Signs a pairing claim using `key` (`ML-DSA-65`), returning the unpadded base64url signature
/// (3309 raw bytes).
pub fn sign_claim(
    key: &MlDsa65Keypair,
    worker_id: &str,
    fingerprint: &Digest,
    secret_bytes: &[u8; 32],
) -> String {
    let payload = claim_signing_payload(worker_id, fingerprint, secret_bytes);
    let sig = key
        .sign(&payload)
        .expect("ML-DSA-65 signing with a valid keypair succeeds");
    URL_SAFE_NO_PAD.encode(sig)
}

/// Verifies a pairing claim's `ML-DSA-65` signature strictly against `public_key`, bound to
/// `worker_id`, `fingerprint`, and `secret_bytes`.
pub fn verify_claim(
    public_key: &str,
    signature: &str,
    worker_id: &str,
    fingerprint: &Digest,
    secret_bytes: &[u8; 32],
) -> Result<MlDsa65VerifyingKey, PairError> {
    let verifying = decode_public_key(public_key)?;
    let sig_bytes = URL_SAFE_NO_PAD
        .decode(signature.trim())
        .map_err(|_| PairError::InvalidSignature)?;
    if sig_bytes.len() != ML_DSA_65_SIGNATURE_BYTES {
        return Err(PairError::InvalidSignature);
    }
    let payload = claim_signing_payload(worker_id, fingerprint, secret_bytes);
    verifying
        .verify_strict(&payload, &sig_bytes)
        .map_err(|_| PairError::InvalidSignature)?;
    Ok(verifying)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairing_token_encode_decode_round_trip_and_validation() {
        let secret = [0x42u8; 32];
        let fp = Digest::of(b"test-leaf-cert-der");
        let token = PairingToken {
            addrs: vec!["100.88.12.34:8443".into(), "192.168.1.50:8443".into()],
            fp,
            worker_id: "local".into(),
            secret: encode_secret(&secret),
            tier: PeerTier::VaultPeer,
            name: Some("studio-box".into()),
            expires_at_ms: 1_700_000_300_000,
        };

        let encoded = token.encode().unwrap();
        assert!(encoded.starts_with(PAIR_TOKEN_PREFIX));

        let decoded = PairingToken::decode(&format!("  {encoded}\n")).unwrap();
        assert_eq!(
            decoded.addrs,
            vec![
                "192.168.1.50:8443".to_owned(),
                "100.88.12.34:8443".to_owned()
            ],
            "addrs should be canonically ordered LAN-first"
        );
        assert_eq!(decoded.fp, fp);
        assert_eq!(decoded.worker_id, "local");
        assert_eq!(decoded.secret_bytes().unwrap(), secret);
        assert_eq!(decoded.tier, PeerTier::VaultPeer);
        assert_eq!(decoded.name.as_deref(), Some("studio-box"));
        assert_eq!(decoded.expires_at_ms, 1_700_000_300_000);

        assert!(matches!(
            PairingToken::decode("https://example.com"),
            Err(PairError::InvalidToken(_))
        ));

        let mut empty_addrs = token.clone();
        empty_addrs.addrs.clear();
        assert!(matches!(
            empty_addrs.encode(),
            Err(PairError::InvalidToken(_))
        ));

        let mut unknown_tier = token.clone();
        unknown_tier.tier = PeerTier::Unknown;
        assert!(matches!(
            unknown_tier.encode(),
            Err(PairError::InvalidToken(_))
        ));

        let mut short_secret = token;
        short_secret.secret = URL_SAFE_NO_PAD.encode([1u8; 16]);
        assert!(matches!(
            short_secret.encode(),
            Err(PairError::InvalidSecret)
        ));
    }

    #[test]
    fn claim_signature_binds_worker_id_fingerprint_and_secret() {
        let key = MlDsa65Keypair::from_seed(&[7u8; 32]).unwrap();
        let pub_b64 = encode_public_key(&key.verifying_key());
        let other_key = MlDsa65Keypair::from_seed(&[9u8; 32]).unwrap();
        let other_pub = encode_public_key(&other_key.verifying_key());

        let fp = Digest::of(b"leaf-a");
        let wrong_fp = Digest::of(b"leaf-b");
        let secret = [0xABu8; 32];
        let wrong_secret = [0xCDu8; 32];

        let sig = sign_claim(&key, "local", &fp, &secret);
        let verified = verify_claim(&pub_b64, &sig, "local", &fp, &secret).unwrap();
        assert_eq!(verified, key.verifying_key());

        assert_eq!(
            verify_claim(&pub_b64, &sig, "local", &wrong_fp, &secret),
            Err(PairError::InvalidSignature)
        );
        assert_eq!(
            verify_claim(&pub_b64, &sig, "other-worker", &fp, &secret),
            Err(PairError::InvalidSignature)
        );
        assert_eq!(
            verify_claim(&pub_b64, &sig, "local", &fp, &wrong_secret),
            Err(PairError::InvalidSignature)
        );
        assert_eq!(
            verify_claim(&other_pub, &sig, "local", &fp, &secret),
            Err(PairError::InvalidSignature)
        );
        // Legacy 32-byte public key rejected.
        assert_eq!(
            verify_claim(&URL_SAFE_NO_PAD.encode([1u8; 32]), &sig, "local", &fp, &secret),
            Err(PairError::InvalidPublicKey)
        );
    }
}
