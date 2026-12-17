//! Cozy-Cap: the signed grant a client presents to one machine (`authorization: Cozy-Cap <token>`,
//! or a media session's hello). An authorized key permits reading a run's outputs, or every
//! `cozy.machine.v1` call, until an expiry. Machines verify offline and store no bearer.
//!
//! Token: `base64url(payload) "." base64url(ed25519(DOMAIN || payload))`, payload the grant's
//! JSON. Byte-identical with the Go client's former `internal/capability`.
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ed25519_dalek::{Signature, Signer as _, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

const DOMAIN: &[u8] = b"cozy-capability/1\0";

/// How far past its expiry a machine still takes a machine-scope capability, for a clock ahead of
/// its signer's (one rental booted 675 s ahead). These are minted per request and sent only to a
/// pinned machine. A run-scope play link's expiry is its signer's choice, so it stays exact.
const CLOCK_SKEW_SECONDS: i64 = 1800;

/// The scheme of the `authorization` metadata value.
pub const SCHEME: &str = "Cozy-Cap ";

/// The machine-wide scope: every `cozy.machine.v1` call.
pub const MACHINE: &str = "machine";

/// What a capability allows. A member this verifier does not know refuses the whole grant: a
/// restriction an older machine cannot read must not be dropped.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    /// The machine's worker id.
    #[serde(rename = "m")]
    pub machine: String,
    /// A run id on that machine, or empty for an action.
    #[serde(rename = "r", default, skip_serializing_if = "String::is_empty")]
    pub run: String,
    /// A machine-wide action ([`MACHINE`]), never with `run`.
    #[serde(rename = "a", default, skip_serializing_if = "String::is_empty")]
    pub action: String,
    /// `name` (every index) or `name/i`; empty: every output of `run`.
    #[serde(rename = "p", default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// The project workspace `run` was made in on this computer's machine (its private storage's project id), whose outputs the
    /// machine opens there, as long as the signer has it open, unencrypted; empty: the machine's own runs. Only with a `run`.
    #[serde(rename = "s", default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
    /// `scope`'s generation as the link was made: an encryption or a rekey since ends the link.
    #[serde(rename = "g", default, skip_serializing_if = "is_zero")]
    pub generation: u64,
    /// Unix seconds.
    #[serde(rename = "e")]
    pub expires: i64,
    /// The signer's [`key_id`]; [`mint`] fills it.
    #[serde(rename = "k")]
    pub key: String,
    /// The client's DTLS certificate (`sha-256 AB:…`), WebRTC only.
    #[serde(rename = "x", default, skip_serializing_if = "String::is_empty")]
    pub binding: String,
    /// Object-scoped selective read grant: specific `sha256:<64 lowercase hex>` digests
    /// readable via `GET`/`HEAD /v1/objects/{digest}`. Mutually exclusive with `run` and `action`.
    #[serde(rename = "o", default, skip_serializing_if = "Vec::is_empty")]
    pub digests: Vec<String>,
    /// Grantor actor id (`hex(signer_public_key)`) whose object namespace an object-scoped grant
    /// shares. [`mint`] fills it automatically; [`verify`] enforces that it matches the signer.
    #[serde(rename = "u", default, skip_serializing_if = "String::is_empty")]
    pub grantor: String,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Why [`verify`] refused a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("the capability is malformed or not signed by an authorized key")]
    Invalid,
    #[error("the capability has expired")]
    Expired,
    #[error("the clocks of this machine and the computer asking differ by over {} minutes", CLOCK_SKEW_SECONDS / 60)]
    Clock,
    #[error("the capability does not grant this")]
    Scope,
}

/// A public key's compact name: base64url of the first 16 bytes of its SHA-256.
pub(crate) fn key_id(key: &VerifyingKey) -> String {
    URL_SAFE_NO_PAD.encode(&Sha256::digest(key.as_bytes())[..16])
}

/// Signs `grant` with `key`.
pub fn mint(key: &SigningKey, mut grant: Grant) -> String {
    grant.key = key_id(&key.verifying_key());
    if !grant.digests.is_empty() && grant.grantor.is_empty() {
        grant.grantor = hex::encode(key.verifying_key().as_bytes());
    }
    let payload = serde_json::to_vec(&grant).expect("a grant serializes");
    let signature = key.sign(&[DOMAIN, &payload].concat());
    format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(&payload),
        URL_SAFE_NO_PAD.encode(signature.to_bytes())
    )
}

/// Admits `token` for `machine` at `now` (unix seconds), signed by one of `keys`, and answers
/// the grant with the key that signed it (the run's actor). `binding` is the client's DTLS
/// fingerprint on WebRTC and empty elsewhere: a grant naming a binding holds only there.
pub fn verify(
    token: &str,
    machine: &str,
    keys: &[VerifyingKey],
    now: i64,
    binding: &str,
) -> Result<(Grant, VerifyingKey), Refusal> {
    let (encoded, signature) = token.split_once('.').ok_or(Refusal::Invalid)?;
    let payload = URL_SAFE_NO_PAD
        .decode(encoded)
        .map_err(|_| Refusal::Invalid)?;
    let signature = URL_SAFE_NO_PAD
        .decode(signature)
        .ok()
        .and_then(|bytes| Signature::from_slice(&bytes).ok())
        .ok_or(Refusal::Invalid)?;
    let grant: Grant = serde_json::from_slice(&payload).map_err(|_| Refusal::Invalid)?;
    let scope_count = usize::from(!grant.run.is_empty())
        + usize::from(!grant.action.is_empty())
        + usize::from(!grant.digests.is_empty());
    if grant.machine.is_empty() || scope_count != 1 || grant.expires == 0 {
        return Err(Refusal::Invalid);
    }
    if !grant.digests.is_empty() {
        if !grant.outputs.is_empty()
            || !grant.scope.is_empty()
            || grant.generation != 0
            || !grant.digests.iter().all(|d| is_valid_object_digest(d))
        {
            return Err(Refusal::Invalid);
        }
    } else if !grant.grantor.is_empty() {
        return Err(Refusal::Invalid);
    }
    let signed = [DOMAIN, &payload].concat();
    let signer = *keys
        .iter()
        .find(|key| key_id(key) == grant.key && key.verify_strict(&signed, &signature).is_ok())
        .ok_or(Refusal::Invalid)?;
    if !grant.grantor.is_empty() && grant.grantor != hex::encode(signer.as_bytes()) {
        return Err(Refusal::Invalid);
    }
    if grant.machine != machine || !grant.binding.is_empty() && grant.binding != binding {
        return Err(Refusal::Invalid);
    }
    match grant.action == MACHINE {
        true if now >= grant.expires + CLOCK_SKEW_SECONDS => return Err(Refusal::Clock),
        false if now >= grant.expires => return Err(Refusal::Expired),
        _ => {}
    }
    Ok((grant, signer))
}

impl Grant {
    /// Constructs an object-scoped selective read grant for `digests` (`sha256:<64 lowercase hex>`).
    pub fn for_objects(
        machine: impl Into<String>,
        digests: Vec<String>,
        expires: i64,
    ) -> Self {
        Self {
            machine: machine.into(),
            digests,
            expires,
            ..Self::default()
        }
    }

    /// Whether this grant is an object-scoped selective read capability.
    pub fn is_object_scope(&self) -> bool {
        !self.digests.is_empty() && self.run.is_empty() && self.action.is_empty()
    }

    /// Whether this object-scoped grant authorizes reading `digest` (`sha256:<64 lowercase hex>`).
    pub fn allows_object(&self, digest: &str) -> bool {
        self.is_object_scope() && self.digests.iter().any(|allowed| allowed == digest)
    }

    /// Whether the grant covers one output of a run; `index` is a list item's 1-based index.
    pub fn allows(&self, run: &str, output: &str, index: Option<u32>) -> bool {
        run == self.run
            && (self.outputs.is_empty()
                || self.outputs.iter().any(|granted| {
                    granted == output || index.is_some_and(|i| *granted == format!("{output}/{i}"))
                }))
    }
}

fn is_valid_object_digest(digest: &str) -> bool {
    digest
        .strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(seed: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed; 32])
    }

    #[test]
    fn object_scoped_grant_roundtrip_expiry_and_spoof_rejection() {
        let key_a = test_key(0x11);
        let key_b = test_key(0x22);
        let vk_a = key_a.verifying_key();
        let vk_b = key_b.verifying_key();
        let digest_ok = format!("sha256:{}", "a".repeat(64));
        let digest_other = format!("sha256:{}", "b".repeat(64));

        let token = mint(&key_a, Grant::for_objects("worker-1", vec![digest_ok.clone()], 2000));
        let (grant, signer) = verify(&token, "worker-1", &[vk_a, vk_b], 1000, "").expect("verify");
        assert_eq!(signer, vk_a);
        assert!(grant.is_object_scope());
        assert_eq!(grant.grantor, hex::encode(vk_a.as_bytes()));
        assert!(grant.allows_object(&digest_ok));
        assert!(!grant.allows_object(&digest_other));

        // Exact expiry enforced (no 1800s machine clock skew allowance).
        assert_eq!(
            verify(&token, "worker-1", &[vk_a], 2000, ""),
            Err(Refusal::Expired)
        );

        // Spoofing another actor's grantor is rejected.
        let mut spoof = Grant::for_objects("worker-1", vec![digest_ok.clone()], 2000);
        spoof.grantor = hex::encode(vk_a.as_bytes());
        let spoof_token = mint(&key_b, spoof);
        assert_eq!(
            verify(&spoof_token, "worker-1", &[vk_a, vk_b], 1000, ""),
            Err(Refusal::Invalid)
        );

        // Combining machine action and object digests is rejected.
        let mut mixed = Grant::for_objects("worker-1", vec![digest_ok.clone()], 2000);
        mixed.action = MACHINE.into();
        let mixed_token = mint(&key_a, mixed);
        assert_eq!(
            verify(&mixed_token, "worker-1", &[vk_a], 1000, ""),
            Err(Refusal::Invalid)
        );

        // Malformed digest in object grant is rejected.
        let bad = Grant::for_objects("worker-1", vec!["sha256:nothex".into()], 2000);
        let bad_token = mint(&key_a, bad);
        assert_eq!(
            verify(&bad_token, "worker-1", &[vk_a], 1000, ""),
            Err(Refusal::Invalid)
        );
    }
}
