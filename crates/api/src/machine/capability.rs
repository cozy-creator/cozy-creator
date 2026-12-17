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

/// Maximum seconds ahead of the machine's own clock a machine-scope capability's expiry may sit.
/// Caps are minted per request on the machine's observed clock (~300 s ahead), so anything past
/// `expires` or more than 600 s ahead is refused as expired (prompting a single retry after reading
/// the machine's `Date` header).
pub const MAX_MACHINE_CAP_AHEAD_SECONDS: i64 = 600;

/// The scheme of the `authorization` metadata value.
pub const SCHEME: &str = "Cozy-Cap ";

/// The machine-wide scope: every `cozy.machine.v1` call.
pub const MACHINE: &str = "machine";

/// What a capability allows. A member this verifier does not know refuses the whole grant: a
/// restriction an older machine cannot read must not be dropped.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    /// The audience machine's pinned TLS leaf fingerprint (`sha256:<64 hex>`), or a legacy
    /// rental's Hub worker id during the 0.29 skew window.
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
    /// Unix seconds on the target machine's clock.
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
    #[error("the capability does not grant this")]
    Scope,
    #[error("this machine requires fingerprint-bound capabilities; run `cozy update`")]
    LegacyLocal,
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
    verify_for(token, &[machine], keys, now, binding)
}

/// Like [`verify`], accepting any audience string in `audiences` (for example, a rental accepting
/// both its TLS leaf fingerprint and its Hub worker id during the 0.29 skew window).
pub fn verify_for(
    token: &str,
    audiences: &[&str],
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
    if !audiences.iter().any(|&aud| !aud.is_empty() && grant.machine == aud) {
        if grant.machine == "local" {
            return Err(Refusal::LegacyLocal);
        }
        return Err(Refusal::Invalid);
    }
    if !grant.binding.is_empty() && grant.binding != binding {
        return Err(Refusal::Invalid);
    }
    if now >= grant.expires {
        return Err(Refusal::Expired);
    }
    if grant.action == MACHINE && grant.expires > now.saturating_add(MAX_MACHINE_CAP_AHEAD_SECONDS)
    {
        return Err(Refusal::Expired);
    }
    Ok((grant, signer))
}

/// Formats `unix_secs` as an RFC 7231 IMF-fixdate (`Sun, 06 Nov 1994 08:49:37 GMT`).
pub fn format_http_date(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    // 1970-01-01 was a Thursday (index 4 where Sun=0).
    let dow = (days + 4).rem_euclid(7) as usize;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    format!(
        "{}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        DAYS[dow],
        day,
        MONTHS[(month - 1) as usize],
        year,
        hour,
        minute,
        second
    )
}

/// Parses an RFC 7231 IMF-fixdate (`Sun, 06 Nov 1994 08:49:37 GMT`) into Unix seconds.
pub fn parse_http_date(raw: &str) -> Option<i64> {
    // Format: "Sun, 06 Nov 1994 08:49:37 GMT"
    let s = raw.trim();
    let (_, rest) = s.split_once(',')?;
    let mut parts = rest.split_whitespace();
    let day: i64 = parts.next()?.parse().ok()?;
    let mon = match parts.next()? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts.next()?.parse().ok()?;
    let time = parts.next()?;
    let tz = parts.next()?;
    if tz != "GMT" || parts.next().is_some() {
        return None;
    }
    let mut hms = time.split(':');
    let hour: i64 = hms.next()?.parse().ok()?;
    let minute: i64 = hms.next()?.parse().ok()?;
    let second: i64 = hms.next()?.parse().ok()?;
    if hms.next().is_some()
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    // Howard Hinnant's days-from-civil inverse.
    let y = year - i64::from(mon <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = if mon > 2 { mon - 3 } else { mon + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second.min(59))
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

    #[test]
    fn http_date_formats_and_parses_rfc7231() {
        assert_eq!(format_http_date(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(parse_http_date("Thu, 01 Jan 1970 00:00:00 GMT"), Some(0));
        assert_eq!(
            format_http_date(784_111_777),
            "Sun, 06 Nov 1994 08:49:37 GMT"
        );
        assert_eq!(
            parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777)
        );
        let ts = 1_797_465_600; // 2026-12-17 00:00:00 UTC
        assert_eq!(parse_http_date(&format_http_date(ts)), Some(ts));
        assert_eq!(parse_http_date("not a date"), None);
    }

    #[test]
    fn machine_cap_enforces_exact_expiry_and_600s_ahead_bound() {
        let key = SigningKey::from_bytes(&[7u8; 32]);
        let vk = key.verifying_key();
        let fp = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let now = 1_797_465_600;

        let valid = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 300,
                ..Default::default()
            },
        );
        assert!(verify(&valid, fp, &[vk], now, "").is_ok());
        // Past expiry by even 1 second -> Expired (no 1800 s skew tolerance!).
        assert_eq!(verify(&valid, fp, &[vk], now + 300, ""), Err(Refusal::Expired));
        assert_eq!(verify(&valid, fp, &[vk], now + 360, ""), Err(Refusal::Expired));

        // More than 600 s ahead -> Expired.
        let too_far = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 601,
                ..Default::default()
            },
        );
        assert_eq!(verify(&too_far, fp, &[vk], now, ""), Err(Refusal::Expired));

        // Exactly 600 s ahead -> OK.
        let at_limit = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 600,
                ..Default::default()
            },
        );
        assert!(verify(&at_limit, fp, &[vk], now, "").is_ok());

        // Wrong audience -> Invalid.
        let other_fp = "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert_eq!(verify(&valid, other_fp, &[vk], now, ""), Err(Refusal::Invalid));

        // Legacy literal "local" audience -> LegacyLocal.
        let legacy = mint(
            &key,
            Grant {
                machine: "local".into(),
                action: MACHINE.into(),
                expires: now + 300,
                ..Default::default()
            },
        );
        assert_eq!(verify(&legacy, fp, &[vk], now, ""), Err(Refusal::LegacyLocal));

        // Run-scope play link may exceed 600 s ahead (e.g. 24 h).
        let play = mint(
            &key,
            Grant {
                machine: fp.into(),
                run: "run-123".into(),
                expires: now + 86_400,
                ..Default::default()
            },
        );
        assert!(verify(&play, fp, &[vk], now, "").is_ok());
    }
}
