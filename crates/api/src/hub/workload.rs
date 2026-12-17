//! A machine's workload identity at a Hub (cl-675): AuthKit's jwt-bearer grant (RFC 7523) with a
//! capability the owner's device key signed for the machine's key, and DPoP (RFC 9449) binding
//! every token to that key. Pure post-quantum NIST FIPS 204 `ML-DSA-65` (zero ECC), kept in
//! memory only and never written.
use aws_lc_rs::{
    digest::{SHA256, digest},
    rand::{SecureRandom, SystemRandom},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use reqwest::{
    Url,
    header::{AGE, DATE, HeaderMap, HeaderName},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    hub::{Client, Error, types::WorkloadToken},
    machine::capability::MlDsa65Keypair,
};

/// The OAuth client every machine redeems capabilities as (external TensorHub AuthKit `WorkloadClient`).
pub(crate) const CLIENT: &str = "tensord";
const JWT_BEARER: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";

/// An ephemeral `ML-DSA-65` key: what a machine's capabilities bind (`cnf.jkt`) and its tokens prove.
pub struct WorkloadKey {
    key: MlDsa65Keypair,
    jwk: Jwk,
    thumbprint: String,
}

/// An `ML-DSA-65` public key as a proof's header carries it (`draft-ietf-cose-dilithium` /
/// `AKP` JWK: `kty`, `alg`, and unpadded base64url `pub`).
#[derive(Serialize)]
pub(crate) struct Jwk {
    kty: &'static str,
    alg: &'static str,
    #[serde(rename = "pub")]
    pub_key: String,
}

/// A JWS protected header (RFC 7515), its members in this order.
#[derive(Serialize)]
pub(crate) struct Header<'a> {
    pub typ: &'a str,
    pub alg: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jwk: Option<&'a Jwk>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kid: Option<&'a str>,
}

/// `header.claims.signature` (JWS compact serialization), each part unpadded base64url;
/// `sign` signs the first two as they are joined.
pub(crate) fn jws(
    header: &Header<'_>,
    claims: &Value,
    sign: impl FnOnce(&[u8]) -> Vec<u8>,
) -> String {
    fn part(value: &impl Serialize) -> String {
        URL_SAFE_NO_PAD.encode(serde_json::to_vec(value).expect("a JWS part serializes"))
    }
    let mut token = format!("{}.{}", part(header), part(claims));
    let signature = sign(token.as_bytes());
    token.push('.');
    token.push_str(&URL_SAFE_NO_PAD.encode(signature));
    token
}

impl WorkloadKey {
    /// A new `ML-DSA-65` key, in memory only.
    pub fn generate() -> Self {
        let key = MlDsa65Keypair::generate().expect("an ML-DSA-65 workload key");
        let jwk = Jwk {
            kty: "AKP",
            alg: "ML-DSA-65",
            pub_key: URL_SAFE_NO_PAD.encode(key.public_key()),
        };
        // RFC 7638 thumbprint: required AKP members in lexicographic order, without whitespace.
        let members = format!(
            r#"{{"alg":"{}","kty":"{}","pub":"{}"}}"#,
            jwk.alg, jwk.kty, jwk.pub_key
        );
        let thumbprint = URL_SAFE_NO_PAD.encode(digest(&SHA256, members.as_bytes()));
        Self {
            key,
            jwk,
            thumbprint,
        }
    }

    /// The RFC 7638 thumbprint, unpadded base64url.
    pub fn thumbprint(&self) -> &str {
        &self.thumbprint
    }

    fn sign(&self, typ: &str, claims: &Value) -> String {
        let header = Header {
            typ,
            alg: "ML-DSA-65",
            jwk: Some(&self.jwk),
            kid: None,
        };
        jws(&header, claims, |signed| {
            self.key.sign(signed).expect("ML-DSA-65 signs")
        })
    }

    /// A proof of this key for `method` on `url` (its query and fragment dropped), naming `token`
    /// when it goes with one.
    pub fn proof(&self, method: &str, url: &str, token: Option<&str>) -> String {
        let htu = url.split(['?', '#']).next().unwrap_or(url);
        let mut claims = json!({"htm": method, "htu": htu, "iat": hub_now(url), "jti": jti()});
        if let Some(token) = token {
            claims["ath"] = URL_SAFE_NO_PAD.encode(digest(&SHA256, token.as_bytes())).into();
        }
        self.sign("dpop+jwt", &claims)
    }

    /// The assertion that presents `capability` at `token_endpoint`, signed by this key.
    fn assertion(&self, token_endpoint: &str, capability: &str) -> String {
        let now = hub_now(token_endpoint);
        let claims = json!({
            "iss": CLIENT, "sub": self.thumbprint, "aud": token_endpoint,
            "iat": now, "exp": now + 60, "jti": jti(), "capability": capability,
        });
        self.sign("JWT", &claims)
    }
}

impl Client {
    /// Where this Hub redeems capabilities: the token endpoint of the authorization server its
    /// protected-resource metadata names (RFC 9728, then AuthKit's metadata beneath the issuer).
    pub async fn token_endpoint(&self) -> Result<String, Error> {
        let resource = self.get_protected_resource_metadata().await?;
        let issuer = resource
            .authorization_servers
            .first()
            .ok_or_else(|| Error::Answer("the Hub names no authorization server".into()))?;
        let url = format!(
            "{}/.well-known/oauth-authorization-server",
            issuer.trim_end_matches('/')
        );
        tensorfs::fetch::check_url(&url)
            .await
            .map_err(|e| Error::Answer(e.detail))?;
        let response = self
            .http()
            .get(url)
            .send()
            .await
            .map_err(|e| Error::unanswered(&e))?;
        observe(response.url(), response.headers());
        if !response.status().is_success() {
            return Err(Error::refused(response).await);
        }
        let metadata: Value = response
            .json()
            .await
            .map_err(|e| Error::Answer(e.to_string()))?;
        let endpoint = metadata["token_endpoint"]
            .as_str()
            .filter(|endpoint| !endpoint.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| {
                Error::Answer("the authorization server names no token endpoint".into())
            })?;
        tensorfs::fetch::check_url(&endpoint)
            .await
            .map_err(|e| Error::Answer(e.detail))?;
        Ok(endpoint)
    }

    /// `capability` redeemed at `token_endpoint` for a token bound to `key`. A proof refused on a
    /// clock its answer corrected is made again, once, in the Hub's time.
    pub async fn redeem(
        &self,
        key: &WorkloadKey,
        token_endpoint: &str,
        capability: &str,
    ) -> Result<WorkloadToken, Error> {
        tensorfs::fetch::check_url(token_endpoint)
            .await
            .map_err(|e| Error::Answer(e.detail))?;
        let mut again = true;
        loop {
            let signed_at = hub_now(token_endpoint);
            let form = [
                ("grant_type", JWT_BEARER),
                ("client_id", CLIENT),
                ("assertion", &key.assertion(token_endpoint, capability)),
            ];
            let request = self
                .http()
                .post(token_endpoint)
                .header("dpop", key.proof("POST", token_endpoint, None))
                .form(&form);
            let response = request.send().await.map_err(|e| Error::unanswered(&e))?;
            observe(response.url(), response.headers());
            let status = response.status().as_u16();
            let body: Value = response
                .json()
                .await
                .map_err(|e| Error::Answer(e.to_string()))?;
            if status == 200 {
                return serde_json::from_value(body).map_err(|e| Error::Answer(e.to_string()));
            }
            let text = |name: &str| body[name].as_str().unwrap_or_default().to_owned();
            let (error, reason) = (text("error"), text("reason"));
            if std::mem::take(&mut again)
                && error == "invalid_dpop_proof"
                && hub_now(token_endpoint).abs_diff(signed_at) > SKEWED_S as u64
            {
                continue;
            }
            return Err(Error::Hub {
                status,
                code: if reason.is_empty() { error } else { reason },
                message: text("error_description"),
                remedy: String::new(),
                retry_after_s: None,
                metadata: None,
            });
        }
    }
}

/// How far each Hub's clock reads ahead of this host's, in seconds, by origin. AuthKit takes a
/// proof only within 60 s of its own clock, so a workload signs in the Hub's time: a rental host's
/// clock ran 11 minutes fast, and every redemption there was refused.
static AHEAD: Mutex<BTreeMap<String, i64>> = Mutex::new(BTreeMap::new());

/// A Hub this far off is named in the log.
const SKEWED_S: i64 = 30;

/// Reads the clock of the Hub that answered `url` from the answer's `Date`, plus its `Age` when a
/// cache kept it.
pub(crate) fn observe(url: &Url, headers: &HeaderMap) {
    let text = |name: HeaderName| headers.get(name)?.to_str().ok();
    let Some(date) = text(DATE).and_then(parse_http_date) else {
        return;
    };
    let age = text(AGE)
        .and_then(|age| age.trim().parse::<i64>().ok())
        .unwrap_or(0);
    let hub = date.as_second().max(0) + age;
    let ahead = hub - local_now() as i64;
    let origin = url.origin().ascii_serialization();
    let before = AHEAD.lock().unwrap().insert(origin.clone(), ahead);
    if ahead.abs() > SKEWED_S && before.is_none_or(|before| before.abs() <= SKEWED_S) {
        let (seconds, way) = (ahead.abs(), if ahead > 0 { "behind" } else { "ahead of" });
        tracing::warn!(%origin, ahead_s = ahead, "this host's clock is {seconds} s {way} the Hub's: its proofs there are signed in the Hub's time");
    }
}

/// Parses an RFC 9110 §5.6.7 HTTP-date (`IMF-fixdate`, obsolete `rfc850-date`, or `asctime-date`).
pub(crate) fn parse_http_date(value: &str) -> Option<jiff::Timestamp> {
    const FORMATS: [&str; 3] = [
        "%a, %d %b %Y %H:%M:%S GMT",
        "%A, %d-%b-%y %H:%M:%S GMT",
        "%a %b %e %H:%M:%S %Y",
    ];
    let trimmed = value.trim();
    for format in FORMATS {
        if let Ok(dt) = jiff::civil::DateTime::strptime(format, trimmed)
            && let Ok(ts) = jiff::tz::Offset::UTC.to_timestamp(dt)
            && ts.as_second() >= 0
        {
            return Some(ts);
        }
    }
    None
}

/// Now on the clock of the Hub that serves `url`; this host's until that Hub has answered.
fn hub_now(url: &str) -> u64 {
    let origin = Url::parse(url)
        .map(|url| url.origin().ascii_serialization())
        .unwrap_or_default();
    let ahead = AHEAD.lock().unwrap().get(&origin).copied().unwrap_or(0);
    local_now().saturating_add_signed(ahead)
}

fn local_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// 128 random bits, unpadded base64url.
pub(crate) fn jti() -> String {
    let mut bytes = [0u8; 16];
    SystemRandom::new().fill(&mut bytes).expect("random bytes");
    URL_SAFE_NO_PAD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::{WorkloadKey, parse_http_date};
    use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

    #[test]
    fn workload_key_signs_verifiable_mldsa65_dpop_jws() {
        let wk = WorkloadKey::generate();
        let proof = wk.proof("POST", "https://hub.example/oauth/token", None);
        let parts: Vec<&str> = proof.split('.').collect();
        assert_eq!(parts.len(), 3);
        let header: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[0]).unwrap()).unwrap();
        assert_eq!(header["alg"], "ML-DSA-65");
        assert_eq!(header["typ"], "dpop+jwt");
        assert_eq!(header["jwk"]["kty"], "AKP");
        assert_eq!(header["jwk"]["alg"], "ML-DSA-65");
        assert_eq!(header["jwk"].as_object().unwrap().len(), 3);
        let pub_b64 = header["jwk"]["pub"].as_str().unwrap();
        assert_eq!(pub_b64.len(), 2603);
        assert_eq!(
            URL_SAFE_NO_PAD.decode(pub_b64).unwrap().len(),
            crate::machine::capability::ML_DSA_65_PUBLIC_KEY_BYTES
        );
        // RFC 7638 / RFC 9964 thumbprint matches AuthKit's VerifyEmbeddedMLDSA65 byte-for-byte.
        let expected_jkt = URL_SAFE_NO_PAD.encode(aws_lc_rs::digest::digest(
            &aws_lc_rs::digest::SHA256,
            format!(r#"{{"alg":"ML-DSA-65","kty":"AKP","pub":"{pub_b64}"}}"#).as_bytes(),
        ));
        assert_eq!(wk.thumbprint(), expected_jkt);
        assert_eq!(parts[2].len(), 4412);
        let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        assert_eq!(sig.len(), crate::machine::capability::ML_DSA_65_SIGNATURE_BYTES);
        let signing_input = format!("{}.{}", parts[0], parts[1]);
        wk.key
            .verifying_key()
            .verify_strict(signing_input.as_bytes(), &sig)
            .expect("ML-DSA-65 DPoP proof verifies");

        // jwt-bearer assertion also carries embedded AKP ML-DSA-65 JWK and verifies cleanly.
        let assertion = wk.assertion("https://hub.example/oauth/token", "cap.jwt.placeholder");
        let ap: Vec<&str> = assertion.split('.').collect();
        assert_eq!(ap.len(), 3);
        let a_header: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(ap[0]).unwrap()).unwrap();
        assert_eq!(a_header["alg"], "ML-DSA-65");
        assert_eq!(a_header["typ"], "JWT");
        assert_eq!(a_header["jwk"]["pub"].as_str().unwrap(), pub_b64);
        let a_sig = URL_SAFE_NO_PAD.decode(ap[2]).unwrap();
        assert_eq!(a_sig.len(), crate::machine::capability::ML_DSA_65_SIGNATURE_BYTES);
        wk.key
            .verifying_key()
            .verify_strict(format!("{}.{}", ap[0], ap[1]).as_bytes(), &a_sig)
            .expect("ML-DSA-65 jwt-bearer assertion verifies");
    }

    #[test]
    fn parses_rfc9110_http_date_formats() {
        const EXPECTED: i64 = 784_111_777;
        assert_eq!(
            parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT").map(|ts| ts.as_second()),
            Some(EXPECTED)
        );
        assert_eq!(
            parse_http_date("Sunday, 06-Nov-94 08:49:37 GMT").map(|ts| ts.as_second()),
            Some(EXPECTED)
        );
        assert_eq!(
            parse_http_date("Sun Nov  6 08:49:37 1994").map(|ts| ts.as_second()),
            Some(EXPECTED)
        );
        assert_eq!(
            parse_http_date("Wed Nov 16 08:49:37 1994").map(|ts| ts.as_second()),
            Some(784_975_777)
        );
        assert_eq!(
            parse_http_date("Monday, 07-Dec-26 19:44:49 GMT").map(|ts| ts.as_second()),
            Some(1_796_672_689)
        );
        assert_eq!(
            parse_http_date("  Sun, 06 Nov 1994 08:49:37 GMT  ").map(|ts| ts.as_second()),
            Some(EXPECTED)
        );
    }

    #[test]
    fn rejects_invalid_http_dates() {
        for bad in [
            "",
            "not a date",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 06 Nov 1994 08:49:37 +0000",
            "Sun, 31 Feb 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 25:00:00 GMT",
            "Mon, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 08:49:37 GMT trailing",
            "Thu, 01 Jan 1969 00:00:00 GMT",
        ] {
            assert_eq!(parse_http_date(bad), None, "expected None for {bad:?}");
        }
    }
}
