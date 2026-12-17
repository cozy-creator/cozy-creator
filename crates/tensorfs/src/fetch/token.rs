//! What a request presents (tensorfs-api §1): a token provider is asked per request with its
//! method, URL, headers and payload digest, so a bearer token and S3 SigV4 both fit.
//! [`default_for`] picks the provider an endpoint gets when the caller gives none, by host.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::SystemTime;

pub use super::net::HeaderMap;
use super::policy::base_host;
use super::Boxed;
use crate::err::{refuse, Code, Refusal, Result};

/// A request about to be sent.
pub struct Request<'a> {
    pub method: &'a str,
    pub url: &'a str,
    /// The headers it carries besides the provider's own (after a send: with them).
    pub headers: &'a [(String, String)],
    /// The hex SHA-256 of the body, when it has one and it is known.
    pub payload: Option<&'a str>,
}

/// What authorizes requests: the headers for each one, and whether an answer earns a retry.
pub trait TokenProvider: Send + Sync {
    /// The headers that authorize `request`.
    fn headers<'a>(&'a self, request: &'a Request<'a>) -> Boxed<'a, Result<Vec<(String, String)>>>;

    /// The answer to `sent` was `status` with `headers`: true asks once more (a DPoP nonce, a
    /// refreshed token).
    fn retry(&self, sent: &Request<'_>, status: u16, headers: &HeaderMap) -> Result<bool> {
        let _ = (sent, status, headers);
        Ok(false)
    }
}

/// `Authorization: Bearer <token>`.
pub(crate) struct Bearer(pub String);

impl TokenProvider for Bearer {
    fn headers<'a>(&'a self, _: &'a Request<'a>) -> Boxed<'a, Result<Vec<(String, String)>>> {
        Box::pin(async move { Ok(vec![("authorization".into(), format!("Bearer {}", self.0))]) })
    }
}

/// A bearer provider for `token`.
pub fn bearer(token: impl Into<String>) -> Arc<dyn TokenProvider> {
    Arc::new(Bearer(token.into()))
}

/// Tensorhub, the default endpoint.
const DEFAULT_ENDPOINT: &str = "https://tensorhub.com";

/// The default TensorFS endpoint (`https://tensorhub.com`). Library callers pass explicit
/// endpoints rather than reading `TENSORFS_ENDPOINT` from the process environment (`cr-365`).
pub(crate) fn default_endpoint() -> String {
    DEFAULT_ENDPOINT.into()
}

/// Builds a [`TokenProvider`] for `url` from an explicit environment map (for `tfs` and SDK
/// entrypoints ONLY; the TensorFS library never reads `std::env` implicitly, `cl-1379`).
pub fn provider_from_env_map(
    url: &str,
    default_endpoint: &str,
    env: &BTreeMap<String, String>,
) -> Option<Arc<dyn TokenProvider>> {
    let get = |var: &str| {
        env.get(var)
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    };
    if url.starts_with("s3://") {
        let region = get("AWS_REGION")
            .or_else(|| get("AWS_DEFAULT_REGION"))
            .unwrap_or_else(|| "us-east-1".into());
        return Some(Arc::new(SigV4::new(
            &get("AWS_ACCESS_KEY_ID")?,
            &get("AWS_SECRET_ACCESS_KEY")?,
            get("AWS_SESSION_TOKEN"),
            &region,
        )));
    }
    let host = base_host(url).ok()?;
    let var = match host.as_str() {
        "huggingface.co" | "hf.co" => "HF_TOKEN",
        "civitai.com" => "CIVITAI_TOKEN",
        h if base_host(default_endpoint).is_ok_and(|d| d == h) => "TENSORFS_TOKEN",
        _ => return None,
    };
    get(var).map(bearer)
}

/// AWS Signature Version 4 for S3 and its kin (R2, MinIO): every header but `range` signed, the
/// payload by its digest when known, the path as sent (S3's is encoded once, never normalized).
pub struct SigV4 {
    access_key: String,
    secret: String,
    session: Option<String>,
    region: String,
}

impl SigV4 {
    pub fn new(access_key: &str, secret: &str, session: Option<String>, region: &str) -> SigV4 {
        SigV4 { access_key: access_key.into(), secret: secret.into(), session, region: region.into() }
    }

    /// The headers that sign `request` (all of its headers) at `now`, seconds since the epoch.
    fn sign(&self, request: &Request<'_>, now: u64) -> Result<Vec<(String, String)>> {
        let failed = |detail: String| Refusal { code: Code::CREDENTIAL_REQUIRED, detail: format!("SigV4: {detail}") };
        let uri = super::net::Url::parse(request.url).map_err(|e| failed(format!("{}: {e}", request.url)))?;
        let name = uri.host_str().ok_or_else(|| failed(format!("{} names no host", request.url)))?;
        let stamp = utc_stamp(now);
        let scope = format!("{}/{}/s3/aws4_request", &stamp[..8], self.region);
        let payload = request.payload.unwrap_or("UNSIGNED-PAYLOAD");
        let mut own = vec![("x-amz-date".to_owned(), stamp.clone()), ("x-amz-content-sha256".to_owned(), payload.to_owned())];
        if let Some(token) = &self.session {
            own.push(("x-amz-security-token".into(), token.clone()));
        }
        // Names lowercased and sorted; a repeated header's trimmed values joined by commas.
        let mut headers: BTreeMap<String, Vec<String>> = BTreeMap::new();
        // What a proxy or the transport may change is never signed (as AWS's SDKs leave it).
        const UNSIGNED: [&str; 4] = ["authorization", "user-agent", "x-amzn-trace-id", "transfer-encoding"];
        for (name, value) in request.headers.iter().filter(|(name, _)| !UNSIGNED.iter().any(|u| name.eq_ignore_ascii_case(u))) {
            headers.entry(name.to_ascii_lowercase()).or_default().push(value.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" "));
        }
        // `port` is None at the scheme's default, as the Host header leaves it out.
        let host = uri.port().map_or_else(|| name.to_owned(), |port| format!("{name}:{port}"));
        headers.entry("host".into()).or_insert_with(|| vec![host]);
        for (name, value) in &own {
            headers.insert(name.clone(), vec![value.clone()]);
        }
        let signed = headers.keys().map(String::as_str).collect::<Vec<_>>().join(";");
        let mut canonical = format!("{}\n{}\n{}\n", request.method, uri.path(), canonical_query(uri.query().unwrap_or("")));
        for (name, values) in &headers {
            canonical += &format!("{name}:{}\n", values.join(","));
        }
        canonical += &format!("\n{signed}\n{payload}");
        let to_sign = format!("AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}", crate::sha256::hex_digest(canonical.as_bytes()));
        let mut key = hmac(format!("AWS4{}", self.secret).as_bytes(), &stamp.as_bytes()[..8]);
        for part in [self.region.as_str(), "s3", "aws4_request"] {
            key = hmac(&key, part.as_bytes());
        }
        let signature = hmac(&key, to_sign.as_bytes());
        let authorization = format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed}, Signature={}",
            self.access_key,
            signature.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        own.push(("authorization".into(), authorization));
        Ok(own)
    }
}

impl TokenProvider for SigV4 {
    fn headers<'a>(&'a self, request: &'a Request<'a>) -> Boxed<'a, Result<Vec<(String, String)>>> {
        Box::pin(async move {
            let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let headers: Vec<_> = request.headers.iter().filter(|(name, _)| !name.eq_ignore_ascii_case("range")).cloned().collect();
            self.sign(&Request { headers: &headers, ..*request }, now)
        })
    }
}

fn hmac(key: &[u8], message: &[u8]) -> [u8; 32] {
    let tag = aws_lc_rs::hmac::sign(&aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, key), message);
    tag.as_ref().try_into().expect("HMAC-SHA256 is 32 bytes")
}

/// `YYYYMMDDTHHMMSSZ` for `secs` since the Unix epoch (days to the civil date, proleptic Gregorian).
fn utc_stamp(secs: u64) -> String {
    let (days, time) = ((secs / 86_400) as i64 + 719_468, secs % 86_400);
    let (era, day_of_era) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z", time / 3600, time / 60 % 60, time % 60)
}

/// The query as SigV4 signs it: each pair decoded as a form, encoded again with only the
/// unreserved characters bare, the pairs sorted.
fn canonical_query(query: &str) -> String {
    let mut pairs: Vec<(String, String)> = (query.split('&').filter(|pair| !pair.is_empty()))
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (encode(&decode(key)), encode(&decode(value)))
        })
        .collect();
    pairs.sort();
    pairs.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join("&")
}

/// Form decoding: `+` is a space, `%XX` a byte, anything else itself.
fn decode(text: &str) -> String {
    let (bytes, mut out, mut at) = (text.as_bytes(), Vec::with_capacity(text.len()), 0);
    while at < bytes.len() {
        let hex = |i: usize| bytes.get(i).and_then(|b| (*b as char).to_digit(16));
        match (bytes[at], hex(at + 1), hex(at + 2)) {
            (b'+', ..) => out.push(b' '),
            (b'%', Some(high), Some(low)) => {
                out.push((high * 16 + low) as u8);
                at += 2;
            }
            (byte, ..) => out.push(byte),
        }
        at += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn encode(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The HTTP base of `s3://<bucket>[/<prefix>]`, path-style, using AWS's standard regional
/// endpoint (`us-east-1` default) without reading `AWS_*` from the process environment (`cl-1379`).
pub(crate) fn s3_base(url: &str) -> Result<String> {
    s3_base_with(url, None, None)
}

/// The HTTP base of `s3://<bucket>[/<prefix>]` with an optional caller-supplied S3 endpoint URL
/// and region.
fn s3_base_with(url: &str, endpoint_url: Option<&str>, region: Option<&str>) -> Result<String> {
    let Some(path) = url.strip_prefix("s3://").filter(|p| !p.is_empty() && !p.starts_with('/')) else {
        return refuse(Code::SOURCE_NOT_ALLOWED, format!("{url}: not s3://<bucket>[/<prefix>]"));
    };
    let service = endpoint_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            let region = region
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("us-east-1");
            format!("https://s3.{region}.amazonaws.com")
        });
    Ok(format!("{}/{path}", service.trim_end_matches('/')))
}
