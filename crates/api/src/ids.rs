//! Identifiers that cross process boundaries.
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// A run's id: the caller's id on the machine (`RunRequest.id`), the same in Calcifer, the CLI
/// and Engine. Minted as `run-` and 24 hex characters; any 1–256 bytes are accepted, so runs
/// another client sent keep their ids.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(try_from = "String", into = "String")]
pub struct RunId(String);

impl RunId {
    /// A new id: `run-` and `random` as 24 hex characters.
    pub fn mint(random: [u8; 12]) -> Self {
        Self(format!("run-{}", hex::encode(random)))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for RunId {
    type Error = &'static str;
    fn try_from(id: String) -> Result<Self, Self::Error> {
        if id.is_empty() || id.len() > 256 {
            return Err("a run id is 1-256 bytes");
        }
        Ok(Self(id))
    }
}

impl From<RunId> for String {
    fn from(id: RunId) -> Self {
        id.0
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Content's name on the wire: `sha256:` and 64 lowercase hex characters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(type = "string"))]
#[serde(try_from = "String", into = "String")]
pub struct Digest([u8; 32]);

impl Digest {
    /// The SHA-256 of `bytes`.
    pub fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    /// A digest already computed, from its 32 raw bytes.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::str::FromStr for Digest {
    type Err = &'static str;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let hex = text
            .strip_prefix("sha256:")
            .ok_or("a digest is sha256:<64 hex>")?;
        let mut bytes = [0; 32];
        if hex.len() != 64 || hex.bytes().any(|b| b.is_ascii_uppercase()) {
            return Err("a digest is sha256:<64 lowercase hex>");
        }
        hex::decode_to_slice(hex, &mut bytes)
            .map_err(|_| "a digest is sha256:<64 lowercase hex>")?;
        Ok(Self(bytes))
    }
}

impl TryFrom<String> for Digest {
    type Error = &'static str;
    fn try_from(text: String) -> Result<Self, Self::Error> {
        text.parse()
    }
}

impl From<Digest> for String {
    fn from(digest: Digest) -> Self {
        digest.to_string()
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sha256:{}", hex::encode(self.0))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Canonical prefix for content-addressed remote artifact handles (`artifact:sha256:<hex>`).
pub const ARTIFACT_PREFIX: &str = "artifact:";
/// Canonical prefix for run-output artifact handles (`run:<id>/<output>[/<index>]`).
pub const RUN_REF_PREFIX: &str = "run:";

/// Formats a content digest as a zero-round-trip remote artifact handle (`artifact:sha256:<hex>`).
pub fn artifact_handle(digest: &Digest) -> String {
    format!("{ARTIFACT_PREFIX}{digest}")
}

/// Formats a run output as a structured reference (`run:<id>/<output>` or `run:<id>/<output>/<index>`).
pub fn run_output_ref(run: &str, output: &str, index: u32) -> String {
    if index > 0 {
        format!("{RUN_REF_PREFIX}{run}/{output}/{index}")
    } else {
        format!("{RUN_REF_PREFIX}{run}/{output}")
    }
}

/// A zero-round-trip remote artifact reference accepted as a run input or release handle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ArtifactRef {
    /// Content-addressed artifact handle (`artifact:sha256:<64 lowercase hex>`).
    Digest(Digest),
    /// Run-scoped output reference (`run:<id_or_name>/<output>[/<index>]`).
    RunOutput {
        run: String,
        output: String,
        index: u32,
    },
}

impl ArtifactRef {
    /// Parses `artifact:sha256:<64 lowercase hex>` or `run:<id>/<output>[/<index>]`.
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix(ARTIFACT_PREFIX) {
            let digest: Digest = rest.parse().ok()?;
            return Some(Self::Digest(digest));
        }
        if let Some(rest) = trimmed.strip_prefix(RUN_REF_PREFIX) {
            let (run, tail) = rest.split_once('/')?;
            if run.is_empty() || tail.is_empty() {
                return None;
            }
            if let Some((head, idx_str)) = tail.rsplit_once('/')
                && !head.is_empty()
                && let Ok(index) = idx_str.parse::<u32>()
                && index > 0
            {
                return Some(Self::RunOutput {
                    run: run.to_owned(),
                    output: head.to_owned(),
                    index,
                });
            }
            return Some(Self::RunOutput {
                run: run.to_owned(),
                output: tail.to_owned(),
                index: 0,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_ref_parses_digest_and_run_output_handles() {
        let digest = Digest::of(b"remote-artifact-bytes");
        let handle = artifact_handle(&digest);
        assert!(handle.starts_with("artifact:sha256:"));
        assert_eq!(ArtifactRef::parse(&handle), Some(ArtifactRef::Digest(digest)));
        assert_eq!(ArtifactRef::parse("artifact:sha256:short"), None);
        assert_eq!(ArtifactRef::parse("sha256:0000"), None);

        let r1 = run_output_ref("run-abc123", "image", 0);
        assert_eq!(r1, "run:run-abc123/image");
        assert_eq!(
            ArtifactRef::parse(&r1),
            Some(ArtifactRef::RunOutput {
                run: "run-abc123".into(),
                output: "image".into(),
                index: 0,
            })
        );

        let r2 = run_output_ref("SE-5", "frames", 2);
        assert_eq!(r2, "run:SE-5/frames/2");
        assert_eq!(
            ArtifactRef::parse(&r2),
            Some(ArtifactRef::RunOutput {
                run: "SE-5".into(),
                output: "frames".into(),
                index: 2,
            })
        );

        assert_eq!(ArtifactRef::parse("run:only-run"), None);
        assert_eq!(ArtifactRef::parse("run:/output"), None);
        assert_eq!(ArtifactRef::parse("run:id/"), None);
    }
}
