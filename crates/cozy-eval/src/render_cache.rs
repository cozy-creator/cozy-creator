//! An output is reusable only when its request and its bytes both match.
//! Persist the receipt alongside the ordinary flat run metadata. Old metadata
//! remains readable, but cannot establish a cache hit.
use crate::{EvalError, Result};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

#[derive(Serialize, Deserialize)]
struct Saved<T> {
    render_key: String,
    output_sha256: String,
    #[serde(flatten)]
    record: T,
}

fn content(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

pub(crate) fn key<'a>(
    request: impl Serialize,
    root: &Path,
    references: impl IntoIterator<Item = &'a str>,
) -> Result<String> {
    let hashes = references
        .into_iter()
        .map(|p| content(&root.join(p)))
        .collect::<Result<Vec<_>>>()?;
    let bytes = serde_json::to_vec(&("render-v1", api::VERSION, api::COMMIT, request, hashes))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

pub(crate) fn load<T: DeserializeOwned>(
    meta: &Path,
    media: &Path,
    expected: &str,
    score_only: bool,
) -> Result<Option<T>> {
    let cached = match fs::read(meta) {
        Ok(bytes) => serde_json::from_slice::<Saved<T>>(&bytes).ok(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(saved) = cached
        && saved.render_key == expected
        && saved.output_sha256 == content(media)?
    {
        return Ok(Some(saved.record));
    }
    if score_only {
        return Err(EvalError::Manifest(format!(
            "Cannot verify provenance for {}. Restore matching media and metadata or render again before scoring.",
            media.display()
        )));
    }
    Ok(None)
}

pub(crate) fn save(
    meta: &Path,
    media: &Path,
    key: String,
    record: &impl Serialize,
    rendered: bool,
) -> Result<()> {
    let json = if rendered {
        serde_json::to_string_pretty(&Saved {
            render_key: key,
            output_sha256: content(media)?,
            record,
        })?
    } else {
        serde_json::to_string_pretty(record)?
    };
    fs::write(meta, json + "\n")?;
    Ok(())
}
