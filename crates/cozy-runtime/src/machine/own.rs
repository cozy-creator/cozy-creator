//! Who a machine is, for one that's told so each time it starts (`cozy machine serve --identity <file>`). What its private key is made from is
//! in `<file>`, which lies in memory, and never in its folders, which others can read or write. The same `<file>` makes it the same machine
//! wherever it starts. Its certificate is public, and is kept in its folders to stay the same too.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::Deserialize;
use std::{fs, io, path::Path};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

#[derive(Deserialize, Zeroize, ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
struct Told {
    /// What its ML-DSA-65 key is made from: 32 bytes in base64.
    seed: String,
}

pub(crate) struct Own {
    seed: Zeroizing<[u8; 32]>,
}

impl Own {
    pub(crate) fn new(seed: [u8; 32]) -> Self {
        Self { seed: Zeroizing::new(seed) }
    }

    pub(crate) fn read(file: &Path) -> io::Result<Self> {
        let refused = |why: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {why}", file.display()));
        let raw = Zeroizing::new(fs::read(file).map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", file.display())))?);
        // What's in it isn't repeated.
        let told: Told = serde_json::from_slice(&raw).map_err(|_| refused("it can't be read"))?;
        let seed = Zeroizing::new(STANDARD.decode(&told.seed).unwrap_or_default());
        Ok(Self {
            seed: Zeroizing::new(seed.as_slice().try_into().map_err(|_| refused("the seed isn't 32 bytes in base64"))?),
        })
    }

    /// Its certificate, the one in `dir` if that's its own, and its key.
    pub(super) fn leaf(&self, dir: &Path) -> io::Result<(String, String)> {
        let (made, key) = ::api::tls::mldsa65_leaf_from(&self.seed, ::api::machine::SERVER_NAME)?;
        let path = dir.join("tls.crt");
        match fs::read_to_string(&path) {
            Ok(kept) if public(&kept).is_some_and(|kept| Some(kept) == public(&made)) => Ok((kept, key)),
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => {
                super::identity::write_atomic(&path, made.as_bytes(), 0o444)?;
                Ok((made, key))
            }
        }
    }
}

/// The SHA-256 of the public key in the certificate `pem`.
fn public(pem: &str) -> Option<[u8; 32]> {
    use rustls::pki_types::{pem::PemObject, CertificateDer};
    project_vault::wrap::x509_spki_sha256(&CertificateDer::from_pem_slice(pem.as_bytes()).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{grant, identity};

    fn told(seed: u8) -> Own {
        let file = tempfile::NamedTempFile::new().unwrap();
        fs::write(file.path(), serde_json::json!({"seed": STANDARD.encode([seed; 32])}).to_string()).unwrap();
        Own::read(file.path()).unwrap()
    }

    #[test]
    fn a_machine_is_the_same_wherever_it_is_told_the_same() {
        let starts = |root: &Path, seed| identity::open_as(&grant::Layout::new(root, None), Some(&told(seed))).unwrap();
        let (one, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let first = starts(one.path(), 7);
        assert_eq!(starts(one.path(), 7).cert_pem, first.cert_pem, "its certificate stays");
        assert_eq!(public(&starts(other.path(), 7).cert_pem), public(&first.cert_pem));
        // Another machine on the same folders is another one, and this one is itself again after it.
        let kept = grant::Layout::new(one.path(), None).bootstrap.join("tls.crt");
        let another = starts(one.path(), 8);
        assert_ne!(public(&another.cert_pem), public(&first.cert_pem));
        assert_eq!(fs::read_to_string(&kept).unwrap(), another.cert_pem);
        assert_eq!(public(&starts(one.path(), 7).cert_pem), public(&first.cert_pem));

        // Its private key is nowhere in its folders.
        let secret = first.key_pem.lines().nth(1).unwrap().as_bytes();
        let mut folders = vec![one.path().to_owned()];
        while let Some(folder) = folders.pop() {
            for path in fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()) {
                match path.is_dir() {
                    true => folders.push(path),
                    false => assert!(!fs::read(&path).unwrap().windows(secret.len()).any(|at| at == secret), "{}", path.display()),
                }
            }
        }
    }
}
