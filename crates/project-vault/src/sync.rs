//! Zero-knowledge project sync cryptography.
//!
//! All subkeys are derived strictly on the client from an unlocked [`ProjectSecret`] via
//! HKDF-SHA256 bound to `(project_id, generation)`. Sync peers receive only opaque vault/blob
//! identifiers, authenticated AES-256-GCM CRDT envelopes, and streaming 64 KiB framed AEAD
//! media blobs.
use std::{
    fmt,
    io::{self, Cursor, Read, Write},
};

use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    hkdf, hmac,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{Error, ProjectSecret, Result, validate_project_id};

const VAULT_ID_DOMAIN: &[u8] = b"cozy-vault-id/1\0";
const SYNC_DOC_INFO: &[u8] = b"cozy-vault-sync-doc-v1";
const SYNC_BLOB_INFO: &[u8] = b"cozy-vault-sync-blob-v1";
const SYNC_BLOB_ID_INFO: &[u8] = b"cozy-vault-sync-blob-id-v1";
const DOC_AAD_DOMAIN: &str = "cozy-vault-doc/1";
const BLOB_AAD_DOMAIN: &[u8] = b"cozy-vault-blob/1\0";

/// Header magic for streaming framed AEAD media blobs.
pub const BLOB_MAGIC: &[u8; 5] = b"CZVB1";
/// Plaintext chunk size (64 KiB) for streaming framed AEAD media blobs.
pub const BLOB_CHUNK_BYTES: usize = 64 * 1024;
const NONCE_BYTES: usize = 12;
const TAG_BYTES: usize = 16;

/// Computes the deterministic, domain-separated opaque vault identifier for `project_id`:
/// `hex(sha256("cozy-vault-id/1\0" || project_id))` (64 lowercase hex characters).
pub fn opaque_vault_id(project_id: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(VAULT_ID_DOMAIN);
    hash.update(project_id.as_bytes());
    hex::encode(hash.finalize())
}

/// Kind of encrypted CRDT log entry carried in a [`SealedEnvelope`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeKind {
    Delta,
    Snapshot,
}

impl EnvelopeKind {
    /// Canonical lowercase wire name included in envelope AAD and JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Delta => "delta",
            Self::Snapshot => "snapshot",
        }
    }
}

/// Authenticated, zero-knowledge encrypted CRDT log envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedEnvelope {
    /// Deterministic `hex(sha256(nonce || ciphertext_with_tag))` for idempotent append retries.
    pub envelope_id: String,
    pub generation: u64,
    pub kind: EnvelopeKind,
    /// Fresh 96-bit AES-256-GCM nonce encoded as 24 lowercase hex characters.
    pub nonce: String,
    /// Standard base64-encoded AES-256-GCM ciphertext with trailing 16-byte authentication tag.
    pub ciphertext: String,
}

/// Client-side subkeys for zero-knowledge project sync, derived via HKDF-SHA256 and zeroized on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct SyncKeys {
    #[zeroize(skip)]
    project_id: String,
    #[zeroize(skip)]
    generation: u64,
    k_doc: [u8; 32],
    k_blob: [u8; 32],
    k_id: [u8; 32],
}

impl fmt::Debug for SyncKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SyncKeys")
            .field("project_id", &self.project_id)
            .field("generation", &self.generation)
            .field("k_doc", &"[REDACTED]")
            .field("k_blob", &"[REDACTED]")
            .field("k_id", &"[REDACTED]")
            .finish()
    }
}

impl SyncKeys {
    /// Derives domain-separated `K_doc`, `K_blob`, and `K_id` from an unlocked [`ProjectSecret`].
    pub fn derive(secret: &ProjectSecret) -> Result<Self> {
        Self::derive_for(secret, secret.project_id(), secret.generation())
    }

    /// Derives sync subkeys after verifying `secret` matches `(project_id, generation)`.
    pub fn derive_for(secret: &ProjectSecret, project_id: &str, generation: u64) -> Result<Self> {
        if secret.project_id() != project_id || secret.generation() != generation {
            return Err(Error::WrongProject);
        }
        secret.with_bytes(|ikm| Self::derive_raw(ikm, project_id, generation))
    }

    fn derive_raw(ikm: &[u8], project_id: &str, generation: u64) -> Result<Self> {
        validate_project_id(project_id)?;
        if generation == 0 {
            return Err(Error::Format("generation must be positive"));
        }
        let mut salt = Vec::with_capacity(project_id.len() + 8);
        salt.extend_from_slice(project_id.as_bytes());
        salt.extend_from_slice(&generation.to_be_bytes());
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(ikm);

        let k_doc = expand_subkey(&prk, SYNC_DOC_INFO)?;
        let k_blob = expand_subkey(&prk, SYNC_BLOB_INFO)?;
        let k_id = expand_subkey(&prk, SYNC_BLOB_ID_INFO)?;

        Ok(Self {
            project_id: project_id.to_owned(),
            generation,
            k_doc,
            k_blob,
            k_id,
        })
    }

    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Opaque vault identifier for this project.
    pub fn vault_id(&self) -> String {
        opaque_vault_id(&self.project_id)
    }

    /// Computes the project-and-generation-scoped opaque blob identifier:
    /// `hex(HMAC-SHA256(K_id, plaintext_sha256))`.
    ///
    /// Deterministic within `(project_id, generation)` for deduplication, while cryptographically
    /// unlinkable across distinct projects or key generations.
    pub fn opaque_blob_id(&self, plaintext_sha256: &str) -> String {
        let key = hmac::Key::new(hmac::HMAC_SHA256, &self.k_id);
        let tag = hmac::sign(&key, plaintext_sha256.as_bytes());
        hex::encode(tag.as_ref())
    }

    /// Encrypts a CRDT delta or snapshot into an authenticated [`SealedEnvelope`].
    pub fn seal_envelope(&self, kind: EnvelopeKind, plaintext: &[u8]) -> Result<SealedEnvelope> {
        let mut nonce = [0u8; NONCE_BYTES];
        getrandom::fill(&mut nonce).map_err(|_| Error::Random)?;

        let cipher = aes_gcm_key(&self.k_doc, Error::Encrypt)?;
        let aad = envelope_aad(&self.project_id, self.generation, kind)?;
        let mut body = Zeroizing::new(plaintext.to_vec());
        cipher
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(aad.as_slice()),
                &mut *body,
            )
            .map_err(|_| Error::Encrypt)?;

        let envelope_id = compute_envelope_id(&nonce, &body);
        Ok(SealedEnvelope {
            envelope_id,
            generation: self.generation,
            kind,
            nonce: hex::encode(nonce),
            ciphertext: STANDARD.encode(&*body),
        })
    }

    /// Authenticates and decrypts a [`SealedEnvelope`], rejecting tampered ciphertext, mismatched
    /// `envelope_id`, wrong generation, wrong project, or swapped [`EnvelopeKind`].
    pub fn open_envelope(&self, env: &SealedEnvelope) -> Result<Vec<u8>> {
        if env.generation != self.generation {
            return Err(Error::WrongProject);
        }
        if env.nonce.len() != NONCE_BYTES * 2
            || !env.nonce.bytes().all(|b| b.is_ascii_hexdigit())
            || env.envelope_id.len() != 64
            || !env.envelope_id.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(Error::Unlock);
        }
        let nonce: [u8; NONCE_BYTES] = hex::decode(&env.nonce)
            .map_err(|_| Error::Unlock)?
            .try_into()
            .map_err(|_| Error::Unlock)?;
        let mut body = Zeroizing::new(
            STANDARD
                .decode(&env.ciphertext)
                .map_err(|_| Error::Unlock)?,
        );
        if body.len() < TAG_BYTES {
            return Err(Error::Unlock);
        }
        if compute_envelope_id(&nonce, &body) != env.envelope_id {
            return Err(Error::Unlock);
        }

        let cipher = aes_gcm_key(&self.k_doc, Error::Unlock)?;
        let aad = envelope_aad(&self.project_id, self.generation, env.kind)?;
        let opened = cipher
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(aad.as_slice()),
                &mut body,
            )
            .map_err(|_| Error::Unlock)?;
        Ok(opened.to_vec())
    }

    /// Streams plaintext from `reader`, encrypting into 64 KiB `CZVB1` AEAD frames written to
    /// `writer`. Returns the total number of plaintext bytes sealed.
    pub fn seal_blob_stream<R: Read, W: Write>(
        &self,
        blob_id: &str,
        mut reader: R,
        mut writer: W,
    ) -> Result<u64> {
        if blob_id.is_empty() {
            return Err(Error::Format("blob id must not be empty"));
        }
        let cipher = aes_gcm_key(&self.k_blob, Error::Encrypt)?;
        writer.write_all(BLOB_MAGIC)?;

        // Read up to CHUNK + 1 bytes so exact multiples of BLOB_CHUNK_BYTES know whether EOF
        // follows immediately without emitting an extra empty trailing chunk.
        let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES + 1]);
        let mut filled = read_up_to(&mut reader, &mut buf)?;
        if filled == 0 {
            seal_blob_chunk(
                &cipher,
                &self.project_id,
                self.generation,
                blob_id,
                0,
                true,
                &[],
                &mut writer,
            )?;
            return Ok(0);
        }

        let mut chunk_index = 0u64;
        let mut total_plaintext = 0u64;
        loop {
            if filled <= BLOB_CHUNK_BYTES {
                seal_blob_chunk(
                    &cipher,
                    &self.project_id,
                    self.generation,
                    blob_id,
                    chunk_index,
                    true,
                    &buf[..filled],
                    &mut writer,
                )?;
                total_plaintext = total_plaintext
                    .checked_add(filled as u64)
                    .ok_or(Error::Encrypt)?;
                break;
            }

            seal_blob_chunk(
                &cipher,
                &self.project_id,
                self.generation,
                blob_id,
                chunk_index,
                false,
                &buf[..BLOB_CHUNK_BYTES],
                &mut writer,
            )?;
            total_plaintext = total_plaintext
                .checked_add(BLOB_CHUNK_BYTES as u64)
                .ok_or(Error::Encrypt)?;
            chunk_index = chunk_index.checked_add(1).ok_or(Error::Encrypt)?;

            buf[0] = buf[BLOB_CHUNK_BYTES];
            let more = read_up_to(&mut reader, &mut buf[1..])?;
            filled = 1 + more;
        }

        Ok(total_plaintext)
    }

    /// Streams `CZVB1` framed AEAD ciphertext from `reader`, authenticating every 64 KiB chunk
    /// and writing plaintext to `writer`. Returns the total number of plaintext bytes written.
    ///
    /// Rejects invalid headers, 0-chunk files, truncated streams, trailing bytes after the final
    /// chunk, chunk reordering, and cross-blob/cross-project/cross-generation substitution.
    pub fn open_blob_stream<R: Read, W: Write>(
        &self,
        blob_id: &str,
        mut reader: R,
        mut writer: W,
    ) -> Result<u64> {
        if blob_id.is_empty() {
            return Err(Error::Format("blob id must not be empty"));
        }
        let mut magic = [0u8; BLOB_MAGIC.len()];
        read_exact_header(&mut reader, &mut magic)?;
        if &magic != BLOB_MAGIC {
            return Err(Error::Format("invalid encrypted blob header"));
        }

        let cipher = aes_gcm_key(&self.k_blob, Error::Unlock)?;
        let mut chunk_index = 0u64;
        let mut total_plaintext = 0u64;
        let mut saw_final = false;
        let mut frame_buf = Zeroizing::new(Vec::with_capacity(BLOB_CHUNK_BYTES + TAG_BYTES));

        loop {
            let Some(flags) = read_optional_byte(&mut reader)? else {
                if !saw_final {
                    return Err(Error::Unlock);
                }
                break;
            };
            if saw_final {
                return Err(Error::Unlock);
            }
            let is_final = match flags {
                0 => false,
                1 => true,
                _ => return Err(Error::Format("invalid encrypted blob chunk flags")),
            };

            let mut len_bytes = [0u8; 4];
            read_exact_body(&mut reader, &mut len_bytes)?;
            let ciphertext_len = u32::from_be_bytes(len_bytes) as usize;
            if !(TAG_BYTES..=BLOB_CHUNK_BYTES + TAG_BYTES).contains(&ciphertext_len) {
                return Err(Error::Format("invalid encrypted blob chunk length"));
            }

            let mut nonce = [0u8; NONCE_BYTES];
            read_exact_body(&mut reader, &mut nonce)?;

            frame_buf.resize(ciphertext_len, 0);
            read_exact_body(&mut reader, &mut frame_buf[..ciphertext_len])?;

            let aad = blob_chunk_aad(
                &self.project_id,
                self.generation,
                blob_id,
                chunk_index,
                is_final,
            );
            let opened = cipher
                .open_in_place(
                    Nonce::assume_unique_for_key(nonce),
                    Aad::from(aad.as_slice()),
                    &mut frame_buf[..ciphertext_len],
                )
                .map_err(|_| Error::Unlock)?;

            writer.write_all(opened)?;
            total_plaintext = total_plaintext
                .checked_add(opened.len() as u64)
                .ok_or(Error::Unlock)?;

            if is_final {
                saw_final = true;
            } else {
                chunk_index = chunk_index.checked_add(1).ok_or(Error::Unlock)?;
            }
        }

        Ok(total_plaintext)
    }

    /// Convenience wrapper over [`Self::seal_blob_stream`] for in-memory buffers.
    pub fn seal_blob_bytes(&self, blob_id: &str, plaintext: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(BLOB_MAGIC.len() + plaintext.len() + 64);
        self.seal_blob_stream(blob_id, Cursor::new(plaintext), &mut out)?;
        Ok(out)
    }

    /// Convenience wrapper over [`Self::open_blob_stream`] for in-memory buffers.
    pub fn open_blob_bytes(&self, blob_id: &str, ciphertext: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(ciphertext.len());
        self.open_blob_stream(blob_id, Cursor::new(ciphertext), &mut out)?;
        Ok(out)
    }
}

fn expand_subkey(prk: &hkdf::Prk, info: &'static [u8]) -> Result<[u8; 32]> {
    let info_slices = [info];
    let okm = prk
        .expand(&info_slices, hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut key = [0u8; 32];
    okm.fill(&mut key).map_err(|_| Error::Encrypt)?;
    Ok(key)
}

fn aes_gcm_key(raw: &[u8; 32], on_err: Error) -> Result<LessSafeKey> {
    let unbound = UnboundKey::new(&AES_256_GCM, raw).map_err(|_| on_err)?;
    Ok(LessSafeKey::new(unbound))
}

fn envelope_aad(project_id: &str, generation: u64, kind: EnvelopeKind) -> Result<Vec<u8>> {
    serde_json::to_vec(&(DOC_AAD_DOMAIN, project_id, generation, kind.as_str()))
        .map_err(|_| Error::Encrypt)
}

fn compute_envelope_id(nonce: &[u8; NONCE_BYTES], ciphertext: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(nonce);
    hash.update(ciphertext);
    hex::encode(hash.finalize())
}

fn blob_chunk_aad(
    project_id: &str,
    generation: u64,
    blob_id: &str,
    chunk_index: u64,
    is_final: bool,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        BLOB_AAD_DOMAIN.len() + 4 + project_id.len() + 8 + 4 + blob_id.len() + 9,
    );
    aad.extend_from_slice(BLOB_AAD_DOMAIN);
    aad.extend_from_slice(&(project_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(project_id.as_bytes());
    aad.extend_from_slice(&generation.to_be_bytes());
    aad.extend_from_slice(&(blob_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(blob_id.as_bytes());
    aad.extend_from_slice(&chunk_index.to_be_bytes());
    aad.push(u8::from(is_final));
    aad
}

#[allow(clippy::too_many_arguments)]
fn seal_blob_chunk<W: Write>(
    cipher: &LessSafeKey,
    project_id: &str,
    generation: u64,
    blob_id: &str,
    chunk_index: u64,
    is_final: bool,
    plaintext: &[u8],
    writer: &mut W,
) -> Result<()> {
    let mut nonce = [0u8; NONCE_BYTES];
    getrandom::fill(&mut nonce).map_err(|_| Error::Random)?;

    let mut body = Zeroizing::new(Vec::with_capacity(plaintext.len() + TAG_BYTES));
    body.extend_from_slice(plaintext);
    let aad = blob_chunk_aad(project_id, generation, blob_id, chunk_index, is_final);
    cipher
        .seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad.as_slice()),
            &mut *body,
        )
        .map_err(|_| Error::Encrypt)?;

    let len = u32::try_from(body.len()).map_err(|_| Error::Encrypt)?;
    writer.write_all(&[u8::from(is_final)])?;
    writer.write_all(&len.to_be_bytes())?;
    writer.write_all(&nonce)?;
    writer.write_all(&body)?;
    Ok(())
}

fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(total)
}

fn read_optional_byte<R: Read>(reader: &mut R) -> io::Result<Option<u8>> {
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Ok(None),
            Ok(_) => return Ok(Some(byte[0])),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
}

fn read_exact_header<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<()> {
    reader.read_exact(buf).map_err(|err| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Error::Format("invalid encrypted blob header")
        } else {
            Error::Io(err)
        }
    })
}

fn read_exact_body<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<()> {
    reader.read_exact(buf).map_err(|err| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Error::Unlock
        } else {
            Error::Io(err)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Credential, Keybag, SecretString};

    struct ChunkedReader<'a> {
        data: &'a [u8],
        step: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.data.is_empty() {
                return Ok(0);
            }
            let n = self.data.len().min(buf.len()).min(self.step);
            buf[..n].copy_from_slice(&self.data[..n]);
            self.data = &self.data[n..];
            Ok(n)
        }
    }

    fn test_keys(project_id: &str, generation: u64, ikm: &[u8]) -> SyncKeys {
        SyncKeys::derive_raw(ikm, project_id, generation).expect("derive sync keys")
    }

    #[test]
    fn hkdf_domain_separation_and_generation_isolation() {
        let ikm = b"0123456789abcdef0123456789abcdef0123456789a";
        let g1 = test_keys("proj-alpha", 1, ikm);
        let g2 = test_keys("proj-alpha", 2, ikm);
        let other = test_keys("proj-beta", 1, ikm);

        assert_ne!(g1.k_doc, [0u8; 32]);
        assert_ne!(g1.k_blob, [0u8; 32]);
        assert_ne!(g1.k_id, [0u8; 32]);
        assert_ne!(g1.k_doc, g1.k_blob);
        assert_ne!(g1.k_doc, g1.k_id);
        assert_ne!(g1.k_blob, g1.k_id);

        // Generation and project bindings produce completely independent subkeys.
        assert_ne!(g1.k_doc, g2.k_doc);
        assert_ne!(g1.k_blob, g2.k_blob);
        assert_ne!(g1.k_id, g2.k_id);
        assert_ne!(g1.k_doc, other.k_doc);
        assert_ne!(g1.k_blob, other.k_blob);
        assert_ne!(g1.k_id, other.k_id);

        // Debug redacts key bytes.
        let dbg = format!("{g1:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&hex::encode(g1.k_doc)));
        assert!(!dbg.contains(&hex::encode(g1.k_blob)));
        assert!(!dbg.contains(&hex::encode(g1.k_id)));
    }

    #[test]
    fn opaque_vault_id_is_deterministic_and_domain_separated() {
        let a1 = opaque_vault_id("proj-alpha");
        let a2 = opaque_vault_id("proj-alpha");
        let b = opaque_vault_id("proj-beta");
        let raw_sha = hex::encode(Sha256::digest(b"proj-alpha"));

        assert_eq!(a1, a2);
        assert_eq!(a1.len(), 64);
        assert!(a1.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(a1, b);
        assert_ne!(a1, raw_sha);
    }

    #[test]
    fn opaque_blob_id_is_deterministic_within_project_and_unlinkable_across_projects() {
        let ikm_a = b"secret-a-0123456789abcdef0123456789abcdef01";
        let ikm_b = b"secret-b-0123456789abcdef0123456789abcdef01";
        let a_g1 = test_keys("proj-alpha", 1, ikm_a);
        let a_g2 = test_keys("proj-alpha", 2, ikm_a);
        let b_g1 = test_keys("proj-beta", 1, ikm_b);
        let b_same_ikm = test_keys("proj-beta", 1, ikm_a);

        let digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let id1 = a_g1.opaque_blob_id(digest);
        let id2 = a_g1.opaque_blob_id(digest);

        assert_eq!(id1, id2);
        assert_eq!(id1.len(), 64);
        assert!(id1.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(id1, a_g2.opaque_blob_id(digest));
        assert_ne!(id1, b_g1.opaque_blob_id(digest));
        assert_ne!(id1, b_same_ikm.opaque_blob_id(digest));
    }

    #[test]
    fn envelope_roundtrip_and_tamper_wrong_gen_wrong_kind_rejection() {
        let ikm = b"envelope-secret-0123456789abcdef01234567890";
        let keys_g1 = test_keys("proj-doc", 1, ikm);
        let keys_g2 = test_keys("proj-doc", 2, ikm);
        let keys_other = test_keys("proj-other", 1, ikm);

        let plaintext = b"{\"op\":\"insert_node\",\"prompt\":\"canary-secret-prompt\"}";
        let env1 = keys_g1
            .seal_envelope(EnvelopeKind::Delta, plaintext)
            .expect("seal delta");
        let env2 = keys_g1
            .seal_envelope(EnvelopeKind::Delta, plaintext)
            .expect("seal delta again");
        assert_ne!(env1.nonce, env2.nonce, "fresh 96-bit nonce per seal");
        assert_ne!(env1.envelope_id, env2.envelope_id);
        assert_eq!(env1.envelope_id.len(), 64);
        assert_eq!(keys_g1.open_envelope(&env1).expect("open delta"), plaintext);

        // Empty snapshot roundtrip.
        let snap = keys_g1
            .seal_envelope(EnvelopeKind::Snapshot, b"")
            .expect("seal empty snapshot");
        assert!(keys_g1.open_envelope(&snap).expect("open empty").is_empty());

        // Wrong kind rejected by AAD.
        let mut wrong_kind = env1.clone();
        wrong_kind.kind = EnvelopeKind::Snapshot;
        assert!(matches!(
            keys_g1.open_envelope(&wrong_kind),
            Err(Error::Unlock)
        ));

        // Tampered ciphertext rejected.
        let mut tampered = env1.clone();
        let mut raw = STANDARD.decode(&tampered.ciphertext).unwrap();
        raw[0] ^= 0xff;
        tampered.ciphertext = STANDARD.encode(&raw);
        let nonce_bytes: [u8; NONCE_BYTES] =
            hex::decode(&tampered.nonce).unwrap().try_into().unwrap();
        tampered.envelope_id = compute_envelope_id(&nonce_bytes, &raw);
        assert!(matches!(
            keys_g1.open_envelope(&tampered),
            Err(Error::Unlock)
        ));

        // Mismatched envelope_id rejected.
        let mut bad_id = env1.clone();
        bad_id.envelope_id = "0".repeat(64);
        assert!(matches!(keys_g1.open_envelope(&bad_id), Err(Error::Unlock)));

        // Wrong generation rejected (both header check and AEAD check if forged).
        assert!(matches!(
            keys_g2.open_envelope(&env1),
            Err(Error::WrongProject)
        ));
        let mut forged_gen = env1.clone();
        forged_gen.generation = 2;
        assert!(matches!(
            keys_g2.open_envelope(&forged_gen),
            Err(Error::Unlock)
        ));

        // Wrong project rejected.
        assert!(matches!(
            keys_other.open_envelope(&env1),
            Err(Error::Unlock)
        ));
    }

    #[test]
    fn blob_stream_multi_chunk_roundtrip_and_tamper_rejection() {
        let ikm = b"blob-secret-0123456789abcdef0123456789abcde";
        let keys = test_keys("proj-media", 1, ikm);
        let keys_g2 = test_keys("proj-media", 2, ikm);
        let blob_id = keys.opaque_blob_id("deadbeef");
        let other_blob_id = keys.opaque_blob_id("cafebabe");

        // Boundary sizes: 0, 1, 64KiB-1, 64KiB, 64KiB+1, 128KiB, 200_000 (multi-chunk).
        for size in [
            0usize,
            1,
            BLOB_CHUNK_BYTES - 1,
            BLOB_CHUNK_BYTES,
            BLOB_CHUNK_BYTES + 1,
            BLOB_CHUNK_BYTES * 2,
            200_000,
        ] {
            let plaintext: Vec<u8> = (0..size).map(|i| ((i * 31 + 7) % 251) as u8).collect();
            let mut sealed = Vec::new();
            let sealed_len = keys
                .seal_blob_stream(
                    &blob_id,
                    ChunkedReader {
                        data: &plaintext,
                        step: 137,
                    },
                    &mut sealed,
                )
                .expect("seal stream");
            assert_eq!(sealed_len, size as u64);
            assert!(sealed.starts_with(BLOB_MAGIC));

            let mut opened = Vec::new();
            let opened_len = keys
                .open_blob_stream(
                    &blob_id,
                    ChunkedReader {
                        data: &sealed,
                        step: 193,
                    },
                    &mut opened,
                )
                .expect("open stream");
            assert_eq!(opened_len, size as u64);
            assert_eq!(opened, plaintext);
        }

        // 0-chunk file (magic only) must be rejected.
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, BLOB_MAGIC),
            Err(Error::Unlock)
        ));

        // Wrong magic must be rejected.
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, b"CZVB2xxxx"),
            Err(Error::Format(_))
        ));

        // Build a 3-chunk blob (150 KiB) for structural attacks.
        let payload: Vec<u8> = (0..150_000usize).map(|i| (i % 253) as u8).collect();
        let sealed = keys
            .seal_blob_bytes(&blob_id, &payload)
            .expect("seal 150 KiB");
        assert_eq!(keys.open_blob_bytes(&blob_id, &sealed).unwrap(), payload);

        // Locate frame boundaries: [magic(5)][frame0][frame1][frame2].
        let frame0_start = BLOB_MAGIC.len();
        let frame0_ct_len = u32::from_be_bytes(
            sealed[frame0_start + 1..frame0_start + 5]
                .try_into()
                .unwrap(),
        ) as usize;
        let frame1_start = frame0_start + 1 + 4 + NONCE_BYTES + frame0_ct_len;
        let frame1_ct_len = u32::from_be_bytes(
            sealed[frame1_start + 1..frame1_start + 5]
                .try_into()
                .unwrap(),
        ) as usize;
        let frame2_start = frame1_start + 1 + 4 + NONCE_BYTES + frame1_ct_len;
        assert!(frame2_start < sealed.len());

        // Attack 1: Truncation after chunk 0 (non-final).
        let truncated = &sealed[..frame1_start];
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, truncated),
            Err(Error::Unlock)
        ));

        // Attack 2: Truncation + forging final flag on chunk 0 -> caught by AAD is_final_u8.
        let mut forged_final = truncated.to_vec();
        forged_final[frame0_start] = 1;
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, &forged_final),
            Err(Error::Unlock)
        ));

        // Attack 3: Trailing garbage after final chunk.
        let mut trailing = sealed.clone();
        trailing.push(0x00);
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, &trailing),
            Err(Error::Unlock)
        ));

        // Attack 4: Reordering chunk 0 and chunk 1 -> caught by AAD chunk_index_u64_be.
        let mut reordered = Vec::with_capacity(sealed.len());
        reordered.extend_from_slice(BLOB_MAGIC);
        reordered.extend_from_slice(&sealed[frame1_start..frame2_start]);
        reordered.extend_from_slice(&sealed[frame0_start..frame1_start]);
        reordered.extend_from_slice(&sealed[frame2_start..]);
        assert!(matches!(
            keys.open_blob_bytes(&blob_id, &reordered),
            Err(Error::Unlock)
        ));

        // Attack 5: Cross-blob substitution -> caught by AAD blob_id.
        assert!(matches!(
            keys.open_blob_bytes(&other_blob_id, &sealed),
            Err(Error::Unlock)
        ));

        // Attack 6: Wrong generation keys.
        assert!(matches!(
            keys_g2.open_blob_bytes(&blob_id, &sealed),
            Err(Error::Unlock)
        ));
    }

    #[test]
    fn derive_from_unlocked_project_secret_roundtrip() {
        let created = Keybag::create("proj-real", SecretString::from("passphrase-123".to_owned()))
            .expect("create keybag");
        let unlocked = created
            .keybag
            .unlock(Credential::Recovery(SecretString::from(
                created.recovery_secret.expose().to_owned(),
            )))
            .expect("unlock via recovery");
        let keys = SyncKeys::derive(&unlocked).expect("derive sync keys");
        assert_eq!(keys.project_id(), "proj-real");
        assert_eq!(keys.generation(), 1);
        assert_eq!(keys.vault_id(), opaque_vault_id("proj-real"));
        assert!(matches!(
            SyncKeys::derive_for(&unlocked, "other-proj", 1),
            Err(Error::WrongProject)
        ));
        assert!(matches!(
            SyncKeys::derive_for(&unlocked, "proj-real", 2),
            Err(Error::WrongProject)
        ));

        let env = keys
            .seal_envelope(EnvelopeKind::Delta, b"hello vault")
            .expect("seal");
        assert_eq!(keys.open_envelope(&env).expect("open"), b"hello vault");

        let blob_id = keys.opaque_blob_id("abc123");
        let ct = keys
            .seal_blob_bytes(&blob_id, b"media-bytes")
            .expect("seal blob");
        assert_eq!(
            keys.open_blob_bytes(&blob_id, &ct).expect("open blob"),
            b"media-bytes"
        );
    }
}
