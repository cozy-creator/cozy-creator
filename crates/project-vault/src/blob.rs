//! Shared streaming `CZVB1` AEAD blob codec.
//!
//! Used by both zero-knowledge project vault sync (`project_vault::sync`) and encrypted worker
//! object storage (`engine::ephemeral`). Every blob is framed as:
//!
//! ```text
//! [magic: "CZVB1" (5 bytes)]
//! [frame 0] [frame 1] ... [final frame]
//! ```
//!
//! Each frame is:
//!
//! ```text
//! [is_final: u8 (0 or 1)]
//! [ciphertext_len: u32 BE (plaintext_len + 16)]
//! [nonce: 12 random bytes]
//! [ciphertext || 16-byte AES-256-GCM tag]
//! ```
//!
//! Canonical writers (`seal_stream`, `ChunkedEncryptingWriter`) emit strictly `64 KiB` plaintext
//! chunks for every non-final frame (`65_569` bytes per frame on disk), enabling O(1) random
//! access via `5 + chunk_index * 65_569` with a single `64 KiB` zeroizing chunk cache in
//! [`DecryptingFileReader`].
use std::{
    fmt,
    fs::File,
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::Path,
};

use aws_lc_rs::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::{Error, Result};

/// Header magic for streaming framed AEAD blobs.
pub const BLOB_MAGIC: &[u8; 5] = b"CZVB1";
/// Plaintext chunk size (64 KiB) for streaming framed AEAD blobs.
pub const BLOB_CHUNK_BYTES: usize = 64 * 1024;
/// AES-256-GCM nonce length in bytes.
pub const NONCE_BYTES: usize = 12;
/// AES-256-GCM authentication tag length in bytes.
pub const TAG_BYTES: usize = 16;
/// Byte length of the `CZVB1` file header (`BLOB_MAGIC`).
pub const HEADER_BYTES: u64 = BLOB_MAGIC.len() as u64;
/// Per-frame header overhead: `flags (1) + ciphertext_len (4) + nonce (12)`.
pub const FRAME_HEADER_BYTES: u64 = (1 + 4 + NONCE_BYTES) as u64;
/// Per-frame total overhead (header + 16-byte AEAD tag).
pub const FRAME_OVERHEAD_BYTES: u64 = FRAME_HEADER_BYTES + TAG_BYTES as u64;
/// Exact on-disk byte stride of every full 64 KiB non-final frame (`1 + 4 + 12 + 65536 + 16`).
pub const FULL_FRAME_BYTES: u64 = FRAME_OVERHEAD_BYTES + BLOB_CHUNK_BYTES as u64;
/// Minimum valid `CZVB1` blob size on disk (header + single empty final frame = 38 bytes).
pub const MIN_SEALED_BYTES: u64 = HEADER_BYTES + FRAME_OVERHEAD_BYTES;

/// Redacted, zeroizing 256-bit AES-256-GCM key for `CZVB1` blobs.
#[derive(Clone)]
pub struct BlobKey(Zeroizing<[u8; 32]>);

impl BlobKey {
    /// Wraps raw 32-byte key material in a zeroizing [`BlobKey`].
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Generates a fresh 256-bit key from OS randomness.
    pub fn generate() -> Result<Self> {
        let mut raw = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *raw).map_err(|_| Error::Random)?;
        Ok(Self(raw))
    }

    /// Exposes the raw 32-byte key slice.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    fn less_safe_key(&self, on_err: Error) -> Result<LessSafeKey> {
        let unbound = UnboundKey::new(&AES_256_GCM, self.as_bytes()).map_err(|_| on_err)?;
        Ok(LessSafeKey::new(unbound))
    }
}

impl fmt::Debug for BlobKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BlobKey([REDACTED])")
    }
}

/// Domain-separated authenticated associated data binding for a `CZVB1` blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobAadContext<'a> {
    pub domain: &'a [u8],
    pub scope: &'a str,
    pub generation: u64,
    pub blob_id: &'a str,
}

impl<'a> BlobAadContext<'a> {
    fn validate(self) -> Result<()> {
        if self.domain.is_empty() {
            return Err(Error::Format("blob aad domain must not be empty"));
        }
        if self.blob_id.is_empty() {
            return Err(Error::Format("blob id must not be empty"));
        }
        Ok(())
    }

    fn to_owned(self) -> OwnedBlobAad {
        OwnedBlobAad {
            domain: self.domain.to_vec(),
            scope: self.scope.to_owned(),
            generation: self.generation,
            blob_id: self.blob_id.to_owned(),
        }
    }
}

#[derive(Clone, Debug)]
struct OwnedBlobAad {
    domain: Vec<u8>,
    scope: String,
    generation: u64,
    blob_id: String,
}

impl OwnedBlobAad {
    fn as_context(&self) -> BlobAadContext<'_> {
        BlobAadContext {
            domain: &self.domain,
            scope: &self.scope,
            generation: self.generation,
            blob_id: &self.blob_id,
        }
    }
}

fn build_chunk_aad(ctx: BlobAadContext<'_>, chunk_index: u64, is_final: bool) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        ctx.domain.len() + 4 + ctx.scope.len() + 8 + 4 + ctx.blob_id.len() + 9,
    );
    aad.extend_from_slice(ctx.domain);
    aad.extend_from_slice(&(ctx.scope.len() as u32).to_be_bytes());
    aad.extend_from_slice(ctx.scope.as_bytes());
    aad.extend_from_slice(&ctx.generation.to_be_bytes());
    aad.extend_from_slice(&(ctx.blob_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(ctx.blob_id.as_bytes());
    aad.extend_from_slice(&chunk_index.to_be_bytes());
    aad.push(u8::from(is_final));
    aad
}

fn seal_chunk<W: Write>(
    cipher: &LessSafeKey,
    ctx: BlobAadContext<'_>,
    chunk_index: u64,
    is_final: bool,
    plaintext: &[u8],
    writer: &mut W,
) -> Result<()> {
    let mut nonce = [0u8; NONCE_BYTES];
    getrandom::fill(&mut nonce).map_err(|_| Error::Random)?;

    let mut body = Zeroizing::new(Vec::with_capacity(plaintext.len() + TAG_BYTES));
    body.extend_from_slice(plaintext);
    let aad = build_chunk_aad(ctx, chunk_index, is_final);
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

/// Summary returned by [`ChunkedEncryptingWriter::finish`].
pub struct SealedBlob<W> {
    pub writer: W,
    /// SHA-256 digest of the plaintext stream, computed in the same pass as encryption.
    pub sha256: [u8; 32],
    /// Total number of plaintext bytes encrypted.
    pub plaintext_len: u64,
}

impl<W> SealedBlob<W> {
    /// Lowercase hex encoding of [`Self::sha256`].
    pub fn sha256_hex(&self) -> String {
        hex::encode(self.sha256)
    }
}

/// Streaming single-pass `CZVB1` writer that encrypts 64 KiB AEAD frames and hashes plaintext
/// SHA-256 simultaneously without buffering the whole payload in RAM.
///
/// Exact multiples of 64 KiB never emit a spurious trailing empty chunk: a full 64 KiB buffer is
/// emitted as a non-final frame only when the next plaintext byte arrives, and [`Self::finish`]
/// emits whatever remains (including 0 bytes for an empty blob) with `is_final = true`.
pub struct ChunkedEncryptingWriter<W: Write> {
    writer: W,
    cipher: LessSafeKey,
    aad: OwnedBlobAad,
    buf: Zeroizing<Vec<u8>>,
    chunk_index: u64,
    plaintext_len: u64,
    hasher: Sha256,
    finished: bool,
}

impl<W: Write> ChunkedEncryptingWriter<W> {
    /// Creates a new `CZVB1` writer and immediately emits the 5-byte `BLOB_MAGIC` header.
    pub fn new(key: &BlobKey, aad: BlobAadContext<'_>, mut writer: W) -> Result<Self> {
        aad.validate()?;
        let cipher = key.less_safe_key(Error::Encrypt)?;
        writer.write_all(BLOB_MAGIC)?;
        Ok(Self {
            writer,
            cipher,
            aad: aad.to_owned(),
            buf: Zeroizing::new(Vec::with_capacity(BLOB_CHUNK_BYTES)),
            chunk_index: 0,
            plaintext_len: 0,
            hasher: Sha256::new(),
            finished: false,
        })
    }

    /// Total plaintext bytes accepted so far.
    pub fn plaintext_len(&self) -> u64 {
        self.plaintext_len
    }

    fn flush_non_final(&mut self) -> Result<()> {
        debug_assert_eq!(self.buf.len(), BLOB_CHUNK_BYTES);
        seal_chunk(
            &self.cipher,
            self.aad.as_context(),
            self.chunk_index,
            false,
            &self.buf,
            &mut self.writer,
        )?;
        self.chunk_index = self.chunk_index.checked_add(1).ok_or(Error::Encrypt)?;
        self.buf.clear();
        Ok(())
    }

    /// Writes `data` into the encrypted stream, sealing full 64 KiB frames as needed.
    pub fn write_plaintext(&mut self, mut data: &[u8]) -> Result<()> {
        if self.finished {
            return Err(Error::Encrypt);
        }
        if data.is_empty() {
            return Ok(());
        }
        self.hasher.update(data);
        self.plaintext_len = self
            .plaintext_len
            .checked_add(data.len() as u64)
            .ok_or(Error::Encrypt)?;

        while !data.is_empty() {
            if self.buf.len() == BLOB_CHUNK_BYTES {
                self.flush_non_final()?;
            }
            let space = BLOB_CHUNK_BYTES - self.buf.len();
            let take = space.min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
        }
        Ok(())
    }

    /// Seals the final chunk (even when empty for a 0-byte blob), flushes the underlying writer,
    /// and returns the plaintext SHA-256 digest and byte length.
    pub fn finish(mut self) -> Result<SealedBlob<W>> {
        if self.finished {
            return Err(Error::Encrypt);
        }
        self.finished = true;
        seal_chunk(
            &self.cipher,
            self.aad.as_context(),
            self.chunk_index,
            true,
            &self.buf,
            &mut self.writer,
        )?;
        self.buf.clear();
        self.writer.flush()?;
        let digest = self.hasher.finalize();
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&digest);
        Ok(SealedBlob {
            writer: self.writer,
            sha256,
            plaintext_len: self.plaintext_len,
        })
    }
}

impl<W: Write> Write for ChunkedEncryptingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_plaintext(buf).map_err(|err| match err {
            Error::Io(io_err) => io_err,
            other => io::Error::other(other.to_string()),
        })?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Streams plaintext from `reader`, encrypting into 64 KiB `CZVB1` AEAD frames written to
/// `writer`. Returns the total number of plaintext bytes sealed.
pub fn seal_stream<R: Read, W: Write>(
    key: &BlobKey,
    aad: BlobAadContext<'_>,
    mut reader: R,
    writer: W,
) -> Result<u64> {
    let mut enc = ChunkedEncryptingWriter::new(key, aad, writer)?;
    let mut buf = Zeroizing::new(vec![0u8; BLOB_CHUNK_BYTES]);
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => enc.write_plaintext(&buf[..n])?,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(Error::Io(err)),
        }
    }
    let sealed = enc.finish()?;
    Ok(sealed.plaintext_len)
}

/// Convenience wrapper over [`seal_stream`] for in-memory buffers.
pub fn seal_bytes(key: &BlobKey, aad: BlobAadContext<'_>, plaintext: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(BLOB_MAGIC.len() + plaintext.len() + 64);
    seal_stream(key, aad, Cursor::new(plaintext), &mut out)?;
    Ok(out)
}

/// Streams `CZVB1` framed AEAD ciphertext from `reader`, authenticating every 64 KiB chunk
/// and writing plaintext to `writer`. Returns the total number of plaintext bytes written.
///
/// Rejects invalid headers, 0-chunk files, truncated streams, trailing bytes after the final
/// chunk, chunk reordering, and cross-blob/cross-scope/cross-generation substitution.
pub fn open_stream<R: Read, W: Write>(
    key: &BlobKey,
    aad: BlobAadContext<'_>,
    mut reader: R,
    mut writer: W,
) -> Result<u64> {
    aad.validate()?;
    let mut magic = [0u8; BLOB_MAGIC.len()];
    read_exact_header(&mut reader, &mut magic)?;
    if &magic != BLOB_MAGIC {
        return Err(Error::Format("invalid encrypted blob header"));
    }

    let cipher = key.less_safe_key(Error::Unlock)?;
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

        let chunk_aad = build_chunk_aad(aad, chunk_index, is_final);
        let opened = cipher
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(chunk_aad.as_slice()),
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

/// Convenience wrapper over [`open_stream`] for in-memory buffers.
pub fn open_bytes(key: &BlobKey, aad: BlobAadContext<'_>, ciphertext: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(ciphertext.len());
    open_stream(key, aad, Cursor::new(ciphertext), &mut out)?;
    Ok(out)
}

/// Computes the plaintext byte length and last chunk index of a canonical `CZVB1` file from its
/// on-disk byte length.
pub fn plaintext_len_from_sealed_len(sealed_len: u64) -> Result<(u64, u64)> {
    if sealed_len < MIN_SEALED_BYTES {
        return Err(Error::Format("encrypted blob is too short"));
    }
    let body_len = sealed_len - HEADER_BYTES;
    let full_chunks = (body_len - 1) / FULL_FRAME_BYTES;
    let last_frame_len = body_len - full_chunks * FULL_FRAME_BYTES;
    if last_frame_len < FRAME_OVERHEAD_BYTES {
        return Err(Error::Format("encrypted blob has truncated final frame"));
    }
    let last_plaintext = last_frame_len - FRAME_OVERHEAD_BYTES;
    if full_chunks > 0 && last_plaintext == 0 {
        return Err(Error::Format("encrypted blob has unexpected empty trailing chunk"));
    }
    let plaintext_len = full_chunks
        .checked_mul(BLOB_CHUNK_BYTES as u64)
        .and_then(|n| n.checked_add(last_plaintext))
        .ok_or(Error::Format("encrypted blob length overflow"))?;
    Ok((plaintext_len, full_chunks))
}

/// Random-access `Read + Seek` decrypting reader over a canonical `CZVB1` file.
///
/// Seeks directly to `5 + chunk_index * 65569` in O(1), authenticates the AES-256-GCM tag on
/// every chunk read, and keeps at most one 64 KiB `Zeroizing<Vec<u8>>` plaintext chunk in RAM.
pub struct DecryptingFileReader {
    file: File,
    cipher: LessSafeKey,
    aad: OwnedBlobAad,
    sealed_len: u64,
    plaintext_len: u64,
    last_chunk_index: u64,
    pos: u64,
    cached_index: Option<u64>,
    cached_chunk: Zeroizing<Vec<u8>>,
}

impl DecryptingFileReader {
    /// Opens an already-open `CZVB1` file, validates the magic header and canonical frame geometry,
    /// and (for 0-byte blobs) authenticates the empty final frame immediately.
    pub fn open(mut file: File, key: &BlobKey, aad: BlobAadContext<'_>) -> Result<Self> {
        aad.validate()?;
        let sealed_len = file.metadata()?.len();
        let (plaintext_len, last_chunk_index) = plaintext_len_from_sealed_len(sealed_len)?;

        file.seek(SeekFrom::Start(0))?;
        let mut magic = [0u8; BLOB_MAGIC.len()];
        read_exact_header(&mut file, &mut magic)?;
        if &magic != BLOB_MAGIC {
            return Err(Error::Format("invalid encrypted blob header"));
        }

        let cipher = key.less_safe_key(Error::Unlock)?;
        let mut reader = Self {
            file,
            cipher,
            aad: aad.to_owned(),
            sealed_len,
            plaintext_len,
            last_chunk_index,
            pos: 0,
            cached_index: None,
            // Pre-allocate full chunk capacity so seeking from a short tail chunk to a full 64 KiB
            // chunk never reallocates and frees an unzeroized plaintext buffer.
            cached_chunk: Zeroizing::new(Vec::with_capacity(BLOB_CHUNK_BYTES)),
        };

        // 0-byte blobs never enter the chunk loop on Read::read; authenticate chunk 0 now so
        // tampered or wrong-key empty files fail on open.
        if plaintext_len == 0 {
            reader.load_chunk(0)?;
        }

        Ok(reader)
    }

    /// Convenience wrapper over [`Self::open`] opening `path` read-only.
    pub fn open_path(path: &Path, key: &BlobKey, aad: BlobAadContext<'_>) -> Result<Self> {
        let file = File::open(path)?;
        Self::open(file, key, aad)
    }

    /// Total plaintext byte length of the blob.
    pub fn plaintext_len(&self) -> u64 {
        self.plaintext_len
    }

    /// Reads exact plaintext bytes at `offset` without modifying the current seek cursor.
    pub fn read_exact_at(&mut self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "offset overflow"))?;
        if end > self.plaintext_len {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        let saved = self.pos;
        self.pos = offset;
        let result = self.read_exact(buf);
        self.pos = saved;
        result
    }

    /// Reads exact plaintext bytes at `offset`, preserving typed vault [`Error`]s (such as
    /// [`Error::Unlock`] on AEAD tag failure) without downgrading them to `io::Error`.
    pub(crate) fn read_exact_at_checked(&mut self, buf: &mut [u8], offset: u64) -> Result<()> {
        let len_u64 = u64::try_from(buf.len()).map_err(|_| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range length overflow",
            ))
        })?;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range offset overflow",
            ))
        })?;
        if end > self.plaintext_len {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "byte range out of bounds",
            )));
        }
        if buf.is_empty() {
            if self.plaintext_len > 0 {
                let probe_chunk = offset.min(self.plaintext_len - 1) / BLOB_CHUNK_BYTES as u64;
                self.load_chunk(probe_chunk)?;
            }
            return Ok(());
        }
        let mut cur_offset = offset;
        let mut written = 0usize;
        while written < buf.len() {
            let chunk_index = cur_offset / BLOB_CHUNK_BYTES as u64;
            let in_chunk = (cur_offset % BLOB_CHUNK_BYTES as u64) as usize;
            if let Err(err) = self.load_chunk(chunk_index) {
                buf[..written].zeroize();
                return Err(err);
            }
            let available = self.cached_chunk.len().saturating_sub(in_chunk);
            if available == 0 {
                buf[..written].zeroize();
                return Err(Error::Unlock);
            }
            let take = (buf.len() - written).min(available);
            buf[written..written + take]
                .copy_from_slice(&self.cached_chunk[in_chunk..in_chunk + take]);
            written += take;
            cur_offset += take as u64;
        }
        Ok(())
    }

    fn clear_cache(&mut self) {
        self.cached_chunk.as_mut_slice().zeroize();
        self.cached_chunk.clear();
        self.cached_index = None;
    }

    fn load_chunk(&mut self, chunk_index: u64) -> Result<()> {
        if self.cached_index == Some(chunk_index) {
            return Ok(());
        }
        if let Err(err) = self.load_chunk_inner(chunk_index) {
            self.clear_cache();
            return Err(err);
        }
        Ok(())
    }

    fn load_chunk_inner(&mut self, chunk_index: u64) -> Result<()> {
        if chunk_index > self.last_chunk_index {
            return Err(Error::Unlock);
        }
        let frame_offset = HEADER_BYTES
            .checked_add(
                chunk_index
                    .checked_mul(FULL_FRAME_BYTES)
                    .ok_or(Error::Unlock)?,
            )
            .ok_or(Error::Unlock)?;
        self.file.seek(SeekFrom::Start(frame_offset))?;

        let mut header = [0u8; 1 + 4 + NONCE_BYTES];
        read_exact_body(&mut self.file, &mut header)?;

        let is_final = match header[0] {
            0 => false,
            1 => true,
            _ => return Err(Error::Format("invalid encrypted blob chunk flags")),
        };
        let expect_final = chunk_index == self.last_chunk_index;
        if is_final != expect_final {
            return Err(Error::Unlock);
        }

        let ct_len = u32::from_be_bytes([header[1], header[2], header[3], header[4]]) as usize;
        if is_final {
            if !(TAG_BYTES..=BLOB_CHUNK_BYTES + TAG_BYTES).contains(&ct_len) {
                return Err(Error::Format("invalid encrypted blob chunk length"));
            }
            let frame_end = frame_offset
                .checked_add(FRAME_HEADER_BYTES)
                .and_then(|n| n.checked_add(ct_len as u64))
                .ok_or(Error::Unlock)?;
            if frame_end != self.sealed_len {
                return Err(Error::Unlock);
            }
        } else if ct_len != BLOB_CHUNK_BYTES + TAG_BYTES {
            return Err(Error::Format("non-canonical encrypted blob chunk length"));
        }

        let nonce: [u8; NONCE_BYTES] = header[5..5 + NONCE_BYTES]
            .try_into()
            .map_err(|_| Error::Unlock)?;

        let mut frame_buf = Zeroizing::new(vec![0u8; ct_len]);
        read_exact_body(&mut self.file, &mut frame_buf)?;

        let chunk_aad = build_chunk_aad(self.aad.as_context(), chunk_index, is_final);
        let opened = self
            .cipher
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(chunk_aad.as_slice()),
                &mut frame_buf,
            )
            .map_err(|_| Error::Unlock)?;

        let pt_len = opened.len();
        self.cached_chunk.as_mut_slice().zeroize();
        self.cached_chunk.clear();
        self.cached_chunk.extend_from_slice(&frame_buf[..pt_len]);
        self.cached_index = Some(chunk_index);
        Ok(())
    }
}

impl Read for DecryptingFileReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.plaintext_len {
            return Ok(0);
        }
        let chunk_index = self.pos / BLOB_CHUNK_BYTES as u64;
        let in_chunk = (self.pos % BLOB_CHUNK_BYTES as u64) as usize;
        self.load_chunk(chunk_index).map_err(|err| match err {
            Error::Io(io_err) => io_err,
            other => io::Error::new(io::ErrorKind::InvalidData, other.to_string()),
        })?;
        let available = self.cached_chunk.len().saturating_sub(in_chunk);
        if available == 0 {
            return Ok(0);
        }
        let n = buf.len().min(available);
        buf[..n].copy_from_slice(&self.cached_chunk[in_chunk..in_chunk + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for DecryptingFileReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(offset) => offset,
            SeekFrom::End(delta) => checked_offset(self.plaintext_len, delta)?,
            SeekFrom::Current(delta) => checked_offset(self.pos, delta)?,
        };
        self.pos = next;
        Ok(next)
    }
}

fn checked_offset(base: u64, delta: i64) -> io::Result<u64> {
    let next = if delta >= 0 {
        base.checked_add(delta as u64)
    } else {
        base.checked_sub(delta.unsigned_abs())
    };
    next.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid seek to a negative or overflowing position",
        )
    })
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

    fn test_aad<'a>(blob_id: &'a str) -> BlobAadContext<'a> {
        BlobAadContext {
            domain: b"cozy-test-blob/1\0",
            scope: "test-scope",
            generation: 1,
            blob_id,
        }
    }

    #[test]
    fn blob_key_debug_redacts_material() {
        let key = BlobKey::from_bytes([0x42u8; 32]);
        let dbg = format!("{key:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("4242"));
    }

    #[test]
    fn chunked_writer_and_stream_boundary_sizes_roundtrip_and_sha256() {
        let key = BlobKey::generate().expect("key");
        let aad = test_aad("blob-boundaries");

        for size in [
            0usize,
            1,
            BLOB_CHUNK_BYTES - 1,
            BLOB_CHUNK_BYTES,
            BLOB_CHUNK_BYTES + 1,
            BLOB_CHUNK_BYTES * 2,
            200_000,
            262_144,
        ] {
            let plaintext: Vec<u8> = (0..size).map(|i| ((i * 29 + 13) % 251) as u8).collect();
            let expected_sha = hex::encode(Sha256::digest(&plaintext));

            // Write via ChunkedEncryptingWriter in uneven pieces.
            let mut sealed = Vec::new();
            let mut writer = ChunkedEncryptingWriter::new(&key, aad, &mut sealed).expect("writer");
            for piece in plaintext.chunks(1337) {
                writer.write_all(piece).expect("write");
            }
            let summary = writer.finish().expect("finish");
            assert_eq!(summary.plaintext_len, size as u64);
            assert_eq!(summary.sha256_hex(), expected_sha);
            assert!(sealed.starts_with(BLOB_MAGIC));

            // Verify canonical sealed length matches plaintext_len_from_sealed_len.
            let (derived_len, _) =
                plaintext_len_from_sealed_len(sealed.len() as u64).expect("derived len");
            assert_eq!(derived_len, size as u64);

            // Decrypt via open_stream.
            let opened = open_bytes(&key, aad, &sealed).expect("open_bytes");
            assert_eq!(opened, plaintext);
        }
    }

    #[test]
    fn decrypting_file_reader_empty_blob_and_tamper_rejected_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.czvb1");
        let key = BlobKey::generate().unwrap();
        let wrong_key = BlobKey::generate().unwrap();
        let aad = test_aad("empty-blob");

        let sealed = seal_bytes(&key, aad, b"").unwrap();
        assert_eq!(sealed.len() as u64, MIN_SEALED_BYTES);
        std::fs::write(&path, &sealed).unwrap();

        let mut reader = DecryptingFileReader::open_path(&path, &key, aad).unwrap();
        assert_eq!(reader.plaintext_len(), 0);
        let mut out = Vec::new();
        assert_eq!(reader.read_to_end(&mut out).unwrap(), 0);
        assert_eq!(reader.seek(SeekFrom::End(0)).unwrap(), 0);
        assert_eq!(reader.seek(SeekFrom::Start(0)).unwrap(), 0);

        // Wrong key or wrong AAD must fail immediately on open for 0-byte blobs.
        assert!(matches!(
            DecryptingFileReader::open_path(&path, &wrong_key, aad),
            Err(Error::Unlock)
        ));
        assert!(matches!(
            DecryptingFileReader::open_path(&path, &key, test_aad("other")),
            Err(Error::Unlock)
        ));

        // Tampered tag byte must fail immediately on open.
        let mut tampered = sealed.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        std::fs::write(&path, &tampered).unwrap();
        assert!(matches!(
            DecryptingFileReader::open_path(&path, &key, aad),
            Err(Error::Unlock)
        ));
    }

    #[test]
    fn decrypting_file_reader_o1_random_seek_and_tamper_detection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.czvb1");
        let key = BlobKey::generate().unwrap();
        let aad = test_aad("multi-chunk");

        // >200 KiB => 4 chunks (64 KiB + 64 KiB + 64 KiB + 32_144 B).
        let plaintext: Vec<u8> = (0..228_752usize).map(|i| ((i * 73 + 19) % 251) as u8).collect();
        {
            let file = File::create(&path).unwrap();
            let mut enc = ChunkedEncryptingWriter::new(&key, aad, file).unwrap();
            enc.write_all(&plaintext).unwrap();
            let summary = enc.finish().unwrap();
            assert_eq!(summary.plaintext_len, plaintext.len() as u64);
        }

        let mut reader = DecryptingFileReader::open_path(&path, &key, aad).unwrap();
        assert_eq!(reader.plaintext_len(), plaintext.len() as u64);

        // Jump straight to chunk 3 (O(1) seek without touching chunks 0..2).
        assert_eq!(reader.seek(SeekFrom::Start(200_000)).unwrap(), 200_000);
        let mut slice = vec![0u8; 4096];
        reader.read_exact(&mut slice).unwrap();
        assert_eq!(slice, plaintext[200_000..204_096]);

        // Seek relative backward across chunk boundary (chunk 3 -> chunk 2).
        assert_eq!(reader.seek(SeekFrom::Current(-20_000)).unwrap(), 184_096);
        let mut cross = vec![0u8; 25_000];
        reader.read_exact(&mut cross).unwrap();
        assert_eq!(cross, plaintext[184_096..209_096]);

        // Seek from End.
        assert_eq!(reader.seek(SeekFrom::End(-512)).unwrap(), plaintext.len() as u64 - 512);
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, plaintext[plaintext.len() - 512..]);

        // Seek before start fails with InvalidInput.
        assert_eq!(
            reader.seek(SeekFrom::Start(10)).unwrap(),
            10
        );
        assert_eq!(
            reader.seek(SeekFrom::Current(-11)).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );

        // read_exact_at preserves seek position.
        reader.seek(SeekFrom::Start(1234)).unwrap();
        let mut at = vec![0u8; 100];
        reader.read_exact_at(&mut at, 65_500).unwrap();
        assert_eq!(at, plaintext[65_500..65_600]);
        assert_eq!(reader.stream_position().unwrap(), 1234);

        // Tamper one byte in chunk 2 on disk: reading chunk 0 still succeeds, reading chunk 2 fails!
        let mut raw = std::fs::read(&path).unwrap();
        let chunk2_payload = (HEADER_BYTES + 2 * FULL_FRAME_BYTES + FRAME_HEADER_BYTES + 10) as usize;
        raw[chunk2_payload] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();

        let mut tampered_reader = DecryptingFileReader::open_path(&path, &key, aad).unwrap();
        let mut ok_buf = vec![0u8; 64];
        tampered_reader.read_exact(&mut ok_buf).unwrap();
        assert_eq!(ok_buf, plaintext[..64]);

        tampered_reader
            .seek(SeekFrom::Start(2 * BLOB_CHUNK_BYTES as u64))
            .unwrap();
        let mut bad_buf = vec![0u8; 64];
        let err = tampered_reader.read_exact(&mut bad_buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // Stale plaintext from chunk 0 must be wiped from cache after chunk 2 AEAD failure.
        assert!(tampered_reader.cached_index.is_none());
        assert!(tampered_reader.cached_chunk.is_empty());
    }

    #[test]
    fn decrypting_file_reader_preallocates_cache_and_zeroizes_partial_buffer_on_aead_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial.czvb1");
        let key = BlobKey::generate().unwrap();
        let aad = test_aad("partial-zeroize");

        // 2 full chunks + short 500-byte tail chunk.
        let plaintext: Vec<u8> = (0..(BLOB_CHUNK_BYTES * 2 + 500))
            .map(|i| ((i * 37 + 11) % 251) as u8)
            .collect();
        let sealed = seal_bytes(&key, aad, &plaintext).unwrap();
        std::fs::write(&path, &sealed).unwrap();

        let mut reader = DecryptingFileReader::open_path(&path, &key, aad).unwrap();
        assert!(reader.cached_chunk.capacity() >= BLOB_CHUNK_BYTES);
        let initial_ptr = reader.cached_chunk.as_ptr();

        // Read short tail chunk first, then seek back to full chunk 0: cache must not reallocate.
        let mut tail = vec![0u8; 500];
        reader
            .read_exact_at_checked(&mut tail, (BLOB_CHUNK_BYTES * 2) as u64)
            .unwrap();
        assert_eq!(tail, plaintext[BLOB_CHUNK_BYTES * 2..]);
        let mut head = vec![0u8; 1024];
        reader.read_exact_at_checked(&mut head, 0).unwrap();
        assert_eq!(head, plaintext[..1024]);
        assert_eq!(
            reader.cached_chunk.as_ptr(),
            initial_ptr,
            "cached_chunk must not reallocate between short tail and full 64 KiB chunk"
        );

        // Corrupt chunk 1 on disk; span chunk 0 -> chunk 1 via read_exact_at_checked.
        let mut raw = sealed;
        raw[(HEADER_BYTES + FULL_FRAME_BYTES + FRAME_HEADER_BYTES + 4) as usize] ^= 0xAA;
        std::fs::write(&path, &raw).unwrap();

        let mut tampered = DecryptingFileReader::open_path(&path, &key, aad).unwrap();
        let mut out = vec![0xCCu8; BLOB_CHUNK_BYTES + 128];
        assert!(matches!(
            tampered.read_exact_at_checked(&mut out, 0),
            Err(Error::Unlock)
        ));
        assert!(
            out[..BLOB_CHUNK_BYTES].iter().all(|&b| b == 0),
            "chunk 0 plaintext copied before chunk 1 AEAD error must be zeroized"
        );
        assert!(tampered.cached_index.is_none());
        assert!(tampered.cached_chunk.is_empty());
    }
}
