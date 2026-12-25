//! Seekable byte part for object and output streaming (`File`, streaming `CZVB1` decryptor,
//! or zero-copy `BlobStore` memory / `SharedSlabRo` backing, `cl-1495`).
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    sync::{Arc, Mutex},
};

use platform::{durable::FileAt, shm::SharedSlabRo};
use project_vault::blob::DecryptingFileReader;

/// An output or object byte part: an open file (local plaintext or opaque client-sealed
/// `CZVB1`), a streaming 64 KiB `CZVB1` decryptor, or a zero-copy in-memory / `memfd` blob.
pub(crate) enum Part {
    File(File),
    Encrypted(Mutex<DecryptingFileReader>),
    Bytes(Arc<[u8]>, u64),
    Shared(Arc<SharedSlabRo>, u64),
}

impl From<File> for Part {
    fn from(file: File) -> Self {
        Self::File(file)
    }
}

fn read_slice_exact_at(slice: &[u8], buf: &mut [u8], offset: u64) -> io::Result<()> {
    let start = usize::try_from(offset)
        .map_err(|_| io::Error::new(io::ErrorKind::UnexpectedEof, "offset out of range"))?;
    let end = start
        .checked_add(buf.len())
        .filter(|&end| end <= slice.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "read past end of blob"))?;
    buf.copy_from_slice(&slice[start..end]);
    Ok(())
}

fn read_slice_cursor(slice: &[u8], cursor: &mut u64, buf: &mut [u8]) -> usize {
    let pos = (*cursor).min(slice.len() as u64) as usize;
    let avail = &slice[pos..];
    let n = avail.len().min(buf.len());
    buf[..n].copy_from_slice(&avail[..n]);
    *cursor = (pos + n) as u64;
    n
}

fn seek_cursor(len: u64, cursor: &mut u64, pos: SeekFrom) -> io::Result<u64> {
    let target: i128 = match pos {
        SeekFrom::Start(off) => i128::from(off),
        SeekFrom::End(delta) => i128::from(len) + i128::from(delta),
        SeekFrom::Current(delta) => i128::from(*cursor) + i128::from(delta),
    };
    if target < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "seek before start of blob",
        ));
    }
    let next = u64::try_from(target)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "seek offset overflow"))?;
    *cursor = next;
    Ok(next)
}

impl Part {
    pub(crate) fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        match self {
            Self::File(file) => file.read_exact_at(buf, offset),
            Self::Encrypted(reader) => reader.lock().unwrap().read_exact_at(buf, offset),
            Self::Bytes(bytes, _) => read_slice_exact_at(bytes, buf, offset),
            Self::Shared(slab, _) => read_slice_exact_at(slab.as_slice(), buf, offset),
        }
    }
}

impl Read for Part {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Encrypted(reader) => reader.lock().unwrap().read(buf),
            Self::Bytes(bytes, cursor) => Ok(read_slice_cursor(bytes, cursor, buf)),
            Self::Shared(slab, cursor) => Ok(read_slice_cursor(slab.as_slice(), cursor, buf)),
        }
    }
}

impl Seek for Part {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Encrypted(reader) => reader.lock().unwrap().seek(pos),
            Self::Bytes(bytes, cursor) => seek_cursor(bytes.len() as u64, cursor, pos),
            Self::Shared(slab, cursor) => seek_cursor(slab.len() as u64, cursor, pos),
        }
    }
}
