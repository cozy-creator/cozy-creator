//! Seekable byte part for object and output streaming (`File` or streaming `CZVB1` decryptor).
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    sync::Mutex,
};

use platform::durable::FileAt;
use project_vault::blob::DecryptingFileReader;

/// An output or object byte part: either an open file (local plaintext or opaque client-sealed
/// `CZVB1`) or an O(1)-seekable 64 KiB streaming decrypting reader.
pub(crate) enum Part {
    File(File),
    Encrypted(Mutex<DecryptingFileReader>),
}

impl From<File> for Part {
    fn from(file: File) -> Self {
        Self::File(file)
    }
}

impl Part {
    pub(crate) fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        match self {
            Self::File(file) => file.read_exact_at(buf, offset),
            Self::Encrypted(reader) => reader.lock().unwrap().read_exact_at(buf, offset),
        }
    }
}

impl Read for Part {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Encrypted(reader) => reader.lock().unwrap().read(buf),
        }
    }
}

impl Seek for Part {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Encrypted(reader) => reader.lock().unwrap().seek(pos),
        }
    }
}
