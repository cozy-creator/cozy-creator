//! Bounded CBOR framing and portable `.cozytensors` file layout (spec §11).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use super::{fail, invalid, Result, MAX_DOCUMENT};
use crate::format::{self, Header, ObjectRef};

/// Read only the first CBOR item from `path` in a single pass, bounded by [`MAX_DOCUMENT`].
/// Its definite lengths frame the header independently of any trailing embedded payload, and
/// the returned `File` is positioned immediately after the header bytes.
pub fn header(path: &Path) -> Result<(File, Vec<u8>, Header)> {
    let file = File::open(path).map_err(fail("open", path))?;
    let size = file.metadata().map_err(fail("stat", path))?.len();
    let mut reader = BufReader::new(file);
    fn item(
        reader: &mut BufReader<File>,
        out: &mut Vec<u8>,
        size: u64,
        depth: usize,
    ) -> std::io::Result<()> {
        let bad = |why| std::io::Error::new(std::io::ErrorKind::InvalidData, why);
        if depth > 64 {
            return Err(bad("checkpoint header is nested too deep"));
        }
        let pos = out.len() as u64;
        let next = pos
            .checked_add(1)
            .ok_or_else(|| bad("checkpoint header offset overflows"))?;
        if next > MAX_DOCUMENT {
            return Err(bad("checkpoint header exceeds maximum size"));
        }
        let mut first = [0u8; 1];
        reader.read_exact(&mut first)?;
        out.push(first[0]);
        let (major, info) = (first[0] >> 5, first[0] & 31);
        if depth == 0 && major != 4 {
            return Err(bad("checkpoint header must be a CBOR array"));
        }
        let wide = match info {
            0..=23 => 0,
            24 => 1,
            25 => 2,
            26 => 4,
            27 => 8,
            _ => return Err(bad("invalid or indefinite checkpoint header")),
        };
        let pos = (out.len() as u64)
            .checked_add(wide as u64)
            .ok_or_else(|| bad("checkpoint header offset overflows"))?;
        if pos > MAX_DOCUMENT {
            return Err(bad("checkpoint header exceeds maximum size"));
        }
        let mut bytes = [0u8; 8];
        if wide > 0 {
            reader.read_exact(&mut bytes[8 - wide..])?;
            out.extend_from_slice(&bytes[8 - wide..]);
        }
        let n = if wide == 0 {
            info as u64
        } else {
            u64::from_be_bytes(bytes)
        };
        match major {
            2 | 3 => {
                let end = pos
                    .checked_add(n)
                    .filter(|end| *end <= size)
                    .ok_or_else(|| bad("truncated checkpoint header"))?;
                if end > MAX_DOCUMENT {
                    return Err(bad("checkpoint header exceeds maximum size"));
                }
                let n_usize = usize::try_from(n)
                    .map_err(|_| bad("checkpoint header exceeds this platform"))?;
                let start = out.len();
                let new_len = start
                    .checked_add(n_usize)
                    .ok_or_else(|| bad("checkpoint header exceeds this platform"))?;
                out.resize(new_len, 0);
                reader.read_exact(&mut out[start..])?;
            }
            4 | 5 => {
                let count = n
                    .checked_mul(if major == 5 { 2 } else { 1 })
                    .filter(|count| *count <= size.saturating_sub(pos))
                    .ok_or_else(|| bad("checkpoint header count exceeds the file"))?;
                if count > MAX_DOCUMENT.saturating_sub(pos) {
                    return Err(bad("checkpoint header exceeds maximum size"));
                }
                for _ in 0..count {
                    item(reader, out, size, depth + 1)?;
                }
            }
            6 => item(reader, out, size, depth + 1)?,
            _ => {}
        }
        Ok(())
    }
    let cap = usize::try_from(size.min(64 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    item(&mut reader, &mut bytes, size, 0)
        .map_err(|e| invalid(path, format!("cannot read checkpoint header: {e}")))?;
    let extent = bytes.len() as u64;
    if extent > MAX_DOCUMENT {
        return Err(invalid(
            path,
            format!("checkpoint header exceeds {MAX_DOCUMENT} bytes"),
        ));
    }
    let mut file = reader.into_inner();
    file.seek(SeekFrom::Start(extent))
        .map_err(fail("seek", path))?;
    let parsed = Header::from_cbor(&bytes)?;
    Ok((file, bytes, parsed))
}

/// Physical and logical portable `.cozytensors` files share the exact same layout (spec §11):
/// header bytes, then chunks and component assets each aligned to 4 KiB.
pub fn layout(header: &Header, extent: u64) -> format::Result<(Vec<(u64, ObjectRef)>, u64)> {
    let mut objects: Vec<_> = header.chunks.iter().collect();
    for component in header.components() {
        let mut assets: Vec<_> = component.assets.iter().collect();
        assets.sort_by_key(|(name, _)| (name.len(), name.as_bytes()));
        objects.extend(assets.into_iter().map(|(_, object)| object));
    }
    let (mut out, mut len, mut seen) = (Vec::new(), extent, BTreeMap::new());
    for object in objects {
        if seen
            .insert(&object.sha256, object.length)
            .is_some_and(|old| old != object.length)
        {
            return format::invalid(format!("{}: conflicting object lengths", object.sha256));
        }
        let start = len
            .checked_add(4095)
            .map(|n| n / 4096 * 4096)
            .ok_or_else(|| format::Error::Invalid("checkpoint file offset overflows".into()))?;
        len = start
            .checked_add(object.length)
            .ok_or_else(|| format::Error::Invalid("checkpoint file length overflows".into()))?;
        out.push((start, object.clone()));
    }
    Ok((out, len))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::format::{Body, ClassRef, Component, Config, Dtype, Location, Metadata, Tensor};

    #[test]
    fn single_pass_header_reads_cbor_and_positions_file_at_payload_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single_pass.cozytensors");
        let chunk = vec![0xABu8; 4096];
        let chunk_ref = ObjectRef::of(&chunk);
        let hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "1", "Toy"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "w.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let hdr_bytes = hdr.to_cbor().unwrap();
        let trailing = b"TRAILER-BYTES-AFTER-HEADER";
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&hdr_bytes).unwrap();
            f.write_all(trailing).unwrap();
        }

        let (mut file, read_bytes, parsed) = header(&path).unwrap();
        assert_eq!(read_bytes, hdr_bytes);
        assert_eq!(parsed, hdr);
        assert_eq!(file.stream_position().unwrap(), hdr_bytes.len() as u64);

        let mut after = Vec::new();
        file.read_to_end(&mut after).unwrap();
        assert_eq!(after, trailing);
    }

    #[test]
    fn single_pass_header_rejects_oversized_and_truncated_cbor() {
        let dir = tempfile::tempdir().unwrap();

        let oversized_path = dir.path().join("oversized.cozytensors");
        let file = File::create(&oversized_path).unwrap();
        file.set_len(MAX_DOCUMENT + 4096).unwrap();
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&oversized_path)
            .unwrap();
        let mut prefix = vec![0x81, 0x5a];
        prefix.extend_from_slice(&((MAX_DOCUMENT + 1) as u32).to_be_bytes());
        f.write_all(&prefix).unwrap();
        drop(f);
        let err = header(&oversized_path).unwrap_err().to_string();
        assert!(err.contains("exceeds maximum size"), "unexpected: {err}");

        let truncated_path = dir.path().join("truncated.cozytensors");
        std::fs::write(&truncated_path, [0x81, 0x58, 0x40, 0x01, 0x02]).unwrap();
        let err = header(&truncated_path).unwrap_err().to_string();
        assert!(err.contains("truncated"), "unexpected: {err}");
    }
}
