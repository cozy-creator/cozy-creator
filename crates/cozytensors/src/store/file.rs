//! Bounded CBOR framing and portable `.cozytensors` file layout (spec §11).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use super::{fail, invalid, Result, MAX_DOCUMENT};
use crate::format::{self, Header, ObjectRef};

/// Read only the first CBOR item from `path`, bounded by [`MAX_DOCUMENT`]. Its definite lengths
/// frame the header independently of any trailing embedded payload.
pub fn header(path: &Path) -> Result<(File, Vec<u8>, Header)> {
    let file = File::open(path).map_err(fail("open", path))?;
    let size = file.metadata().map_err(fail("stat", path))?.len();
    let mut reader = BufReader::new(file);
    fn item(
        reader: &mut BufReader<File>,
        pos: &mut u64,
        size: u64,
        depth: usize,
    ) -> std::io::Result<()> {
        let bad = |why| std::io::Error::new(std::io::ErrorKind::InvalidData, why);
        if depth > 64 {
            return Err(bad("checkpoint header is nested too deep"));
        }
        let mut first = [0];
        reader.read_exact(&mut first)?;
        *pos = pos
            .checked_add(1)
            .ok_or_else(|| bad("checkpoint header offset overflows"))?;
        if *pos > MAX_DOCUMENT {
            return Err(bad("checkpoint header exceeds maximum size"));
        }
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
        let mut bytes = [0; 8];
        reader.read_exact(&mut bytes[8 - wide..])?;
        *pos = pos
            .checked_add(wide as u64)
            .ok_or_else(|| bad("checkpoint header offset overflows"))?;
        if *pos > MAX_DOCUMENT {
            return Err(bad("checkpoint header exceeds maximum size"));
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
                if let Ok(delta) = i64::try_from(n) {
                    reader.seek_relative(delta)?;
                } else {
                    reader.seek(SeekFrom::Start(end))?;
                }
                *pos = end;
            }
            4 | 5 => {
                let count = n
                    .checked_mul(if major == 5 { 2 } else { 1 })
                    .filter(|count| *count <= size.saturating_sub(*pos))
                    .ok_or_else(|| bad("checkpoint header count exceeds the file"))?;
                if count > MAX_DOCUMENT.saturating_sub(*pos) {
                    return Err(bad("checkpoint header exceeds maximum size"));
                }
                for _ in 0..count {
                    item(reader, pos, size, depth + 1)?;
                }
            }
            6 => item(reader, pos, size, depth + 1)?,
            _ => {}
        }
        Ok(())
    }
    let mut extent = 0u64;
    item(&mut reader, &mut extent, size, 0)
        .map_err(|e| invalid(path, format!("cannot read checkpoint header: {e}")))?;
    if extent > MAX_DOCUMENT {
        return Err(invalid(
            path,
            format!("checkpoint header exceeds {MAX_DOCUMENT} bytes"),
        ));
    }
    let len = usize::try_from(extent)
        .map_err(|_| invalid(path, "checkpoint header exceeds this platform"))?;
    let mut file = reader.into_inner();
    let mut bytes = vec![0; len];
    file.seek(SeekFrom::Start(0)).map_err(fail("seek", path))?;
    file.read_exact(&mut bytes)
        .map_err(fail("read header", path))?;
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
