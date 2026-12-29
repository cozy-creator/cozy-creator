//! Complete portable checkpoints use the logical layout, without changing any object identity.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::{fail, invalid, Result, Store};
use crate::format::{Header, ObjectRef, Tree};

/// Read only the first CBOR item. Its definite lengths frame the header independently of payload.
pub fn header(path: &Path) -> Result<(File, Vec<u8>, Header)> {
    Ok(cozytensors::store::file::header(path)?)
}

/// Physical and logical files have exactly the same layout (spec §11).
pub fn layout(
    header: &Header,
    extent: u64,
) -> crate::format::Result<(Vec<(u64, ObjectRef)>, u64)> {
    cozytensors::store::file::layout(header, extent)
}

impl Store {
    /// Admit a complete `.cozytensors` file as a checkpoint in `lane`, returning its tree id.
    /// Every embedded occurrence is checked even when the CAS already holds that object.
    /// Header-only inputs with external references are thin and are refused here.
    pub fn admit_file(&self, path: &Path, lane: &str) -> Result<ObjectRef> {
        let (mut file, bytes, header) = header(path)?;
        let (layout, length) = layout(&header, bytes.len() as u64)?;
        let tree = Tree::of(lane, ObjectRef::of(&bytes), &BTreeMap::new())?;
        let actual = file.metadata().map_err(fail("stat", path))?.len();
        if actual != length {
            return Err(invalid(path, format!("complete checkpoint needs {length} bytes, has {actual} (thin, truncated or trailing data)")));
        }
        let header_id = ObjectRef::of(&bytes);
        let _hold = self.hold(
            &std::iter::once(header_id.clone())
                .chain(header.objects().cloned())
                .collect::<Vec<_>>(),
        )?;
        let mut cursor = bytes.len() as u64;
        let mut buffer = vec![0; 1 << 20];
        for (start, object) in layout {
            let gap = (start - cursor) as usize;
            file.read_exact(&mut buffer[..gap])
                .map_err(fail("read checkpoint padding", path))?;
            if buffer[..gap].iter().any(|&b| b != 0) {
                return Err(invalid(
                    path,
                    format!("nonzero checkpoint padding at {cursor}"),
                ));
            }
            // Do not use put(expect): it skips reading a source when its object is cached.
            // When the object is already present in CAS, stream-verify its SHA-256 in RAM
            // rather than allocating and writing a duplicate multi-GiB temp file on disk.
            if !self.is_link(&object.sha256) && self.reuse(&object)? {
                let mut hash = crate::sha256::Sha256::new();
                let mut left = object.length;
                while left > 0 {
                    let n = left.min(buffer.len() as u64) as usize;
                    file.read_exact(&mut buffer[..n])
                        .map_err(fail("read checkpoint object", path))?;
                    hash.update(&buffer[..n]);
                    left -= n as u64;
                }
                let got_sha = crate::sha256::hex(&hash.finish());
                if got_sha != object.sha256 {
                    let len = object.length;
                    return Err(super::Error::Mismatch {
                        expected: object,
                        got: format!("{got_sha} ({len} bytes)"),
                    });
                }
            } else {
                let mut admission = self.admit(Some(&object))?;
                let mut left = object.length;
                while left > 0 {
                    let n = left.min(buffer.len() as u64) as usize;
                    file.read_exact(&mut buffer[..n])
                        .map_err(fail("read checkpoint object", path))?;
                    std::io::Write::write_all(&mut admission, &buffer[..n])
                        .map_err(|e| admission.refusal(e))?;
                    left -= n as u64;
                }
                admission.finish()?;
            }
            cursor = start + object.length;
        }
        // Publish metadata only after all embedded bytes have passed verification.
        self.put_bytes(&bytes)?;
        let tree_id = self.put_tree(&tree)?;
        self.used(
            &tree_id.sha256,
            [&tree_id, &header_id].into_iter().chain(header.objects()),
        )?;
        Ok(tree_id)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Seek;
    use super::super::gc::MAX_DOCUMENT;
    use super::*;
    use crate::format::{Body, ClassRef, Component, Dtype, Location, Tensor};
    use std::fs;
    use std::io::Write;

    pub(crate) fn fixture() -> (Header, Vec<u8>, Vec<u8>) {
        let weights = [1f32, 2., 3., 4.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let tokenizer = br#"{"model":{"vocab":{"hello":0}}}"#.to_vec();
        let component = Component {
            name: "model".into(),
            class: ClassRef::new("fixture", "1", "Linear"),
            config: serde_json::from_str(r#"{"in_features":2,"out_features":2}"#).unwrap(),
            tensors: vec![Tensor {
                key: "weight".into(),
                dtype: Dtype::F32,
                shape: vec![2, 2],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: weights.len() as u64,
                }),
            }],
            // Repeated refs must appear physically twice and be checked twice.
            assets: BTreeMap::from([
                ("tokenizer.json".into(), ObjectRef::of(&tokenizer)),
                ("same.json".into(), ObjectRef::of(&tokenizer)),
            ]),
            ..Default::default()
        };
        (
            Header::new(
                vec![ObjectRef::of(&weights)],
                None,
                vec![component],
                BTreeMap::new(),
            )
            .unwrap(),
            weights,
            tokenizer,
        )
    }

    pub(crate) type CompleteFixture = (Header, Vec<u8>, Vec<u8>, Vec<(u64, ObjectRef)>);

    pub(crate) fn complete(path: &Path) -> CompleteFixture {
        let (header, weights, tokenizer) = fixture();
        let bytes = header.to_cbor().unwrap();
        let (objects, _) = layout(&header, bytes.len() as u64).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&bytes).unwrap();
        for (offset, object) in &objects {
            let cursor = file.stream_position().unwrap();
            file.write_all(&vec![0; (*offset - cursor) as usize])
                .unwrap();
            file.write_all(if *object == ObjectRef::of(&weights) {
                &weights
            } else {
                &tokenizer
            })
            .unwrap();
        }
        (header, weights, tokenizer, objects)
    }

    #[test]
    fn portable_checkpoint_fresh_store_offline_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("only.cozytensors");
        let (header, weights, tokenizer, _) = complete(&path);
        let (_w, store) = super::super::test_store(dir.path().join("fresh"));
        let tree = store.admit_file(&path, "f32").unwrap();
        // The admitted checkpoint remains usable when its sole input file is removed.
        fs::remove_file(path).unwrap();
        let checkpoint = store.at_checkpoint(&tree).unwrap();
        assert_eq!(checkpoint.id(), &ObjectRef::of(&header.to_cbor().unwrap()));
        assert_eq!(
            checkpoint.asset("model", "tokenizer.json").unwrap(),
            tokenizer
        );
        assert_eq!(
            checkpoint.component("model").unwrap().config,
            header.components()[0].config
        );
        let mut actual = Vec::new();
        checkpoint
            .chunk(0)
            .unwrap()
            .read_to_end(&mut actual)
            .unwrap();
        assert_eq!(actual, weights);
        // Tiny CPU inference from the admitted tensor, independent of source/provider caches.
        let values: Vec<_> = actual
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(
            [
                values[0] * 2. + values[1] * 3.,
                values[2] * 2. + values[3] * 3.
            ],
            [8., 18.]
        );
    }

    #[test]
    fn portable_checkpoint_rejects_damage_even_in_warm_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("only.cozytensors");
        let (header, weights, _, objects) = complete(&path);
        let (_w, store) = super::super::test_store(dir.path().join("store"));
        store.admit_file(&path, "f32").unwrap();
        let good = fs::read(&path).unwrap();
        for (label, index, expected) in [
            ("weight hash", objects[0].0, "expected "),
            ("last duplicate hash", objects[2].0, "expected "),
            (
                "padding",
                header.to_cbor().unwrap().len() as u64,
                "nonzero checkpoint padding",
            ),
        ] {
            let mut damaged = good.clone();
            damaged[index as usize] ^= 1;
            fs::write(&path, damaged).unwrap();
            let error = store.admit_file(&path, "f32").unwrap_err().to_string();
            assert!(error.contains(expected), "{label}: {error}");
        }
        for bytes in [
            &good[..good.len() - 1],
            &[good.as_slice(), &[0]].concat(),
            &header.to_cbor().unwrap(),
        ] {
            fs::write(&path, bytes).unwrap();
            let error = store.admit_file(&path, "f32").unwrap_err().to_string();
            assert!(error.contains("complete checkpoint needs"), "{error}");
        }
        fs::write(&path, &good[..5]).unwrap();
        assert!(store
            .admit_file(&path, "f32")
            .unwrap_err()
            .to_string()
            .contains("header"));
        // Existing verified CAS bytes remain intact throughout failed admissions.
        assert_eq!(store.read(&header.chunks[0]).unwrap(), weights);
    }

    #[test]
    fn portable_checkpoint_empty_closure_and_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.cozytensors");
        fs::write(&path, Header::default().to_cbor().unwrap()).unwrap();
        let (_w, store) = super::super::test_store(dir.path().join("store"));
        store.admit_file(&path, "empty").unwrap();
        let (mut header, _, _) = fixture();
        header.chunks[0].length = (1u64 << 33) + 17;
        let (objects, length) = layout(&header, 32).unwrap();
        assert!(objects[1].0 > u32::MAX as u64);
        assert!(length > 1u64 << 33);
        header.chunks[0].length = u64::MAX;
        assert!(layout(&header, 32)
            .unwrap_err()
            .to_string()
            .contains("overflows"));
    }

    #[test]
    fn header_rejects_oversized_cbor_without_oom() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.cozytensors");
        let file = File::create(&path).unwrap();
        // Sparse file larger than MAX_DOCUMENT (costs no real disk blocks) with a CBOR array
        // containing a byte string whose definite length exceeds MAX_DOCUMENT.
        let oversized = (MAX_DOCUMENT + 1) as u32;
        let mut prefix = vec![0x81, 0x5a]; // 1-element CBOR array, 4-byte-length byte string
        prefix.extend_from_slice(&oversized.to_be_bytes());
        file.set_len(MAX_DOCUMENT + 4096).unwrap();
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all(&prefix).unwrap();
        drop(file);

        let err = header(&path).unwrap_err().to_string();
        assert!(err.contains("exceeds maximum size"), "unexpected error: {err}");
    }

    #[test]
    fn warm_cache_admit_file_verifies_in_ram_without_temp_copy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("warm.cozytensors");
        let (_, weights, _, _) = complete(&path);
        let (_w, store) = super::super::test_store(dir.path().join("store"));

        // First admission populates CAS.
        let tree1 = store.admit_file(&path, "f32").unwrap();

        // Second admission hits `self.reuse(&object)? == true` and verifies all objects in RAM
        // without creating any `put-*` temp files on disk.
        let tmp_dir = store.root().join("tmp");
        let put_files = || -> usize {
            fs::read_dir(&tmp_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().starts_with("put-"))
                .count()
        };
        assert_eq!(put_files(), 0);
        let tree2 = store.admit_file(&path, "f32").unwrap();
        assert_eq!(tree1, tree2);
        assert_eq!(put_files(), 0);
        assert_eq!(store.read(&ObjectRef::of(&weights)).unwrap(), weights);
    }
}
