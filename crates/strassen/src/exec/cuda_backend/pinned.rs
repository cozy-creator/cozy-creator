//! Stage only missing weights. The caller publishes a complete batch after success.
#[cfg(test)]
use std::collections::BTreeMap;

use super::ExecError;
#[cfg(test)]
use super::WeightRef;

type Key = (String, String);

pub(super) fn stage_missing<Host: AsRef<[u8]>, Device>(
    missing: &[(Key, u64)],
    mut load: impl FnMut(&Key) -> Result<Host, ExecError>,
    mut upload_sync: impl FnMut(&Key, &[u8]) -> Result<Device, ExecError>,
) -> Result<Vec<(Key, Device)>, ExecError> {
    stage_missing_payloads(
        missing,
        |key| load(key),
        |h| h.as_ref().len(),
        |key, h| upload_sync(key, h.as_ref()),
    )
}

/// Generic single-weight-at-a-time staging that supports zero-alloc payloads (e.g.
/// `LoadedWeightBytes::FileSlices` read straight into the pinned pieces of a `PinnedDmaRing`).
pub(super) fn stage_missing_payloads<Host, Device>(
    missing: &[(Key, u64)],
    mut load: impl FnMut(&Key) -> Result<Host, ExecError>,
    mut payload_len: impl FnMut(&Host) -> usize,
    mut upload_sync: impl FnMut(&Key, &Host) -> Result<Device, ExecError>,
) -> Result<Vec<(Key, Device)>, ExecError> {
    // Pending devices stay private until every miss succeeds. On any error,
    // dropping this vec releases all new allocations through their stream.
    let mut pending = Vec::with_capacity(missing.len());
    for (key, declared) in missing {
        let data = load(key)?;
        let len = payload_len(&data);
        if len as u64 != *declared {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("pinned weight '{}'", key.1),
                expected: usize::try_from(*declared).unwrap_or(usize::MAX),
                actual: len,
            });
        }
        let buf = upload_sync(key, &data)?;
        pending.push((key.clone(), buf));
        // Drop this payload before loading the next. The upload keeps what it still reads.
    }
    Ok(pending)
}

#[cfg(test)]
pub(super) fn stage<Host: AsRef<[u8]>, Device>(
    required: &BTreeMap<Key, WeightRef>,
    resident: &BTreeMap<Key, Device>,
    load: impl FnMut(&Key) -> Result<Host, ExecError>,
    mut upload_sync: impl FnMut(&[u8]) -> Result<Device, ExecError>,
) -> Result<BTreeMap<Key, Device>, ExecError> {
    let missing: Vec<(Key, u64)> = required
        .iter()
        .filter(|(key, _)| !resident.contains_key(*key))
        .map(|(key, weight)| (key.clone(), weight.bytes))
        .collect();
    Ok(stage_missing(&missing, load, |_, data| upload_sync(data))?
        .into_iter()
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::WeightEncoding;
    use std::cell::Cell;
    use std::rc::Rc;

    fn weights() -> BTreeMap<Key, WeightRef> {
        [("a", 8), ("b", 16), ("c", 32), ("d", 4)]
            .into_iter()
            .map(|(k, n)| {
                (
                    ("model".into(), k.to_owned()),
                    WeightRef::new("model", k, n, WeightEncoding::F32),
                )
            })
            .collect()
    }

    // Tracking actual destructor lifetimes also catches code that keeps the
    // temporary allocation after starting the next read.
    struct Payload<'a> {
        data: Vec<u8>,
        live: &'a Cell<usize>,
    }
    impl AsRef<[u8]> for Payload<'_> {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }
    impl Drop for Payload<'_> {
        fn drop(&mut self) {
            self.live.set(self.live.get() - self.data.len());
        }
    }

    #[test]
    fn staging_peak_is_one_matrix_and_warm_weights_are_skipped() {
        let required = weights();
        let warm = ("model".to_string(), "c".to_string());
        let mut resident = BTreeMap::from([(warm.clone(), vec![9; 32])]);
        let live = Cell::new(0usize);
        let mut peak = 0;
        let mut reads = Vec::new();
        let new = stage(
            &required,
            &resident,
            |key| {
                reads.push(key.1.clone());
                let len = required[key].bytes as usize;
                live.set(live.get() + len);
                peak = peak.max(live.get());
                Ok(Payload {
                    data: vec![len as u8; len],
                    live: &live,
                })
            },
            |bytes| Ok(bytes.to_vec()),
        )
        .unwrap();
        assert_eq!(reads, ["a", "b", "d"]);
        assert_eq!(live.get(), 0);
        assert_eq!(peak, 16, "sum of misses is 28, largest miss is 16");
        resident.extend(new);
        assert_eq!(resident[&warm], vec![9; 32]);
        assert_eq!(resident[&("model".into(), "b".into())], vec![16; 16]);
        let result = stage(
            &required,
            &resident,
            |_| -> Result<Vec<u8>, _> { panic!("warm read") },
            |_| panic!("warm upload"),
        )
        .unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn load_errors_are_propagated_and_release_previous_device_allocations() {
        let required = weights();
        let warm = Rc::new(());
        let resident = BTreeMap::from([(("model".to_string(), "c".to_string()), Rc::clone(&warm))]);
        let mut uploads = 0;
        let mut reads = 0;
        let mut staged = None;
        let result = stage(
            &required,
            &resident,
            |key| {
                reads += 1;
                if key.1 == "b" {
                    return Err(ExecError::MissingWeight {
                        slot: key.0.clone(),
                        key: key.1.clone(),
                    });
                }
                Ok(vec![1; required[key].bytes as usize])
            },
            |_| {
                uploads += 1;
                let value = Rc::new(());
                staged = Some(Rc::downgrade(&value));
                Ok(value)
            },
        );
        assert!(matches!(result,Err(ExecError::MissingWeight{key,..}) if key=="b"));
        assert_eq!((reads, uploads), (2, 1));
        assert!(staged.unwrap().upgrade().is_none());
        assert_eq!(Rc::strong_count(&warm), 2);
    }

    #[test]
    fn reject_size_mismatch_before_upload_and_stop_loading_on_device_failure() {
        let required = weights();
        for bad_len in [true, false] {
            let mut reads = 0;
            let mut uploads = 0;
            let handle = Rc::new(());
            let result = stage(
                &required,
                &BTreeMap::new(),
                |key| {
                    reads += 1;
                    Ok(vec![
                        0;
                        if bad_len && key.1 == "b" {
                            4
                        } else {
                            required[key].bytes as usize
                        }
                    ])
                },
                |_| {
                    uploads += 1;
                    if uploads == 2 {
                        return Err(ExecError::OutOfMemory {
                            location: "upload".into(),
                            requested_bytes: 16,
                            available_bytes: 0,
                        });
                    }
                    Ok(Rc::clone(&handle))
                },
            );
            if bad_len {
                assert!(matches!(
                    result,
                    Err(ExecError::ByteLengthMismatch {
                        expected: 16,
                        actual: 4,
                        ..
                    })
                ));
                assert_eq!(uploads, 1);
            } else {
                assert!(matches!(result, Err(ExecError::OutOfMemory { .. })));
                assert_eq!(uploads, 2);
            }
            assert_eq!(reads, 2);
            assert_eq!(Rc::strong_count(&handle), 1);
        }
    }
}
