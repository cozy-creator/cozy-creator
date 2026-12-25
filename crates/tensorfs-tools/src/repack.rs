//! Lays a `cozytensors/2` checkpoint out again by its groups (`format::layout`), without decoding anything.
//!
//! Streams every stored part and asset from a source [`Checkpoint`] into fresh chunks in `dst_store`, with no temporary
//! file, and reads each back and compares it with the source before the new header is committed.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use sha2::{Digest, Sha256};

use crate::format::layout::{self, ALIGN};
use crate::format::{Body, Component, ComponentV2, GroupMeta, Header, Location, ObjectRef, Part, Tensor};
use crate::store::retention::Hold;
use crate::store::{fail, Checkpoint, Error, Result, Store};

const COPY_BUF_BYTES: usize = 4 << 20;
const MAX_REPACK_WORKERS: usize = 12;
const MAX_OPEN_CHUNKS: usize = 64;
const ZEROS: [u8; ALIGN as usize] = [0; ALIGN as usize];

/// Summary of a completed lossless block-slab checkpoint repack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepackReport {
    /// Source checkpoint header digest & length.
    pub source_header: ObjectRef,
    /// Repacked checkpoint header digest & length.
    pub header: ObjectRef,
    /// Number of chunks in the source checkpoint.
    pub source_chunks: usize,
    /// Number of chunks in the repacked checkpoint.
    pub repacked_chunks: usize,
    /// Total tensors verified bit-exact (per-tensor & per-part SHA-256 parity).
    pub verified_tensors: usize,
    /// Total stored parts (plain tensors + encoded parts) verified bit-exact.
    pub verified_parts: usize,
    /// Total companion assets verified bit-exact.
    pub verified_assets: usize,
    /// Total raw tensor payload bytes streamed.
    pub tensor_bytes: u64,
    /// Total repacked chunk bytes on disk (including 4 KiB intra-chunk alignment padding).
    pub chunk_bytes: u64,
}

struct SourcePart<'a> {
    component: &'a str,
    loc: Location,
    group_id: u32,
    zeroed_tail_bytes: u64,
}

struct DestSlice {
    dst_offset: u64,
    part_idx: usize,
    part_offset: u64,
    length: u64,
}

/// `src` laid out again into `dst_store`, every tensor and asset compared with the source before the new header is
/// committed.
pub fn repack_checkpoint(dst_store: &Store, src: &Checkpoint) -> Result<RepackReport> {
    repack_checkpoint_with_progress(dst_store, src, &|_, _| {})
}

/// Like [`repack_checkpoint`], reporting `(streamed_bytes, total_tensor_bytes)` as chunks seal.
pub fn repack_checkpoint_with_progress(
    dst_store: &Store,
    src: &Checkpoint,
    progress: &dyn Fn(u64, u64),
) -> Result<RepackReport> {
    let src_header = src.header();
    crate::format::current(src_header)?;
    // Do NOT hold a retention acquisition fence across the entire repack: `dst_store.admit(None)`
    // runs `Store::maintain(0)` to evict unheld cache entries under pressure, which would be
    // blocked by a function-wide fence. Instead, acquire the fence tightly around each
    // `(admit.finish() / reuse) + hold.extend(...)` critical section so newly admitted/reused
    // blobs are never raced by GC while cache eviction remains unblocked between slabs.
    let hold = Hold::new(dst_store, std::iter::empty::<String>())?;

    // 1. Enumerate every stored part in exact header construction order.
    let mut parts: Vec<SourcePart<'_>> = Vec::new();
    let mut total_tensors = 0usize;
    for comp in src_header.components() {
        for tensor in &comp.tensors {
            total_tensors += 1;
            let group_id = group_of(src_header, &comp.name, &tensor.key)?;
            match &tensor.body {
                Body::Data(loc) => parts.push(SourcePart {
                    component: comp.name.as_str(),
                    loc: *loc,
                    group_id,
                    zeroed_tail_bytes: 0,
                }),
                Body::Encoded { parts: enc_parts, .. } => {
                    let ggml_tail = match crate::ExecLayout::validate_canonical_v2(tensor)? {
                        crate::ExecLayout::Ggml(_) => crate::ExecLayout::ggml_placement(tensor)?.zeroed_tail_bytes,
                        _ => 0,
                    };
                    for p in enc_parts {
                        parts.push(SourcePart {
                            component: comp.name.as_str(),
                            loc: p.at(),
                            group_id,
                            zeroed_tail_bytes: if p.role == "blocks" { ggml_tail } else { 0 },
                        });
                    }
                }
            }
        }
    }

    let items: Vec<layout::Item<'_>> = parts
        .iter()
        .map(|p| layout::Item {
            component: p.component,
            group_id: p.group_id,
            length: p.loc.length,
            zeroed_tail_bytes: p.zeroed_tail_bytes,
        })
        .collect();
    let layout::Plan { chunks: plan_chunks, places: plan_places, group_aligned_bytes } = layout::plan(&items);

    // 2. Slice each part across its destination chunks in `plan`.
    let mut chunk_slices: Vec<Vec<DestSlice>> = (0..plan_chunks.len()).map(|_| Vec::new()).collect();
    let mut part_chunk_counts: Vec<usize> = vec![0usize; parts.len()];
    let mut total_tensor_bytes = 0u64;
    for (part_idx, (part, place)) in parts.iter().zip(&plan_places).enumerate() {
        if part.loc.length == 0 {
            continue;
        }
        total_tensor_bytes = total_tensor_bytes.saturating_add(part.loc.length);
        let mut chunk_idx = place.chunk as usize;
        let mut dst_offset = place.offset;
        let mut part_offset = 0u64;
        let mut left = place.length;
        while left > 0 {
            let room = plan_chunks[chunk_idx] - dst_offset;
            let take = left.min(room);
            chunk_slices[chunk_idx].push(DestSlice {
                dst_offset,
                part_idx,
                part_offset,
                length: take,
            });
            part_chunk_counts[part_idx] += 1;
            left -= take;
            part_offset += take;
            chunk_idx += 1;
            dst_offset = 0;
        }
    }
    for slices in &mut chunk_slices {
        slices.sort_by_key(|s| s.dst_offset);
    }

    // 3. Stream raw bytes chunk-by-chunk in parallel into `dst_store` (bounded scratch memory:
    //    `workers * COPY_BUF_BYTES <= 48 MiB`), computing per-part SHA-256 digests inline for
    //    single-chunk parts and hashing any rare multi-chunk (> 64 MiB) parts in parallel.
    let worker_cap = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_REPACK_WORKERS);
    let pack_workers = plan_chunks.len().min(worker_cap).max(1);

    let mut expected_part_digests: Vec<Option<[u8; 32]>> = parts
        .iter()
        .map(|p| {
            if p.loc.length == 0 {
                Some(Sha256::new().finalize().into())
            } else {
                None
            }
        })
        .collect();
    let mut new_chunks_opt: Vec<Option<ObjectRef>> = vec![None; plan_chunks.len()];
    let mut streamed = 0u64;
    progress(0, total_tensor_bytes);

    if !plan_chunks.is_empty() {
        type ChunkDone = (usize, ObjectRef, u64, Vec<(usize, [u8; 32])>);
        let next_chunk = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let chunk_slices_ref: &[Vec<DestSlice>] = &chunk_slices;
        let plan_chunks_ref: &[u64] = &plan_chunks;
        let parts_ref: &[SourcePart<'_>] = &parts;
        let part_chunk_counts_ref: &[usize] = &part_chunk_counts;
        let hold_ref = &hold;

        let mut first_err: Option<Error> = None;
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<Result<ChunkDone>>();
            for _ in 0..pack_workers {
                let tx = tx.clone();
                let next_chunk = &next_chunk;
                let aborted = &aborted;
                s.spawn(move || {
                    let mut open_src_chunks: BTreeMap<usize, File> = BTreeMap::new();
                    let mut buf = vec![0u8; COPY_BUF_BYTES];
                    loop {
                        if aborted.load(Ordering::Acquire) {
                            break;
                        }
                        let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if chunk_idx >= chunk_slices_ref.len() {
                            break;
                        }
                        let res = pack_single_chunk(
                            dst_store,
                            hold_ref,
                            src,
                            chunk_idx,
                            plan_chunks_ref[chunk_idx],
                            &chunk_slices_ref[chunk_idx],
                            parts_ref,
                            part_chunk_counts_ref,
                            &mut open_src_chunks,
                            &mut buf,
                        );
                        let is_err = res.is_err();
                        if is_err {
                            aborted.store(true, Ordering::Release);
                        }
                        let _ = tx.send(res);
                        if is_err {
                            break;
                        }
                    }
                });
            }
            drop(tx);

            for msg in rx {
                match msg {
                    Ok((chunk_idx, obj, chunk_streamed, local_digests)) => {
                        new_chunks_opt[chunk_idx] = Some(obj);
                        for (part_idx, digest) in local_digests {
                            expected_part_digests[part_idx] = Some(digest);
                        }
                        streamed += chunk_streamed;
                        if first_err.is_none() {
                            progress(streamed, total_tensor_bytes);
                        }
                    }
                    Err(e) => {
                        aborted.store(true, Ordering::Release);
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
    }

    let new_chunks: Vec<ObjectRef> = new_chunks_opt
        .into_iter()
        .map(|o| o.expect("every planned chunk packed"))
        .collect();

    // Compute source SHA-256 digests for any multi-chunk (> 64 MiB) parts in parallel.
    let multi_chunk_parts: Vec<usize> = part_chunk_counts
        .iter()
        .enumerate()
        .filter_map(|(idx, &cnt)| (cnt > 1).then_some(idx))
        .collect();
    if !multi_chunk_parts.is_empty() {
        let hash_workers = multi_chunk_parts.len().min(worker_cap).max(1);
        let next_multi = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let parts_ref: &[SourcePart<'_>] = &parts;
        let multi_ref: &[usize] = &multi_chunk_parts;
        let mut first_err: Option<Error> = None;

        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<Result<(usize, [u8; 32])>>();
            for _ in 0..hash_workers {
                let tx = tx.clone();
                let next_multi = &next_multi;
                let aborted = &aborted;
                s.spawn(move || {
                    let mut open_src_chunks: BTreeMap<usize, File> = BTreeMap::new();
                    let mut buf = vec![0u8; COPY_BUF_BYTES];
                    loop {
                        if aborted.load(Ordering::Acquire) {
                            break;
                        }
                        let pos = next_multi.fetch_add(1, Ordering::Relaxed);
                        if pos >= multi_ref.len() {
                            break;
                        }
                        let part_idx = multi_ref[pos];
                        let res = hash_source_location(
                            src,
                            &mut open_src_chunks,
                            &parts_ref[part_idx].loc,
                            &mut buf,
                        )
                        .map(|digest| (part_idx, digest));
                        let is_err = res.is_err();
                        if is_err {
                            aborted.store(true, Ordering::Release);
                        }
                        let _ = tx.send(res);
                        if is_err {
                            break;
                        }
                    }
                });
            }
            drop(tx);

            for msg in rx {
                match msg {
                    Ok((part_idx, digest)) => expected_part_digests[part_idx] = Some(digest),
                    Err(e) => {
                        aborted.store(true, Ordering::Release);
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
    }

    let expected_part_digests: Vec<[u8; 32]> = expected_part_digests
        .into_iter()
        .map(|d| d.expect("every part digest computed"))
        .collect();

    let mut buf = vec![0u8; COPY_BUF_BYTES];

    // 4. Copy & verify all companion assets into `dst_store`.
    let mut copied_assets: BTreeSet<String> = BTreeSet::new();
    let mut verified_assets = 0usize;
    for (comp_name, asset_name, asset_ref) in src_header.assets() {
        if copied_assets.insert(asset_ref.sha256.clone()) {
            copy_asset_verified(dst_store, &hold, src, comp_name, asset_name, asset_ref, &mut buf)?;
        }
        verified_assets += 1;
    }

    // 5. Assemble the repacked `Header` preserving every component, class, config, asset,
    //    metadata, and tensor order/encoding verbatim, but for the paths of the computer that made it.
    let mut place_iter = plan_places.iter();
    let new_components: Vec<Component> = src_header
        .components()
        .iter()
        .map(|comp| {
            let tensors: Vec<Tensor> = comp
                .tensors
                .iter()
                .map(|t| {
                    let body = match &t.body {
                        Body::Data(_) => {
                            let loc = *place_iter.next().expect("one place per plain tensor");
                            Body::Data(loc)
                        }
                        Body::Encoded { encoding, parts: enc_parts } => {
                            let new_parts: Vec<Part> = enc_parts
                                .iter()
                                .map(|p| {
                                    let loc = *place_iter.next().expect("one place per encoded part");
                                    Part {
                                        role: p.role.clone(),
                                        dtype: p.dtype.clone(),
                                        shape: p.shape.clone(),
                                        chunk: loc.chunk,
                                        offset: loc.offset,
                                        length: loc.length,
                                    }
                                })
                                .collect();
                            Body::Encoded {
                                encoding: encoding.clone(),
                                parts: new_parts,
                            }
                        }
                    };
                    Tensor {
                        key: t.key.clone(),
                        dtype: t.dtype.clone(),
                        shape: t.shape.clone(),
                        body,
                    }
                })
                .collect();
            Component {
                name: comp.name.clone(),
                class: comp.class.clone(),
                config: comp.config.clone(),
                tensors,
                assets: comp.assets.clone(),
                config_file: comp.config_file.clone(),
            }
        })
        .collect();

    let components = new_components
        .into_iter()
        .map(|comp| {
            let what = |part| crate::format::Error::Invalid(format!("component {:?}: no {part}", comp.name));
            let arch = src_header.component_arch(&comp.name).ok_or_else(|| what("arch"))?.to_owned();
            let groups = src_header
                .component_groups(&comp.name)
                .ok_or_else(|| what("groups"))?
                .iter()
                .map(|(&gid, meta)| {
                    let aligned_bytes = group_aligned_bytes.get(&(comp.name.clone(), gid)).copied().unwrap_or(0);
                    (gid, GroupMeta { kind: meta.kind, aligned_bytes })
                })
                .collect();
            let tensor_groups = comp
                .tensors
                .iter()
                .map(|t| group_of(src_header, &comp.name, &t.key))
                .collect::<crate::format::Result<Vec<_>>>()?;
            Ok(ComponentV2 { component: comp, arch, groups, tensor_groups })
        })
        .collect::<crate::format::Result<Vec<_>>>()?;
    let mut new_header =
        Header::new_v2(new_chunks, src_header.pipeline().cloned(), components, src_header.metadata.clone())?;
    new_header.forget_paths();

    // 6. Pre-commit independent bit-exact SHA-256 verification: read back every tensor part
    //    from the newly admitted blobs in `dst_store` and assert bit-exact parity against
    //    the source stream digests before writing or registering the new header.
    verify_repacked_before_commit(dst_store, &new_header, &expected_part_digests, &mut buf)?;

    // 7. Commit the verified header into `dst_store` and record its retention closure.
    let header_cbor = new_header.to_cbor()?;
    let mut header_admit = dst_store.admit(None)?;
    header_admit
        .write_all(&header_cbor)
        .map_err(fail("write", dst_store.root()))?;
    let header_ref = {
        let _acquisition = hold.gc_read();
        let header_ref = header_admit.finish()?;
        hold.extend([header_ref.sha256.clone()])?;
        header_ref
    };
    dst_store.used(
        &header_ref.sha256,
        std::iter::once(&header_ref).chain(new_header.objects()),
    )?;

    let chunk_bytes: u64 = new_header.chunks.iter().map(|c| c.length).sum();
    Ok(RepackReport {
        source_header: src.id().clone(),
        header: header_ref,
        source_chunks: src_header.chunks.len(),
        repacked_chunks: new_header.chunks.len(),
        verified_tensors: total_tensors,
        verified_parts: parts.len(),
        verified_assets,
        tensor_bytes: total_tensor_bytes,
        chunk_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_single_chunk(
    dst_store: &Store,
    hold: &Hold,
    src: &Checkpoint,
    chunk_idx: usize,
    expected_len: u64,
    slices: &[DestSlice],
    parts: &[SourcePart<'_>],
    part_chunk_counts: &[usize],
    open_src_chunks: &mut BTreeMap<usize, File>,
    buf: &mut [u8],
) -> Result<(usize, ObjectRef, u64, Vec<(usize, [u8; 32])>)> {
    let mut admit = dst_store.admit(None)?;
    let mut end = 0u64;
    let mut chunk_streamed = 0u64;
    let mut local_digests = Vec::new();
    let write_zeros = |admit: &mut dyn Write, mut remaining: u64| -> Result<()> {
        while remaining > 0 {
            let step = remaining.min(ZEROS.len() as u64) as usize;
            admit
                .write_all(&ZEROS[..step])
                .map_err(fail("write", dst_store.root()))?;
            remaining -= step as u64;
        }
        Ok(())
    };
    for slice in slices {
        write_zeros(&mut admit, slice.dst_offset - end)?;
        let single_chunk = part_chunk_counts[slice.part_idx] == 1;
        let mut part_hasher = single_chunk.then(Sha256::new);
        stream_location_slice(
            src,
            open_src_chunks,
            &parts[slice.part_idx].loc,
            slice.part_offset,
            slice.length,
            buf,
            &mut admit,
            part_hasher.as_mut(),
        )?;
        if let Some(h) = part_hasher {
            local_digests.push((slice.part_idx, h.finalize().into()));
        }
        end = slice.dst_offset + slice.length;
        chunk_streamed += slice.length;
    }
    if end < expected_len {
        write_zeros(&mut admit, expected_len - end)?;
    }
    // Sync temp file data OUTSIDE the retention acquisition fence so parallel workers overlap
    // `fdatasync` and keep the fence critical section down to rename + hold extension.
    admit.sync_data()?;
    let obj = {
        let _acquisition = hold.gc_read();
        let obj = admit.finish()?;
        hold.extend([obj.sha256.clone()])?;
        obj
    };
    if obj.length != expected_len {
        return Err(Error::Mismatch {
            expected: ObjectRef {
                sha256: obj.sha256.clone(),
                length: expected_len,
            },
            got: format!("repacked chunk {chunk_idx} length {} bytes", obj.length),
        });
    }
    Ok((chunk_idx, obj, chunk_streamed, local_digests))
}

fn hash_source_location(
    src: &Checkpoint,
    open_chunks: &mut BTreeMap<usize, File>,
    loc: &Location,
    buf: &mut [u8],
) -> Result<[u8; 32]> {
    let header = src.header();
    let mut hasher = Sha256::new();
    let mut left_total = loc.length;
    for span in header.spans(loc) {
        if open_chunks.len() >= MAX_OPEN_CHUNKS && !open_chunks.contains_key(&span.chunk) {
            open_chunks.clear();
        }
        if let std::collections::btree_map::Entry::Vacant(entry) = open_chunks.entry(span.chunk) {
            entry.insert(src.chunk(span.chunk)?);
        }
        let file = open_chunks.get_mut(&span.chunk).expect("chunk opened");
        let chunk_path = src.chunk_path(span.chunk);
        file.seek(SeekFrom::Start(span.start))
            .map_err(fail("seek", &chunk_path))?;
        let mut left = span.length;
        while left > 0 {
            let step = left.min(buf.len() as u64) as usize;
            let n = read_retry(file, &mut buf[..step]).map_err(fail("read", &chunk_path))?;
            if n == 0 {
                return Err(Error::Mismatch {
                    expected: header.chunks[span.chunk].clone(),
                    got: format!("unexpected EOF reading chunk {}", span.chunk),
                });
            }
            hasher.update(&buf[..n]);
            left -= n as u64;
            left_total -= n as u64;
        }
    }
    if left_total != 0 {
        return Err(Error::Io {
            op: "read",
            path: PathBuf::from("repack source"),
            source: io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short read: {left_total} bytes remaining"),
            ),
        });
    }
    Ok(hasher.finalize().into())
}

#[allow(clippy::too_many_arguments)]
fn stream_location_slice(
    src: &Checkpoint,
    open_chunks: &mut BTreeMap<usize, File>,
    loc: &Location,
    mut skip: u64,
    mut take: u64,
    buf: &mut [u8],
    dst: &mut dyn Write,
    mut hasher: Option<&mut Sha256>,
) -> Result<()> {
    let header = src.header();
    for span in header.spans(loc) {
        if take == 0 {
            break;
        }
        if skip >= span.length {
            skip -= span.length;
            continue;
        }
        let start = span.start + skip;
        let want = take.min(span.length - skip);
        skip = 0;

        if open_chunks.len() >= MAX_OPEN_CHUNKS && !open_chunks.contains_key(&span.chunk) {
            open_chunks.clear();
        }
        if let std::collections::btree_map::Entry::Vacant(entry) = open_chunks.entry(span.chunk) {
            entry.insert(src.chunk(span.chunk)?);
        }
        let file = open_chunks.get_mut(&span.chunk).expect("chunk opened");
        let chunk_path = src.chunk_path(span.chunk);
        file.seek(SeekFrom::Start(start))
            .map_err(fail("seek", &chunk_path))?;

        let mut left = want;
        while left > 0 {
            let step = left.min(buf.len() as u64) as usize;
            let n = read_retry(file, &mut buf[..step]).map_err(fail("read", &chunk_path))?;
            if n == 0 {
                return Err(Error::Mismatch {
                    expected: header.chunks[span.chunk].clone(),
                    got: format!("unexpected EOF reading chunk {}", span.chunk),
                });
            }
            let chunk_bytes = &buf[..n];
            dst.write_all(chunk_bytes)
                .map_err(fail("write", &chunk_path))?;
            if let Some(h) = hasher.as_deref_mut() {
                h.update(chunk_bytes);
            }
            left -= n as u64;
        }
        take -= want;
    }
    if take != 0 {
        return Err(Error::Io {
            op: "read",
            path: PathBuf::from("repack source"),
            source: io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short read: {take} bytes remaining"),
            ),
        });
    }
    Ok(())
}

fn copy_asset_verified(
    dst_store: &Store,
    hold: &Hold,
    src: &Checkpoint,
    component: &str,
    asset_name: &str,
    asset_ref: &ObjectRef,
    buf: &mut [u8],
) -> Result<()> {
    // Pin an already-present asset atomically under the acquisition fence before dropping the
    // fence so `dst_store.admit(None)` below can run `maintain(0)` freely if admission is needed.
    let need_admit = {
        let _acquisition = hold.gc_read();
        if dst_store.reuse(asset_ref)? {
            hold.extend([asset_ref.sha256.clone()])?;
            false
        } else {
            true
        }
    };
    // Always stream and verify source asset bytes against `asset_ref` (and admit into `dst_store` if absent).
    let mut src_file = src.object(asset_ref)?;
    let mut admit = if need_admit {
        Some(dst_store.admit(None)?)
    } else {
        None
    };
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    loop {
        let n = read_retry(&mut src_file, buf)
            .map_err(fail("read", format!("{component}/{asset_name}")))?;
        if n == 0 {
            break;
        }
        let slice = &buf[..n];
        hasher.update(slice);
        if let Some(a) = admit.as_mut() {
            a.write_all(slice)
                .map_err(fail("write", dst_store.root()))?;
        }
        total += n as u64;
    }
    let src_hex = hex_digest(&hasher.finalize());
    if total != asset_ref.length || src_hex != asset_ref.sha256 {
        return Err(Error::Mismatch {
            expected: asset_ref.clone(),
            got: format!("source asset {component}/{asset_name}: {src_hex} ({total} bytes)"),
        });
    }
    if let Some(a) = admit {
        let _acquisition = hold.gc_read();
        let got = a.finish()?;
        if got != *asset_ref {
            return Err(Error::Mismatch {
                expected: asset_ref.clone(),
                got: format!(
                    "admitted asset {component}/{asset_name}: {} ({} bytes)",
                    got.sha256, got.length
                ),
            });
        }
        hold.extend([asset_ref.sha256.clone()])?;
    }
    Ok(())
}

fn verify_repacked_before_commit(
    dst_store: &Store,
    new_header: &Header,
    expected_part_digests: &[[u8; 32]],
    buf: &mut [u8],
) -> Result<()> {
    struct VerifyTask<'a> {
        comp_name: &'a str,
        tensor_key: &'a str,
        role: &'a str,
        loc: Location,
        expected: [u8; 32],
    }

    let mut tasks: Vec<VerifyTask<'_>> = Vec::with_capacity(expected_part_digests.len());
    let mut part_idx = 0usize;
    for comp in new_header.components() {
        for tensor in &comp.tensors {
            for (role, loc) in tensor.locations() {
                tasks.push(VerifyTask {
                    comp_name: comp.name.as_str(),
                    tensor_key: tensor.key.as_str(),
                    role,
                    loc,
                    expected: expected_part_digests[part_idx],
                });
                part_idx += 1;
            }
        }
    }

    if !tasks.is_empty() {
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_REPACK_WORKERS)
            .min(tasks.len())
            .max(1);
        let next_task = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let tasks_ref: &[VerifyTask<'_>] = &tasks;

        let verify_one = |task: &VerifyTask<'_>,
                          open_dst_chunks: &mut BTreeMap<usize, File>,
                          read_buf: &mut [u8]|
         -> Result<()> {
            let mut hasher = Sha256::new();
            for span in new_header.spans(&task.loc) {
                if open_dst_chunks.len() >= MAX_OPEN_CHUNKS
                    && !open_dst_chunks.contains_key(&span.chunk)
                {
                    open_dst_chunks.clear();
                }
                let chunk_ref = &new_header.chunks[span.chunk];
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    open_dst_chunks.entry(span.chunk)
                {
                    entry.insert(dst_store.file(chunk_ref)?);
                }
                let file = open_dst_chunks.get_mut(&span.chunk).expect("chunk opened");
                let path = dst_store.object_path(&chunk_ref.sha256);
                file.seek(SeekFrom::Start(span.start))
                    .map_err(fail("seek", &path))?;
                let mut left = span.length;
                while left > 0 {
                    let step = left.min(read_buf.len() as u64) as usize;
                    let n = read_retry(file, &mut read_buf[..step]).map_err(fail("read", &path))?;
                    if n == 0 {
                        return Err(Error::Mismatch {
                            expected: chunk_ref.clone(),
                            got: format!(
                                "unexpected EOF verifying {}/{}{}",
                                task.comp_name,
                                task.tensor_key,
                                if task.role.is_empty() {
                                    String::new()
                                } else {
                                    format!(" part {}", task.role)
                                }
                            ),
                        });
                    }
                    hasher.update(&read_buf[..n]);
                    left -= n as u64;
                }
            }
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != task.expected {
                return Err(Error::Mismatch {
                    expected: ObjectRef {
                        sha256: hex_digest(&task.expected),
                        length: task.loc.length,
                    },
                    got: format!(
                        "repack parity mismatch for {}/{}{}: got {}",
                        task.comp_name,
                        task.tensor_key,
                        if task.role.is_empty() {
                            String::new()
                        } else {
                            format!(" part {}", task.role)
                        },
                        hex_digest(&actual)
                    ),
                });
            }
            Ok(())
        };

        if workers <= 1 {
            let mut open_dst_chunks: BTreeMap<usize, File> = BTreeMap::new();
            for task in tasks_ref {
                verify_one(task, &mut open_dst_chunks, buf)?;
            }
        } else {
            let first_err: Option<Error> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers - 1);
                for _ in 1..workers {
                    let next_task = &next_task;
                    let aborted = &aborted;
                    handles.push(s.spawn(move || -> Result<()> {
                        let mut open_dst_chunks: BTreeMap<usize, File> = BTreeMap::new();
                        let mut worker_buf = vec![0u8; COPY_BUF_BYTES];
                        loop {
                            if aborted.load(Ordering::Acquire) {
                                return Ok(());
                            }
                            let idx = next_task.fetch_add(1, Ordering::Relaxed);
                            if idx >= tasks_ref.len() {
                                return Ok(());
                            }
                            if let Err(e) =
                                verify_one(&tasks_ref[idx], &mut open_dst_chunks, &mut worker_buf)
                            {
                                aborted.store(true, Ordering::Release);
                                return Err(e);
                            }
                        }
                    }));
                }
                let mut err: Option<Error> = None;
                let mut open_dst_chunks: BTreeMap<usize, File> = BTreeMap::new();
                loop {
                    if aborted.load(Ordering::Acquire) {
                        break;
                    }
                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= tasks_ref.len() {
                        break;
                    }
                    if let Err(e) = verify_one(&tasks_ref[idx], &mut open_dst_chunks, buf) {
                        aborted.store(true, Ordering::Release);
                        err = Some(e);
                        break;
                    }
                }
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if err.is_none() {
                                err = Some(e);
                            }
                        }
                        Err(payload) => std::panic::resume_unwind(payload),
                    }
                }
                err
            });
            if let Some(err) = first_err {
                return Err(err);
            }
        }
    }

    // Independently verify every unique companion asset in `dst_store`.
    let mut verified_asset_shas: BTreeSet<String> = BTreeSet::new();
    for (comp_name, asset_name, asset_ref) in new_header.assets() {
        if !verified_asset_shas.insert(asset_ref.sha256.clone()) {
            continue;
        }
        let mut file = dst_store.file(asset_ref)?;
        let path = dst_store.object_path(&asset_ref.sha256);
        let mut hasher = Sha256::new();
        let mut total = 0u64;
        loop {
            let n = read_retry(&mut file, buf).map_err(fail("read", &path))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            total += n as u64;
        }
        let actual_hex = hex_digest(&hasher.finalize());
        if total != asset_ref.length || actual_hex != asset_ref.sha256 {
            return Err(Error::Mismatch {
                expected: asset_ref.clone(),
                got: format!(
                    "repack asset parity mismatch for {comp_name}/{asset_name}: {actual_hex} ({total} bytes)"
                ),
            });
        }
    }
    Ok(())
}

fn read_retry(file: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match file.read(buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            res => return res,
        }
    }
}

fn group_of(header: &Header, component: &str, key: &str) -> crate::format::Result<u32> {
    header
        .tensor_group_id(component, key)
        .ok_or_else(|| crate::format::Error::Invalid(format!("{component}/{key}: no group")))
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ClassRef, Config, Dtype, Encoding};
    use crate::writer::{Data, PartData, Writer};

    fn pattern_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for chunk in out.chunks_mut(8) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
        out
    }

    /// Four groups: the shared one, two blocks (one tensor in two parts) and the head, with two assets.
    fn checkpoint(store: &Store) -> Checkpoint {
        let mut w = Writer::open(store, None, None).unwrap();
        let mut c = w
            .component("transformer", ClassRef::new("diffusers", "0.35.0", "TestTransformer"), Config::new(), None)
            .unwrap();
        c.set_arch("cozy.test/1").unwrap();
        for (seed, key) in (1u64..).zip(["img_in.weight", "blocks.0.norm1.weight", "blocks.1.norm1.weight", "lm_head.weight"]) {
            let bytes = pattern_bytes(seed, 8192);
            c.put(key, &Dtype::BF16, &[4096], Data::Plain(&mut &bytes[..])).unwrap();
        }
        let (weight, scale) = (pattern_bytes(5, 256 * 256), 1f32.to_le_bytes().repeat(256));
        c.put(
            "blocks.0.attn.out.weight",
            &Dtype::BF16,
            &[256, 256],
            Data::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: vec![
                    PartData { role: "weight".into(), dtype: Dtype::F8_E4M3, shape: vec![256, 256], data: &mut &weight[..] },
                    PartData { role: "scale".into(), dtype: Dtype::F32, shape: vec![256], data: &mut &scale[..] },
                ],
            },
        )
        .unwrap();
        c.asset("tokenizer.json", br#"{"model":"test"}"#).unwrap();
        c.asset("nested/vocab.json", br#"{"hello":1}"#).unwrap();
        store.checkpoint(&w.commit().unwrap()).unwrap()
    }

    fn open_test_store(path: &std::path::Path) -> (crate::store::StoreWriter, Store) {
        let mut w = crate::store::StoreWriter::open_exclusive(path).unwrap();
        w.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = w.store().clone();
        (w, store)
    }

    #[test]
    fn repack_handles_block_exceeding_64mib_across_contiguous_slabs() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = open_test_store(dir.path());
        let mib = 1usize << 20;

        // Write a > 64 MiB block (36 + 36 = 72 MiB) via Writer, then repack into another store.
        let t0 = pattern_bytes(100, 36 * mib);
        let t1 = pattern_bytes(101, 36 * mib);
        let t2 = pattern_bytes(102, 8192);
        let mut w = crate::writer::Writer::open(&store, None, None).unwrap();
        {
            let mut c = w
                .component("dit", ClassRef::default(), Config::new(), None)
                .unwrap();
            c.set_arch("cozy.test/1").unwrap();
            c.put(
                "blocks.0.a.weight",
                &Dtype::U8,
                &[t0.len() as u64],
                crate::writer::Data::Plain(&mut &t0[..]),
            )
            .unwrap();
            c.put(
                "blocks.0.b.weight",
                &Dtype::U8,
                &[t1.len() as u64],
                crate::writer::Data::Plain(&mut &t1[..]),
            )
            .unwrap();
            c.put(
                "blocks.1.norm.weight",
                &Dtype::U8,
                &[t2.len() as u64],
                crate::writer::Data::Plain(&mut &t2[..]),
            )
            .unwrap();
        }
        let orig_id = w.commit().unwrap();
        let orig_ck = store.checkpoint(&orig_id).unwrap();
        // Verify Writer itself already laid out 64 MiB + 8 MiB for blocks.0, and 8 KiB for blocks.1!
        assert_eq!(orig_ck.header().chunks.len(), 3);
        assert_eq!(orig_ck.header().chunks[0].length, 64 * mib as u64);
        assert_eq!(orig_ck.header().chunks[1].length, 8 * mib as u64);
        assert_eq!(orig_ck.header().chunks[2].length, 8192);
        assert_eq!(orig_ck.read("dit", "blocks.0.a.weight").unwrap(), t0);
        assert_eq!(orig_ck.read("dit", "blocks.0.b.weight").unwrap(), t1);
        assert_eq!(orig_ck.read("dit", "blocks.1.norm.weight").unwrap(), t2);

        // Repack into a completely fresh second store and verify identical header & bytes.
        let dst_dir = tempfile::tempdir().unwrap();
        let (_dst_w, dst_store) = open_test_store(dst_dir.path());
        let report = repack_checkpoint(&dst_store, &orig_ck).unwrap();
        assert_eq!(report.repacked_chunks, 3);
        assert_eq!(report.header, orig_id);
        let dst_ck = dst_store.checkpoint(&report.header).unwrap();
        assert_eq!(dst_ck.read("dit", "blocks.0.a.weight").unwrap(), t0);
        assert_eq!(dst_ck.read("dit", "blocks.0.b.weight").unwrap(), t1);
        assert_eq!(dst_ck.read("dit", "blocks.1.norm.weight").unwrap(), t2);
    }

    #[test]
    fn repack_does_not_hold_retention_fence_across_slabs_allowing_gc_eviction() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let src_dir = tempfile::tempdir().unwrap();
        let (_src_w, src_store) = open_test_store(src_dir.path());
        let source = checkpoint(&src_store);

        let dst_dir = tempfile::tempdir().unwrap();
        let (_dst_w, dst_store) = open_test_store(dst_dir.path());

        let stale = dst_store.put_bytes(b"unheld-stale-blob-to-evict").unwrap();
        assert!(dst_store.holds(&stale));

        let gc_ran_mid_repack = AtomicUsize::new(0);
        let progress = |done: u64, _total: u64| {
            // Between slabs, no GC read guard may be held by `repack`, so GC runs cleanly
            // mid-repack and evicts unheld blobs while newly admitted chunks stay pinned by `hold`.
            if done > 0 {
                let _ = dst_store.maintain(0).unwrap();
                let _ = dst_store.collect_garbage(stale.length, std::time::Duration::ZERO).unwrap();
                gc_ran_mid_repack.fetch_add(1, Ordering::Relaxed);
            }
        };

        let report =
            repack_checkpoint_with_progress(&dst_store, &source, &progress).expect("repack must succeed");
        assert!(
            gc_ran_mid_repack.load(Ordering::Relaxed) >= 1,
            "GC must be able to run between slabs during repack (not blocked by a function-wide read guard)"
        );
        assert!(!dst_store.holds(&stale), "unheld stale blob must be evicted mid-repack");

        // Verify the repacked checkpoint committed cleanly and reads all tensors bit-identically.
        let repacked_ck = dst_store.checkpoint(&report.header).unwrap();
        assert_eq!(report.verified_tensors, 5);
        assert_eq!(report.verified_assets, 2);
        for (comp_name, tensor) in source.header().tensors() {
            assert_eq!(
                crate::decode_checkpoint_tensor(&source, comp_name, &tensor.key).unwrap(),
                crate::decode_checkpoint_tensor(&repacked_ck, comp_name, &tensor.key).unwrap(),
            );
        }
    }

    #[test]
    fn client_open_reads_source_and_repacked_identically() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = open_test_store(dir.path());
        let source = checkpoint(&store);
        let source_ref = format!("sha256:{}", source.id().sha256);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut cfg = crate::Config::from_env();
            cfg.cache_dir = dir.path().to_path_buf();
            let client = crate::Client::with_store(cfg, store.clone()).unwrap();

            let opened_source = client
                .open(&source_ref, &crate::Open::default())
                .await
                .unwrap();
            let (opened_repacked, report) =
                crate::repack_checkpoint_session(&client, &opened_source, None)
                    .await
                    .unwrap();
            assert_eq!(report.verified_tensors, 5);
            assert_eq!(report.verified_parts, 6);
            assert_eq!(report.verified_assets, 2);

            let published_ref: crate::Ref = "local/repacked-test".parse().unwrap();
            let _commit = client
                .publish_checkpoint(&published_ref, &report.header, "bf16")
                .await
                .unwrap();
            let reopened = client
                .open("local/repacked-test", &crate::Open::default())
                .await
                .unwrap();
            assert_eq!(reopened.id(), opened_repacked.id());

            for comp in opened_source.components() {
                let repacked_comp = reopened.component(comp.name()).unwrap();
                for tensor in comp.tensors() {
                    let a_raw = comp.read(&tensor.key).unwrap();
                    let b_raw = repacked_comp.read(&tensor.key).unwrap();
                    assert_eq!(
                        a_raw, b_raw,
                        "Client::open raw read mismatch between source and repacked for {}/{}",
                        comp.name(),
                        tensor.key
                    );
                    let a_dec = crate::read_decoded(&comp, &tensor.key).unwrap();
                    let b_dec = crate::read_decoded(&repacked_comp, &tensor.key).unwrap();
                    assert_eq!(
                        a_dec, b_dec,
                        "Client::open decoded read mismatch between source and repacked for {}/{}",
                        comp.name(),
                        tensor.key
                    );
                }
            }
        });
    }

    #[test]
    fn repack_preserves_cozytensors_v2_arch_groups_and_bit_exact_bytes() {
        use crate::format::{GroupKind, Metadata, GROUP_PINNED_SHARED, SLAB_ALIGN};

        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_ws, src_store) = open_test_store(src_dir.path());
        let (_wd, dst_store) = open_test_store(dst_dir.path());

        let w0: Vec<u8> = (0u16..16).flat_map(|i| (0x3f80u16 + i).to_le_bytes()).collect();
        let w1: Vec<u8> = (0u16..16).flat_map(|i| (0x4000u16 + i).to_le_bytes()).collect();
        let mut c0 = vec![0u8; 512];
        c0[..w0.len()].copy_from_slice(&w0);
        c0[SLAB_ALIGN as usize..SLAB_ALIGN as usize + w1.len()].copy_from_slice(&w1);
        let c0_ref = src_store.put_bytes(&c0).unwrap();

        let b0: Vec<u8> = (0u16..16).flat_map(|i| (0x4100u16 + i).to_le_bytes()).collect();
        let mut c1 = vec![0u8; 256];
        c1[..b0.len()].copy_from_slice(&b0);
        let c1_ref = src_store.put_bytes(&c1).unwrap();

        let comp_v2 = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "img_in.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: w0.len() as u64 }),
                    },
                    Tensor {
                        key: "norm.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 0, offset: SLAB_ALIGN, length: w1.len() as u64 }),
                    },
                    Tensor {
                        key: "blocks.0.to_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: b0.len() as u64 }),
                    },
                ],
                ..Component::default()
            },
            arch: "cozy.minimax_h3.dit/1".into(),
            groups: BTreeMap::from([
                (
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: c0_ref.length,
                    },
                ),
                (
                    1,
                    GroupMeta {
                        kind: GroupKind::StreamedBlock { index: 0 },
                        aligned_bytes: c1_ref.length,
                    },
                ),
            ]),
            tensor_groups: vec![GROUP_PINNED_SHARED, GROUP_PINNED_SHARED, 1],
        };
        let hdr = Header::new_v2(vec![c0_ref, c1_ref], None, vec![comp_v2], Metadata::new()).unwrap();
        let hdr_ref = src_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let src_ck = src_store.checkpoint(&hdr_ref).unwrap();

        let report = repack_checkpoint(&dst_store, &src_ck).expect("v2 repack must succeed");
        let repacked = dst_store.checkpoint(&report.header).unwrap();
        let rh = repacked.header();
        assert!(rh.is_v2());
        assert_eq!(rh.component_arch("transformer"), Some("cozy.minimax_h3.dit/1"));
        assert_eq!(rh.tensor_group_id("transformer", "img_in.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(rh.tensor_group_id("transformer", "norm.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(rh.tensor_group_id("transformer", "blocks.0.to_q.weight"), Some(1));
        assert_eq!(repacked.read("transformer", "img_in.weight").unwrap(), w0);
        assert_eq!(repacked.read("transformer", "norm.weight").unwrap(), w1);
        assert_eq!(repacked.read("transformer", "blocks.0.to_q.weight").unwrap(), b0);
    }

    #[test]
    fn repack_v2_preserves_ggml_512_elem_zeroed_row_tail() {
        use crate::format::{GroupKind, Metadata, SLAB_ALIGN};
        use crate::GgmlQuant;

        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_ws, src_store) = open_test_store(src_dir.path());
        let (_wd, dst_store) = open_test_store(dst_dir.path());

        // GGML Q8_0 shape [2, 256]: row_bytes = 8 * 34 = 272, data_bytes = 544,
        // zeroed_tail_bytes = 8 * 34 = 272 -> total reserved = 816, rounded to 1024 B.
        let blocks_bytes = pattern_bytes(77, 544);
        let mut src_chunk = vec![0u8; 1024];
        src_chunk[..544].copy_from_slice(&blocks_bytes);
        let src_chunk_ref = src_store.put_bytes(&src_chunk).unwrap();

        let ggml_tensor = Tensor {
            key: "blk.0.attn_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 256],
            body: Body::Encoded {
                encoding: Encoding::ggml(GgmlQuant::Q8_0),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![2, 8, 34],
                    chunk: 0,
                    offset: 0,
                    length: 544,
                }],
            },
        };
        let comp_v2 = ComponentV2 {
            component: Component {
                name: "lm".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![ggml_tensor],
                ..Component::default()
            },
            arch: "cozy.qwen4.lm/1".into(),
            groups: BTreeMap::from([(
                1,
                GroupMeta {
                    kind: GroupKind::StreamedBlock { index: 0 },
                    aligned_bytes: src_chunk_ref.length,
                },
            )]),
            tensor_groups: vec![1],
        };
        let hdr = Header::new_v2(vec![src_chunk_ref], None, vec![comp_v2], Metadata::new()).unwrap();
        let hdr_ref = src_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let src_ck = src_store.checkpoint(&hdr_ref).unwrap();

        let report = repack_checkpoint(&dst_store, &src_ck).expect("v2 GGML repack must succeed");
        let repacked = dst_store.checkpoint(&report.header).unwrap();
        let rh = repacked.header();
        assert!(rh.is_v2());
        assert_eq!(rh.component_arch("lm"), Some("cozy.qwen4.lm/1"));
        assert_eq!(rh.tensor_group_id("lm", "blk.0.attn_q.weight"), Some(1));

        let repacked_tensor = rh.tensor("lm", "blk.0.attn_q.weight").unwrap();
        let placement = crate::ExecLayout::ggml_placement(repacked_tensor).unwrap();
        assert_eq!(placement.data_bytes, 544);
        assert_eq!(placement.zeroed_tail_bytes, 272);
        let blocks_part = repacked_tensor.part("blocks").unwrap();
        let chunk_bytes = dst_store.read(&rh.chunks[blocks_part.chunk as usize]).unwrap();
        assert_eq!(chunk_bytes.len() as u64 % SLAB_ALIGN, 0);
        let start = blocks_part.offset as usize;
        assert_eq!(&chunk_bytes[start..start + 544], blocks_bytes.as_slice());
        cozytensors::validate_ggml_row_tail_zeroed(&placement, &chunk_bytes[start..])
            .expect("repacked GGML chunk must reserve zeroed 512-element row tail");
    }
}
