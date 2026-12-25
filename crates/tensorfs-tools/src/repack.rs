//! Pure-CPU lossless checkpoint repacking into TensorFS's block-scoped 64 MiB aligned slab layout.
//!
//! Streams raw plain tensor bytes, encoded tensor parts (zero decoding / zero re-quantization),
//! and companion assets directly from a source [`Checkpoint`] into fresh `<= 64 MiB` block-scoped
//! chunks in `dst_store` with zero temporary spool file and bounded memory. Before committing the
//! new header, independently reads back every tensor part and companion asset from the newly
//! admitted blobs in `dst_store` and verifies 100% bit-exact SHA-256 parity against the source.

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
    key: &'a str,
    loc: Location,
    group_id: Option<u32>,
    zeroed_tail_bytes: u64,
}

struct DestSlice {
    dst_offset: u64,
    part_idx: usize,
    part_offset: u64,
    length: u64,
}

/// Losslessly repack `src` into `dst_store` using TensorFS's block-scoped 64 MiB aligned
/// chunk layout, verifying bit-exact per-tensor and per-asset SHA-256 parity before
/// committing the new header into `dst_store`.
///
/// Pure CPU, zero GPU, zero decoding or re-quantization.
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
    // Do NOT hold a retention acquisition fence across the entire repack: `dst_store.admit(None)`
    // runs `Store::maintain(0)` to evict unheld cache entries under pressure, which would be
    // blocked by a function-wide fence. Instead, acquire the fence tightly around each
    // `(admit.finish() / reuse) + hold.extend(...)` critical section so newly admitted/reused
    // blobs are never raced by GC while cache eviction remains unblocked between slabs.
    let hold = Hold::new(dst_store, std::iter::empty::<String>())?;

    // 1. Enumerate every stored part in exact header construction order.
    let is_v2 = src_header.is_v2();
    let mut parts: Vec<SourcePart<'_>> = Vec::new();
    let mut total_tensors = 0usize;
    for comp in src_header.components() {
        for tensor in &comp.tensors {
            total_tensors += 1;
            let group_id = src_header.tensor_group_id(&comp.name, &tensor.key);
            match &tensor.body {
                Body::Data(loc) => parts.push(SourcePart {
                    component: comp.name.as_str(),
                    key: tensor.key.as_str(),
                    loc: *loc,
                    group_id,
                    zeroed_tail_bytes: 0,
                }),
                Body::Encoded { parts: enc_parts, .. } => {
                    let ggml_tail = if is_v2
                        && matches!(
                            crate::ExecLayout::validate_canonical_v2(tensor)?,
                            crate::ExecLayout::Ggml(_)
                        )
                    {
                        crate::ExecLayout::ggml_placement(tensor)?.zeroed_tail_bytes
                    } else {
                        0
                    };
                    for p in enc_parts {
                        parts.push(SourcePart {
                            component: comp.name.as_str(),
                            key: tensor.key.as_str(),
                            loc: p.at(),
                            group_id,
                            zeroed_tail_bytes: if p.role == "blocks" { ggml_tail } else { 0 },
                        });
                    }
                }
            }
        }
    }

    let (plan_chunks, plan_places, v2_group_aligned_bytes) = if is_v2 {
        let items_v2: Vec<layout::ItemV2<'_>> = parts
            .iter()
            .map(|p| {
                let gid = p.group_id.ok_or_else(|| {
                    crate::format::Error::Invalid(format!(
                        "{}/{}: cozytensors/2 tensor missing required group_id",
                        p.component, p.key
                    ))
                })?;
                Ok(layout::ItemV2 {
                    component: p.component,
                    group_id: gid,
                    length: p.loc.length,
                    zeroed_tail_bytes: p.zeroed_tail_bytes,
                })
            })
            .collect::<crate::format::Result<Vec<_>>>()?;
        let plan_v2 = layout::plan_v2(&items_v2);
        (plan_v2.chunks, plan_v2.places, Some(plan_v2.group_aligned_bytes))
    } else {
        let items: Vec<layout::Item<'_>> = parts
            .iter()
            .map(|p| layout::Item {
                component: p.component,
                key: p.key,
                length: p.loc.length,
                standalone: false,
                group_id: p.group_id,
            })
            .collect();
        let plan = layout::plan(&items);
        (plan.chunks, plan.places, None)
    };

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

    let mut new_header = if let Some(ref group_aligned_bytes) = v2_group_aligned_bytes {
        let components_v2 = new_components
            .into_iter()
            .map(|comp| {
                let arch = src_header
                    .component_arch(&comp.name)
                    .ok_or_else(|| {
                        crate::format::Error::Invalid(format!(
                            "component {:?}: missing cozytensors/2 arch",
                            comp.name
                        ))
                    })?
                    .to_owned();
                let src_groups = src_header.component_groups(&comp.name).ok_or_else(|| {
                    crate::format::Error::Invalid(format!(
                        "component {:?}: missing cozytensors/2 groups",
                        comp.name
                    ))
                })?;
                let groups: BTreeMap<u32, GroupMeta> = src_groups
                    .iter()
                    .map(|(&gid, meta)| {
                        let aligned_bytes = group_aligned_bytes
                            .get(&(comp.name.clone(), gid))
                            .copied()
                            .unwrap_or(0);
                        (
                            gid,
                            GroupMeta {
                                kind: meta.kind,
                                aligned_bytes,
                            },
                        )
                    })
                    .collect();
                let tensor_groups = comp
                    .tensors
                    .iter()
                    .map(|t| {
                        src_header
                            .tensor_group_id(&comp.name, &t.key)
                            .ok_or_else(|| {
                                crate::format::Error::Invalid(format!(
                                    "{}/{}: cozytensors/2 tensor missing required group_id",
                                    comp.name, t.key
                                ))
                            })
                    })
                    .collect::<crate::format::Result<Vec<_>>>()?;
                Ok(ComponentV2 {
                    component: comp,
                    arch,
                    groups,
                    tensor_groups,
                })
            })
            .collect::<crate::format::Result<Vec<_>>>()?;
        Header::new_v2(
            new_chunks,
            src_header.pipeline().cloned(),
            components_v2,
            src_header.metadata.clone(),
        )?
    } else {
        let mut hdr = Header::new(
            new_chunks,
            src_header.pipeline().cloned(),
            new_components,
            src_header.metadata.clone(),
        )?;
        for comp in src_header.components() {
            for tensor in &comp.tensors {
                if let Some(gid) = src_header.tensor_group_id(&comp.name, &tensor.key) {
                    hdr.set_tensor_group_id(&comp.name, &tensor.key, Some(gid))?;
                }
            }
        }
        hdr
    };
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

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::layout::{block_of, ALIGN, PACK};
    use crate::format::{ClassRef, Config, Dtype, Encoding, Pipeline, Value};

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

    /// Build a realistic OLD-layout checkpoint directly:
    /// - Cross-block packed chunk (mixing `blocks.0` small tensors with `blocks.1` small tensors,
    ///   as the old `BLOCK_CLOSE = 16 MiB` rule did!)
    /// - `>= 16 MiB` tensors split out into standalone chunks (as the old `STANDALONE = 16 MiB` rule did!)
    /// - Encoded multi-part `int8.convrot` tensor (`weight` + `scale`)
    /// - Shared/non-block tensors (`img_in.weight`, `norm_out.weight`)
    /// - Companion assets (`tokenizer.json`, `vocab.json`)
    fn build_legacy_layout_checkpoint(store: &Store) -> (Checkpoint, BTreeMap<String, Vec<u8>>) {
        let mib = 1usize << 20;
        let mut expected_raw: BTreeMap<String, Vec<u8>> = BTreeMap::new();

        // Shared prefix tensor (small)
        let img_in = pattern_bytes(1, 8192);
        // Block 0: two >= 16 MiB tensors (split out standalone in legacy layout!) + one small norm + one encoded int8.convrot
        let b0_qkv = pattern_bytes(2, 20 * mib);
        let b0_mlp = pattern_bytes(3, 18 * mib);
        let b0_norm = pattern_bytes(4, 4096);
        let b0_enc_w = pattern_bytes(5, 256 * 256); // i8 [256, 256]
        let b0_enc_s = pattern_bytes(6, 256 * 4); // f32 [256]
        // Block 1: one small norm + one >= 16 MiB tensor + one nested ff.net.0 tensor
        let b1_norm = pattern_bytes(7, 4096);
        let b1_qkv = pattern_bytes(8, 17 * mib);
        let b1_ff = pattern_bytes(9, 12 * mib);
        // Shared suffix tensors
        let norm_out = pattern_bytes(10, 4096);
        let proj_out = pattern_bytes(11, 16_384);

        expected_raw.insert("img_in.weight".into(), img_in.clone());
        expected_raw.insert("blocks.0.attn.qkv.weight".into(), b0_qkv.clone());
        expected_raw.insert("blocks.0.mlp.fc1.weight".into(), b0_mlp.clone());
        expected_raw.insert("blocks.0.norm1.weight".into(), b0_norm.clone());
        expected_raw.insert("blocks.0.attn.out.weight#weight".into(), b0_enc_w.clone());
        expected_raw.insert("blocks.0.attn.out.weight#scale".into(), b0_enc_s.clone());
        expected_raw.insert("blocks.1.norm1.weight".into(), b1_norm.clone());
        expected_raw.insert("blocks.1.attn.qkv.weight".into(), b1_qkv.clone());
        expected_raw.insert("blocks.1.ff.net.0.proj.weight".into(), b1_ff.clone());
        expected_raw.insert("norm_out.weight".into(), norm_out.clone());
        expected_raw.insert("proj_out.weight".into(), proj_out.clone());

        // Legacy chunk 0: mixes img_in, b0_norm, b0_enc_w, b0_enc_s, b1_norm, b1_ff, norm_out, proj_out
        // (exact behavior of legacy layout with BLOCK_CLOSE = 16 MiB and STANDALONE = 16 MiB!).
        let mut c0 = Vec::new();
        let push_aligned = |buf: &mut Vec<u8>, data: &[u8]| -> u64 {
            let rem = buf.len() % (ALIGN as usize);
            if rem != 0 {
                buf.resize(buf.len() + (ALIGN as usize - rem), 0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(data);
            off
        };
        let off_img_in = push_aligned(&mut c0, &img_in);
        let off_b0_norm = push_aligned(&mut c0, &b0_norm);
        let off_b0_enc_w = push_aligned(&mut c0, &b0_enc_w);
        let off_b0_enc_s = push_aligned(&mut c0, &b0_enc_s);
        let off_b1_norm = push_aligned(&mut c0, &b1_norm);
        let off_b1_ff = push_aligned(&mut c0, &b1_ff);
        let off_norm_out = push_aligned(&mut c0, &norm_out);
        let off_proj_out = push_aligned(&mut c0, &proj_out);

        let obj_c0 = store.put_bytes(&c0).unwrap();
        // Legacy standalone chunks for >= 16 MiB tensors:
        let obj_c1 = store.put_bytes(&b0_qkv).unwrap();
        let obj_c2 = store.put_bytes(&b0_mlp).unwrap();
        let obj_c3 = store.put_bytes(&b1_qkv).unwrap();

        let tok_bytes = br#"{"version":"1.0","model":"test"}"#;
        let vocab_bytes = br#"{"hello":1,"world":2}"#;
        let asset_tok = store.put_bytes(tok_bytes).unwrap();
        let asset_vocab = store.put_bytes(vocab_bytes).unwrap();

        let mut enc_params = BTreeMap::new();
        enc_params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
        enc_params.insert("rotation_size".into(), Value::Int(256));
        let encoding = Encoding {
            scheme: "int8.convrot".into(),
            params: enc_params,
        };

        let tensors = vec![
            Tensor {
                key: "img_in.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(img_in.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_img_in, length: img_in.len() as u64 }),
            },
            Tensor {
                key: "blocks.0.attn.qkv.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b0_qkv.len() / 2) as u64],
                body: Body::Data(Location { chunk: 1, offset: 0, length: b0_qkv.len() as u64 }),
            },
            Tensor {
                key: "blocks.0.mlp.fc1.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b0_mlp.len() / 2) as u64],
                body: Body::Data(Location { chunk: 2, offset: 0, length: b0_mlp.len() as u64 }),
            },
            Tensor {
                key: "blocks.0.norm1.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b0_norm.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_b0_norm, length: b0_norm.len() as u64 }),
            },
            Tensor {
                key: "blocks.0.attn.out.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![256, 256],
                body: Body::Encoded {
                    encoding,
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![256, 256],
                            chunk: 0,
                            offset: off_b0_enc_w,
                            length: b0_enc_w.len() as u64,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![256],
                            chunk: 0,
                            offset: off_b0_enc_s,
                            length: b0_enc_s.len() as u64,
                        },
                    ],
                },
            },
            Tensor {
                key: "blocks.1.norm1.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b1_norm.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_b1_norm, length: b1_norm.len() as u64 }),
            },
            Tensor {
                key: "blocks.1.attn.qkv.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b1_qkv.len() / 2) as u64],
                body: Body::Data(Location { chunk: 3, offset: 0, length: b1_qkv.len() as u64 }),
            },
            Tensor {
                key: "blocks.1.ff.net.0.proj.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(b1_ff.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_b1_ff, length: b1_ff.len() as u64 }),
            },
            Tensor {
                key: "norm_out.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(norm_out.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_norm_out, length: norm_out.len() as u64 }),
            },
            Tensor {
                key: "proj_out.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![(proj_out.len() / 2) as u64],
                body: Body::Data(Location { chunk: 0, offset: off_proj_out, length: proj_out.len() as u64 }),
            },
        ];

        let mut assets = BTreeMap::new();
        assets.insert("tokenizer.json".into(), asset_tok);
        assets.insert("nested/vocab.json".into(), asset_vocab);

        let mut config = Config::new();
        config.insert("num_layers".into(), serde_json::json!(2));

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.35.0", "TestTransformer"),
            config,
            tensors,
            assets,
            config_file: None,
        };
        let mut metadata = BTreeMap::new();
        metadata.insert("source".into(), Value::Str("legacy-test".into()));

        let header = Header::new(
            vec![obj_c0, obj_c1, obj_c2, obj_c3],
            Some(Pipeline {
                class: ClassRef::new("diffusers", "0.35.0", "TestPipeline"),
                config: Config::new(),
            }),
            vec![comp],
            metadata,
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        (store.checkpoint(&header_ref).unwrap(), expected_raw)
    }

    fn open_test_store(path: &std::path::Path) -> (crate::store::StoreWriter, Store) {
        let mut w = crate::store::StoreWriter::open_exclusive(path).unwrap();
        w.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = w.store().clone();
        (w, store)
    }

    #[test]
    fn repack_old_layout_to_block_slabs_preserves_bit_exact_parity_and_eliminates_cross_block_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = open_test_store(dir.path());
        let (legacy_ck, expected_raw) = build_legacy_layout_checkpoint(&store);

        // Sanity-check legacy checkpoint has cross-block chunk 0 and standalone >= 16 MiB chunks.
        assert_eq!(legacy_ck.header().chunks.len(), 4);

        let report = repack_checkpoint(&store, &legacy_ck).expect("repack must succeed");
        assert_eq!(report.source_header, *legacy_ck.id());
        assert_eq!(report.source_chunks, 4);
        assert_eq!(report.verified_tensors, 10);
        assert_eq!(report.verified_parts, 11);
        assert_eq!(report.verified_assets, 2);

        let repacked_ck = store.checkpoint(&report.header).unwrap();
        let rh = repacked_ck.header();

        // Expected chunks under block-scoped 64 MiB slabs:
        // - Chunk 0: shared prefix (`img_in.weight`)
        // - Chunk 1: `blocks.0` (20 + 18 MiB + 4 KiB + 64 KiB + 1 KiB < 64 MiB -> ONE slab!)
        // - Chunk 2: `blocks.1` (4 KiB + 17 MiB + 12 MiB < 64 MiB -> ONE slab!)
        // - Chunk 3: shared suffix (`norm_out.weight` + `proj_out.weight`)
        assert_eq!(rh.chunks.len(), 4);
        for (i, c) in rh.chunks.iter().enumerate() {
            assert!(c.length <= PACK, "chunk {i} exceeds 64 MiB: {}", c.length);
        }

        // Assert ZERO cross-block chunks and ZERO >= 16 MiB split-outs inside any block.
        let mut chunk_scopes: BTreeMap<usize, BTreeSet<(&str, &str)>> = BTreeMap::new();
        let mut block_chunks: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        for (comp_name, tensor) in rh.tensors() {
            let blk = block_of(&tensor.key);
            for (_, loc) in tensor.locations() {
                assert_eq!(loc.offset % ALIGN, 0, "part offset must be 4 KiB aligned");
                for span in rh.spans(&loc) {
                    chunk_scopes
                        .entry(span.chunk)
                        .or_default()
                        .insert((comp_name, blk));
                    if !blk.is_empty() {
                        block_chunks.entry(blk).or_default().insert(span.chunk);
                    }
                }
            }
        }
        for (chunk_idx, scopes) in &chunk_scopes {
            assert_eq!(
                scopes.len(),
                1,
                "repacked chunk {chunk_idx} mixes multiple block scopes: {scopes:?}"
            );
        }
        // Every < 64 MiB block (even with multiple >= 16 MiB tensors!) lives in ONE slab!
        assert_eq!(block_chunks["blocks.0"].len(), 1);
        assert_eq!(block_chunks["blocks.1"].len(), 1);

        // Both old-layout and repacked checkpoints must read identically for every tensor & asset.
        for (comp_name, tensor) in legacy_ck.header().tensors() {
            // Raw stored bytes per part
            let legacy_locs = tensor.locations();
            let repacked_tensor = repacked_ck.tensor(comp_name, &tensor.key).unwrap();
            let repacked_locs = repacked_tensor.locations();
            assert_eq!(legacy_locs.len(), repacked_locs.len());
            for ((role_l, loc_l), (role_r, loc_r)) in legacy_locs.iter().zip(&repacked_locs) {
                assert_eq!(role_l, role_r);
                assert_eq!(loc_l.length, loc_r.length);
                let mut raw_l = vec![0u8; loc_l.length as usize];
                let mut raw_r = vec![0u8; loc_r.length as usize];
                legacy_ck.bytes_into(loc_l, &mut raw_l).unwrap();
                repacked_ck.bytes_into(loc_r, &mut raw_r).unwrap();
                assert_eq!(raw_l, raw_r, "raw byte mismatch for {comp_name}/{}/{}", tensor.key, role_l);
                let map_key = if role_l.is_empty() {
                    tensor.key.clone()
                } else {
                    format!("{}#{}", tensor.key, role_l)
                };
                assert_eq!(raw_r, expected_raw[&map_key]);
            }
            // Logical decoded bytes via `decode_checkpoint_tensor`
            assert_eq!(
                crate::decode_checkpoint_tensor(&legacy_ck, comp_name, &tensor.key).unwrap(),
                crate::decode_checkpoint_tensor(&repacked_ck, comp_name, &tensor.key).unwrap(),
                "decoded read mismatch for {comp_name}/{}",
                tensor.key
            );
        }

        // Assets & metadata & pipeline preserved identically.
        assert_eq!(repacked_ck.pipeline(), legacy_ck.pipeline());
        assert_eq!(repacked_ck.header().metadata, legacy_ck.header().metadata);
        for (comp_name, asset_name, _) in legacy_ck.header().assets() {
            assert_eq!(
                legacy_ck.asset(comp_name, asset_name).unwrap(),
                repacked_ck.asset(comp_name, asset_name).unwrap(),
            );
        }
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
            c.put(
                "blocks.0.a.weight",
                &Dtype::U8,
                &[t0.len() as u64],
                crate::writer::Data::Plain(crate::writer::Source::Read(&mut &t0[..])),
            )
            .unwrap();
            c.put(
                "blocks.0.b.weight",
                &Dtype::U8,
                &[t1.len() as u64],
                crate::writer::Data::Plain(crate::writer::Source::Read(&mut &t1[..])),
            )
            .unwrap();
            c.put(
                "blocks.1.norm.weight",
                &Dtype::U8,
                &[t2.len() as u64],
                crate::writer::Data::Plain(crate::writer::Source::Read(&mut &t2[..])),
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
        let (legacy_ck, _) = build_legacy_layout_checkpoint(&src_store);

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
            repack_checkpoint_with_progress(&dst_store, &legacy_ck, &progress).expect("repack must succeed");
        assert!(
            gc_ran_mid_repack.load(Ordering::Relaxed) >= 1,
            "GC must be able to run between slabs during repack (not blocked by a function-wide read guard)"
        );
        assert!(!dst_store.holds(&stale), "unheld stale blob must be evicted mid-repack");

        // Verify the repacked checkpoint committed cleanly and reads all tensors bit-identically.
        let repacked_ck = dst_store.checkpoint(&report.header).unwrap();
        assert_eq!(report.verified_tensors, 10);
        assert_eq!(report.verified_assets, 2);
        for (comp_name, tensor) in legacy_ck.header().tensors() {
            assert_eq!(
                crate::decode_checkpoint_tensor(&legacy_ck, comp_name, &tensor.key).unwrap(),
                crate::decode_checkpoint_tensor(&repacked_ck, comp_name, &tensor.key).unwrap(),
            );
        }
    }

    #[test]
    fn client_open_and_repack_reads_old_and_repacked_checkpoints_identically() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = open_test_store(dir.path());
        let (legacy_ck, _) = build_legacy_layout_checkpoint(&store);
        let legacy_ref = format!("sha256:{}", legacy_ck.id().sha256);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut cfg = crate::Config::from_env();
            cfg.cache_dir = dir.path().to_path_buf();
            let client = crate::Client::with_store(cfg, store.clone()).unwrap();

            let opened_legacy = client
                .open(&legacy_ref, &crate::Open::default())
                .await
                .unwrap();
            let (opened_repacked, report) =
                crate::repack_checkpoint_session(&client, &opened_legacy, None)
                    .await
                    .unwrap();
            assert_eq!(report.verified_tensors, 10);
            assert_eq!(report.verified_parts, 11);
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

            for comp in opened_legacy.components() {
                let repacked_comp = reopened.component(comp.name()).unwrap();
                for tensor in comp.tensors() {
                    let a_raw = comp.read(&tensor.key).unwrap();
                    let b_raw = repacked_comp.read(&tensor.key).unwrap();
                    assert_eq!(
                        a_raw, b_raw,
                        "Client::open raw read mismatch between legacy and repacked for {}/{}",
                        comp.name(),
                        tensor.key
                    );
                    let a_dec = crate::read_decoded(&comp, &tensor.key).unwrap();
                    let b_dec = crate::read_decoded(&repacked_comp, &tensor.key).unwrap();
                    assert_eq!(
                        a_dec, b_dec,
                        "Client::open decoded read mismatch between legacy and repacked for {}/{}",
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
