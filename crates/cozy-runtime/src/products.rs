//! The run output log's products: what a run has made so far, as it makes it (wire 65).
//! `Outputs.publish` stores the asset's bytes on the machine, binds them to the run's
//! actor and journals one `product` on the run's log, in that order, so every product a
//! client reads can be fetched with ReadByteTreeObject. A single output's product is replaced
//! by each publish (SET); a list output grows (APPEND). The returned result publishes only
//! what the log does not already show. Runtime checkpoint outputs carry immutable TensorFS
//! references only; Engine records them without adopting or uploading their bytes.
use crate::{
    stored,
    catalog::Generation,
    device_executor::{Answer, CheckpointItem, Publish, SavedFile},
    execution::Engine,
    journal::StoredProduct,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    path::{Component, Path, PathBuf},
};
use tensorfs::format::ObjectRef;
use tensorfs::sha256;

const MAX_PARTS: usize = 128;

fn storage(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

/// Retain one byte string as a one-file tree named by `owner`, bound to `actor` so a reader
/// with that actor's capability can fetch it, and to `run`, so nothing evicts it while that goes on.
/// Idempotent per owner.
pub(crate) fn retain(
    engine: &Engine,
    actor: &str,
    run: &str,
    owner: &str,
    source: &mut dyn io::Read,
    object: &ObjectRef,
) -> io::Result<stored::NativeByteRetentionRequest> {
    retain_with_hooks(engine, actor, run, owner, source, object, || {}, || {})
}

fn retain_with_hooks(
    engine: &Engine, actor: &str, run: &str, owner: &str, source: &mut dyn io::Read, object: &ObjectRef,
    after_object_put: impl FnOnce(), after_tree_put: impl FnOnce(),
) -> io::Result<stored::NativeByteRetentionRequest> {
    // Bytes already held are not read again. Hold RAII StorePins across put -> tree manifest ->
    // journal -> root_objects_for so concurrent GC can never unlink outputs before rooting.
    let scope = engine.private_storage(run)?;
    let _object_pin = if scope.is_none() && engine.is_encrypted_fallback() {
        engine.put_run_object(Some(run), source, Some(object))?;
        None
    } else {
        let store = match &scope {
            Some(scope) => crate::private_io::store(scope)?,
            None => engine.run_store().clone(),
        };
        Some(store.put_pinned(source, Some(object)).map_err(crate::storage::io_error)?.1)
    };
    after_object_put();
    let (tree, _tree_pin) = crate::trees::put_for_pinned(engine, run, owner, [("payload".to_string(), object.clone())].into())?;
    after_tree_put();
    let native = stored::NativeByteRetentionRequest {
        source: Some(stored::NativeByteTreeRef {
            producer_root_id: tree.hold,
            receipt_digest: unhex(&tree.manifest.sha256)?,
            manifest: Some(stored::Ref {
                digest: unhex(&tree.manifest.sha256)?,
                length: tree.manifest.length,
            }),
            content_bytes: object.length,
        }),
        retention_id: owner.into(),
    };
    {
        let _custody = crate::private_io::within(scope.clone(), || engine.hold_objects());
        crate::private_io::within(scope, || {
            engine.bind_native_output_for(run, actor, owner, &crate::stored::encode(&native))
        })?;
        // The signer's own, so a later run of it may name these bytes by their hash, with nothing written.
        engine.with_journal_coalesced(|j| j.adopt_object(actor, run, object))?;
        // Journaled, so the next sweep finds them; held from now so nothing evicts them before it.
        engine.root_objects_for(run, &[tree.manifest, object.clone()])?;
    }
    Ok(native)
}

pub(crate) fn unhex(text: &str) -> io::Result<Vec<u8>> {
    if text.len() != 64 {
        return Err(storage("digest length differs"));
    }
    (0..64)
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).map_err(storage))
        .collect()
}

/// A published asset's bytes: a regular file of the attempt's spool, at most one directory
/// down (a join's parts). Never a symlink or a path outside the spool.
fn spool_file(spool: &Path, name: &str) -> io::Result<PathBuf> {
    let refuse = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "the published file names none in this attempt's spool",
        )
    };
    let relative = Path::new(name);
    let steps: Vec<_> = relative.components().collect();
    if steps.is_empty()
        || steps.len() > 2
        || steps.iter().any(|step| {
            !matches!(step, Component::Normal(part) if !part.to_string_lossy().starts_with('.'))
        })
    {
        return Err(refuse());
    }
    let path = spool.join(relative);
    if steps.len() == 2
        && spool
            .join(steps[0])
            .symlink_metadata()?
            .file_type()
            .is_symlink()
    {
        return Err(refuse());
    }
    let metadata = path.symlink_metadata().map_err(|_| refuse())?;
    if !metadata.file_type().is_file() {
        return Err(refuse());
    }
    Ok(path)
}

/// A file its attempt saved, as a caller passes it to a child: a regular file of its spool whose
/// bytes hash here to the digest it is named by, so only a holder of the bytes passes, whatever
/// digest it names. No tree: its manifest would name objects the caller need not hold.
pub(crate) fn saved(spool: &Path, file: &SavedFile) -> io::Result<(PathBuf, ObjectRef)> {
    if file.media_type == api::tree::MEDIA {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "a tree cannot be passed as a saved file"));
    }
    let path = spool_file(spool, &spool_name(&file.asset_ref))?;
    let object = hash_file(&path)?;
    if format!("sha256:{}", object.sha256) != file.digest {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} does not hold the bytes of {}", file.asset_ref, file.digest),
        ));
    }
    Ok((path, object))
}

/// A saved asset's spool file, named as the SDK's post phase names it:
/// `attempt:<request>/<kind>/<n>` lives at `<kind>-<n>`. A file a child returned is named by
/// its digest, `sha256:<hex>`, and linked into its parent's spool as `sha256-<hex>`
/// (`calls::receive`), so a caller can publish it as it is.
fn spool_name(asset_ref: &str) -> String {
    if let Some(hex) = asset_ref
        .strip_prefix("sha256:")
        .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return format!("sha256-{hex}");
    }
    let tail: Vec<_> = asset_ref.rsplitn(3, '/').collect();
    if tail.len() == 3 {
        format!("{}-{}", tail[1], tail[0])
    } else {
        String::new()
    }
}

fn hash_file(path: &Path) -> io::Result<ObjectRef> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    let mut length = 0u64;
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
        length += count as u64;
    }
    Ok(ObjectRef {
        sha256: sha256::hex(&hash.finalize()),
        length,
    })
}

/// An optional's present type (`T | None`, `{"union": [T, "null"]}`: `T`), else `schema` itself.
pub(crate) fn present(schema: &Value) -> &Value {
    let null = |member: &Value| member.as_str() == Some("null");
    match schema.get("union").and_then(Value::as_array).map(Vec::as_slice) {
        Some([a, b]) if null(a) != null(b) => if null(a) { b } else { a },
        _ => schema,
    }
}

/// How a declared result field takes products: a single asset is SET, a list of assets grows
/// by APPEND, optional or not. Anything else is not a publishable output.
fn output_op(result: &Value, output: &str) -> Option<stored::RunProductOp> {
    let mut schema = result;
    for name in output.split('.') {
        schema = present(schema)
            .get("fields")?
            .as_array()?
            .iter()
            .find(|field| field.get("name").and_then(Value::as_str) == Some(name))?
            .get("type")?;
    }
    let schema = present(schema);
    if schema.get("asset").is_some() {
        Some(stored::RunProductOp::Set)
    } else if schema.get("list")?.get("asset").is_some() {
        Some(stored::RunProductOp::Append)
    } else {
        None
    }
}

pub(crate) fn decode(stored: &StoredProduct) -> io::Result<stored::RunProduct> {
    crate::stored::decode(stored.product.as_slice())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "journaled product is corrupt"))
}

/// The SDK's `publish` request during a running attempt: answers `Published`.
pub(crate) fn publish(engine: &Engine, generation: &Generation, id: &str, spool: &Path, seq: u64, publish: &Publish) -> Answer {
    let mut answer = Answer::unavailable(seq);
    match commit(engine, generation, id, spool, publish) {
        Ok((content, sequence)) => {
            answer.ok = true;
            answer.code.clear();
            answer.detail.clear();
            answer.digest = format!("sha256:{}", sha256::hex(&content.digest));
            answer.length = content.length;
            answer.sequence = sequence;
        }
        Err(error) => {
            answer.code = match error.kind() {
                io::ErrorKind::InvalidInput => "output_undeclared",
                _ => "publish_refused",
            }
            .into();
            answer.detail = error.to_string();
        }
    }
    answer
}

/// The running execution's submission and its entrypoint's declaration, in the App it invokes
/// (`generation`'s own, or a callee's it holds).
fn declared(engine: &Engine, generation: &Generation, id: &str) -> io::Result<(crate::journal::SubmissionContext, Value)> {
    let record = engine.get(id)?;
    let context = record
        .submission
        .ok_or_else(|| io::Error::other("only a public execution has an output log"))?;
    let (_, _, interface) = generation
        .app(&record.invocation.module)
        .ok_or_else(|| io::Error::other("held application interface absent"))?;
    let entry = api::interface::entrypoint(interface, &record.invocation.entrypoint)
        .cloned()
        .ok_or_else(|| io::Error::other("declared entrypoint absent"))?;
    Ok((context, entry))
}

/// Record the checkpoint the Runtime wrote for a weights output, in lane `item.output`; with a Hub
/// destination, `publish` uploads it and the output names the destination's checkpoint instead.
#[allow(clippy::type_complexity)]
pub(crate) fn checkpoint(engine: &Engine, generation: &Generation, id: &str, seq: u64, item: &CheckpointItem,
    publish: &dyn Fn(&str) -> Result<Option<(String, tensorfs::format::ObjectRef)>, crate::objects::Refused>) -> Answer {
    let record = || -> io::Result<u64> {
        let (_, entry) = declared(engine, generation, id)?;
        if !api::interface::weights_outputs(&entry).any(|(output, _)| output == item.output) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                format!("{:?} is not a declared weights output", item.output)));
        }
        if item.model_id.is_empty() {
            return Err(storage("A checkpoint reference needs a model name"));
        }
        crate::storage::check_digest("checkpoint revision", &item.revision, true).map_err(storage)?;
        let (model_id, revision) = match publish(&item.revision).map_err(|refused| io::Error::other(format!("{}: {}", refused.code, refused.message)))? {
            Some((destination, checkpoint)) => (destination, checkpoint.id()),
            None => (item.model_id.clone(), item.revision.clone()),
        };
        let reference = api::machine::CheckpointRef { model_id, revision, lane: item.output.clone() };
        let product = stored::RunProduct {
            output: item.output.clone(), checkpoint: Some(reference.clone()),
            op: stored::RunProductOp::Set as i32, ..Default::default()
        };
        engine.append_product(id, |prior| {
            let prior = prior.iter().map(decode).collect::<io::Result<Vec<_>>>()?;
            let held = prior.iter().rev().find(|p| p.output == product.output)
                .is_some_and(|p| p.checkpoint.as_ref() == Some(&reference));
            Ok((!held).then(|| encode(&product)))
        })
    };
    match record() {
        Ok(sequence) => { let mut answer = Answer::ok(seq); answer.sequence = sequence; answer }
        Err(error) => crate::device_executor::refused(seq,
            if error.kind() == io::ErrorKind::InvalidInput { "output_undeclared" } else { "checkpoint_refused" },
            error.to_string()),
    }
}

fn commit(
    engine: &Engine,
    generation: &Generation,
    id: &str,
    spool: &Path,
    publish: &Publish,
) -> io::Result<(stored::Ref, u64)> {
    let (context, entry) = declared(engine, generation, id)?;
    let result = api::interface::result(&entry).ok_or_else(|| io::Error::other("declared result schema absent"))?;
    let op = output_op(result, &publish.output).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{:?} is not a file field of this function's result",
                publish.output
            ),
        )
    })?;
    if publish.parts.len() > MAX_PARTS {
        return Err(storage(format!("a product has at most {MAX_PARTS} parts")));
    }
    let retain_file = |path: &Path| -> io::Result<(stored::Ref, stored::NativeByteRetentionRequest)> {
        let object = hash_file(path)?;
        // One hold per distinct byte string of the run; TensorFS names owners by digest.
        let named = format!(
            "cozy.product/1\0{}\0{}\0{}",
            engine.workspace_id(),
            context.request_id,
            object.sha256
        );
        let owner = format!("sha256:{}", sha256::hex(&sha256::digest(named.as_bytes())));
        let source = retain(
            engine,
            &context.actor,
            id,
            &owner,
            &mut File::open(path)?,
            &object,
        )?;
        Ok((
            stored::Ref {
                digest: unhex(&object.sha256)?,
                length: object.length,
            },
            source,
        ))
    };
    let mut product = stored::RunProduct {
        output: publish.output.clone(),
        op: op as i32,
        media_type: publish.media_type.clone(),
        label: publish.label.clone(),
        ..Default::default()
    };
    if publish.parts.is_empty() {
        let path = spool_file(spool, &spool_name(&publish.asset_ref))?;
        let (content, source) = retain_file(&path)?;
        product.content = Some(content);
        product.source = Some(source);
    } else {
        let mut whole = sha256::Sha256::new();
        let mut length = 0;
        for part in &publish.parts {
            let path = spool_file(spool, &part.local)?;
            let mut file = File::open(&path)?;
            length += io::copy(&mut file, &mut whole)?;
            let (content, source) = retain_file(&path)?;
            product.parts.push(stored::RunProductPart {
                content: Some(content),
                source: Some(source),
                duration_us: part.duration_us,
            });
        }
        let whole_digest = whole.finish().to_vec();
        product.content = Some(stored::Ref {
            digest: whole_digest.clone(),
            length,
        });
        // Persist part manifest inside the vault's `.vault-machine/parts/` so local multi-part
        // outputs can resume cleanly after a vault lock/unlock (`cl-1374` §6) even after
        // `retire_project` scrubs global `journal.sqlite` (`cl-984`).
        if let Some(scope) = crate::private_io::current() {
            if let Ok(area) = crate::private_io::root(&scope) {
                let parts_dir = area.join("parts");
                if platform::durable::create_dir_below(&area, &parts_dir).is_ok() {
                    let _ = platform::durable::set_mode(&parts_dir, 0o700);
                    let whole_hex = sha256::hex(&whole_digest);
                    let entries: Vec<Value> = product
                        .parts
                        .iter()
                        .filter_map(|p| p.content.as_ref())
                        .map(|c| {
                            json!({
                                "sha256": sha256::hex(&c.digest),
                                "length": c.length,
                            })
                        })
                        .collect();
                    if let Ok(bytes) = serde_json::to_vec(&entries) {
                        let _ = platform::durable::replace(
                            &parts_dir.join(format!("{whole_hex}.json")),
                            &bytes,
                            0o600,
                        );
                    }
                }
            }
        }
    }
    let content = product.content.clone().unwrap_or_default();
    let sequence = engine.append_product(id, |prior| {
        let prior = prior.iter().map(decode).collect::<io::Result<Vec<_>>>()?;
        if op == stored::RunProductOp::Append {
            let items = prior
                .iter()
                .filter(|p| p.output == product.output && p.op == op as i32)
                .count();
            return Ok(Some(encode(&stored::RunProduct { index: items as u32, ..product.clone() })));
        } else if prior
            .iter()
            .rev()
            .find(|p| p.output == product.output && p.op == op as i32)
            .is_some_and(|current| current.content == product.content && current.checkpoint == product.checkpoint)
        {
            return Ok(None); // the log already shows these bytes
        }
        Ok(Some(encode(&product)))
    })?;
    Ok((content, sequence))
}

/// The canonical body of one product event.
pub(crate) fn document(product: &stored::RunProduct) -> io::Result<Value> {
    let missing = || io::Error::new(io::ErrorKind::InvalidData, "product reference absent");
    let reference = |content: &stored::Ref| json!({"digest":format!("sha256:{}",sha256::hex(&content.digest)),"length":content.length});
    let source = |source: &stored::NativeByteRetentionRequest| -> io::Result<Value> {
        let tree = source.source.as_ref().ok_or_else(missing)?;
        let manifest = tree.manifest.as_ref().ok_or_else(missing)?;
        Ok(
            json!({"retention_id":source.retention_id,"source":{"producer_root_id":tree.producer_root_id,"receipt_digest":format!("sha256:{}",sha256::hex(&tree.receipt_digest)),"manifest":reference(manifest),"content_bytes":tree.content_bytes}}),
        )
    };
    if let Some(checkpoint) = &product.checkpoint {
        return Ok(json!({"format":"cozy.machine.product/1", "output":product.output, "op":product.op,
            "checkpoint":checkpoint}));
    }
    let mut document = json!({"format":"cozy.machine.product/1","output":product.output,"op":product.op,
        "content":reference(product.content.as_ref().ok_or_else(missing)?),"media_type":product.media_type});
    if let Some(held) = &product.source {
        document["source"] = source(held)?;
    }
    if product.index != 0 {
        document["index"] = json!(product.index);
    }
    if !product.label.is_empty() {
        document["label"] = json!(product.label);
    }
    if !product.parts.is_empty() {
        document["parts"] = product
            .parts
            .iter()
            .map(|part| {
                let mut value =
                    json!({"content":reference(part.content.as_ref().ok_or_else(missing)?)});
                if let Some(held) = &part.source {
                    value["source"] = source(held)?;
                }
                if part.duration_us != 0 {
                    value["duration_us"] = json!(part.duration_us);
                }
                Ok(value)
            })
            .collect::<io::Result<Vec<_>>>()?
            .into();
    }
    Ok(document)
}

/// Whether the log already shows a returned product: the same bytes as the last SET of that
/// output, or an APPEND at an index the log already holds.
pub(crate) fn shown(log: &[stored::RunProduct], product: &stored::RunProduct) -> bool {
    if product.op == stored::RunProductOp::Append as i32 {
        log.iter()
            .any(|p| p.output == product.output && p.op == product.op && p.index == product.index)
    } else {
        log.iter()
            .rev()
            .find(|p| p.output == product.output && p.op == product.op)
            .is_some_and(|current| current.content == product.content && current.checkpoint == product.checkpoint)
    }
}

/// The product bytes held by the execution journal.
pub(crate) fn encode(product: &stored::RunProduct) -> Vec<u8> { crate::stored::encode(product) }

/// Retain raw bytes and journal one `SET` run product immediately for an in-process `.wasm`
/// `emit-output` / `write-output` call (works even for ad-hoc `.wasm` packages without declared
/// `result.fields`).
pub(crate) fn publish_bytes(
    engine: &Engine,
    actor: &str,
    run_id: &str,
    request_id: &str,
    output_name: &str,
    media_type: &str,
    bytes: &[u8],
) -> io::Result<(ObjectRef, u64)> {
    let object = ObjectRef::of(bytes);
    let named = format!(
        "cozy.product/1\0{}\0{}\0{}",
        engine.workspace_id(),
        request_id,
        object.sha256
    );
    let owner = format!("sha256:{}", sha256::hex(&sha256::digest(named.as_bytes())));
    let mut cursor = io::Cursor::new(bytes);
    let source = retain(engine, actor, run_id, &owner, &mut cursor, &object)?;
    let content = stored::Ref {
        digest: unhex(&object.sha256)?,
        length: object.length,
    };
    let product = stored::RunProduct {
        output: output_name.to_owned(),
        op: stored::RunProductOp::Set as i32,
        media_type: media_type.to_owned(),
        content: Some(content),
        source: Some(source),
        ..Default::default()
    };
    let sequence = engine.append_product(run_id, |prior| {
        let prior = prior.iter().map(decode).collect::<io::Result<Vec<_>>>()?;
        if prior
            .iter()
            .rev()
            .find(|p| p.output == product.output && p.op == product.op)
            .is_some_and(|current| {
                current.content == product.content && current.checkpoint == product.checkpoint
            })
        {
            return Ok(None);
        }
        Ok(Some(encode(&product)))
    })?;
    Ok((object, sequence))
}

#[cfg(test)]
mod pin_regression_tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use tensorfs::store::StoreWriter;

    fn test_engine() -> (tempfile::TempDir, StoreWriter, Arc<tensorfs::store::Store>, Arc<Engine>) {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open_exclusive(dir.path().join("store")).unwrap();
        writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let store = Arc::new(writer.store().clone());
        let engine = Engine::open(&dir.path().join("engine"), Arc::clone(&store)).unwrap();
        (dir, writer, store, engine)
    }

    fn accept_test_run(engine: &Engine, actor: &str, req_id: &str) -> String {
        let req_digest = format!("sha256:{}", sha256::hex(&sha256::digest(req_id.as_bytes())));
        engine.accept_runs(actor, vec![crate::journal::Accepting {
            id: req_id, digest: &req_digest,
            invocation: crate::journal::Invocation { package: "test/pkg".into(), entrypoint: "generate".into(), ..Default::default() },
            objects: &[], spec: b"{}",
        }], false).unwrap().into_iter().next().unwrap().unwrap().0.id
    }

    fn manifest_of(native: &stored::NativeByteRetentionRequest) -> ObjectRef {
        let m = native.source.as_ref().unwrap().manifest.as_ref().unwrap();
        ObjectRef { sha256: sha256::hex(&m.digest), length: m.length }
    }

    #[test]
    fn retain_survives_gc_between_put_tree_and_rooting_then_reclaims_when_unrooted() {
        let (_dir, _writer, store, engine) = test_engine();
        let actor = "actor-custody";
        let run_id = accept_test_run(&engine, actor, "req-gc-custody-1");
        let payload = vec![0xA5u8; 64 << 10];
        let object = ObjectRef::of(&payload);
        let mut src = Cursor::new(payload.as_slice());

        // Trigger aggressive GC right after put AND right after trees::put_for_pinned (before rooting).
        let native = retain_with_hooks(
            &engine, actor, &run_id, "owner:req-gc-custody-1:video:0", &mut src, &object,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).expect("retain must survive aggressive GC before rooting");

        let manifest = manifest_of(&native);
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(store.read(&object).unwrap(), payload);
        assert!(store.holds(&manifest));

        // Unrooting must allow GC to reclaim both blobs (zero leaked pins).
        engine.reroot_objects(&[]).unwrap();
        let collected = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(collected.bytes >= object.length + manifest.length);
        assert!(!store.holds(&object) && !store.holds(&manifest));
    }

    #[test]
    fn retain_duplicate_output_survives_gc_at_every_boundary() {
        let (_dir, _writer, store, engine) = test_engine();
        let actor = "actor-dup";
        let (run1, run2) = (accept_test_run(&engine, actor, "req-dup-1"), accept_test_run(&engine, actor, "req-dup-2"));
        let payload = vec![0x3Cu8; 32 << 10];
        let object = ObjectRef::of(&payload);

        let n1 = retain_with_hooks(
            &engine, actor, &run1, "owner:req-dup-1:image:0", &mut Cursor::new(payload.as_slice()), &object,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).unwrap();
        let n2 = retain_with_hooks(
            &engine, actor, &run2, "owner:req-dup-2:image:0", &mut Cursor::new(payload.as_slice()), &object,
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).unwrap();

        let (m1, m2) = (manifest_of(&n1), manifest_of(&n2));
        assert_eq!(m1, m2);
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(store.read(&object).unwrap(), payload);
        assert!(store.holds(&m1));

        engine.reroot_objects(&[]).unwrap();
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(!store.holds(&object) && !store.holds(&m1));
    }

    #[test]
    fn retain_survives_concurrent_gc_and_sweep_storm_then_reclaims_all() {
        struct StopOnDrop(Arc<AtomicBool>);
        impl Drop for StopOnDrop {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let (_dir, _writer, store, engine) = test_engine();
        let objects = Arc::new(crate::objects::Objects::new(Arc::clone(&engine)));
        let actor = "actor-storm";
        let run_id = accept_test_run(&engine, actor, "req-storm");
        let stop = Arc::new(AtomicBool::new(false));
        let gc_runs = Arc::new(AtomicUsize::new(0));
        let mut retained = Vec::new();

        std::thread::scope(|s| {
            let _stop_guard = StopOnDrop(Arc::clone(&stop));
            let (st, objs, stop_bg, gc_runs_bg) = (Arc::clone(&store), Arc::clone(&objects), Arc::clone(&stop), Arc::clone(&gc_runs));
            s.spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let _ = st.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
                    let _ = objs.sweep();
                    gc_runs_bg.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_micros(500));
                }
            });

            for i in 0..12u32 {
                let payload = format!("render-output-{i}-{}", "z".repeat(4096)).into_bytes();
                let obj = ObjectRef::of(&payload);
                let owner = format!("owner:req-storm:out:{i}");
                let native = retain(&engine, actor, &run_id, &owner, &mut Cursor::new(payload.as_slice()), &obj)
                    .expect("retain must never lose output under concurrent GC + sweep");
                retained.push((obj, manifest_of(&native), payload));
            }
        });

        assert!(gc_runs.load(Ordering::Relaxed) > 0);
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        for (obj, manifest, payload) in &retained {
            assert_eq!(store.read(obj).unwrap(), *payload);
            assert!(store.holds(manifest));
        }

        engine.reroot_objects(&[]).unwrap();
        // What a read had open just now is left to the next collection: a process another test is starting holds a copy of its lock.
        let held = || retained.iter().any(|(obj, manifest, _)| store.holds(obj) || store.holds(manifest));
        for _ in 0..200 {
            let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
            if !held() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!held());
    }
}
