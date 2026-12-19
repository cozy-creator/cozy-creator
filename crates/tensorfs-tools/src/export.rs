//! `tfs export --safetensors`: a checkpoint as the Diffusers/Transformers folder it came from.
//!
//! - Model files (README, LICENSE, images) are written as they are, assets byte-exact into their
//!   component's folder, and `model_index.json` and each component's config (`config.json`, or
//!   its `config_file`) as the HF writers write them ([`config_json`]): equal to the source's as
//!   parsed JSON.
//! - With a pipeline, a component is the folder of its name. Without one, the component
//!   [`ROOT_COMPONENT`] is the root (a Transformers folder), another with a config or assets is
//!   its folder, and any other is `<component>.safetensors` at the root.
//! - A component's weights are `<weights>.safetensors` in its folder, where `<weights>` is
//!   `diffusion_pytorch_model` for a Diffusers component and `model` otherwise.
//! - Files are sharded at [`SHARD`] bytes as `<weights>-00001-of-0000N.safetensors` beside the
//!   standard `<weights>.safetensors.index.json`. Each file's `__metadata__` is its component's
//!   source `__metadata__` ([`crate::import::FILE_METADATA`]), with `format: pt` when it has none.
//! - Each file is laid out as the safetensors library writes one: tensors by dtype (in its order,
//!   descending), then by name; the header lists them in that order with fields `dtype`, `shape`,
//!   `data_offsets`. A folder safetensors wrote is reproduced byte for byte, so its tensors sit at
//!   the same offsets: CPU kernels round differently on differently aligned weights, and a render
//!   from the export must equal upstream's exactly. Construction order stays in the checkpoint.
//! - An encoded tensor `x.weight` keeps its parts: `x.weight` (the `weight` part),
//!   `x.weight_scale`, `x.weight_scale_2`, `x.input_scale`, and `__metadata__`'s
//!   `cozytensors.encodings` names each one's scheme and params. With `decode`, it is decoded
//!   into its logical dtype instead.

mod gguf;

pub use gguf::gguf;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value as Json};

use crate::failure::{fail, Kind, Result};
use crate::format::{
    is_header, Body, Component, Config, ConfigValue, Dtype, Location, ObjectRef, Tensor, Value,
};
use crate::import::{FILE_METADATA, PIPELINE_FILE, ROOT_COMPONENT};
use crate::store::Checkpoint;
use crate::tables::{inspect_side_file_bytes, SideFileSummary};

/// The largest shard, as Diffusers and Transformers write them (20 GB).
pub(crate) const SHARD: u64 = 20_000_000_000;

/// Complete portable native folder. Open every required source before creating any output;
/// the exact source header is atomically published last, after its bounded file copies.
pub(crate) fn cozytensors(
    ck: &Checkpoint,
    repo: &BTreeMap<String, PathBuf>,
    repo_objects: &BTreeMap<String, ObjectRef>,
    dir: &Path,
    header: &[u8],
) -> Result<Vec<String>> {
    if &ObjectRef::of(header) != ck.id() {
        return fail(
            Kind::Integrity,
            "export header differs from the opened checkpoint",
        );
    }
    let header_path = crate::format::HEADER_PATH.to_owned();
    let mut sources = BTreeMap::new();
    for object in ck.header().objects() {
        let path = format!("{}/{}", crate::format::CHUNKS_DIR, object.sha256);
        if let std::collections::btree_map::Entry::Vacant(entry) = sources.entry(path) {
            entry.insert((ck.object(object)?, Some(object.clone())));
        }
    }
    for (name, path) in repo {
        crate::format::check_file(name)?;
        if !is_header(name) {
            sources.insert(
                name.clone(),
                (
                    File::open(path).map_err(|e| io(path, e))?,
                    repo_objects.get(name).cloned(),
                ),
            );
        }
    }
    let mut written = Vec::new();
    for (name, (mut source, expected)) in sources {
        crate::store::copy_checked(&mut source, &dir.join(&name), expected.as_ref())?;
        written.push(name);
    }
    write(&dir.join(&header_path), header)?;
    written.push(header_path);
    Ok(written)
}

/// Where one safetensors tensor's bytes come from.
enum Bytes<'a> {
    Stored(Location),
    Decoded(&'a str),
}

struct Entry<'a> {
    name: String,
    dtype: Dtype,
    shape: Vec<u64>,
    length: u64,
    bytes: Bytes<'a>,
}

/// The safetensors name of part `role` of tensor `key`.
fn part_name(key: &str, role: &str) -> String {
    match role {
        "weight" => key.to_owned(),
        "input_scale" => match key.strip_suffix(".weight") {
            Some(base) => format!("{base}.input_scale"),
            None => format!("{key}_input_scale"),
        },
        role => format!("{key}_{role}"),
    }
}

/// Writes `ck` into `dir` as a Diffusers/Transformers folder, with the repo files `repo` (path →
/// local file; a commit's files other than its header); the paths written, relative. `decode`
/// writes each encoded tensor in its logical dtype.
pub(crate) fn safetensors(
    ck: &Checkpoint,
    repo: &BTreeMap<String, PathBuf>,
    dir: &Path,
    decode: bool,
) -> Result<Vec<String>> {
    let header = ck.header();
    let file_metadata = match header.metadata.get(FILE_METADATA) {
        Some(Value::Map(m)) => m.clone(),
        _ => BTreeMap::new(),
    };
    let mut written = Vec::new();
    for (path, local) in repo.iter().filter(|(p, _)| !is_header(p)) {
        let dest = dir.join(path);
        copy(&mut File::open(local).map_err(|e| io(local, e))?, &dest)?;
        written.push(path.clone());
    }
    if let Some(pipeline) = header.pipeline() {
        write(&dir.join(PIPELINE_FILE), &crate::format::config_json(&pipeline.config))?;
        written.push(PIPELINE_FILE.to_owned());
    }
    for c in header.components() {
        let component = &c.name;
        let bare = c.config.is_empty() && c.config_file.is_none() && c.assets.is_empty();
        let (folder, weights) = match (header.pipeline(), component.as_str()) {
            (None, ROOT_COMPONENT) => (String::new(), weights_name(c)),
            (None, name) if bare => (String::new(), name.to_owned()),
            _ => (format!("{component}/"), weights_name(c)),
        };
        if !c.config.is_empty() || c.config_file.is_some() {
            let path = format!("{folder}{}", c.config_name());
            write(&dir.join(&path), &crate::format::config_json(&c.config))?;
            written.push(path);
        }
        for (name, object) in &c.assets {
            let path = format!("{folder}{name}");
            copy(&mut ck.object(object)?, &dir.join(&path))?;
            written.push(path);
        }
        if c.tensors.is_empty() {
            continue;
        }
        let (entries, encodings) = collect_entries(component, &c.tensors, decode)?;
        let mut metadata: Map<String, Json> = match file_metadata.get(component) {
            Some(Value::Map(m)) => (m.iter())
                .filter_map(|(k, v)| Some((k.clone(), Json::from(v.as_str()?))))
                .collect(),
            _ => Map::new(),
        };
        metadata.entry("format").or_insert(Json::from("pt"));
        if !encodings.is_empty() {
            let text = serde_json::to_string(&encodings).expect("JSON values serialize");
            metadata.insert("cozytensors.encodings".to_owned(), Json::from(text));
        }
        let mut shards: Vec<Vec<Entry>> = vec![vec![]];
        let mut size = 0;
        for e in entries {
            if size > 0 && size + e.length > SHARD {
                shards.push(vec![]);
                size = 0;
            }
            size += e.length;
            shards.last_mut().expect("a shard is open").push(e);
        }
        let n = shards.len();
        let mut weight_map = Config::new();
        let mut total = 0;
        for (i, shard) in shards.iter().enumerate() {
            let file = match n {
                1 => format!("{weights}.safetensors"),
                _ => format!("{weights}-{:05}-of-{n:05}.safetensors", i + 1),
            };
            for e in shard {
                weight_map.insert(e.name.clone(), ConfigValue::from(file.as_str()));
                total += e.length;
            }
            write_file(
                ck,
                component,
                shard,
                &metadata,
                &dir.join(&folder).join(&file),
            )?;
            written.push(format!("{folder}{file}"));
        }
        if n > 1 {
            let file = format!("{folder}{weights}.safetensors.index.json");
            let doc = json!({"metadata": {"total_size": total}, "weight_map": weight_map});
            write(
                &dir.join(&file),
                &crate::format::config_json(doc.as_object().expect("a map")),
            )?;
            written.push(file);
        }
    }
    Ok(written)
}

/// Export selected `keys` of `component` into a single canonical `.safetensors` file at `dest`
/// (atomically replaced), verifying the serialized bytes with [`inspect_side_file_bytes`] before
/// publishing at `dest`.
pub fn safetensors_selected(
    ck: &Checkpoint,
    component: &str,
    keys: &[String],
    dest: &Path,
    decode: bool,
) -> Result<SideFileSummary> {
    if keys.is_empty() {
        return fail(
            Kind::Invalid,
            format!("{component}: safetensors export requires at least one tensor key"),
        );
    }
    if dest.file_name().is_none() {
        return fail(
            Kind::Invalid,
            format!("output path {} has no file name", dest.display()),
        );
    }
    let dest_label = dest.to_string_lossy();
    if dest_label.ends_with(".cozytensors") {
        return fail(
            Kind::Invalid,
            format!(
                "output path {} must be a .safetensors path, not .cozytensors",
                dest.display()
            ),
        );
    }
    ck.component(component)?;
    let mut tensors = Vec::with_capacity(keys.len());
    for key in keys {
        tensors.push(ck.tensor(component, key)?);
    }
    let (entries, encodings) = collect_entries(component, tensors, decode)?;
    let mut metadata = Map::new();
    metadata.insert("format".to_owned(), Json::from("pt"));
    if !encodings.is_empty() {
        let text = serde_json::to_string(&encodings).expect("JSON values serialize");
        metadata.insert("cozytensors.encodings".to_owned(), Json::from(text));
    }
    let temp = write_file_temp(ck, component, &entries, &metadata, dest)?;
    let verified = (|| -> Result<SideFileSummary> {
        let bytes = fs::read(&temp).map_err(|e| io(&temp, e))?;
        let summary = inspect_side_file_bytes(&dest_label, &bytes)?;
        fs::rename(&temp, dest).map_err(|e| io(dest, e))?;
        Ok(summary)
    })();
    if verified.is_err() {
        let _ = fs::remove_file(&temp);
    }
    verified
}

fn collect_entries<'a>(
    component: &str,
    tensors: impl IntoIterator<Item = &'a Tensor>,
    decode: bool,
) -> Result<(Vec<Entry<'a>>, Map<String, Json>)> {
    let mut entries = Vec::new();
    let mut encodings = Map::new();
    for t in tensors {
        let key = &t.key;
        match (&t.body, decode) {
            (Body::Data(at), _) => entries.push(Entry {
                name: key.clone(),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                length: at.length,
                bytes: Bytes::Stored(*at),
            }),
            (Body::Encoded { .. }, true) => {
                let Some(length) = t.dtype.byte_len(&t.shape) else {
                    return fail(
                        Kind::Invalid,
                        format!("{component}/{key}: {:?} overflows", t.shape),
                    );
                };
                entries.push(Entry {
                    name: key.clone(),
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    length,
                    bytes: Bytes::Decoded(key),
                })
            }
            (Body::Encoded { encoding, parts }, false) => {
                let names: Map<String, Json> = parts
                    .iter()
                    .map(|p| (p.role.clone(), Json::from(part_name(key, &p.role))))
                    .collect();
                encodings.insert(
                    key.clone(),
                    json!({"scheme": encoding.scheme, "params": encoding.params, "parts": names}),
                );
                for p in parts {
                    entries.push(Entry {
                        name: part_name(key, &p.role),
                        dtype: p.dtype.clone(),
                        shape: p.shape.clone(),
                        length: p.length,
                        bytes: Bytes::Stored(p.at()),
                    });
                }
            }
        }
    }
    if let Some(e) = entries.iter().find(|e| matches!(e.dtype, Dtype::Other(_))) {
        return fail(
            Kind::Unsupported,
            format!(
                "{component}/{}: safetensors has no dtype {}",
                e.name, e.dtype
            ),
        );
    }
    // The safetensors writer's own order (its `prepare`): dtype descending, then name.
    entries.sort_by(|a, b| b.dtype.cmp(&a.dtype).then_with(|| a.name.cmp(&b.name)));
    {
        let mut seen = std::collections::HashSet::new();
        if let Some(e) = entries.iter().find(|e| !seen.insert(e.name.as_str())) {
            return fail(
                Kind::Invalid,
                format!("{component}: two tensors export as {}", e.name),
            );
        }
    }
    Ok((entries, encodings))
}

/// `diffusion_pytorch_model` for a Diffusers component, `model` for any other.
fn weights_name(c: &Component) -> String {
    match c.class.library == "diffusers" || c.config.contains_key("_diffusers_version") {
        true => "diffusion_pytorch_model",
        false => "model",
    }
    .to_owned()
}

fn write(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    platform::durable::replace(dest, bytes, 0o644).map_err(|e| io(dest, e.into()))
}

/// An asset or repo file, byte-exact.
fn copy(from: &mut File, dest: &Path) -> Result<()> {
    Ok(crate::store::copy_checked(from, dest, None)?)
}

fn write_file(
    ck: &Checkpoint,
    component: &str,
    entries: &[Entry],
    metadata: &Map<String, Json>,
    dest: &Path,
) -> Result<()> {
    let temp = write_file_temp(ck, component, entries, metadata, dest)?;
    if let Err(e) = fs::rename(&temp, dest).map_err(|e| io(dest, e)) {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    Ok(())
}

fn write_file_temp(
    ck: &Checkpoint,
    component: &str,
    entries: &[Entry],
    metadata: &Map<String, Json>,
    dest: &Path,
) -> Result<PathBuf> {
    // As safetensors serializes its header: `__metadata__`, then each tensor in data order as
    // `{"dtype","shape","data_offsets"}`, padded with spaces to a multiple of 8.
    let string = |s: &str| serde_json::to_string(s).expect("a string serializes");
    let mut text = format!(
        "{{\"__metadata__\":{}",
        serde_json::to_string(metadata).expect("JSON")
    );
    let mut offset = 0;
    for e in entries {
        let shape = serde_json::to_string(&e.shape).expect("JSON");
        let end = offset + e.length;
        text += &format!(
            ",{}:{{\"dtype\":{},\"shape\":{shape},\"data_offsets\":[{offset},{end}]}}",
            string(&e.name),
            string(e.dtype.name())
        );
        offset = end;
    }
    text.push('}');
    let mut text = text.into_bytes();
    text.resize(text.len().next_multiple_of(8), b' ');
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = dest.with_extension(format!("tmp-{}-{seq}", std::process::id()));
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&temp).map_err(|e| io(&temp, e))?);
    let wrote = (|| -> Result<()> {
        out.write_all(&(text.len() as u64).to_le_bytes())?;
        out.write_all(&text)?;
        for e in entries {
            match &e.bytes {
                Bytes::Stored(at) => stored(ck, at, &mut out)?,
                Bytes::Decoded(key) => {
                    out.write_all(&crate::decode_checkpoint_tensor(ck, component, key)?)?
                }
            }
        }
        out.flush()?;
        Ok(())
    })();
    drop(out);
    if let Err(e) = wrote {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    Ok(temp)
}

/// Streams the stored bytes at `at` from their chunk files.
fn stored(ck: &Checkpoint, at: &Location, out: &mut impl Write) -> Result<()> {
    for span in ck.header().spans(at) {
        let path = &ck.chunk_path(span.chunk);
        let mut file = ck.chunk(span.chunk)?;
        file.seek(SeekFrom::Start(span.start))
            .map_err(|e| io(path, e))?;
        let n = io::copy(&mut file.take(span.length), out).map_err(|e| io(path, e))?;
        if n != span.length {
            return fail(
                Kind::Integrity,
                format!("{}: {n} of {} bytes", path.display(), span.length),
            );
        }
    }
    Ok(())
}

pub(crate) fn io(path: &Path, e: std::io::Error) -> crate::failure::Failure {
    let mut failure = crate::failure::Failure::from(e);
    failure.detail = format!("{}: {}", path.display(), failure.detail);
    failure
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ClassRef, Header, Metadata, CHUNKS_DIR, HEADER_PATH};

    #[test]
    fn safetensors_selected_exports_only_requested_tensors_without_touching_absent_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo");
        fs::create_dir_all(repo_dir.join(CHUNKS_DIR)).unwrap();

        // Chunk 0 represents heavy weights that are intentionally ABSENT from disk.
        let absent_chunk_ref = ObjectRef::of(&[0xaa_u8; 4096]);

        // Chunk 1 holds two 4 KiB-aligned BF16 table tensors.
        let mut table_chunk = vec![0u8; 4096 + 32];
        let block_table_bytes: Vec<u8> = (0u8..96).collect();
        let norm_table_bytes: Vec<u8> = (100u8..132).collect();
        table_chunk[0..96].copy_from_slice(&block_table_bytes);
        table_chunk[4096..4096 + 32].copy_from_slice(&norm_table_bytes);
        let table_chunk_ref = ObjectRef::of(&table_chunk);
        fs::write(
            repo_dir.join(CHUNKS_DIR).join(&table_chunk_ref.sha256),
            &table_chunk,
        )
        .unwrap();

        let header = Header::new(
            vec![absent_chunk_ref, table_chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 4096,
                        }),
                    },
                    Tensor {
                        key: "transformer_blocks.0.adaln_proj.table".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 6, 4],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 0,
                            length: 96,
                        }),
                    },
                    Tensor {
                        key: "norm_out.table".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 2, 4],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 4096,
                            length: 32,
                        }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        fs::write(repo_dir.join(HEADER_PATH), header.to_cbor().unwrap()).unwrap();

        let ck = Checkpoint::folder(&repo_dir, None).unwrap();
        let out_path = dir.path().join("out/adaln_tables.safetensors");
        let keys = vec![
            "transformer_blocks.0.adaln_proj.table".to_owned(),
            "norm_out.table".to_owned(),
        ];
        let summary = safetensors_selected(&ck, "transformer", &keys, &out_path, false).unwrap();
        assert_eq!(summary.format, "safetensors");
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.payload_bytes, 128);
        assert_eq!(summary.tensors["norm_out.table"].dtype, Dtype::BF16);
        assert_eq!(summary.tensors["norm_out.table"].shape, vec![2, 2, 4]);
        assert_eq!(
            summary.tensors["transformer_blocks.0.adaln_proj.table"].dtype,
            Dtype::BF16
        );
        assert_eq!(
            summary.tensors["transformer_blocks.0.adaln_proj.table"].shape,
            vec![2, 6, 4]
        );

        let raw = fs::read(&out_path).unwrap();
        let reparsed = inspect_side_file_bytes("adaln_tables.safetensors", &raw).unwrap();
        assert_eq!(reparsed, summary);
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        assert_eq!(header_len % 8, 0);
        let payload = &raw[8 + header_len..];
        // Both tensors are BF16 so safetensors order is ascending by key name:
        // "norm_out.table" (32 B) then "transformer_blocks.0.adaln_proj.table" (96 B).
        assert_eq!(&payload[0..32], norm_table_bytes.as_slice());
        assert_eq!(&payload[32..128], block_table_bytes.as_slice());
    }
}
