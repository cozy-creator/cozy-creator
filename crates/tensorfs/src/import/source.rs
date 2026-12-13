//! A source, read from its safetensors headers only: tensor groups (a folder's sharded
//! checkpoint, or one loose file) and plain files. A large remote file may hold only its header
//! locally until it lands whole; [`SourceSet::read_at`] reads what is not here yet by range.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Deserialize;

use crate::err::{refuse, Code, Refusal, Result};
use crate::format::Dtype;

#[derive(Debug, Clone)]
pub(crate) struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Index into `SourceSet::files`, and the tensor's first byte there.
    pub file: usize,
    pub start: u64,
    /// Bytes; an unknown dtype's are its declared range, read as they are.
    pub len: u64,
    /// A quantized carrier's tensors folded into one (`carriers`): `dtype` and `shape` are then
    /// the logical ones, and the location is the data part's.
    pub encoded: Option<Box<super::carriers::Folded>>,
    /// Bytes computed from its source range as it is read (Nunchaku's tiles, unswizzled).
    pub derive: Option<Derive>,
}

/// The computation of a derived tensor's bytes from its source ranges' bytes.
pub(crate) type Compute = std::sync::Arc<dyn Fn(&[&[u8]]) -> Vec<u8> + Send + Sync>;

/// `len` bytes computed from a tensor's source range and the further ranges `with` of its file.
#[derive(Clone)]
pub(crate) struct Derive {
    pub with: Vec<(u64, u64)>,
    pub len: u64,
    pub f: Compute,
}

impl std::fmt::Debug for Derive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Derive({} bytes)", self.len)
    }
}

#[derive(Debug)]
pub(crate) struct Group {
    /// The folder it sits in, relative to the source root (`""` at the root).
    pub folder: String,
    /// The loose file's name without `.safetensors`, or the index's stem.
    pub stem: String,
    pub tensors: BTreeMap<String, Tensor>,
    /// The files' safetensors `__metadata__`.
    pub metadata: BTreeMap<String, String>,
}

impl Group {
    pub(crate) fn label(&self) -> String {
        match self.folder.as_str() {
            "" => self.stem.clone(),
            folder => format!("{folder}/{}", self.stem),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Plain {
    pub path: String,
    pub file: usize,
    pub len: u64,
}

#[derive(Debug, Default)]
pub(crate) struct SourceSet {
    pub files: Vec<PathBuf>,
    /// Each file's remote member, read by range while only its header is local.
    pub remote: Vec<Option<super::remote::Member>>,
    pub access: Option<super::remote::Access>,
    pub groups: Vec<Group>,
    pub plain: Vec<Plain>,
    digests: Mutex<BTreeMap<usize, String>>,
    /// Bytes read ahead by range: `(file, start) -> bytes` covering `start..start + bytes.len()`.
    fetched: Mutex<BTreeMap<(usize, u64), Vec<u8>>>,
}

/// Adjacent or nearby ranges on the same file separated by at most this gap are merged into one
/// remote range request, preventing tiny strided HTTP range storms.
const COALESCE_GAP: u64 = 256 << 10;
/// Maximum byte span of a single coalesced remote range request.
const COALESCE_MAX: u64 = 16 << 20;

/// Coalesces `(file, start, len)` byte ranges on the same file that overlap or are separated by at
/// most `gap` bytes, keeping each coalesced span within `max_span` bytes (while leaving any single
/// input range already larger than `max_span` intact).
pub(crate) fn coalesce_ranges(
    ranges: &[(usize, u64, u64)],
    gap: u64,
    max_span: u64,
) -> Vec<(usize, u64, u64)> {
    let mut sorted: Vec<(usize, u64, u64)> =
        ranges.iter().copied().filter(|&(_, _, len)| len > 0).collect();
    sorted.sort_unstable();
    let mut out: Vec<(usize, u64, u64)> = Vec::new();
    for (file, start, len) in sorted {
        let end = start.saturating_add(len);
        if let Some(last) = out.last_mut().filter(|last| last.0 == file) {
            let last_end = last.1.saturating_add(last.2);
            if end <= last_end {
                continue;
            }
            if start <= last_end.saturating_add(gap) && end - last.1 <= max_span {
                last.2 = end - last.1;
                continue;
            }
        }
        out.push((file, start, len));
    }
    out
}

/// A member as the scan reads it: its local file (whole, or a remote file's prefix holding its
/// header) and its whole length.
#[derive(Debug, Clone)]
pub(crate) struct Head {
    pub path: String,
    pub local: PathBuf,
    pub length: u64,
    pub remote: Option<super::remote::Member>,
}

fn io(what: &Path, e: std::io::Error) -> Refusal {
    crate::err::classify_io(format!("read {}", what.display()), e)
}

#[derive(Deserialize)]
struct Entry {
    dtype: Dtype,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

/// A safetensors file's tensors, validated against its whole length `len_of_file` (whole-byte
/// sizes that fit the data section and do not overlap), and its `__metadata__`. Only the header
/// need be at `path`.
pub(crate) fn read_header(path: &Path, file: usize, len_of_file: u64) -> Result<Header> {
    let mut f = File::open(path).map_err(|e| io(path, e))?;
    let mut prefix = [0u8; 8];
    f.read_exact(&mut prefix).map_err(|e| io(path, e))?;
    let n = u64::from_le_bytes(prefix);
    if n > 100 << 20 || 8 + n > len_of_file {
        return refuse(
            Code::CARRIER_GEOMETRY,
            format!("{}: header length {n} outside the file", path.display()),
        );
    }
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head).map_err(|e| io(path, e))?;
    let mut doc: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&head).map_err(|e| Refusal {
            code: Code::MALFORMED_JSON,
            detail: format!("{}: {e}", path.display()),
        })?;
    // Safetensors metadata is string to string; anything else is not read.
    let metadata = match doc.remove("__metadata__") {
        Some(serde_json::Value::Object(m)) => m
            .into_iter()
            .filter_map(|(k, v)| Some((k, v.as_str()?.to_owned())))
            .collect(),
        _ => BTreeMap::new(),
    };
    let data = 8 + n;
    let mut out = BTreeMap::new();
    let mut spans = Vec::new();
    for (key, value) in doc {
        let e: Entry = serde_json::from_value(value).map_err(|err| Refusal {
            code: Code::CARRIER_GEOMETRY,
            detail: format!("{}: {key}: {err}", path.display()),
        })?;
        let (begin, end) = e.data_offsets;
        let len = end.wrapping_sub(begin);
        let fits = match e.dtype.byte_len(&e.shape) {
            Some(want) => want == len,
            None => matches!(e.dtype, Dtype::Other(_)),
        };
        // Compare relative offsets before adding the header: a hostile u64 offset must not
        // wrap back into the header in an optimized build.
        if !fits || end < begin || end > len_of_file - data {
            return refuse(
                Code::CARRIER_GEOMETRY,
                format!(
                    "{}: {key} {} {:?} at {begin}..{end}",
                    path.display(),
                    e.dtype,
                    e.shape
                ),
            );
        }
        spans.push((begin, end, key.clone()));
        out.insert(
            key,
            Tensor {
                dtype: e.dtype,
                shape: e.shape,
                file,
                start: data + begin,
                len,
                encoded: None,
                derive: None,
            },
        );
    }
    spans.sort();
    if let Some(w) = spans.windows(2).find(|w| w[0].1 > w[1].0) {
        return refuse(
            Code::CARRIER_OVERLAP,
            format!("{}: {} overlaps {}", path.display(), w[0].2, w[1].2),
        );
    }
    Ok((out, metadata))
}

pub(crate) type Header = (BTreeMap<String, Tensor>, BTreeMap<String, String>);

fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

impl SourceSet {
    /// The source from its members: each `*.safetensors.index.json` with its shards is one
    /// group, every other `*.safetensors` file one group (groups by folder, then stem, however
    /// they are sharded), and the rest plain files (whole).
    pub(crate) fn scan(members: &[Head]) -> Result<SourceSet> {
        let mut set = SourceSet::default();
        let by_path: BTreeMap<&str, &Head> = members.iter().map(|h| (h.path.as_str(), h)).collect();
        let mut sharded = std::collections::BTreeSet::new();
        for Head { path, local, .. } in members {
            let Some(stem) = path
                .strip_suffix(".json")
                .and_then(|p| p.split_once(".safetensors.index"))
                .map(|(s, _)| s)
            else {
                continue;
            };
            let bytes = std::fs::read(local).map_err(|e| io(local, e))?;
            let index: Index = serde_json::from_slice(&bytes).map_err(|e| Refusal {
                code: Code::MALFORMED_JSON,
                detail: format!("{path}: {e}"),
            })?;
            let (folder, stem) = split(stem);
            let mut group = Group {
                folder: folder.into(),
                stem: stem.into(),
                tensors: BTreeMap::new(),
                metadata: BTreeMap::new(),
            };
            let mut shards: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for (key, shard) in &index.weight_map {
                shards.entry(shard).or_default().push(key);
            }
            for (shard, keys) in shards {
                let shard_path = if folder.is_empty() {
                    shard.to_string()
                } else {
                    format!("{folder}/{shard}")
                };
                let Some(shard) = by_path.get(shard_path.as_str()) else {
                    return refuse(
                        Code::MISSING_TENSOR,
                        format!("{path}: shard {shard_path} is not in the source"),
                    );
                };
                sharded.insert(shard_path.clone());
                let file = set.push(shard);
                let (tensors, metadata) = read_header(&shard.local, file, shard.length)?;
                let mut named: Vec<&str> = keys.clone();
                named.sort();
                // The shard's own header is the truth; a stale index is no reason to refuse it.
                if tensors.keys().map(String::as_str).ne(named.iter().copied()) {
                    tracing::warn!("{shard_path}: its keys differ from {path}'s weight map; taking the shard's");
                }
                group.tensors.extend(tensors);
                group.metadata.extend(metadata);
            }
            set.groups.push(group);
        }
        for head in members {
            let path = &head.path;
            if path.ends_with(".safetensors") && !sharded.contains(path) {
                let file = set.push(head);
                let (folder, name) = split(path);
                let stem = name.strip_suffix(".safetensors").unwrap_or(name);
                let (tensors, metadata) = read_header(&head.local, file, head.length)?;
                set.groups.push(Group {
                    folder: folder.into(),
                    stem: stem.into(),
                    tensors,
                    metadata,
                });
            } else if !path.contains(".safetensors") {
                let file = set.push(head);
                set.plain.push(Plain { path: path.clone(), file, len: head.length });
            }
        }
        set.groups.sort_by(|a, b| (&a.folder, &a.stem).cmp(&(&b.folder, &b.stem)));
        Ok(set)
    }

    fn push(&mut self, head: &Head) -> usize {
        self.files.push(head.local.clone());
        self.remote.push(head.remote.clone());
        self.files.len() - 1
    }

    /// Reads ahead, by range and several at once, the tensors `wanted` names that are not here
    /// yet: what folding and normalizing read of a file only its header holds (markers, stated
    /// shapes, LoRA alphas), so that is not one request after another.
    pub(crate) fn read_ahead(&self, wanted: impl Fn(&str, &Tensor) -> bool) -> Result<()> {
        let ranges: Vec<(usize, u64, u64)> = (self.groups.iter())
            .flat_map(|g| g.tensors.iter())
            .filter(|(k, t)| wanted(k, t))
            .map(|(_, t)| (t.file, t.start, t.len))
            .collect();
        self.read_ranges(&ranges)
    }

    fn cached(&self, file: usize, start: u64, len: u64) -> Option<Vec<u8>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let end = start.checked_add(len)?;
        let fetched = self.fetched.lock().unwrap_or_else(|e| e.into_inner());
        for (&(_, s), buf) in fetched.range(..=(file, start)).rev().take_while(|(&(f, _), _)| f == file) {
            if s.saturating_add(buf.len() as u64) >= end {
                let from = (start - s) as usize;
                let to = (end - s) as usize;
                return Some(buf[from..to].to_vec());
            }
        }
        None
    }

    fn is_cached(&self, file: usize, start: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        let fetched = self.fetched.lock().unwrap_or_else(|e| e.into_inner());
        fetched
            .range(..=(file, start))
            .rev()
            .take_while(|(&(f, _), _)| f == file)
            .any(|(&(_, s), buf)| s.saturating_add(buf.len() as u64) >= end)
    }

    /// Reads `(file, start, len)` ranges that are not here yet by range, coalescing nearby ranges
    /// and running up to eight fetches in parallel, for [`SourceSet::read_at`].
    pub(crate) fn read_ranges(&self, ranges: &[(usize, u64, u64)]) -> Result<()> {
        let Some(access) = &self.access else { return Ok(()) };
        self.read_ranges_with(ranges, |member, start, end| {
            super::remote::read_range(member, start, end, access)
        })
    }

    /// Like [`SourceSet::read_ranges`], invoking `fetch(member, start, end)` for each coalesced
    /// remote byte range `[start, end)`.
    pub(crate) fn read_ranges_with<F>(&self, ranges: &[(usize, u64, u64)], fetch: F) -> Result<()>
    where
        F: Fn(&super::remote::Member, u64, u64) -> Result<Vec<u8>> + Sync,
    {
        let here: Vec<u64> = self.files.iter().map(|p| std::fs::metadata(p).map_or(0, |m| m.len())).collect();
        let needed: Vec<(usize, u64, u64)> = (ranges.iter().copied())
            .filter(|&(file, start, len)| {
                len > 0
                    && start.saturating_add(len) > here[file]
                    && self.remote[file].is_some()
                    && !self.is_cached(file, start, len)
            })
            .collect();
        let todo = coalesce_ranges(&needed, COALESCE_GAP, COALESCE_MAX);
        if todo.is_empty() {
            return Ok(());
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8.min(todo.len()))
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&(file, start, len)) = todo.get(i) else { return Ok(()) };
                            let member = self.remote[file].as_ref().expect("remote");
                            let bytes = fetch(member, start, start.saturating_add(len))?;
                            let mut fetched = self.fetched.lock().unwrap_or_else(|e| e.into_inner());
                            if fetched.get(&(file, start)).is_none_or(|existing| existing.len() < bytes.len()) {
                                fetched.insert((file, start), bytes);
                            }
                        }
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|w| w.join().expect("a read-ahead worker"))
        })
    }

    /// Lets go of what was read ahead (the layout probe's rows), once nothing reads it again.
    pub(crate) fn forget_read_ahead(&self) {
        self.fetched.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// `len` bytes of `file` at `start`: from the local file when they are there, else read
    /// ahead or by range from its remote member (before it lands whole).
    pub(crate) fn read_at(&self, file: usize, start: u64, len: u64) -> Result<Vec<u8>> {
        use platform::durable::FileAt as _;
        if let Some(bytes) = self.cached(file, start, len) {
            return Ok(bytes);
        }
        let path = &self.files[file];
        let here = std::fs::metadata(path).map_err(|e| io(path, e))?.len();
        if start + len <= here {
            let mut buf = vec![0u8; len as usize];
            File::open(path).and_then(|f| f.read_exact_at(&mut buf, start)).map_err(|e| io(path, e))?;
            return Ok(buf);
        }
        match (self.remote.get(file).and_then(Option::as_ref), &self.access) {
            (Some(member), Some(access)) => super::remote::read_range(member, start, start + len, access),
            _ => refuse(
                Code::CARRIER_TRUNCATED,
                format!("{}: {start}+{len} is past its {here} bytes", path.display()),
            ),
        }
    }

    /// The plain file whose bytes are `sha256` (hashed only when its length matches).
    pub(crate) fn find_raw(&self, sha256: &str, length: u64) -> Option<(usize, u64)> {
        for p in self.plain.iter().filter(|p| p.len == length) {
            let mut digests = self.digests.lock().unwrap_or_else(|e| e.into_inner());
            if let std::collections::btree_map::Entry::Vacant(e) = digests.entry(p.file) {
                e.insert(file_sha256(&self.files[p.file]).ok()?);
            }
            if digests[&p.file] == sha256 {
                return Some((p.file, p.len));
            }
        }
        None
    }

    pub(crate) fn read_plain(&self, p: &Plain) -> Result<Vec<u8>> {
        let path = &self.files[p.file];
        std::fs::read(path).map_err(|e| io(path, e))
    }

    /// The model class a group's `config.json` names: Diffusers' `_class_name`, or the first of
    /// Transformers' `architectures`.
    pub(crate) fn class_of(&self, group: &Group) -> Option<String> {
        let path = match group.folder.as_str() {
            "" => "config.json".to_owned(),
            folder => format!("{folder}/config.json"),
        };
        let plain = self.plain.iter().find(|p| p.path == path)?;
        let config: serde_json::Value =
            serde_json::from_slice(&self.read_plain(plain).ok()?).ok()?;
        let class = config
            .get("_class_name")
            .or_else(|| config.get("architectures")?.get(0));
        class?.as_str().map(str::to_owned)
    }
}

pub(crate) fn file_sha256(path: &Path) -> Result<String> {
    let mut f = File::open(path).map_err(|e| io(path, e))?;
    let mut hash = crate::sha256::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match f.read(&mut buf).map_err(|e| io(path, e))? {
            0 => return Ok(crate::sha256::hex(&hash.finish())),
            n => hash.update(&buf[..n]),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{coalesce_ranges, read_header, SourceSet, COALESCE_GAP, COALESCE_MAX};
    use crate::err::Code;
    use crate::import::remote::{At, Member, Provider};

    fn safetensors(begin: u64, end: u64, payload: &[u8]) -> tempfile::NamedTempFile {
        let mut file = tempfile::Builder::new()
            .suffix(".safetensors")
            .tempfile()
            .unwrap();
        let head =
            serde_json::json!({"w": {"dtype": "U8", "shape": [1], "data_offsets": [begin, end]}})
                .to_string();
        file.write_all(&(head.len() as u64).to_le_bytes()).unwrap();
        file.write_all(head.as_bytes()).unwrap();
        file.write_all(payload).unwrap();
        file
    }

    #[test]
    fn safetensors_offsets_stay_in_the_payload() {
        let valid = safetensors(0, 1, &[7]);
        let length = valid.as_file().metadata().unwrap().len();
        let (tensors, _) = read_header(valid.path(), 0, length).unwrap();
        assert_eq!(tensors["w"].start, length - 1);
        assert_eq!(tensors["w"].len, 1);
        for (begin, end) in [(u64::MAX - 32, u64::MAX - 31), (0, 1), (2, 1)] {
            let file = safetensors(begin, end, &[]);
            let length = file.as_file().metadata().unwrap().len();
            assert_eq!(
                read_header(file.path(), 0, length).unwrap_err().code,
                Code::CARRIER_GEOMETRY
            );
        }
    }

    #[test]
    fn coalesce_ranges_merges_strided_reads_and_respects_gap_and_max_span() {
        // 1,280 strided 2-byte reads across a [1280, 1280] F16 tensor (stride 2,560 bytes, span 3.125 MiB)
        // coalesce into a single contiguous range request.
        let base = 246_705_512u64;
        let strided: Vec<(usize, u64, u64)> = (0..1280u64).map(|col| (0, base + col * 2560, 2)).collect();
        let merged = coalesce_ranges(&strided, COALESCE_GAP, COALESCE_MAX);
        assert_eq!(merged, vec![(0, base, 1279 * 2560 + 2)]);

        // Distant ranges (> gap) and ranges on different files stay separate; duplicates/nested collapse.
        let mixed = vec![
            (0, 100, 50),
            (0, 100, 50),
            (0, 110, 20),
            (0, 150 + COALESCE_GAP, 10),
            (0, 150 + COALESCE_GAP + 10 + COALESCE_GAP + 1, 10),
            (1, 100, 50),
            (0, 500, 0),
        ];
        let merged = coalesce_ranges(&mixed, COALESCE_GAP, COALESCE_MAX);
        assert_eq!(
            merged,
            vec![
                (0, 100, 50 + COALESCE_GAP + 10),
                (0, 150 + COALESCE_GAP + 10 + COALESCE_GAP + 1, 10),
                (1, 100, 50),
            ]
        );

        // Merging stops at max_span, while an individual range larger than max_span stays intact.
        let capped = vec![
            (0, 0, 10 << 20),
            (0, 10 << 20, 10 << 20),
            (0, 30 << 20, 20 << 20),
        ];
        let merged = coalesce_ranges(&capped, COALESCE_GAP, COALESCE_MAX);
        assert_eq!(merged, vec![(0, 0, 10 << 20), (0, 10 << 20, 10 << 20), (0, 30 << 20, 20 << 20)]);
    }

    #[test]
    fn read_ranges_coalesces_strided_fetches_and_serves_subranges_from_cache() {
        let header_only = tempfile::NamedTempFile::new().unwrap();
        let base = 1024u64;
        let stride = 2560u64;
        let payload_len = 1280 * stride;
        let remote_member = Member {
            path: "model.safetensors".into(),
            at: At::Remote {
                url: "https://example.test/model.safetensors".into(),
                provider: Provider::Hf,
            },
            length: Some(base + payload_len),
            sha256: None,
        };
        let mut set = SourceSet::default();
        set.files.push(header_only.path().to_path_buf());
        set.remote.push(Some(remote_member));

        // Issue 1,280 strided 2-byte reads (simulating one transposed row of [1280, 1280] F16).
        let strided: Vec<(usize, u64, u64)> = (0..1280u64).map(|col| (0, base + col * stride, 2)).collect();
        let fetches = AtomicUsize::new(0);
        set.read_ranges_with(&strided, |_m, start, end| {
            fetches.fetch_add(1, Ordering::Relaxed);
            Ok((start..end).map(|b| (b % 251) as u8).collect())
        })
        .unwrap();
        assert_eq!(fetches.load(Ordering::Relaxed), 1, "1,280 strided reads must coalesce into 1 range fetch");

        // Every individual 2-byte subrange is served from the coalesced cache with exact bytes.
        for col in [0u64, 1, 639, 1279] {
            let start = base + col * stride;
            let got = set.read_at(0, start, 2).unwrap();
            assert_eq!(got, vec![(start % 251) as u8, ((start + 1) % 251) as u8]);
        }

        // Re-requesting any subrange inside the cached span issues 0 additional remote fetches.
        set.read_ranges_with(&[(0, base + 100, 512), (0, base + 1279 * stride, 2)], |_, _, _| {
            fetches.fetch_add(1, Ordering::Relaxed);
            Ok(Vec::new())
        })
        .unwrap();
        assert_eq!(fetches.load(Ordering::Relaxed), 1);
    }
}
