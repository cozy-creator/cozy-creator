//! Minimal sequential disk throughput probe for `tfs ceiling` (replaces deleted `tensorfs::io::probe`).

use std::cmp::Reverse;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use platform::durable;

const PROBE_BYTES: u64 = 1 << 30;
const MIN_EXISTING_BYTES: u64 = 256 << 20;
const SCRATCH_BYTES: u64 = 512 << 20;
const BLOCK_BYTES: usize = 4 << 20;
const THREADS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ceiling {
    pub disk_gbps: f64,
    pub disk_direct: bool,
    pub h2d_gbps: Option<f64>,
    pub streams: Option<u32>,
}

pub(crate) fn measure(device: Option<i32>, path: &Path) -> io::Result<Ceiling> {
    if device.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "H2D ceiling is unavailable in pure-CPU tensorfs",
        ));
    }
    let volume = durable::device(path).map_err(io::Error::other)?;
    let mut found = Vec::new();
    collect_files(path, volume, &mut found)?;
    found.sort_by_key(|f| Reverse(f.0));
    let held: u64 = found.iter().map(|f| f.0).sum();
    let scratch = (held < MIN_EXISTING_BYTES)
        .then(|| write_scratch(path))
        .transpose()?;
    if let Some(scratch_path) = &scratch {
        found = vec![(SCRATCH_BYTES, scratch_path.clone())];
    }
    let res = read_blocks(&found);
    if let Some(scratch_path) = scratch {
        let _ = fs::remove_file(scratch_path);
    }
    let (disk_gbps, disk_direct) = res?;
    Ok(Ceiling {
        disk_gbps,
        disk_direct,
        h2d_gbps: None,
        streams: None,
    })
}

fn collect_files(path: &Path, volume: u64, out: &mut Vec<(u64, PathBuf)>) -> io::Result<()> {
    if durable::device(path).map_err(io::Error::other)? != volume {
        return Ok(());
    }
    let meta = fs::metadata(path)?;
    if meta.is_file() {
        out.push((meta.len(), path.to_path_buf()));
        return Ok(());
    }
    if !meta.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if !entry.file_type()?.is_symlink() {
            collect_files(&entry.path(), volume, out)?;
        }
    }
    Ok(())
}

fn write_scratch(path: &Path) -> io::Result<PathBuf> {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let at = dir.join(format!(".tensorfs-disk-probe-{}", std::process::id()));
    let made = (|| {
        let mut f = File::create(&at)?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(std::process::id());
        let mut chunk = vec![0u8; 8 << 20];
        for _ in 0..(SCRATCH_BYTES / chunk.len() as u64) {
            for word in chunk.as_chunks_mut::<8>().0 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *word = state.to_le_bytes();
            }
            f.write_all(&chunk)?;
        }
        f.sync_all()?;
        #[cfg(target_os = "linux")]
        let _ = rustix::fs::fadvise(&f, 0, None, rustix::fs::Advice::DontNeed);
        Ok(())
    })();
    if let Err(err) = made {
        let _ = fs::remove_file(&at);
        return Err(err);
    }
    Ok(at)
}

fn read_blocks(files: &[(u64, PathBuf)]) -> io::Result<(f64, bool)> {
    let mut work: Vec<(usize, u64, usize)> = Vec::new();
    let mut opened = Vec::new();
    let mut queued = 0u64;
    for &(len, ref path) in files {
        if queued >= PROBE_BYTES {
            break;
        }
        let whole = len / (BLOCK_BYTES as u64) * (BLOCK_BYTES as u64);
        if whole == 0 {
            continue;
        }
        let file = File::open(path)?;
        let idx = opened.len();
        opened.push(file);
        let mut off = 0u64;
        while off < whole && queued < PROBE_BYTES {
            work.push((idx, off, BLOCK_BYTES));
            off += BLOCK_BYTES as u64;
            queued += BLOCK_BYTES as u64;
        }
    }
    if work.is_empty() {
        return Err(io::Error::other("no readable blocks for disk ceiling probe"));
    }
    let next = AtomicU64::new(0);
    let total = AtomicU64::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..THREADS.min(work.len()) {
            handles.push(scope.spawn(|| -> io::Result<()> {
                let mut buf = vec![0u8; BLOCK_BYTES];
                loop {
                    let i = next.fetch_add(1, Relaxed) as usize;
                    if i >= work.len() {
                        break;
                    }
                    let (file_idx, off, len) = work[i];
                    cozytensors::direct::read_file_exact_at(&opened[file_idx], &mut buf[..len], off)?;
                    total.fetch_add(len as u64, Relaxed);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| io::Error::other("ceiling worker panicked"))??;
        }
        Ok::<(), io::Error>(())
    })?;
    let elapsed = started.elapsed().as_secs_f64().max(1e-9);
    let gbps = (total.load(Relaxed) as f64 / 1e9) / elapsed;
    Ok((gbps, false))
}
