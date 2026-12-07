//! What TensorFS copies are measured against: a GPU's pinned host→device bandwidth (best of 1,
//! 2 and 4 streams), and a volume's O_DIRECT read (`probe`). Ceilings are kept per
//! boot (`probe::keep`), the GPU's by UUID and driver. Reads never measure one (`io::ceiling`
//! does); a run faster than its ceiling raises it.

use std::fs::File;
use std::os::unix::fs::MetadataExt;

use super::probe;

/// A run of reads from `files`, held to its volume's kept ceiling. Only a run the page cache had
/// no part in measures the volume, and only to raise the ceiling a probe kept: a run's time holds
/// what it waited for (another run's staging, its copies, a cancel), so its rate never seeds one.
pub(crate) fn disk_run(files: &[&File], ns: u64, direct: u64, cached: u64) {
    let Some(volume) = files.first().and_then(|f| f.metadata().ok()).map(|m| volume(m.dev())) else {
        return;
    };
    let rate = direct as f64 / ns.max(1) as f64;
    let kept = probe::disk_known(volume).map(|(gbps, _)| gbps);
    let measures = cached == 0 && kept.is_some_and(|k| rate > k);
    if measures {
        probe::disk_keep(volume, (rate, true));
    }
}

/// A `st_dev` as `durable::device` names its volume.
#[cfg(target_os = "linux")]
fn volume(dev: u64) -> u64 {
    u64::from(libc::major(dev)) << 32 | u64::from(libc::minor(dev))
}

#[cfg(not(target_os = "linux"))]
fn volume(dev: u64) -> u64 {
    dev
}
