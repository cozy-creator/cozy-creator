//! Readiness: what this machine measured about itself, kept once per boot and carried by Status
//! without a capability. The reader is Tensorhub `internal/podreadiness`, over the TLS connection
//! it opens to the address the provider reports: it pins the leaf that answers there, so these
//! facts carry no key of their own.
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
};

const MAX_FACTS_BYTES: usize = 64 << 10;

/// This boot's readiness facts. A rental's are measured once and served byte for byte across
/// restarts, so its Hub reads one boot; this computer's may refresh GPU discovery, never its
/// identity.
pub(crate) struct Readiness {
    path: Option<PathBuf>,
    rental: bool,
    arbiter_managed: bool,
    state: Mutex<State>,
    proved: Condvar,
}
#[derive(Default)]
struct State {
    facts: Option<Vec<u8>>,
    proved: bool,
}

impl Readiness {
    /// `path` None keeps the facts in memory (development front doors).
    /// When `arbiter_managed` is `true` (`--gpu-arbiter-socket`), physical GPU reassignment across
    /// park/wake restarts is expected and logged at INFO instead of WARN.
    pub(crate) fn open(
        path: Option<PathBuf>,
        rental: bool,
        arbiter_managed: bool,
    ) -> io::Result<Arc<Self>> {
        let facts = match &path {
            Some(path) => match fs::read(path) {
                Ok(raw) if !raw.is_empty() && raw.len() <= MAX_FACTS_BYTES => Some(raw),
                Ok(_) => return Err(invalid("the retained readiness facts are unreadable")),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            },
            None => None,
        };
        Ok(Arc::new(Self {
            path,
            rental,
            arbiter_managed,
            state: Mutex::new(State { facts, proved: false }),
            proved: Condvar::new(),
        }))
    }

    /// Persisted facts belong to a real machine, which measures its GPUs. Development front doors
    /// report none rather than query the driver of the computer they run on.
    pub(crate) fn measures_gpus(&self) -> bool {
        self.path.is_some()
    }

    /// This boot's facts (retained, or measured by this process), or None before readiness.
    pub(crate) fn facts(&self) -> Option<Vec<u8>> {
        self.state.lock().unwrap().facts.clone()
    }

    /// True when this call publishes new facts. A rental keeps the same boot, leaf and GPU set;
    /// this computer's restart may update discovery, never its identity.
    pub(crate) fn seal(&self, payload: Vec<u8>) -> io::Result<bool> {
        let mut state = self.state.lock().unwrap();
        if let Some(kept) = &state.facts {
            if same_attestation(kept, &payload, !self.rental, self.arbiter_managed)? {
                state.proved = true;
                self.proved.notify_all();
                return Ok(false);
            }
        }
        if payload.len() > MAX_FACTS_BYTES {
            return Err(invalid("the readiness facts exceed 64 KiB"));
        }
        if let Some(path) = &self.path {
            super::identity::write_atomic(path, &payload, 0o444)?;
        }
        state.facts = Some(payload);
        state.proved = true;
        self.proved.notify_all();
        Ok(true)
    }

    pub(crate) fn proved(&self) -> bool {
        self.state.lock().unwrap().proved
    }

    /// Blocks until this process has proved readiness (sealed, or matched the retained seal).
    pub(crate) fn wait_proved(&self) {
        let state = self.state.lock().unwrap();
        drop(self.proved.wait_while(state, |s| !s.proved).unwrap());
    }
}

/// What an earlier start measured is no word of this one's.
pub(crate) fn forget(facts: &std::path::Path) -> io::Result<()> {
    match fs::remove_file(facts) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// One accelerator as the Runtime and Hub name it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Gpu {
    pub device_index: u32,
    pub device_name: String,
    pub device_uuid: String,
    pub driver_version: String,
    pub memory_bytes: u64,
    pub pci_bus_id: String,
    /// `"9.0"`: the lane rule's row (`precision`).
    #[serde(default)]
    pub compute_cap: String,
    /// How it reaches host memory (`discrete`, `coherent`, `unified`); empty when unread. Status
    /// reports it; the readiness facts do not carry it.
    #[serde(skip)]
    pub memory_class: String,
}

/// Why a fresh process didn't open the GPUs: it answered why (no CUDA, say), or it stalled in
/// the driver on liveness evidence (`stuck_in_kernel` / `hung` / `flat`).
pub(crate) enum Unopened {
    Refused(String),
    Silent(String),
}

/// The driver's inventory (NVML) and each GPU's memory class (CUDA's device attributes), which a process of its own reads
/// (`probe_gpus`): Engine never initializes CUDA itself, so its own exit never waits in the driver (cl-977). With `contexts`
/// that process also opens each GPU as an executor does and must exit, within `OPENING_S`: whether a fresh process can still
/// use them, the last answer an error saying why not. When `arbiter_managed` is true (`--gpu-arbiter-socket`), skip eager
/// startup CUDA probing and fall back to `/proc/driver/nvidia/gpus/*/information` if NVML reports zero GPUs under
/// cgroup device gating. No NVIDIA driver is a CPU machine.
pub(crate) fn gpus(
    visible: Option<&str>,
    contexts: bool,
    arbiter_managed: bool,
) -> (Vec<Gpu>, Vec<String>, Result<(), Unopened>) {
    let (mut probed, mut problems) = platform::gpu::probe(visible);
    if arbiter_managed
        && probed.is_empty()
        && !visible.is_some_and(|v| v.trim().is_empty())
    {
        let proc_gpus = probe_proc_nvidia_gpus(
            Path::new("/proc/driver/nvidia/gpus"),
            Path::new("/proc/driver/nvidia/version"),
            visible,
        );
        if !proc_gpus.is_empty() {
            problems.clear();
            return (proc_gpus, problems, Ok(()));
        }
    }
    let opened = match probed.is_empty() || arbiter_managed {
        true => Ok(()),
        false => opened(&probed, contexts).map(|classes| {
            probed
                .iter_mut()
                .zip(classes)
                .for_each(|(gpu, class)| gpu.memory_class = class)
        }),
    };
    if let (Err(Unopened::Refused(why)), false) = (&opened, contexts) {
        tracing::warn!("the GPUs' memory classes are unread: {why}");
    }
    let gpus = (probed.into_iter())
        .filter_map(|gpu| {
            let row = row(gpu);
            if let Err(why) = &row {
                problems.push(why.clone());
            }
            row.ok()
        })
        .collect();
    (gpus, problems, opened)
}

/// Convert `ServerMsg::Welcome.gpus` advertised by an external GPU arbiter into [`Gpu`] inventory
/// rows, applying the same `CUDA_VISIBLE_DEVICES` filter semantics as [`platform::gpu::probe`].
pub(crate) fn gpus_from_arbiter_welcome(
    welcome_gpus: &[crate::arbiter_client::WelcomeGpuInfo],
    visible: Option<&str>,
) -> Vec<Gpu> {
    if visible.is_some_and(|v| v.trim().is_empty()) {
        return Vec::new();
    }
    let mut gpus: Vec<Gpu> = welcome_gpus
        .iter()
        .map(|g| Gpu {
            device_index: g.index,
            device_name: g.model_name.clone(),
            device_uuid: g.uuid.clone(),
            driver_version: g.driver_version.clone().unwrap_or_default(),
            memory_bytes: g.total_vram_bytes >> 20 << 20,
            pci_bus_id: g.pci_bus_id.clone().unwrap_or_default(),
            compute_cap: g.compute_cap.clone().unwrap_or_default(),
            memory_class: String::new(),
        })
        .collect();
    filter_and_sort_visible(&mut gpus, visible);
    gpus
}

fn filter_and_sort_visible(gpus: &mut Vec<Gpu>, visible: Option<&str>) {
    if let Some(visible) = visible {
        let named: Vec<&str> = visible.split(',').map(str::trim).collect();
        gpus.retain(|gpu| {
            named.contains(&gpu.device_index.to_string().as_str())
                || named.contains(&gpu.device_uuid.as_str())
        });
    }
    gpus.sort_by_key(|gpu| gpu.device_index);
}

fn parse_proc_nvidia_driver_version(text: &str) -> String {
    text.lines()
        .find(|line| line.starts_with("NVRM version:"))
        .and_then(|line| {
            line.split_whitespace().find(|tok| {
                let mut parts = tok.split('.');
                let count = parts.clone().count();
                (2..=3).contains(&count)
                    && parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            })
        })
        .unwrap_or_default()
        .to_owned()
}

/// Fallback GPU inventory reader over `/proc/driver/nvidia/gpus/*/information` when NVML reports
/// zero devices at boot because `/dev/nvidia<minor>` is cgroup-gated until a lease is granted.
fn probe_proc_nvidia_gpus(gpus_dir: &Path, version_path: &Path, visible: Option<&str>) -> Vec<Gpu> {
    if visible.is_some_and(|v| v.trim().is_empty()) {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(gpus_dir) else {
        return Vec::new();
    };
    let driver_version = std::fs::read_to_string(version_path)
        .map(|text| parse_proc_nvidia_driver_version(&text))
        .unwrap_or_default();
    let mut gpus = Vec::new();
    for entry in entries.flatten() {
        let Ok(info) = std::fs::read_to_string(entry.path().join("information")) else {
            continue;
        };
        let (mut name, mut uuid, mut bus_id, mut minor, mut firmware, mut excluded) =
            (String::new(), String::new(), String::new(), None, String::new(), false);
        for line in info.lines() {
            let Some((key, val)) = line.split_once(':') else {
                continue;
            };
            let (key, val) = (key.trim(), val.trim());
            match key {
                "Model" => name = val.to_owned(),
                "GPU UUID" => uuid = val.to_owned(),
                "Bus Location" => bus_id = val.to_owned(),
                "Device Minor" => minor = val.parse::<u32>().ok(),
                "GPU Firmware" => firmware = val.to_owned(),
                "GPU Excluded" => excluded = val.eq_ignore_ascii_case("yes"),
                _ => {}
            }
        }
        if excluded {
            continue;
        }
        let Some(device_index) = minor else {
            continue;
        };
        if uuid.is_empty() {
            continue;
        }
        if bus_id.is_empty() {
            bus_id = entry.file_name().to_string_lossy().into_owned();
        }
        let driver = if !driver_version.is_empty() {
            driver_version.clone()
        } else {
            firmware
        };
        gpus.push(Gpu {
            device_index,
            device_name: name,
            device_uuid: uuid,
            driver_version: driver,
            memory_bytes: 0,
            pci_bus_id: bus_id,
            compute_cap: String::new(),
            memory_class: String::new(),
        });
    }
    filter_and_sort_visible(&mut gpus, visible);
    gpus
}

/// `<this binary> probe-gpus`'s answer for `gpus`, in their order; an error when it refused, or didn't answer (and with
/// `contexts` exit) within `OPENING_S`.
fn opened(gpus: &[platform::gpu::Gpu], contexts: bool) -> Result<Vec<Option<platform::gpu::MemoryClass>>, Unopened> {
    use std::io::BufRead;
    let ids: Vec<&str> = gpus.iter().map(|gpu| gpu.pci_bus_id.as_str()).collect();
    let program = match cfg!(target_os = "linux") {
        true => PathBuf::from("/proc/self/exe"),
        false => std::env::current_exe().map_err(|e| Unopened::Refused(format!("this binary's path: {e}")))?,
    };
    let mut command = std::process::Command::new(program);
    // `cozy machine probe-gpus` (from `cozy machine serve` or in-process `cozy calcifer`,
    // matching `crates/cozy/src/main.rs` which ignores `--json`).
    if std::env::args_os()
        .skip(1)
        .find(|word| word != "--json")
        .is_some_and(|word| word == "machine" || word == "calcifer")
    {
        command.arg("machine");
    }
    command.arg("probe-gpus").arg(ids.join(","));
    if contexts {
        command.arg("--contexts");
    }
    command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
    let mut child = command.spawn().map_err(|e| Unopened::Refused(format!("a process to open the GPUs: {e}")))?;
    let stdout = child.stdout.take().ok_or_else(|| Unopened::Refused("no answer from the process opening the GPUs".into()))?;
    let pid = child.id();
    let birth = platform::process::Birth::of(pid).ok();
    let (said, heard) = std::sync::mpsc::channel();
    // A process stuck in the driver answers nothing: this thread waits on it for as long as it lives, unwaited on.
    std::thread::Builder::new()
        .name("probe-gpus".into())
        .spawn(move || {
            let mut line = String::new();
            let _ = std::io::BufReader::new(stdout).read_line(&mut line);
            let _ = said.send(Some(line));
            let _ = said.send(child.wait().ok().map(|status| status.to_string()));
        })
        .map_err(|e| Unopened::Refused(format!("a thread to wait on the GPUs' process: {e}")))?;
    // Evidence-based wait (cl-1376, design/liveness.md §2): a many-GPU host opening CUDA contexts
    // slowly stays live while CPU/I/O progress; fail only on `all_stuck` or liveness stall evidence.
    let mut watcher = platform::liveness::PidWatcher::new(pid, std::time::Instant::now());
    let mut wait = |what: &str| -> Result<Option<String>, Unopened> {
        loop {
            match heard.recv_timeout(platform::liveness::SAMPLE_INTERVAL) {
                Ok(msg) => return Ok(msg),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(birth) = &birth {
                        if platform::contain::all_stuck(std::slice::from_ref(birth)) {
                            return Err(Unopened::Silent(format!(
                                "a new process opening them (pid {pid}) is stuck_in_kernel before it could {what}"
                            )));
                        }
                    }
                    let report = watcher.check(std::time::Instant::now(), 0);
                    if report.is_stalled() {
                        if report.evidence == Some(platform::liveness::Evidence::Exited) {
                            // Give the reader thread one beat to deliver what it read before EOF.
                            return Ok(heard
                                .recv_timeout(std::time::Duration::from_millis(250))
                                .ok()
                                .flatten());
                        }
                        return Err(Unopened::Silent(format!(
                            "a new process opening them (pid {pid}) stalled before it could {what} ({})",
                            report.summary()
                        )));
                    }
                }
            }
        }
    };
    let line = wait("answer")?
        .ok_or_else(|| Unopened::Refused(format!("the process opening them (pid {pid}) exited without answering")))?;
    let answer: serde_json::Value =
        serde_json::from_str(&line).map_err(|_| Unopened::Refused(format!("the process opening them answered {:?}", line.trim())))?;
    if let Some(why) = answer["error"].as_str() {
        return Err(Unopened::Refused(why.to_owned()));
    }
    if contexts {
        wait("exit")?;
    }
    let class = |class: &serde_json::Value| match class.as_str() {
        Some("discrete") => Some(platform::gpu::MemoryClass::Discrete),
        Some("coherent") => Some(platform::gpu::MemoryClass::Coherent),
        Some("unified") => Some(platform::gpu::MemoryClass::Unified),
        _ => None,
    };
    Ok(answer["classes"].as_array().map(|classes| classes.iter().map(class).collect()).unwrap_or_default())
}

/// `probe-gpus <bus ids> [--contexts]`: opens those GPUs through CUDA (`platform::gpu::open_cuda`) and answers one JSON line,
/// `{"classes": [...]}` or `{"error": "..."}`, then exits.
pub(crate) fn probe_gpus(args: impl IntoIterator<Item = std::ffi::OsString>) -> std::process::ExitCode {
    let args: Vec<String> = args.into_iter().map(|arg| arg.to_string_lossy().into_owned()).collect();
    let contexts = args.iter().any(|arg| arg == "--contexts");
    let ids: Vec<String> = (args.iter().find(|arg| !arg.starts_with("--")))
        .map(|ids| ids.split(',').filter(|id| !id.is_empty()).map(str::to_owned).collect())
        .unwrap_or_default();
    let answer = match platform::gpu::open_cuda(&ids, contexts) {
        Ok(classes) => serde_json::json!({"classes": classes.iter().map(|class| match class {
            Some(platform::gpu::MemoryClass::Discrete) => "discrete",
            Some(platform::gpu::MemoryClass::Coherent) => "coherent",
            Some(platform::gpu::MemoryClass::Unified) => "unified",
            None => "",
        }).collect::<Vec<_>>()}),
        Err(why) => serde_json::json!({"error": why}),
    };
    println!("{answer}");
    std::process::ExitCode::SUCCESS
}

/// One probed GPU as the receipt names it. An integrated GPU's (GB10) memory is the host's, as
/// the probe reads it.
fn row(g: platform::gpu::Gpu) -> Result<Gpu, String> {
    use platform::gpu::MemoryClass;
    let memory_bytes = match g.memory_bytes {
        0 => return Err(format!("the driver reports no memory for GPU {} ({}): it is not used", g.index, g.name)),
        // Whole MiB, as the readiness facts have always named it.
        bytes => bytes >> 20 << 20,
    };
    Ok(Gpu {
        device_index: g.index,
        device_name: g.name,
        device_uuid: g.uuid,
        driver_version: g.driver,
        memory_bytes,
        pci_bus_id: g.pci_bus_id,
        compute_cap: g.capability,
        memory_class: match g.memory_class {
            Some(MemoryClass::Discrete) => "discrete",
            Some(MemoryClass::Coherent) => "coherent",
            Some(MemoryClass::Unified) => "unified",
            None => "",
        }
        .into(),
    })
}

/// The facts the Hub's readiness reader requires of a machine image, as measured here on
/// `cozy.machine.v1`, the one protocol this listener serves.
pub(crate) struct Measured<'a> {
    pub boot_id: &'a str,
    pub worker_port: u16,
    pub cert_der: &'a [u8],
    pub gpus: Vec<Gpu>,
    pub listener_bound: bool,
    pub foreign_credential_refused: bool,
    /// The port `cozy/1` is served on; the Hub derives its pin from the leaf.
    pub webrtc_port: Option<u16>,
}
impl Measured<'_> {
    pub(crate) fn payload(&self) -> Vec<u8> {
        let mut value = serde_json::json!({
            "pod_boot_id": self.boot_id,
            "worker_internal_port": self.worker_port,
            "machine_protocol": "cozy.machine.v1",
            "worker_listener_bound": self.listener_bound,
            "worker_foreign_credential_refused": self.foreign_credential_refused,
            "tls_certificate_der_base64": STANDARD.encode(self.cert_der),
            "runtime_gpus": self.gpus,
            "machine_version": ::api::version(),
        });
        if let Some(port) = self.webrtc_port {
            value["webrtc"] = serde_json::json!({ "port": port });
        }
        serde_json::to_vec(&value).expect("a JSON value serializes")
    }
}

/// The attested facts, as compared across a same-boot restart.
fn same_attestation(
    before: &[u8],
    after: &[u8],
    refresh_local_gpu: bool,
    arbiter_managed: bool,
) -> io::Result<bool> {
    fn facts(raw: &[u8]) -> io::Result<BTreeMap<&'static str, String>> {
        #[derive(serde::Deserialize)]
        struct Uuid {
            device_uuid: String,
        }
        #[derive(serde::Deserialize)]
        struct Attested {
            pod_boot_id: String,
            tls_certificate_der_base64: String,
            #[serde(default)]
            runtime_gpus: Vec<Uuid>,
        }
        let a: Attested = serde_json::from_slice(raw)?;
        let mut gpus: Vec<_> = a.runtime_gpus.into_iter().map(|g| g.device_uuid).collect();
        gpus.sort();
        Ok(BTreeMap::from([
            ("boot", a.pod_boot_id),
            ("leaf", a.tls_certificate_der_base64),
            ("gpus", gpus.join(",")),
        ]))
    }
    let before = facts(before).map_err(|_| invalid("retained readiness facts are unreadable"))?;
    let after = facts(after).map_err(|_| invalid("current readiness facts are unreadable"))?;
    let same_gpus = before.get("gpus") == after.get("gpus");
    // A rental's facts are served as measured: a GPU lost since costs that GPU, and Status says so.
    // Under `--gpu-arbiter-socket`, waking onto a different physical GPU is expected.
    if !same_gpus && !refresh_local_gpu {
        if arbiter_managed {
            tracing::info!(target: crate::config::MACHINE, "this machine's GPUs differ from what this boot attested");
        } else {
            tracing::warn!(target: crate::config::MACHINE, "this machine's GPUs differ from what this boot attested");
        }
    }
    let different: Vec<_> = before.iter().filter_map(|(key, value)|
        (after.get(key) != Some(value) && *key != "gpus").then_some(*key)).collect();
    if !different.is_empty() {
        // Names only: the leaf, owner key and token hashes are never included in diagnostics.
        return Err(invalid(&format!(
            "this boot attested different facts before restarting: {}", different.join(", ")
        )));
    }
    Ok(same_gpus || !refresh_local_gpu)
}

/// The boot id the payload names.
pub(crate) fn boot_id(payload: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Boot {
        pod_boot_id: String,
    }
    serde_json::from_slice::<Boot>(payload)
        .ok()
        .map(|b| b.pod_boot_id)
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter_client::WelcomeGpuInfo;

    #[test]
    fn proc_nvidia_fallback_and_welcome_gpus_parse_and_filter() {
        let dir = tempfile::tempdir().unwrap();
        let gpus_dir = dir.path().join("gpus");
        let version_path = dir.path().join("version");
        std::fs::write(
            &version_path,
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.71.10  Release Build\n",
        )
        .unwrap();
        for (bus, minor, uuid, excluded) in [
            ("0000:01:00.0", 2, "GPU-aaaa", "No"),
            ("0000:02:00.0", 0, "GPU-bbbb", "No"),
            ("0000:03:00.0", 1, "GPU-cccc", "Yes"),
        ] {
            let d = gpus_dir.join(bus);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(
                d.join("information"),
                format!(
                    "Model:\t\t NVIDIA RTX PRO 6000\nGPU UUID:\t {uuid}\nBus Location:\t {bus}\nDevice Minor:\t {minor}\nGPU Excluded:\t {excluded}\n"
                ),
            )
            .unwrap();
        }

        let all = probe_proc_nvidia_gpus(&gpus_dir, &version_path, None);
        assert_eq!(all.len(), 2);
        assert_eq!((all[0].device_index, all[0].device_uuid.as_str(), all[0].driver_version.as_str()), (0, "GPU-bbbb", "615.71.10"));
        assert_eq!((all[1].device_index, all[1].device_uuid.as_str()), (2, "GPU-aaaa"));
        assert!(probe_proc_nvidia_gpus(&gpus_dir, &version_path, Some("")).is_empty());
        assert_eq!(probe_proc_nvidia_gpus(&gpus_dir, &version_path, Some("2")).len(), 1);

        let welcome = vec![
            WelcomeGpuInfo {
                index: 1,
                uuid: "GPU-w1".into(),
                model_name: "RTX PRO 6000".into(),
                total_vram_bytes: (96u64 << 30) + 123,
                pci_bus_id: Some("0000:02:00.0".into()),
                compute_cap: Some("12.0".into()),
                driver_version: Some("615.71.10".into()),
            },
            WelcomeGpuInfo {
                index: 0,
                uuid: "GPU-w0".into(),
                model_name: "RTX PRO 6000".into(),
                total_vram_bytes: 96u64 << 30,
                pci_bus_id: None,
                compute_cap: Some("12.0".into()),
                driver_version: None,
            },
        ];
        // Explicit JSON `null` in optional WelcomeGpuInfo fields must deserialize cleanly.
        let parsed_null: crate::arbiter_client::ServerMsg = serde_json::from_str(
            r#"{"type":"welcome","protocol_version":1,"server_version":"arbiter/1.2","heartbeat_interval_ms":2500,"gpus":[{"index":0,"uuid":"GPU-null","model_name":"RTX","total_vram_bytes":1073741824,"pci_bus_id":null,"compute_cap":null,"driver_version":null}]}"#,
        )
        .expect("Welcome with explicit null optional GPU fields must parse");
        assert!(matches!(parsed_null, crate::arbiter_client::ServerMsg::Welcome { ref gpus, .. } if gpus.len() == 1 && gpus[0].pci_bus_id.is_none()));
        let rows = gpus_from_arbiter_welcome(&welcome, None);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].device_index, rows[0].compute_cap.as_str()), (0, "12.0"));
        assert_eq!((rows[1].device_index, rows[1].memory_bytes), (1, 96u64 << 30));
        assert!(gpus_from_arbiter_welcome(&welcome, Some("")).is_empty());
        assert_eq!(gpus_from_arbiter_welcome(&welcome, Some("GPU-w1"))[0].device_index, 1);
    }
}
