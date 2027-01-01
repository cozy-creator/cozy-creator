//! J8 (`cpu`) — Nothing of an encrypted project is ever written to a rental's disk.
//!
//! A rental's engine runs here on a disk of its own, an image whose every write is kept in a log. It has a stand-in for a card
//! (`card.c`), as a machine without one isn't sent a model's run. An encrypted and a
//! plain project use it, with a marker in all they send it. The log is searched, so what was deleted or written over at once is found
//! too: while runs go and wait and the rental is ready for the box a page has selected, after the engine is killed, after its next
//! start, and after a lock. Of a plain project only its own packages are there, and while a run goes its files in and out (cl-1688),
//! which have a marker of their own. Pictures that a function of Cozy's takes out of a video have none: a piece of each is looked for.
//!
//! First, on a person's own computer: an encrypted project's run ends there for want of a model and a network, and says which model. Of
//! that no log and no other file of Cozy's has a word.
//!
//! Not seen: a digest of what a project sent, and what the engine writes for a card. Needs FUSE, `mkfs.ext4`, `fuse2fs`, `cc`, and
//! `qemu-storage-daemon`, which keeps the log, and a computer that doesn't swap to a disk: its rental would refuse the encrypted runs.
use std::{
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

use base64::{Engine as _, engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD}};
use flate2::read::{MultiGzDecoder, ZlibDecoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::j1_vault::{as_a_page, calcifer};
use crate::harness::{CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, free_loopback_port, http_client, random_hex, scan_dir_for_plaintext};

pub(super) const RENTAL: &str = "rental";
/// No Hub answers here, so a model's run waits.
pub(super) const NO_HUB: &str = "hub_url = \"https://hub.invalid\"\n";
const PICTURE: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGM4kWIEAANWAV/oF4RSAAAAAElFTkSuQmCC";

pub(super) fn failed(why: impl Into<String>) -> JourneyError {
    JourneyError::Assertion(why.into())
}

pub(super) fn tool(program: &str, args: &[&std::ffi::OsStr]) -> Result<(), JourneyError> {
    let ran = Command::new(program).args(args).output().map_err(|e| failed(format!("{program}: {e}")))?;
    match ran.status.success() {
        true => Ok(()),
        false => Err(failed(format!("{program}: {}", String::from_utf8_lossy(&ran.stderr)))),
    }
}

/// A disk, and all that was ever written to it.
struct Disk {
    at: PathBuf,
    log: PathBuf,
    served: Child,
    /// How much of the log was read last, and how much of it was found clean.
    read: std::cell::Cell<u64>,
    clean: std::cell::Cell<u64>,
}

impl Disk {
    fn new(dir: &Path) -> Result<Self, JourneyError> {
        let [at, image, log, served] = ["rental", "rental.img", "rental.log", "rental.served"].map(|name| dir.join(name));
        std::fs::create_dir_all(&at)?;
        std::fs::File::create(&image)?.set_len(2 << 30)?;
        for empty in [&log, &served] {
            std::fs::File::create(empty)?;
        }
        tool("mkfs.ext4", &["-q".as_ref(), "-F".as_ref(), "-E".as_ref(), "nodiscard".as_ref(), image.as_ref()])?;
        let file = |name: &str, path: &Path| format!("driver=file,node-name={name},filename={}", path.display());
        let server = Command::new("qemu-storage-daemon")
            .args(["--blockdev", &file("image", &image), "--blockdev", &file("log", &log)])
            .args(["--blockdev", "driver=blklogwrites,node-name=logged,file=image,log=log"])
            .args(["--export", &format!("type=fuse,id=disk,node-name=logged,writable=on,mountpoint={}", served.display())])
            .stdin(Stdio::null())
            .spawn()
            .map_err(|e| failed(format!("qemu-storage-daemon (package qemu-utils): {e}")))?;
        let disk = Self { at, log, served: server, read: Default::default(), clean: Default::default() };
        until("a disk", || Ok(std::fs::metadata(&served)?.len() == 2 << 30))?;
        // `sync`: else a small file that's deleted at once may never leave the memory of `fuse2fs`.
        tool("fuse2fs", &["-o".as_ref(), "rw,fakeroot,sync".as_ref(), served.as_ref(), disk.at.as_ref()])?;
        Ok(disk)
    }

    /// Where `markers` were written since [`Self::clean`], each in any form it could be stored in.
    fn find(&self, markers: &[&str], pictures: &[Vec<u8>]) -> Result<Vec<(&'static str, String)>, JourneyError> {
        use std::io::{Read as _, Seek as _};
        std::fs::File::create(self.at.join("flushed"))?.sync_all()?;
        let mut log = std::fs::File::open(&self.log)?;
        log.seek(std::io::SeekFrom::Start(self.clean.get()))?;
        let (mut raw, mut part) = (vec![], vec![0; 1 << 20]);
        loop {
            match log.read(&mut part)? {
                0 => break self.read.set(log.stream_position()?),
                n if part[..n].iter().any(|byte| *byte != 0) => raw.extend(&part[..n]),
                _ => {}
            }
        }
        let forms: Vec<_> = markers.iter().flat_map(|marker| spelled(marker)).chain(pictures.iter().map(|piece| ("picture", piece.clone()))).collect();
        let mut found = looked(&forms, &raw);
        for (at, packed) in raw.windows(3).enumerate() {
            let packed = match packed {
                [0x1f, 0x8b, 8] => &mut MultiGzDecoder::new(&raw[at..]) as &mut dyn std::io::Read,
                [0x78, 0x01 | 0x5e | 0x9c | 0xda, _] => &mut ZlibDecoder::new(&raw[at..]),
                _ => continue,
            };
            let mut whole = vec![];
            // What a cut or foreign stream gives before it ends is looked at too.
            let _ = packed.take(64 << 20).read_to_end(&mut whole);
            found.extend(looked(&forms, &whole).into_iter().map(|(_, near)| ("compressed", near)));
        }
        Ok(found)
    }

    /// What was read last holds nothing. Its last stretch is looked at again: a marker can lie across its end.
    fn is_clean(&self) {
        self.clean.set(self.read.get().saturating_sub(1 << 20));
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        // What was killed may hold a file of it a moment longer.
        let unmount = |how: &str| Command::new("fusermount3").arg(how).arg(&self.at).output().is_ok_and(|ran| ran.status.success());
        if !(0..50).any(|_| unmount("-u") || { std::thread::sleep(Duration::from_millis(200)); false }) {
            unmount("-uz");
        }
        // It takes its own mount away as it's asked to end.
        let _ = Command::new("kill").arg(self.served.id().to_string()).output();
        let _ = self.served.wait();
    }
}

/// The two halves of `marker`, as text may be cut, each as text, UTF-16, hex, base64, and the numbers a list of bytes is written in.
pub(super) fn spelled(marker: &str) -> Vec<(&'static str, Vec<u8>)> {
    let (first, second) = marker.split_at(marker.len() / 2);
    [first, second].iter().flat_map(|half| {
        let bytes = half.as_bytes();
        let numbers: Vec<String> = bytes.iter().map(u8::to_string).collect();
        let mut forms = vec![
            ("text", bytes.to_vec()),
            ("utf-16", half.encode_utf16().flat_map(u16::to_le_bytes).collect()),
            ("hex", hex::encode(bytes).into_bytes()),
            ("numbers", numbers.join(",").into_bytes()),
            ("numbers", numbers.join(", ").into_bytes()),
        ];
        // Its whole groups of three bytes, wherever in one it begins.
        forms.extend([0, 1, 2].map(|cut| ("base64", STANDARD.encode(&bytes[cut..cut + (bytes.len() - cut) / 3 * 3]).into_bytes())));
        forms
    }).collect()
}

fn looked(forms: &[(&'static str, Vec<u8>)], raw: &[u8]) -> Vec<(&'static str, String)> {
    forms.iter().flat_map(|(form, bytes)| {
        memchr::memmem::find_iter(raw, bytes).map(|at| {
            let near = &raw[at.saturating_sub(80)..raw.len().min(at + bytes.len() + 80)];
            (*form, String::from_utf8_lossy(near).replace(|c: char| c.is_control(), " "))
        }).collect::<Vec<_>>()
    }).collect()
}

/// A rental's engine as its first process starts it, with its home and temporary files on `at`, and its card's driver in `driver`.
pub(super) struct Rental<'a> {
    pub cozy: &'a Path,
    pub at: &'a Path,
    pub driver: PathBuf,
    pub port: String,
    /// What it's started with beside `--rental`.
    pub flags: Vec<String>,
    pub engine: Option<Child>,
}

impl Rental<'_> {
    /// Its folder, for a first start: it knows a computer by the key its Hub's last lease named.
    pub(super) fn prepare(at: &Path, key: &api::machine::capability::MlDsa65Keypair) -> Result<(), JourneyError> {
        let state = at.join("root/var/lib/cozy/machine");
        std::fs::create_dir_all(&state)?;
        std::fs::create_dir_all(at.join("tmp"))?;
        std::fs::create_dir_all(at.join(".cozy"))?;
        std::fs::write(at.join(".cozy/config.toml"), format!("[machine]\nroot = \"{}\"\n", at.join("root").display()))?;
        std::fs::write(state.join("lease.json"), json!({"keys": [URL_SAFE_NO_PAD.encode(key.verifying_key().as_bytes())]}).to_string())?;
        // Else a rental with a network puts the RC's newest program where the tested one lies.
        let update = at.join("root/var/lib/cozy/engine/update");
        std::fs::create_dir_all(&update)?;
        Ok(std::fs::write(update.join("manual-engine-override"), "")?)
    }

    pub(super) fn certificate(&self) -> Result<String, JourneyError> {
        Ok(std::fs::read_to_string(self.at.join("root/run/cozy/bootstrap/tls.crt"))?)
    }

    pub(super) fn start(&mut self) -> Result<(), JourneyError> {
        let log = std::fs::File::options().create(true).append(true).open(self.at.join("serve.log"))?;
        let mut serve = Command::new(self.cozy);
        serve.args(["machine", "serve", "--rental"]).args(&self.flags).current_dir(self.at).env_clear();
        serve.envs(std::env::var_os("PATH").map(|path| ("PATH", path)));
        serve.env("HOME", self.at).env("TMPDIR", self.at.join("tmp")).env("COZY_WORKER_ID", "w-journey").env("COZY_WORKER_INTERNAL_PORT", &self.port);
        serve.env("TENSORHUB_ORIGIN", "https://hub.invalid").env("LD_LIBRARY_PATH", &self.driver).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut serve, 0);
        self.engine = Some(serve.spawn()?);
        let cert = self.at.join("root/run/cozy/bootstrap/tls.crt");
        until("the rental's engine", || Ok(cert.exists() && std::net::TcpStream::connect(format!("127.0.0.1:{}", self.port)).is_ok()))
    }

    /// Ends all of it at once, as a crash or a power loss does.
    pub(super) fn kill(&mut self) {
        if let Some(mut engine) = self.engine.take() {
            let _ = Command::new("kill").args(["-9", "--", &format!("-{}", engine.id())]).output();
            let _ = engine.wait();
        }
    }
}

impl Drop for Rental<'_> {
    fn drop(&mut self) {
        self.kill();
    }
}

pub(super) fn until(what: &str, mut holds: impl FnMut() -> Result<bool, JourneyError>) -> Result<(), JourneyError> {
    let end = Instant::now() + Duration::from_secs(90);
    while !holds()? {
        if Instant::now() > end {
            return Err(failed(format!("{what} didn't come")));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Ok(())
}

/// A project that uses the rental, and what it has in all it sends there.
pub(super) struct User<'a> {
    pub runner: &'a CozyRunner,
    pub id: String,
    pub folder: PathBuf,
    pub marker: String,
    /// What its files in and out have instead, and what its own packages have.
    pub files: String,
    pub package: String,
    /// The machine its runs are asked on.
    pub on: &'static str,
}

impl User<'_> {
    pub(super) fn cozy(&self, args: &[&str]) -> Result<Value, JourneyError> {
        self.runner.run_json(&args[..args.len().min(2)].join(" "), &[args, &["--json"]].concat(), &self.folder)
    }

    /// Whether the run of `target`, `given` this, was taken, and ended well if this waits for its end.
    pub(super) fn run(&self, target: &str, given: &str, more: &[&str]) -> Result<bool, JourneyError> {
        let args = [&["run", target, given, "--on", self.on], more, &["--json"]].concat();
        self.runner.run_raw(target, &args, &self.folder).map(|ran| ran.exit_code == 0)
    }

    /// [`Self::run`], left to go on: the run's name.
    pub(super) fn send(&self, target: &str, given: &str, more: &[&str]) -> Result<String, JourneyError> {
        match self.run(target, given, &[more, &["--detach"]].concat())? {
            true => Ok(self.states()?[0].0.clone()),
            false => Err(failed(format!("{target} wasn't taken"))),
        }
    }

    /// The states of its runs, newest first: `sent` before the rental has one, `waits` for one behind another there.
    pub(super) fn states(&self) -> Result<Vec<(String, String)>, JourneyError> {
        let listed = self.cozy(&["run", "ls"])?;
        let text = |run: &Value, key: &str| run[key].as_str().unwrap_or_default().to_owned();
        let state = |run: &Value| match text(run, "waiting") {
            _ if run["accepted_at_ms"].is_null() => "sent".to_owned(),
            waiting if waiting.starts_with("waiting for") => "waits".to_owned(),
            _ => text(run, "status"),
        };
        Ok(listed["runs"].as_array().into_iter().flatten().map(|run| (text(run, "name"), state(run))).collect())
    }

    /// Its own packages: `echo`, `spin`, `long` and `wrong`, and `paint`.
    pub(super) fn packages(&self) -> Result<(), JourneyError> {
        self.package(include_str!("echo.wat"), &[("echo", "input", "str"), ("spin", "input", "str"), ("long", "input", "str"), ("wrong", "input", "{ asset = \"image\" }")])?;
        self.package(include_str!("paint.wat"), &[("paint", "image", "{ asset = \"image\" }")])
    }

    /// A package of its own named after its first function: each has a name, and its output's name and type.
    pub(super) fn package(&self, module: &str, functions: &[(&str, &str, &str)]) -> Result<(), JourneyError> {
        self.package_with(module, functions, "")
    }

    /// The same, `more` standing below its last function in its `cozy.toml`.
    pub(super) fn package_with(&self, module: &str, functions: &[(&str, &str, &str)], more: &str) -> Result<(), JourneyError> {
        let package = &self.package;
        let name = format!("{}-{package}", functions[0].0);
        let folder = self.folder.join(&name);
        std::fs::create_dir(&folder)?;
        std::fs::write(folder.join("module.wasm"), wat::parse_str(module).map_err(|e| failed(e.to_string()))?)?;
        let mut about = format!("[package]\nname = \"journeys/{name}\"\nversion = \"0.1.0\"\nsummary = \"{package} summary\"\n");
        for (name, output, kind) in functions {
            let kind = if kind.starts_with('{') { (*kind).to_owned() } else { format!("\"{kind}\"") };
            about += &format!("\n[[functions]]\nname = \"{name}\"\naccelerator = false\n[functions.request]\nfields = [{{ name = \"input\", type = \"str\", wire = \"required\" }}, {{ name = \"file\", type = {{ asset = \"image\" }}, wire = \"optional\" }}]\n[functions.result]\nfields = [{{ name = \"{output}\", type = {kind} }}]\n");
        }
        std::fs::write(folder.join("cozy.toml"), about + more)?;
        self.cozy(&["package", "build", &folder.to_string_lossy()]).map(drop)
    }

    /// Its packages, and runs that end, with files in and out.
    pub(super) fn begin(&self) -> Result<Vec<Vec<u8>>, JourneyError> {
        let (marker, files, package) = (&self.marker, &self.files, &self.package);
        self.packages()?;
        let picture = self.folder.join(format!("{marker}.png"));
        std::fs::write(&picture, [STANDARD.decode(PICTURE).expect("a picture"), format!("{files} picture").into_bytes()].concat())?;
        let given = format!("input={marker} input");
        // `paint` writes its request into the picture it makes.
        let ends = [
            self.run(&format!("./echo-{package}/echo"), &given, &[])?,
            self.run(&format!("./paint-{package}/paint"), &format!("input={files} input"), &["--file", &format!("file={}", picture.display())])?,
            self.run(&format!("./echo-{package}/wrong"), &given, &[])?,
        ];
        match ends {
            [true, true, false] => self.taken_out(),
            _ => Err(failed(format!("the first two runs should end well and the third fail: {ends:?}"))),
        }
    }

    /// A piece of each picture that `character/frames` takes out of a video of its own.
    fn taken_out(&self) -> Result<Vec<Vec<u8>>, JourneyError> {
        let (video, out) = (self.folder.join(format!("{}.mp4", self.marker)), self.folder.join("frames"));
        let noise = format!("testsrc2=s=320x180:r=24:d=2,noise=alls=40:allf=t:all_seed={}", self.marker.bytes().map(u32::from).sum::<u32>());
        let comment = format!("comment={} video", self.files);
        tool("ffmpeg", &["-v", "error", "-f", "lavfi", "-i", &noise, "-metadata", &comment, "-pix_fmt", "yuv420p", "-c:v", "libx264"].map(std::ffi::OsStr::new).into_iter().chain([video.as_os_str()]).collect::<Vec<_>>())?;
        if !self.run("_/character/frames", "at_s:=[0.5,1.5]", &["--file", &format!("video={}", video.display()), "-o", &out.to_string_lossy()])? {
            return Err(failed("no pictures were taken out of a video"));
        }
        let pictures = std::fs::read_dir(&out)?.map(|file| std::fs::read(file?.path())).collect::<Result<Vec<_>, _>>()?;
        match pictures.len() {
            2 => Ok(pictures.iter().map(|picture| picture[picture.len() / 2..][..32].to_vec()).collect()),
            n => Err(failed(format!("{n} pictures instead of two"))),
        }
    }

    /// A box, rendered twice: the rental hears of the second while it makes the first.
    fn boxed(&self) -> Result<(), JourneyError> {
        let (marker, name) = (&self.marker, format!("box_{}", self.marker));
        let nodes = format!("{name}:\n  kind: image\n  description: {marker} description\n  journeys/shown/paint:\n    prompt: {} prompt\n", self.files);
        self.runner.run_ok_stdin("a box", &["apply", "-f", "-"], &self.folder, &nodes)?;
        self.runner.run_ok("render it", &["render", &name, "-n", "2", "--on", RENTAL], &self.folder).map(drop)
    }

    /// Its box selected on a page, as long as the answer is there: the rental gets ready for the box's next render.
    async fn selected(&self) -> Result<reqwest::Response, JourneyError> {
        self.runner.run_ok("its machine", &["machine", "use", RENTAL], &self.folder)?;
        let page = as_a_page(self.runner, &self.id).await?;
        asked(self.runner, &format!("projects/{}/focus", self.id), json!({"name": format!("box_{}", self.marker)})).await?;
        Ok(page)
    }

    /// Its box says something else, and isn't rendered.
    fn changed(&self) -> Result<(), JourneyError> {
        let held = self.runner.run_ok("a box", &["get", &format!("box_{}", self.marker)], &self.folder)?.stdout;
        let changed: String = held.lines().map(|line| match line.trim_start().starts_with("prompt:") {
            true => format!("    prompt: {} next\n", self.marker),
            false => format!("{line}\n"),
        }).collect();
        self.runner.run_ok_stdin("a box, changed", &["apply", "-f", "-"], &self.folder, &changed).map(drop)
    }

    /// Runs that were canceled, go, wait behind them, and wait for a model.
    fn go_on(&self) -> Result<(), JourneyError> {
        let (spin, given) = (format!("./echo-{}/spin", self.package), format!("input={} input", self.marker));
        let is = |run: &str, wanted: &str| self.states().map(|runs| runs.iter().any(|(name, state)| name == run && state == wanted));
        let canceled = self.send(&spin, &given, &[])?;
        until("a run that goes", || is(&canceled, "in_progress"))?;
        self.cozy(&["run", "cancel", &canceled])?;
        until("its end", || is(&canceled, "canceled"))?;
        let model = self.send("flux.3-klein/image", &format!("prompt={} prompt", self.marker), &["--lora", &format!("{}/lora@1.0", self.marker), "--no-enhance"])?;
        until("the run with a LoRA, on the rental", || is(&model, "in_progress"))?;
        // One runs for each four cores.
        let going = (0..std::thread::available_parallelism()?.get().div_ceil(4)).map(|_| self.send(&spin, &given, &[])).collect::<Result<Vec<_>, _>>()?;
        let waits = self.send(&format!("./paint-{}/paint", self.package), &format!("input={} input", self.files), &[])?;
        until("a run that waits behind one that goes", || Ok(is(&going[0], "in_progress")? && is(&waits, "waits")?))?;
        match is(&model, "in_progress")? {
            true => Ok(()),
            false => Err(failed("the run with a LoRA is over before the search")),
        }
    }
}

/// The stand-in for a card's driver, in `driver`.
pub(super) fn card(driver: &Path) -> Result<(), JourneyError> {
    std::fs::create_dir(driver)?;
    let [source, nvml, cuda] = ["card.c", "libnvidia-ml.so.1", "libcuda.so.1"].map(|name| driver.join(name));
    std::fs::write(&source, include_str!("card.c"))?;
    tool("cc", &["-shared".as_ref(), "-fPIC".as_ref(), "-o".as_ref(), nvml.as_ref(), source.as_ref()])?;
    std::fs::copy(&nvml, &cuda)?;
    Ok(())
}

/// An encrypted project's run on a person's own computer that has no network and not the run's model.
fn without_a_network(config: &HarnessConfig, runner: &CozyRunner) -> Result<(), JourneyError> {
    // A connection that's refused is told with the whole address it was for, and so is one that isn't tried again a moment later.
    let refuses = format!("hub_url = \"http://127.0.0.1:{}\"\n", free_loopback_port()?);
    let home = IsolatedHome::start_prepared(&config.cozy_bin, Some(&refuses), |root| card(&root.join("driver")))?;
    let runner = runner.at(home.env());
    let mut secret = ScratchProject::allocate("j8_own", home.env(), config.keep_on_failure)?;
    let pass = secret.write_support_file("pass.txt", &random_hex(16))?;
    let (at, pass) = (secret.path.to_string_lossy().into_owned(), pass.to_string_lossy().into_owned());
    let made = runner.run_json("new, encrypted, on one's own computer", &["new", &at, "--passphrase-file", &pass, "--no-open", "--json"], home.path())?;
    let view = PathBuf::from(made["view"].as_str().ok_or_else(|| failed(format!("no view: {made}")))?);
    let marker = format!("e{}", random_hex(12));
    // Without a release: the first question is for the model by its name.
    let model = format!("model={marker}/model");
    for prompt in ["first", "second"] {
        let ran = runner.run_raw("a model that isn't here", &["run", "flux.3-klein/image", &format!("prompt={marker} {prompt}"), "--model", &model, "--no-enhance", "--on", "local", "--json"], &view)?;
        let said = format!("{}{}", ran.stdout, ran.stderr);
        if !["model_needs_connection", &format!("{marker}/model")].iter().all(|word| said.contains(word)) {
            return Err(failed(format!("the run should say which model needs a connection: {said}")));
        }
    }
    if scan_dir_for_plaintext(&view, marker.as_bytes())?.is_empty() {
        return Err(failed("the project's own records don't have the model: the search proves nothing"));
    }
    let clean = |when: &str| match [".cozy", "cache", "config"].map(|dir| scan_dir_for_plaintext(&home.path().join(dir), marker.as_bytes())).into_iter().collect::<Result<Vec<_>, _>>()?.concat() {
        // The open project itself is seen there.
        found if found.iter().all(|file| file.starts_with(&view)) => Ok(()),
        found => Err(failed(format!("{when}, files of this computer have a word of an encrypted project's run: {found:?}"))),
    };
    clean("after the run")?;
    runner.run_json("lock", &["lock", &at, "--json"], home.path())?;
    clean("after a lock")?;
    secret.mark_succeeded();
    Ok(())
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    without_a_network(config, runner)?;
    let home = IsolatedHome::start_with_config(&config.cozy_bin, Some(NO_HUB))?;
    let runner = runner.at(home.env());
    let mut plain = ScratchProject::allocate("j8_plain", home.env(), config.keep_on_failure)?;
    let disk = Disk::new(home.path())?;

    // What was written is found in each form, though it's deleted and written over at once, and nobody asked for it to be on the disk.
    let control = random_hex(12);
    let (kept, gone) = (spelled(&control), disk.at.join("gone"));
    let mut packed = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
    std::io::Write::write_all(&mut packed, format!("{control} packed").as_bytes())?;
    let written = [packed.finish()?, kept.iter().flat_map(|(_, bytes)| [b"  ", &bytes[..]].concat()).collect()].concat();
    let length = written.len();
    for written in [written, vec![b'x'; length]] {
        std::fs::write(&gone, written)?;
        std::fs::remove_file(&gone)?;
    }
    let found = disk.find(&[&control], &[])?;
    if let Some(missed) = kept.iter().map(|(form, _)| *form).chain(["compressed"]).find(|form| !found.iter().any(|(is, _)| is == form)) {
        return Err(failed(format!("the search doesn't find a deleted file's {missed}: {found:?}")));
    }

    let bare = runner.run_json("new, plain", &["new", &plain.path.to_string_lossy(), "--unencrypted", "--no-open", "--json"], home.path())?;

    let owner = home.path().join(".cozy/keys/owner.pem");
    let key = api::machine::capability::MlDsa65Keypair::from_pkcs8_pem(&std::fs::read_to_string(&owner)?).map_err(|e| failed(e.to_string()))?;
    Rental::prepare(&disk.at, &key)?;
    let driver = home.path().join("driver");
    card(&driver)?;
    let mut rental = Rental { cozy: &config.cozy_bin, at: &disk.at, driver, port: free_loopback_port()?.to_string(), flags: vec![], engine: None };
    rental.start()?;
    let cert = rental.certificate()?;
    let cert: String = cert.lines().skip(1).take_while(|line| !line.starts_with("---")).collect();
    let (pin, address) = (Sha256::digest(STANDARD.decode(cert).map_err(|e| failed(e.to_string()))?), format!("127.0.0.1:{}", rental.port));
    rusqlite::Connection::open(home.path().join(".cozy/calcifer/state.db")).and_then(|calcifer| calcifer.execute(
        "INSERT INTO machines (name, kind, hub, rental_id, worker_id, address, pin, key, state, served, created_at, addresses)
         VALUES (?1, 'rental', 'https://hub.invalid', 'r-journey', 'w-journey', ?2, ?3, ?4, 'ready', 1, 0, ?5)",
        (RENTAL, &address, &pin[..], owner.to_string_lossy(), json!([address]).to_string()),
    )).map_err(|e| failed(format!("adding the rental: {e}")))?;

    // After the rental, as its lock wants an answer from there.
    let mut secret = ScratchProject::allocate("j8_encrypted", home.env(), config.keep_on_failure)?;
    let pass = secret.write_support_file("pass.txt", &random_hex(16))?;
    let (at, pass) = (secret.path.to_string_lossy().into_owned(), pass.to_string_lossy().into_owned());
    let made = runner.run_json("new, encrypted", &["new", &at, "--passphrase-file", &pass, "--no-open", "--json"], home.path())?;
    let view = made["view"].as_str().ok_or_else(|| failed(format!("no view: {made}")))?;
    let (marked, id) = (|of: &str| format!("{of}{}", random_hex(12)), |made: &Value| made["id"].as_str().unwrap_or_default().to_owned());
    let of_encrypted = marked("e");
    let encrypted = User { runner: &runner, id: id(&made), folder: view.into(), files: of_encrypted.clone(), package: of_encrypted.clone(), marker: of_encrypted, on: RENTAL };
    let other = User { runner: &runner, id: id(&bare), folder: plain.path.clone(), files: marked("f"), package: marked("q"), marker: marked("p"), on: RENTAL };
    let mut searched = vec![];
    let pictures = std::cell::RefCell::new(vec![]);
    let mut clean = |when: &str| match disk.find(&[&encrypted.marker, &other.marker], &pictures.borrow())? {
        found if found.is_empty() => {
            disk.is_clean();
            Ok(searched.push(when.to_owned()))
        }
        found => Err(failed(format!("{when}: what a project sent was written {} times to the rental's disk: {:#?}", found.len(), &found[..found.len().min(8)]))),
    };

    let status = || runner.run_json("machine show", &["machine", "show", RENTAL, "--json"], home.path()).map(|shown| shown["status"].clone());
    // It answers before it has looked for its cards.
    until("the rental's stand-in for a card", || Ok(status()?["gpus"].as_array().is_some_and(|cards| cards.len() == 1)))?;
    let plain_pictures = other.begin()?;
    let none: &[Vec<u8>] = &[];
    for (what, markers, pictures) in [("packages", vec![other.package.as_str()], none), ("files", vec![other.files.as_str()], none), ("pictures", vec![], &plain_pictures[..])] {
        if disk.find(&markers, pictures)?.is_empty() {
            return Err(failed(format!("the plain project's {what} aren't found: the search proves nothing")));
        }
    }
    clean("after the plain project's runs")?;
    // `fuse2fs` keeps a file that's deleted while it's open under a name of its own until it's closed.
    let left = || scan_dir_for_plaintext(&disk.at, other.files.as_bytes())
        .map(|files| files.into_iter().filter(|file| !file.file_name().is_some_and(|name| name.to_string_lossy().starts_with(".fuse_hidden"))).collect::<Vec<_>>());
    until("the end of the ended runs' files", || Ok(left()?.is_empty())).map_err(|late| failed(format!("{late}: {:?}", left())))?;
    *pictures.borrow_mut() = encrypted.begin()?;
    install(&home, &runner).await?;
    // What the rental is ready for though no run asks for it.
    let ready = || status().map(|now| now["ahead"].as_array().into_iter().flatten().filter(|item| item["state"] == "succeeded").map(|item| item["id"].clone()).collect::<Vec<_>>());
    let ready_for = |boxes: usize, but: &[Value]| {
        let mut now = vec![];
        until(&format!("a rental that's ready for {boxes} boxes"), || {
            now = ready()?;
            Ok(now.len() == boxes && !now.iter().any(|item| but.contains(item)))
        }).map(|()| now)
    };
    let mut pages = vec![];
    for user in [&other, &encrypted] {
        user.boxed()?;
        pages.push(user.selected().await?);
    }
    let was = ready_for(2, &[])?;
    for user in [&other, &encrypted] {
        user.changed()?;
    }
    ready_for(2, &was)?;
    encrypted.go_on()?;
    other.send(&format!("./echo-{}/spin", other.package), &format!("input={} input", other.marker), &[])?;
    clean("while runs go and wait")?;
    let began = status()?["started_at_ms"].clone();
    rental.kill();
    clean("after the engine was killed")?;
    rental.start()?;
    until("its runs again", || {
        let now = status()?;
        Ok(now["started_at_ms"].is_i64() && now["started_at_ms"] != began && encrypted.states()?.iter().any(|(_, is)| is == "in_progress"))
    })?;
    ready_for(2, &[])?;
    clean("after its next start")?;
    runner.run_json("lock", &["lock", &at, "--json"], home.path())?;
    ready_for(1, &[])?;
    clean("after a lock")?;
    secret.mark_succeeded();
    plain.mark_succeeded();
    Ok(json!({"searched": searched}))
}

/// Calcifer's answer to a page that asks it for `what`.
async fn asked(runner: &CozyRunner, what: &str, given: Value) -> Result<(), JourneyError> {
    let (at, token) = calcifer(runner)?;
    let answer = http_client()?.post(format!("{at}/v1/{what}")).bearer_auth(token).json(&given).send().await.map_err(|e| failed(e.to_string()))?;
    match answer.status().is_success() {
        true => Ok(()),
        false => Err(failed(format!("{what}: {}", answer.text().await.unwrap_or_default()))),
    }
}

/// A package a box can use, as every project's.
pub(super) async fn install(home: &IsolatedHome, runner: &CozyRunner) -> Result<(), JourneyError> {
    let dir = home.path().join("shown");
    std::fs::create_dir(&dir)?;
    std::fs::write(dir.join("module.wasm"), wat::parse_str(include_str!("paint.wat")).map_err(|e| failed(e.to_string()))?)?;
    std::fs::write(dir.join("interface.json"), json!({"format": "cozy.package.interface/1", "application": "shown:app", "entrypoints": [{
        "name": "paint", "tool": {"label": "Shown", "named": "paint"}, "description": "Paints a picture",
        "request": {"fields": [{"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"}]},
        "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}, "invocable": {"module": "shown", "export": "paint"},
    }]}).to_string())?;
    asked(runner, "packages/install", json!({"package": "journeys/shown", "path": dir.join("module.wasm"), "interface_path": dir.join("interface.json")})).await
}
