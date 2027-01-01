//! J10 (asked for by name) — A rental that is told who it is keeps projects, and only they open what they have there.
//!
//! The rental's engine runs here, installed as in an image (`--fixed-build`), with its folders in `COZY_JOURNEY_VOLUME` if that's set. On this
//! computer's card its pictures lose their background; without one, a package hands them back. Without FUSE there's no encrypted project. Two computers know it: one works, and one only looks at what is closed there. The way to the first can be cut,
//! and counts what goes to the rental; with `COZY_JOURNEY_PACKETS` the first also vanishes without a word. The projects each run a package and make pictures.
//!
//! The only Hub is one that hands on reads of public models, without a sign-in.
use std::{
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, atomic::{AtomicU64, Ordering}},
    time::{Duration, Instant},
};

use axum::{Router, body::Body, extract::State, http::{Request, StatusCode}, response::{IntoResponse, Response}};
use base64::{Engine as _, engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD}};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::{io::{AsyncReadExt as _, AsyncWriteExt as _}, net::{TcpListener, TcpSocket}, sync::watch};

use super::j1_vault::calcifer;
use super::j8_rental_disk::{RENTAL, card, Rental, User, failed, spelled};
use crate::harness::{CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, free_loopback_port, http_client, random_hex, scan_dir_for_plaintext};

mod gaps;

const MODELS: &str = "https://tensorhub.com";

/// Reads of public models, handed on.
async fn models(State(client): State<reqwest::Client>, asked: Request<Body>) -> Response {
    let path = asked.uri().path_and_query().map_or("/", |path| path.as_str()).to_owned();
    if !matches!(asked.method().as_str(), "GET" | "HEAD") {
        eprintln!("not handed on: {} {path}", asked.method());
        return StatusCode::NOT_FOUND.into_response();
    }
    let mut on = client.request(asked.method().clone(), format!("{MODELS}{path}"));
    for name in ["accept", "range", "if-none-match", "user-agent"] {
        if let Some(value) = asked.headers().get(name) { on = on.header(name, value); }
    }
    match on.send().await {
        Ok(answer) => {
            let mut response = Response::builder().status(answer.status());
            for (name, value) in answer.headers() {
                if !matches!(name.as_str(), "connection" | "transfer-encoding" | "set-cookie") { response = response.header(name, value); }
            }
            response.body(Body::from_stream(answer.bytes_stream())).unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
        }
        Err(error) => {
            eprintln!("{path}: {}", error.without_url());
            StatusCode::BAD_GATEWAY.into_response()
        }
    }
}

pub(super) async fn hub() -> Result<String, JourneyError> {
    let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().map_err(|e| failed(e.to_string()))?;
    let listen = TcpListener::bind("127.0.0.1:0").await?;
    let at = format!("http://{}", listen.local_addr()?);
    tokio::spawn(async move { axum::serve(listen, Router::new().fallback(models).with_state(client)).await });
    Ok(at)
}

#[derive(Clone, Copy, PartialEq)]
enum Is {
    Open,
    Cut,
}

/// The first computer's address to the rental.
const COMPUTER: &str = "127.0.0.2";

/// The first computer vanishes, or is there again: not a packet of its connections to the rental arrives any more, nor an answer to it. They
/// are sent: one dropped before that isn't sent for Linux, which then counts otherwise. False: this isn't a computer whose packets may be dropped.
fn vanishes(gone: bool) -> bool {
    let rule = |does: &str, way: &str| Command::new("sudo").args(["-n", "iptables", does, "INPUT", "-i", "lo", "-p", "tcp", way, COMPUTER, "-j", "DROP"])
        .output().is_ok_and(|ran| ran.status.success());
    let both = |does: &str| ["-s", "-d"].map(|way| rule(does, way)) == [true; 2];
    if std::env::var_os("COZY_JOURNEY_PACKETS").is_none() { return false; }
    let done = both(if gone { "-I" } else { "-D" });
    // One of the two alone would stay for the rest of the journey.
    if gone && !done { both("-D"); }
    done
}

/// The way to the rental at `to`.
struct Way {
    address: String,
    is: watch::Sender<Is>,
    sent: Arc<AtomicU64>,
}

impl Way {
    async fn to(to: SocketAddr) -> Result<Self, JourneyError> {
        let listen = TcpListener::bind("127.0.0.1:0").await?;
        let (address, (is, sees), sent) = (listen.local_addr()?.to_string(), watch::channel(Is::Open), Arc::new(AtomicU64::new(0)));
        let count = sent.clone();
        tokio::spawn(async move {
            while let Ok((near, _)) = listen.accept().await {
                let (mut sees, count) = (sees.clone(), count.clone());
                tokio::spawn(async move {
                    if *sees.borrow() == Is::Cut { return; }
                    let Ok(socket) = TcpSocket::new_v4().and_then(|socket| socket.bind(SocketAddr::from((COMPUTER.parse::<Ipv4Addr>().expect("an address"), 0))).map(|()| socket)) else { return };
                    let Ok(far) = socket.connect(to).await else { return };
                    let ((from_near, to_near), (from_far, to_far)) = (near.into_split(), far.into_split());
                    let (up, down) = (pump(from_near, to_far, Some(count)), pump(from_far, to_near, None));
                    tokio::select! {
                        _ = async { tokio::join!(up, down) } => {}
                        _ = sees.wait_for(|is| *is == Is::Cut) => {}
                    }
                });
            }
        });
        Ok(Self { address, is, sent })
    }

    fn becomes(&self, is: Is) {
        self.is.send_replace(is);
    }

    fn sent(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }
}

async fn pump(mut from: tokio::net::tcp::OwnedReadHalf, mut to: tokio::net::tcp::OwnedWriteHalf, count: Option<Arc<AtomicU64>>) {
    let mut part = vec![0; 64 << 10];
    while let Ok(n @ 1..) = from.read(&mut part).await {
        if to.write_all(&part[..n]).await.is_err() { return; }
        if let Some(count) = &count { count.fetch_add(n as u64, Ordering::Relaxed); }
    }
    let _ = to.shutdown().await;
}

/// Sets who may use `path`, where a file says that.
pub(super) fn permits(path: &Path, mode: u32) -> std::io::Result<()> {
    #[cfg(unix)]
    std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(mode))?;
    #[cfg(not(unix))]
    let _ = (path, mode);
    Ok(())
}

pub(super) fn has_card() -> bool {
    Path::new("/dev/nvidiactl").exists()
}

pub(super) fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}

/// Waits up to `most` for `holds`: how long it took.
pub(super) fn within(most: Duration, what: &str, mut holds: impl FnMut() -> Result<bool, JourneyError>) -> Result<u64, JourneyError> {
    let began = Instant::now();
    while !holds()? {
        if began.elapsed() > most { return Err(failed(format!("{what} didn't come within {} s", most.as_secs()))); }
        std::thread::sleep(Duration::from_millis(300));
    }
    Ok(began.elapsed().as_secs())
}

/// Before the card is used: on a computer that others use too, whoever started this says when, by taking the file `turn` away.
pub(super) fn turn(config: &HarnessConfig) -> Result<(), JourneyError> {
    if std::env::var_os("COZY_JOURNEY_TURNS").is_none() { return Ok(()); }
    let turn = config.artifacts_dir.join("turn");
    std::fs::write(&turn, "")?;
    while turn.exists() { std::thread::sleep(Duration::from_millis(500)); }
    Ok(())
}

pub(super) fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |now| now.as_millis() as i64)
}

/// A picture of some megabytes that's like no other, and a small one if not `large`.
pub(super) fn picture(at: &Path, seed: u32, large: bool) -> Result<(), JourneyError> {
    let (size, noise) = if large { (1536, 60) } else { (512, 20) };
    let source = format!("color=c=0x336699:s={size}x{size}:d=1:r=1,drawbox=x=iw/4:y=ih/4:w=iw/2:h=ih/2:c=0xcc4422:t=fill,noise=alls={noise}:allf=u:all_seed={seed}");
    let made = Command::new("ffmpeg").args(["-y", "-v", "error", "-f", "lavfi", "-i", &source, "-frames:v", "1"]).arg(at).output()?;
    match made.status.success() {
        true => Ok(()),
        false => Err(failed(String::from_utf8_lossy(&made.stderr).into_owned())),
    }
}

/// Which of `words` lie where below `root`: each file is read once.
fn found_in(root: &Path, words: &[(String, Vec<u8>)]) -> Result<Vec<String>, JourneyError> {
    let words: Vec<_> = words.iter().map(|(what, bytes)| (what, memchr::memmem::Finder::new(bytes))).collect();
    let (mut folders, mut found) = (vec![root.to_owned()], vec![]);
    while let Some(folder) = folders.pop() {
        // What went meanwhile holds nothing any more.
        let entries = match std::fs::read_dir(&folder) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && folder != root => continue,
            entries => entries?,
        };
        for entry in entries.flatten() {
            let (path, Ok(kind)) = (entry.path(), entry.file_type()) else { continue };
            if kind.is_dir() {
                folders.push(path);
            } else if kind.is_file() {
                let Ok(bytes) = std::fs::read(&path) else { continue };
                found.extend(words.iter().filter(|(_, word)| word.find(&bytes).is_some()).map(|(what, _)| format!("{what}: {}", path.display())));
            }
        }
    }
    Ok(found)
}

fn pin(certificate: &str) -> Result<Vec<u8>, JourneyError> {
    let raw: String = certificate.lines().skip(1).take_while(|line| !line.starts_with("---")).collect();
    Ok(Sha256::digest(STANDARD.decode(raw).map_err(|e| failed(e.to_string()))?).to_vec())
}

fn records(home: &IsolatedHome) -> Result<rusqlite::Connection, JourneyError> {
    let records = rusqlite::Connection::open(home.path().join(".cozy/calcifer/state.db")).map_err(|e| failed(e.to_string()))?;
    records.busy_timeout(Duration::from_secs(10)).map_err(|e| failed(e.to_string()))?;
    Ok(records)
}

fn owner(home: &IsolatedHome) -> Result<api::machine::capability::MlDsa65Keypair, JourneyError> {
    let pem = std::fs::read_to_string(home.path().join(".cozy/keys/owner.pem")).map_err(|e| failed(format!("the computer's key: {e}")))?;
    api::machine::capability::MlDsa65Keypair::from_pkcs8_pem(&pem).map_err(|e| failed(e.to_string()))
}

fn knows(home: &IsolatedHome, name: &str, address: &str, pin: &[u8]) -> Result<(), JourneyError> {
    records(home)?.execute(
        "INSERT INTO machines (name, kind, hub, rental_id, worker_id, address, pin, key, state, served, created_at, addresses)
         VALUES (?1, 'rental', 'https://hub.invalid', 'r-' || ?1, 'w-journey', ?2, ?3, ?4, 'ready', 1, 0, ?5)",
        (name, address, pin, home.path().join(".cozy/keys/owner.pem").to_string_lossy(), json!([address]).to_string()),
    ).map_err(|e| failed(format!("adding the rental: {e}")))?;
    Ok(())
}

/// The rental at the same address, with another certificate, as its Hub would say.
fn is_now(homes: &[&IsolatedHome], certificate: &str) -> Result<(), JourneyError> {
    for home in homes {
        records(home)?.execute("UPDATE machines SET pin = ?2 WHERE name = ?1", (RENTAL, pin(certificate)?)).map_err(|e| failed(e.to_string()))?;
    }
    Ok(())
}

impl User<'_> {
    /// The picture `from`, made anew on the rental: without its background if that has a card.
    fn makes(&self, from: &Path, mode: &str, more: &[&str]) -> Result<(), JourneyError> {
        let (function, given, file) = match has_card() {
            true => ("birefnet/remove_background".to_owned(), format!("output_mode={mode}"), format!("image={}", from.display())),
            false => (format!("./paint-{}/paint", self.package), format!("input={} {mode}", self.marker), format!("file={}", from.display())),
        };
        self.runner.run_ok("a picture on the rental", &[&["run", &function, &given, "--file", &file, "--on", self.on, "--json"], more].concat(), &self.folder).map(drop)
    }

    /// A package that calls another, which this computer installed: it comes to the rental with the run, as there's no Hub to ask.
    async fn has_one_that_calls(&self) -> Result<(), JourneyError> {
        self.package_with(include_str!("echo.wat"), &[("answer", "input", "str")], "[functions.tool]\nlabel = \"Answer\"\nnamed = \"answer\"\n")?;
        let called = format!("journeys/answer-{}", self.package);
        let module = self.folder.join(format!("answer-{}/module.wasm", self.package));
        let (at, token) = calcifer(self.runner)?;
        let asked = http_client()?.post(format!("{at}/v1/packages/install")).bearer_auth(&token).json(&json!({"package": called, "path": module}));
        let answer = asked.send().await.map_err(|e| failed(e.to_string()))?;
        if !answer.status().is_success() {
            return Err(failed(format!("installing {called}: {}", answer.text().await.unwrap_or_default())));
        }
        let target = format!("{called}/answer");
        let module = include_str!("asks.wat").replace("@LENGTH@", &target.len().to_string()).replace("@TARGET@", &target);
        self.package_with(&module, &[("asks", "input", "str")], &format!("[[calls]]\npackage = \"{called}\"\nfunction = \"answer\"\n"))
    }

    fn calls(&self, words: &str) -> Result<(), JourneyError> {
        let said = format!("{} {words}", self.marker);
        let run = self.cozy(&["run", &format!("./asks-{}/asks", self.package), &format!("input={said}"), "--on", self.on])?;
        match run["run"]["result"].to_string().contains(&said) {
            true => Ok(()),
            false => Err(failed(format!("the package that was called didn't answer: {run}"))),
        }
    }

    /// A preview of a run on the rental comes as a page asks for it, and is this project's.
    pub(super) async fn previewed(&self) -> Result<(), JourneyError> {
        self.package(include_str!("draw.wat"), &[("draw", "input", "str")])?;
        let name = self.send(&format!("./draw-{}/draw", self.package), &format!("input={} shown", self.marker), &[])?;
        let (at, token) = calcifer(self.runner)?;
        let (client, began) = (http_client()?, Instant::now());
        loop {
            let run = self.rows()?.into_iter().find(|run| run["name"] == *name).ok_or_else(|| failed("the run isn't listed"))?;
            let ask = client.get(format!("{at}/v1/projects/{}/runs/{}/preview", self.id, text(&run["id"]))).bearer_auth(&token);
            let answer = ask.send().await.map_err(|e| failed(e.to_string()))?;
            let status = answer.status();
            let shown = answer.bytes().await.map_err(|e| failed(e.to_string()))?;
            if status == StatusCode::OK && shown.windows(self.marker.len()).any(|part| part == self.marker.as_bytes()) { break; }
            if status != StatusCode::NO_CONTENT || began.elapsed() > Duration::from_secs(60) {
                return Err(failed(format!("no preview of its own: {status}, {} B, {run}", shown.len())));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        self.cozy(&["run", "cancel", &name])?;
        within(Duration::from_secs(60), "the end of the run with a preview", || Ok(self.rows()?.iter().any(|run| run["name"] == *name && run["status"] == "canceled"))).map(drop)
    }

    fn rows(&self) -> Result<Vec<Value>, JourneyError> {
        Ok(self.cozy(&["run", "ls"])?["runs"].as_array().cloned().unwrap_or_default())
    }
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let hub = hub().await?;
    let settings = format!("hub_url = \"{hub}\"\n");
    // Each with its key from the start.
    let computer = || IsolatedHome::start_prepared(&config.cozy_bin, Some(&settings), |root| {
        let key = api::machine::capability::MlDsa65Keypair::generate().and_then(|key| key.to_pkcs8_pem()).map_err(|e| failed(e.to_string()))?;
        let keys = root.join(".cozy/keys");
        std::fs::create_dir_all(&keys)?;
        permits(&keys, 0o700)?;
        std::fs::write(keys.join("owner.pem"), key.as_bytes())?;
        Ok(permits(&keys.join("owner.pem"), 0o600)?)
    });
    let (home, second) = (computer()?, computer()?);
    let (runner, looks) = (runner.at(home.env()), runner.at(second.env()));
    let at = match std::env::var_os("COZY_JOURNEY_VOLUME") {
        Some(volume) => PathBuf::from(volume).join("rental"),
        None => home.path().join("rental"),
    };
    std::fs::create_dir(&at).map_err(|e| failed(format!("{}: {e}", at.display())))?;
    let runs_programs = {
        let program = at.join("program");
        std::fs::copy("/bin/true", &program)?;
        let runs = Command::new(&program).status().is_ok_and(|ran| ran.success());
        std::fs::remove_file(program)?;
        runs
    };

    // The rental, told who it is, and that both computers may use it.
    Rental::prepare(&at, &owner(&home)?)?;
    let keys = [&home, &second].into_iter().map(|home| Ok(URL_SAFE_NO_PAD.encode(owner(home)?.verifying_key().as_bytes()))).collect::<Result<Vec<_>, JourneyError>>()?;
    std::fs::write(at.join("root/var/lib/cozy/machine/lease.json"), json!({"keys": keys}).to_string())?;
    std::fs::write(at.join(".cozy/config.toml"), format!("local_origins = [\"{hub}\"]\n[machine]\nroot = \"{}\"\n", at.join("root").display()))?;
    let identity = |name: &str| -> Result<String, JourneyError> {
        let file = home.path().join(name);
        std::fs::write(&file, json!({"seed": STANDARD.encode(Sha256::digest(random_hex(32)))}).to_string())?;
        Ok(file.to_string_lossy().into_owned())
    };
    let own = identity("identity.json")?;
    let flags = |identity: &str| ["--fixed-build", "--identity", identity].map(str::to_owned).to_vec();
    let driver = match has_card() {
        true => "/usr/lib/x86_64-linux-gnu".into(),
        false => {
            let driver = home.path().join("driver");
            card(&driver)?;
            driver
        }
    };
    let mut rental = Rental { cozy: &config.cozy_bin, at: &at, driver, port: free_loopback_port()?.to_string(), flags: flags(&own), engine: None };
    rental.start()?;
    let (certificate, direct) = (rental.certificate()?, format!("127.0.0.1:{}", rental.port));
    let way = Way::to(direct.parse().map_err(|_| failed("the rental's address"))?).await?;
    knows(&home, RENTAL, &way.address, &pin(&certificate)?)?;
    knows(&second, RENTAL, &direct, &pin(&certificate)?)?;
    let status = |of: &CozyRunner, home: &IsolatedHome| of.run_json("machine show", &["machine", "show", RENTAL, "--json"], home.path()).map(|shown| shown["status"].clone());
    within(Duration::from_secs(180), "the rental, ready with its card", || Ok(status(&runner, &home)?["gpus"].as_array().is_some_and(|cards| !cards.is_empty()) && status(&looks, &second)?.is_object()))?;
    let its_card = status(&runner, &home)?["gpus"][0].clone();
    let closed = || status(&looks, &second).map(|status| status["locked_projects"].as_u64().unwrap_or(0));

    // An ordinary project, and an encrypted one.
    let mut plain = ScratchProject::allocate("j10_plain", home.env(), config.keep_on_failure)?;
    let mut secret = ScratchProject::allocate("j10_encrypted", home.env(), config.keep_on_failure)?;
    let bare = runner.run_json("new, ordinary", &["new", &plain.path.to_string_lossy(), "--unencrypted", "--no-open", "--json"], home.path())?;
    let user = |kind: &str, id: &Value, folder: PathBuf| {
        let marker = format!("{kind}{}", random_hex(12));
        User { runner: &runner, id: text(&id["id"]), folder, files: marker.clone(), package: format!("q{}", random_hex(12)), marker, on: RENTAL }
    };
    let mut users = vec![user("p", &bare, plain.path.clone())];
    if Path::new("/dev/fuse").exists() {
        let pass = secret.write_support_file("pass.txt", &random_hex(16))?;
        let made = runner.run_json("new, encrypted", &["new", &secret.path.to_string_lossy(), "--passphrase-file", &pass.to_string_lossy(), "--no-open", "--json"], home.path())?;
        users.push(user("e", &made, PathBuf::from(text(&made["view"]))));
    }
    let all = users.len() as u64;

    // Each runs a package of its own, and has a background taken away.
    let out = |user: &User, name: &str| config.artifacts_dir.join(format!("{}-{name}", &user.marker[..1]));
    let mut began = vec![];
    for (n, user) in users.iter().enumerate() {
        user.packages()?;
        if !user.run(&format!("./echo-{}/echo", user.package), &format!("input={} input", user.marker), &[])? {
            return Err(failed("a package's run failed on the rental"));
        }
        let (file, before) = (user.folder.join(format!("{}.png", user.marker)), way.sent());
        picture(&file, n as u32 + 1, true)?;
        let to = out(user, "white");
        turn(config)?;
        user.makes(&file, "white", &["-o", &to.to_string_lossy()])?;
        let (size, sent) = (std::fs::metadata(&file)?.len(), way.sent() - before);
        if sent < size { return Err(failed(format!("{sent} B went to the rental for a file of {size} B: the count is wrong"))); }
        std::fs::copy(&file, to.join("given.png"))?;
        user.previewed().await?;
        user.has_one_that_calls().await?;
        user.calls("asked")?;
        began.push(json!({"file": size, "sent": sent, "preview": true}));
    }

    // Its kernels, NVIDIA's libraries and FFmpeg are the ones it was started with: none lies in its home.
    let (mut folders, mut own_programs) = (vec![at.clone()], vec![]);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder)?.flatten() {
            let (path, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
            match entry.file_type()?.is_dir() {
                true => folders.push(path),
                false if ["libstrassen", "libcudnn", "libcublas", "libnvrtc", "ffmpeg"].iter().any(|kind| name.starts_with(kind)) => own_programs.push(path),
                false => {}
            }
        }
    }
    if !own_programs.is_empty() { return Err(failed(format!("the rental has programs in its home: {own_programs:?}"))); }

    // What lies in the rental's folders of them: nothing of either's content, nor the ordinary one's secret.
    let kept: String = rusqlite::Connection::open(plain.path.join("project.db"))
        .and_then(|db| db.query_row("SELECT value FROM meta WHERE key = 'store_secret'", [], |row| row.get(0))).map_err(|e| failed(format!("the ordinary project's secret: {e}")))?;
    let kept = kept.rsplit(' ').next().unwrap_or_default().to_owned();
    let mut searched = vec![];
    let mut clean = |when: &str| -> Result<(), JourneyError> {
        let encrypted = users.get(1).into_iter().flat_map(|user| [("the encrypted project's", &user.marker), ("the encrypted project's package", &user.package)]);
        let mut words = vec![("the secret's bytes".to_owned(), hex::decode(&kept).unwrap_or_default())];
        for (whose, word) in [("the ordinary project's", &users[0].marker), ("the secret", &kept)].into_iter().chain(encrypted) {
            words.extend(spelled(word).into_iter().map(|(form, bytes)| (format!("{whose} as {form}"), bytes)));
        }
        for user in &users {
            let mut files = vec![user.folder.join(format!("{}.png", user.marker))];
            files.extend(std::fs::read_dir(out(user, "white"))?.flatten().map(|file| file.path()).filter(|file| file.metadata().is_ok_and(|file| file.len() > 200)));
            for file in files {
                let bytes = std::fs::read(&file)?;
                words.push((format!("a piece of {}", file.display()), bytes[bytes.len() / 2..][..48].to_vec()));
            }
        }
        let mut found = found_in(&at, &words)?;
        found.sort();
        found.dedup();
        match found.is_empty() {
            true => { eprintln!("    {when}: nothing found"); searched.push(when.to_owned()); Ok(()) }
            false => Err(failed(format!("{when}, the rental's folders have: {found:#?}"))),
        }
    };
    if users.iter().any(|user| scan_dir_for_plaintext(&user.folder, user.marker.as_bytes()).is_ok_and(|found| found.is_empty())) {
        return Err(failed("a project's own folder doesn't have its word: the search proves nothing"));
    }
    // The search finds what's there.
    let control = at.join("control");
    std::fs::write(&control, format!("so {} on", users[0].marker))?;
    if found_in(&at, &[("a word".to_owned(), users[0].marker.clone().into_bytes())])?.len() != 1 { return Err(failed("the search doesn't find a word that's there")); }
    std::fs::remove_file(control)?;
    clean("after the first pictures")?;

    // Each project does something there, so that it's open: how often that took. What was opened before the computer's status stream began closes
    // with that, and its next use opens it again.
    let opens = || -> Result<u32, JourneyError> {
        let mut uses = 0;
        within(Duration::from_secs(60), "the projects, open there", || {
            uses += 1;
            for user in &users {
                if !user.run(&format!("./echo-{}/echo", user.package), &format!("input={} {}", user.marker, random_hex(4)), &[])? {
                    return Err(failed("a package's run failed on the rental"));
                }
            }
            std::thread::sleep(Duration::from_secs(2));
            Ok(closed()? == 0)
        })?;
        Ok(uses)
    };

    // The computer is cut off while pictures are made. The one that's made is finished, the projects close, and the line waits.
    turn(config)?;
    way.becomes(Is::Cut);
    rental.kill();
    // It starts after a long pause on another host, with all of its folders: it had let itself go as nobody used it, and had another card.
    let (state, facts) = (at.join("root/var/lib/cozy/machine/idle.json"), at.join("root/run/cozy/bootstrap/readiness.json"));
    std::fs::write(&state, json!({"idle_since_ms": 1, "last_job_ended_ms": 1, "released": true}).to_string())?;
    let mut said: Value = serde_json::from_slice(&std::fs::read(&facts)?).map_err(|e| failed(format!("{}: {e}", facts.display())))?;
    *said.pointer_mut("/runtime_gpus/0/device_uuid").ok_or_else(|| failed("no card in the readiness facts"))? = "GPU-of-another-host".into();
    std::fs::remove_file(&facts)?;
    std::fs::write(&facts, said.to_string())?;
    rental.start()?;
    // Seen by the second computer, so that what it says of them from now on is of this engine.
    within(Duration::from_secs(120), "the rental, started anew", || Ok(closed()? == all))?;
    way.becomes(Is::Open);
    let mut uses = vec![opens()?];
    if std::fs::read_to_string(&facts)?.contains("GPU-of-another-host") { return Err(failed("it goes on naming the card it had before")); }
    // A package's picture is made at once, so without a card there's no line.
    let line: Vec<_> = (0..if has_card() { 4 } else { 0 }).map(|n| {
        let user = &users[n % users.len()];
        let file = user.folder.join(format!("{}-{n}.png", user.marker));
        picture(&file, 10 + n as u32, false)?;
        user.makes(&file, "mask", &["--detach"]).map(|_| ())
    }).collect::<Result<_, JourneyError>>()?;
    let at_work = || -> Result<Vec<Value>, JourneyError> { Ok(users.iter().map(|user| user.rows()).collect::<Result<Vec<_>, _>>()?.concat().into_iter().filter(|run| matches!(run["status"].as_str(), Some("queued" | "in_progress"))).collect()) };
    let is_made = || -> Result<bool, JourneyError> { Ok(line.is_empty() || at_work()?.iter().any(|run| !run["started_at_ms"].is_null())) };
    within(Duration::from_secs(120), "a picture that's being made", is_made)?;
    let before = at_work()?.len();
    way.becomes(Is::Cut);
    let cut_at = now_ms();
    let closes_after_a_cut = within(Duration::from_secs(120), "the projects closed after a cut", || Ok(closed()? == all))?;
    clean("while the computer is gone")?;
    std::thread::sleep(Duration::from_secs(5));
    let back_at = now_ms();
    way.becomes(Is::Open);
    within(Duration::from_secs(180), "the rest of the line", || Ok(at_work()?.is_empty()))?;
    let rows = users.iter().map(|user| user.rows()).collect::<Result<Vec<_>, _>>()?.concat();
    if let Some(bad) = rows.iter().find(|run| !matches!(run["status"].as_str(), Some("completed" | "canceled"))) { return Err(failed(format!("a run didn't end well: {bad}"))); }
    let started: Vec<i64> = rows.iter().filter_map(|run| run["started_at_ms"].as_i64()).collect();
    let (meanwhile, afterwards) = (started.iter().filter(|at| (cut_at + 1000..back_at).contains(*at)).count(), started.iter().filter(|at| **at >= back_at).count());

    // The computer vanishes without a word, for a while and for longer.
    uses.push(opens()?);
    let gaps = match std::env::var_os("COZY_JOURNEY_PACKETS") {
        Some(_) => Some(gaps::run(config, &home, &hub, &rental.driver, &users, &closed).await?),
        None => None,
    };

    // The rental starts on the same volume as a container does, with a `/run` of its own, and so with another certificate of the same key. It's
    // closed until the projects open it, and nothing they gave it goes there again.
    way.becomes(Is::Cut);
    rental.kill();
    clean("after the engine was killed")?;
    let run = at.join("root/run");
    std::fs::remove_dir_all(&run)?;
    rental.start()?;
    let renewed = rental.certificate()?;
    if renewed == certificate { return Err(failed("its certificate should be a new one")); }
    is_now(&[&home, &second], &renewed)?;
    within(Duration::from_secs(120), "the rental again", || Ok(closed()? == all))?;
    way.becomes(Is::Open);
    let mut again = vec![];
    for user in &users {
        turn(config)?;
        let (file, before) = (user.folder.join(format!("{}.png", user.marker)), way.sent());
        user.makes(&file, "rgba", &["-o", &out(user, "rgba").to_string_lossy()])?;
        let (size, sent) = (std::fs::metadata(&file)?.len(), way.sent() - before);
        if sent > size / 4 { return Err(failed(format!("{sent} B went to the rental again for a file of {size} B it had"))); }
        // Neither package is there any more: both come from what the project kept, or with the run.
        user.calls("asked again")?;
        again.push(json!({"file": size, "sent": sent}));
    }
    clean("after a new start")?;

    // Nobody uses it for long, and no Hub answers: it leaves by itself, and what the projects have there stays. The computer that's
    // connected takes that for sleep, not for the rental's end, so its next runs go there.
    rental.kill();
    let settings = std::fs::read_to_string(at.join(".cozy/config.toml"))?;
    std::fs::write(at.join(".cozy/config.toml"), format!("dev = true\n{settings}idle_seconds = 20\n"))?;
    rental.start()?;
    let leaves_after = within(Duration::from_secs(180), "the end of a rental that nobody uses", || Ok(match &mut rental.engine {
        Some(engine) => engine.try_wait()?.is_some(),
        None => true,
    }))?;
    std::fs::write(at.join(".cozy/config.toml"), settings)?;
    way.becomes(Is::Cut);
    rental.kill();
    rental.start()?;
    within(Duration::from_secs(120), "the rental after it left", || Ok(closed()? == all))?;
    way.becomes(Is::Open);
    for user in &users {
        turn(config)?;
        let (file, before) = (user.folder.join(format!("{}.png", user.marker)), way.sent());
        user.makes(&file, "white", &["-o", &out(user, "left").to_string_lossy()])?;
        let (size, sent) = (std::fs::metadata(&file)?.len(), way.sent() - before);
        if sent > size / 4 { return Err(failed(format!("{sent} B went to the rental for a file of {size} B it had before it left"))); }
    }
    clean("after it left by itself")?;

    // Nothing that it runs lies in its folders: not even an ordinary project's own package, though it ran here.
    let packages = scan_dir_for_plaintext(&at, users[0].package.as_bytes())?;
    let mut folders = vec![at.clone()];
    while let Some(folder) = folders.pop() {
        for path in std::fs::read_dir(&folder)?.flatten().map(|entry| entry.path()).filter(|path| path.is_dir() && !path.is_symlink()) {
            if path.ends_with("generations") || ["kernels", "home", "jit"].iter().any(|made| path.ends_with(Path::new("gpu").join(made))) { return Err(failed(format!("what it runs lies in {}", path.display()))); }
            folders.push(path);
        }
    }
    if !packages.is_empty() { return Err(failed(format!("an ordinary project's package lies in {packages:#?}"))); }

    // Another machine in its place is refused.
    let sent = way.sent();
    rental.kill();
    std::fs::remove_dir_all(&run)?;
    rental.flags = flags(&identity("another.json")?);
    rental.start()?;
    is_now(&[&home], &rental.certificate()?)?;
    let asked = runner.run_raw("another machine", &["run", &format!("./echo-{}/echo", users[0].package), "input=x", "--on", RENTAL, "--detach", "--json"], &users[0].folder)?;
    let mut said = format!("{}{}", asked.stdout, asked.stderr);
    let refuses = |said: &str| said.contains("another_machine") || said.contains("isn't the machine you rented");
    let _ = within(Duration::from_secs(60), "a refusal", || {
        if !refuses(&said) { said = runner.run_raw("what became of it", &["run", "ls", "--json"], &users[0].folder)?.stdout + &runner.run_raw("the machine", &["machine", "show", RENTAL, "--json"], &users[0].folder)?.stdout; }
        Ok(refuses(&said))
    });
    if !refuses(&said) { return Err(failed(format!("another machine should be refused: {said}"))); }

    secret.mark_succeeded();
    plain.mark_succeeded();
    Ok(json!({
        "card": its_card, "volume_runs_programs": runs_programs, "searched": searched, "first": began, "after_a_new_start": again, "projects": all, "line": line.len(), "uses_until_open": uses, "unfinished_at_the_cut": before,
        "began_while_cut_off": meanwhile, "began_afterwards": afterwards, "closed_after_a_cut_s": closes_after_a_cut, "gaps": gaps, "left_unused_after_s": leaves_after,
        "sent_to_another_machine": way.sent() - sent,
    }))
}
