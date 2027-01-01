//! J1 (`cpu`) — Encrypted Project Lifecycle & Vault Recovery.
//!
//! Exercises 100% real encrypted `project.db` + FUSE/view mount + Calcifer vault endpoints:
//! 1. Non-interactive `cozy new` without credential refuses with `vault_credential`.
//! 2. `--recovery-out` inside the project directory is refused.
//! 3. `cozy new` encrypted creates project + `cozy1...` recovery secret file outside project, its vault's configuration on the disk.
//! 4. `cozy status --json` and `cozy vault status --json` confirm unlocked encrypted vault.
//! 5. Applies a plaintext canary text node into the encrypted project.
//! 6. `cozy lock` unmounts view, enforces `project_locked` on reads, and leaves zero canary plaintext: neither in the project's folder, open or
//!    locked, nor where the view was. Open or locked, this computer's index has only its folder.
//! 7. Wrong passphrase fails with `vault_unlock_failed`.
//! 8. Unlock via passphrase restores readable access. Unlocked again or given another key while it's open, it keeps the times it was opened
//!    with; opened out of a lock, it has the usual ones.
//! 9. Lock + unlock via `cozy1...` recovery secret restores readable access.
//! 10. Passphrase rotation (`cozy vault passphrase`) invalidates old passphrase and unlocks with new one.
//! 11. `cozy open --json` returns a live HTTP 200 `/p/<code>` URL.
//! 12. A run that needs no GPU (`echo.wat`): locked right after it, nothing it said is on disk, and it reads the same once unlocked.
//! 13. Locked with a run still going: the lock ends the run, and the project runs again.
//! 14. The power goes in the middle of its last save: the project opens with every save before it, and says what happened (Linux).
//! 15. A project full of pictures is encrypted while their thumbnails are drawn: all of them end up in its store, and only there.
//! 16. A project with runs, pieces of a film and a cut is encrypted: nothing of its words or its media lies outside its store on this computer.
//! 17. A project is encrypted while a large picture of it is cropped: nothing of the crop lies outside its store.
use serde_json::{Value, json};

use crate::harness::{
    CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, http_client, parse_last_json, random_hex,
    refusal_code, scan_dir_for_plaintext, scan_ended_view,
};

/// All that a log says of it: what was found is looked at where the journey is run by hand.
const STORE_FAILED: &str = "the store's check failed";

const ECHO_TOML: &str = r#"[package]
name = "journeys/echo"
version = "0.1.0"
summary = "Answers its request"

[[functions]]
name = "echo"
accelerator = false
[functions.request]
fields = [{ name = "input", type = "str", wire = "required" }]
[functions.result]
fields = [{ name = "input", type = "str" }]
"#;

/// The index of projects on this computer has the folder of the encrypted one `named` so, and nothing else of it. Looked at in a home of
/// the journey's own only.
fn only_its_folder_in_the_index(runner: &CozyRunner, project: &std::path::Path, named: &[&str], when: &str) -> Result<(), JourneyError> {
    let Some(home) = &runner.env().isolated_root else {
        return Ok(());
    };
    let index = home.join(".cozy/calcifer");
    let folder = project.to_string_lossy();
    if scan_dir_for_plaintext(&index, folder.as_bytes())?.is_empty() {
        return Err(JourneyError::Assertion(format!("the index doesn't know the {when} project's folder")));
    }
    for name in named {
        let found: Vec<_> = scan_dir_for_plaintext(&index, name.as_bytes())?
            .into_iter()
            .filter(|file| file.file_name().is_some_and(|file| file.to_string_lossy().starts_with("state.db")))
            .collect();
        if !found.is_empty() {
            return Err(JourneyError::Assertion(format!("the index names the {when} project: {found:?}")));
        }
    }
    Ok(())
}

/// Without securefs's configuration nothing opens a project, and securefs never flushes it (cl-1531). The kernel says whether it has
/// given a file its place on the disk yet; None where nothing can ask it.
fn config_on_disk(project: &std::path::Path) -> Result<Option<bool>, JourneyError> {
    if !cfg!(target_os = "linux") {
        return Ok(None);
    }
    let config = project.join("project.vault.data/.config.pb");
    std::fs::metadata(&config)?;
    let Ok(asked) = std::process::Command::new("filefrag")
        .arg("-v")
        .arg(&config)
        .output()
    else {
        return Ok(None);
    };
    let said = String::from_utf8_lossy(&asked.stdout);
    if said.contains("delalloc") {
        return Err(JourneyError::Assertion(format!(
            "`cozy new` was done before the vault's configuration was on the disk: {said}"
        )));
    }
    Ok(asked.status.success().then_some(true))
}

/// Where the log of the open database in `view` ends, by the index that SQLite keeps beside it.
fn log_end(view: &std::path::Path) -> Result<u64, JourneyError> {
    let index = std::fs::read(view.join("project.db-shm"))?;
    let pages = index.get(16..20).ok_or_else(|| JourneyError::Assertion("the log has no index".into()))?;
    Ok(32 + u64::from(u32::from_ne_bytes(pages.try_into().expect("four bytes"))) * 4120)
}

/// Where Calcifer listens, and the token it wants.
pub(super) fn calcifer(runner: &CozyRunner) -> Result<(String, String), JourneyError> {
    let dirs = match &runner.env().isolated_root {
        Some(home) => vec![home.join(".cozy/run")],
        None => [("XDG_RUNTIME_DIR", "cozy"), ("HOME", ".cozy/run")]
            .into_iter()
            .filter_map(|(key, below)| Some(std::path::PathBuf::from(std::env::var_os(key)?).join(below)))
            .collect(),
    };
    let record = dirs.iter().find_map(|dir| std::fs::read(dir.join("calcifer.lock.holder")).ok());
    let holder: Value = serde_json::from_slice(&record.ok_or_else(|| JourneyError::Assertion("no Calcifer says where it listens".into()))?)?;
    let said = |key: &str| holder[key].as_str().unwrap_or_default().to_owned();
    Ok((format!("http://{}", said("address")), said("token")))
}

/// Shows the project `id` as a page does, so that it stays open as long as the answer is there. Its last close empties its log.
pub(super) async fn as_a_page(runner: &CozyRunner, id: &str) -> Result<reqwest::Response, JourneyError> {
    let failed = |e: reqwest::Error| JourneyError::Assertion(format!("a page's stream failed: {e}"));
    let (calcifer, token) = calcifer(runner)?;
    let client = http_client()?;
    let events = format!("{calcifer}/v1/events");
    let mut page = client.get(&events).bearer_auth(&token).header("Accept", "text/event-stream").send().await.map_err(failed)?;
    let mut said = String::new();
    let stream = loop {
        if let Some((_, rest)) = said.split_once("\"stream\":\"")
            && let Some((stream, _)) = rest.split_once('"')
        {
            break stream.to_owned();
        }
        let some = page.chunk().await.map_err(failed)?;
        said += &String::from_utf8_lossy(&some.ok_or_else(|| JourneyError::Assertion(format!("a page's stream ended: {said}")))?);
    };
    let shown = client.put(format!("{events}/{stream}")).bearer_auth(&token).json(&json!({"projects": [id], "machines": false, "gpus": false}));
    let held: Value = shown.send().await.map_err(failed)?.json().await.map_err(failed)?;
    if held["held"][0] != id {
        return Err(JourneyError::Assertion(format!("the page doesn't hold the project open: {held}")));
    }
    Ok(page)
}

/// Copies the open project's folder to `copy` as it is on the disk now, and damages one block of its last save: a power loss leaves it so.
fn as_a_power_loss_leaves_it(scratch: &ScratchProject, view: &std::path::Path, copy: &std::path::Path) -> Result<(), JourneyError> {
    // The kernel answers from memory for a second how large a mounted file is, and from when.
    let log = || std::fs::metadata(view.join("project.db-wal")).and_then(|log| Ok((log.len(), log.modified()?)));
    let mut shown = log()?;
    loop {
        let before = shown;
        std::thread::sleep(std::time::Duration::from_millis(1500));
        shown = log()?;
        if shown == before {
            break;
        }
    }
    let (size, time) = shown;
    let end = log_end(view)?;
    let copied = std::process::Command::new("cp").arg("-a").args([scratch.path.as_path(), copy]).status()?;
    if !copied.success() || log()? != shown {
        return Err(JourneyError::Assertion("the open project's folder wasn't copied as it was".into()));
    }
    // 16 bytes, then each block of 4 KiB with 28 more. Its name is encrypted too, its time isn't.
    let stored = 16 + size / 4096 * 4124 + if size.is_multiple_of(4096) { 0 } else { size % 4096 + 28 };
    let (mut dirs, mut logs) = (vec![copy.join("project.vault.data")], vec![]);
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir)? {
            let (path, about) = entry.and_then(|entry| Ok((entry.path(), entry.metadata()?)))?;
            if about.is_dir() {
                dirs.push(path);
            } else if about.len() == stored && about.modified()? == time {
                logs.push(path);
            }
        }
    }
    let [stored] = &logs[..] else {
        return Err(JourneyError::Assertion(format!("{} files may be the encrypted log", logs.len())));
    };
    let mut bytes = std::fs::read(stored)?;
    let block = (end - 2 * 4120 - 2060) / 4096;
    let at = (16 + block * 4124 + 100) as usize;
    bytes[at..at + 64].iter_mut().for_each(|byte| *byte ^= 0xff);
    std::fs::write(stored, bytes)?;
    Ok(())
}

/// What lies in `root` outside its encrypted store that starts as a picture or a video does.
fn pictures_outside(root: &std::path::Path) -> Result<Vec<std::path::PathBuf>, JourneyError> {
    let (mut found, mut folders) = (vec![], vec![root.to_path_buf()]);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder)? {
            let (entry, mut head) = (entry?, vec![]);
            if entry.path() == root.join("project.vault.data") { continue; }
            if entry.file_type()?.is_dir() { folders.push(entry.path()); continue; }
            std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(entry.path())?, 12), &mut head)?;
            let is = |at: usize, sign: &[u8]| head.get(at..).is_some_and(|rest| rest.starts_with(sign));
            if is(0, b"\x89PNG") || is(0, b"\xff\xd8\xff") || is(8, b"WEBP") || is(4, b"ftyp") { found.push(entry.path()); }
        }
    }
    Ok(found)
}

/// A project full of pictures is encrypted while Cozy still draws their thumbnails: it goes through, they're drawn inside its store, and none
/// lies outside. A thumbnail that lies there goes as the project is opened, and nothing else does.
async fn encrypted_among_thumbnails(config: &HarnessConfig, runner: &CozyRunner) -> Result<(), JourneyError> {
    const PICTURES: usize = 150;
    let mut scratch = ScratchProject::allocate("j1_pictures", runner.env().clone(), config.keep_on_failure)?;
    let (at, pass) = (scratch.path.to_string_lossy().into_owned(), scratch.write_support_file("pass.txt", &random_hex(16))?.to_string_lossy().into_owned());
    let made = runner.run_json("new, unencrypted", &["new", &at, "--unencrypted", "--no-open", "--json"], &scratch.support_dir)?;
    let id = made["id"].as_str().unwrap_or_default();
    let drawn = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=8000x8000", "-frames:v", "1"]).arg(scratch.support_dir.join("p.png")).status()?;
    if !drawn.success() { return Err(JourneyError::Assertion("ffmpeg made no pictures".into())); }
    // Each is a file of its own by what stands behind its picture: small to copy and long to draw, so they're drawn all through the encryption.
    let picture = std::fs::read(scratch.support_dir.join("p.png"))?;
    for n in 1..=PICTURES { std::fs::write(scratch.support_dir.join(format!("p{n:03}.png")), [&picture[..], format!("{n}").as_bytes()].concat())?; }
    let boxes: String = (1..=PICTURES).map(|n| format!("p{n}:\n  kind: image\n  takes:\n    - file: {}\n", scratch.support_dir.join(format!("p{n:03}.png")).display())).collect();
    runner.run_ok_stdin("bring in many pictures", &["apply", "-f", "-", "--json"], &scratch.path, &boxes)?;
    // A page asks for them all, and two are drawn at a time.
    let ((url, token), http) = (calcifer(runner)?, http_client()?);
    let ask = async |hex: &String| http.get(format!("{url}/v1/projects/{id}/thumbs/{hex}")).bearer_auth(&token).send().await.map(|answer| answer.status()).map_err(|e| JourneyError::Assertion(e.to_string()));
    let hashes = |at: &std::path::Path| -> Result<Vec<_>, JourneyError> { Ok(std::fs::read_dir(at.join("files"))?.flatten().filter_map(|file| file.path().file_stem().map(|hex| hex.to_string_lossy().into_owned())).collect()) };
    for hex in &hashes(&scratch.path)? { ask(hex).await?; }
    let store = scratch.path.join(".thumbs");
    let drawn = || std::fs::read_dir(&store).map_or(0, |all| all.count());
    super::j8_rental_disk::until("the first thumbnail", || Ok(drawn() > 0))?;
    let changed = runner.run_json("encrypt it", &["vault", "encrypt", "--passphrase-file", &pass, "--json"], &scratch.path)?;
    let status = runner.run_json("where it's open", &["vault", "status", "--json"], &scratch.path)?;
    let view = std::path::PathBuf::from(status["view"].as_str().ok_or_else(|| JourneyError::Assertion(format!("no view: {status}, {changed}")))?);
    // Asked for as a page does: what a change of storage cut short is drawn then.
    let pictures = hashes(&view)?;
    if pictures.len() != PICTURES { return Err(JourneyError::Assertion(format!("{} of {PICTURES} pictures are in the encrypted project", pictures.len()))); }
    for hex in &pictures {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
        loop {
            let answer = ask(hex).await?;
            if answer == 200 { break; }
            if answer != 202 || std::time::Instant::now() > until { return Err(JourneyError::Assertion(format!("a thumbnail didn't come: {answer}"))); }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }
    let found = pictures_outside(&scratch.path)?;
    if !found.is_empty() { return Err(JourneyError::Assertion(STORE_FAILED.into())); }

    runner.run_json("lock it", &["lock", "--json"], &scratch.path)?;
    let thumb = format!("{}-512-0.webp", random_hex(32));
    std::fs::create_dir(&store)?;
    for name in [&thumb, "mine.png"] { std::fs::copy(scratch.support_dir.join("p001.png"), store.join(name))?; }
    runner.run_json("open it again", &["vault", "unlock", "--passphrase-file", &pass, "--json"], &scratch.path)?;
    if store.join(&thumb).exists() || !store.join("mine.png").exists() { return Err(JourneyError::Assertion(STORE_FAILED.into())); }
    scratch.mark_succeeded();
    Ok(())
}

/// Every file below `root`, but for what's below one of `but`.
fn files_below(root: &std::path::Path, but: &[&std::path::Path]) -> Vec<std::path::PathBuf> {
    let (mut files, mut folders) = (vec![], vec![root.to_path_buf()]);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten().filter(|entry| !but.contains(&entry.path().as_path())) {
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => folders.push(entry.path()),
                Ok(kind) if kind.is_file() => files.push(entry.path()),
                _ => {}
            }
        }
    }
    files
}

/// A plain project runs packages, cuts a clip and a frame out of a film and renders a cut. Then it's encrypted: no file of this computer's
/// Cozy, and none in its folder outside its store, has its words or a piece of its pictures and films.
fn encrypted_with_its_pieces(config: &HarnessConfig, runner: &CozyRunner) -> Result<(), JourneyError> {
    use super::j8_rental_disk::{NO_HUB, User, card, failed, tool, until};
    let home = IsolatedHome::start_prepared(&config.cozy_bin, Some(NO_HUB), |root| card(&root.join("driver")))?;
    let runner = runner.at(home.env());
    let mut scratch = ScratchProject::allocate("j1_pieces", home.env(), config.keep_on_failure)?;
    let (at, pass) = (scratch.path.to_string_lossy().into_owned(), scratch.write_support_file("pass.txt", &random_hex(16))?.to_string_lossy().into_owned());
    let made = runner.run_json("new, unencrypted, with a home of its own", &["new", &at, "--unencrypted", "--no-open", "--json"], home.path())?;
    let word = format!("w{}", random_hex(12));
    let user = User { runner: &runner, id: made["id"].as_str().unwrap_or_default().to_owned(), folder: scratch.path.clone(), files: word.clone(), package: format!("q{}", random_hex(4)), marker: word.clone(), on: "local" };
    user.begin()?;
    let film = scratch.support_dir.join("film.mp4");
    tool("ffmpeg", &["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=3,noise=alls=30:allf=t", "-f", "lavfi", "-i", "sine=d=3", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac"].map(std::ffi::OsStr::new).into_iter().chain([film.as_os_str()]).collect::<Vec<_>>())?;
    let film = film.display();
    runner.run_ok_stdin("a film, and what's made of it", &["apply", "-f", "-", "--json"], &scratch.path, &format!(
        "film_{word}:\n  kind: video\n  takes:\n    - file: {film}\ncut_{word}:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: \"<film_{word}>\"\n              in: 12\n              out: 60\n"
    ))?;
    // Once the film is measured.
    until("a run that takes a frame of the film", || user.run(&format!("./paint-{}/paint", user.package), &format!("input={word} prompt"), &[&format!("file=<film_{word}:30>")]))?;
    runner.run_ok("render the cut", &["render", &format!("cut_{word}")], &scratch.path)?;

    let store = scratch.path.join("project.vault.data");
    let media = |file: &std::path::Path| {
        let bytes = std::fs::read(file).unwrap_or_default();
        let is = |at: usize, sign: &[u8]| bytes.get(at..).is_some_and(|rest| rest.starts_with(sign));
        (bytes.len() > 400 && (is(0, b"\x89PNG") || is(0, b"\xff\xd8\xff") || is(8, b"WEBP") || is(4, b"ftyp"))).then(|| bytes[bytes.len() / 2..][..32].to_vec())
    };
    let before = files_below(&scratch.path, &[]);
    if !before.iter().any(|file| file.parent().is_some_and(|dir| dir.ends_with(".vault-calcifer/clips"))) {
        return Err(failed("no piece of a film is in the project: the search proves nothing"));
    }
    let wanted: Vec<Vec<u8>> = before.iter().chain(&files_below(home.path(), &[])).filter_map(|file| media(file)).chain([word.clone().into_bytes()]).collect();
    let wanted: Vec<_> = wanted.iter().map(|bytes| memchr::memmem::Finder::new(bytes)).collect();
    // Asked as a render ends, it's refused until that's all over.
    until("the encryption", || runner.run_raw("encrypt it", &["vault", "encrypt", "--passphrase-file", &pass, "--json"], &scratch.path).map(|done| done.exit_code == 0))?;
    let status = runner.run_json("where it's open", &["vault", "status", "--json"], &scratch.path)?;
    let view = std::path::PathBuf::from(status["view"].as_str().ok_or_else(|| failed(format!("no view: {status}")))?);
    let left: Vec<_> = [(home.path(), view.as_path()), (&scratch.path, store.as_path())].into_iter().flat_map(|(root, but)| files_below(root, &[but]))
        .filter(|file| std::fs::read(file).is_ok_and(|bytes| wanted.iter().any(|piece| piece.find(&bytes).is_some()))).collect();
    if !left.is_empty() { return Err(failed(STORE_FAILED)); }
    scratch.mark_succeeded();
    Ok(())
}

/// A large picture's crop outlasts the encryption of its project: it's kept nowhere, or in the project's store.
async fn encrypted_while_cropped(config: &HarnessConfig, runner: &CozyRunner) -> Result<(), JourneyError> {
    let failed = |why: String| JourneyError::Assertion(why);
    let mut scratch = ScratchProject::allocate("j1_crop", runner.env().clone(), config.keep_on_failure)?;
    let (at, pass) = (scratch.path.to_string_lossy().into_owned(), scratch.write_support_file("pass.txt", &random_hex(16))?.to_string_lossy().into_owned());
    let made = runner.run_json("new, unencrypted, for a crop", &["new", &at, "--unencrypted", "--no-open", "--json"], &scratch.support_dir)?;
    let (id, picture) = (made["id"].as_str().unwrap_or_default(), scratch.support_dir.join("large.png"));
    // Small as a file, so the encryption is quick, and long to crop.
    let drawn = std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=14000x14000", "-frames:v", "1"]).arg(&picture).status()?;
    if !drawn.success() { return Err(failed("ffmpeg made no picture".into())); }
    runner.run_ok_stdin("bring in a large picture", &["apply", "-f", "-", "--json"], &scratch.path, &format!("large:\n  kind: image\n  takes:\n    - file: {}\n", picture.display()))?;
    let (url, token) = calcifer(runner)?;
    let client = reqwest::Client::builder().build().map_err(|e| failed(e.to_string()))?;
    let crop = tokio::spawn(client.post(format!("{url}/v1/projects/{id}/assets/large/crop")).bearer_auth(token).json(&json!({"x": 0.0, "y": 0.0, "w": 0.99, "h": 0.99})).send());
    // It's under way once it's been sent.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    if crop.is_finished() { return Err(failed("the crop was over before the encryption: this proves nothing".into())); }
    runner.run_json("encrypt it", &["vault", "encrypt", "--passphrase-file", &pass, "--json"], &scratch.path)?;
    let outlasted = !crop.is_finished();
    let answer = crop.await.map_err(|e| failed(e.to_string()))?.map_err(|e| failed(e.to_string()))?.status();
    let found = pictures_outside(&scratch.path)?;
    if !found.is_empty() { return Err(failed(STORE_FAILED.into())); }
    eprintln!("    the crop outlasted the encryption: {outlasted}, and was answered {answer}");
    scratch.mark_succeeded();
    Ok(())
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    encrypted_among_thumbnails(config, runner).await?;
    encrypted_with_its_pieces(config, runner)?;
    encrypted_while_cropped(config, runner).await?;
    let mut scratch = ScratchProject::allocate("j1_vault", runner.env().clone(), config.keep_on_failure)?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass1_text = format!("cozy-j1-pass1-{}", random_hex(8));
    let pass2_text = format!("cozy-j1-pass2-{}", random_hex(8));
    let wrong_text = format!("cozy-j1-wrong-{}", random_hex(8));
    let canary = format!("COZY_J1_VAULT_PLAINTEXT_CANARY_{}", random_hex(8));

    let pass1 = scratch.write_support_file("pass1.txt", &pass1_text)?;
    let pass2 = scratch.write_support_file("pass2.txt", &pass2_text)?;
    let wrong = scratch.write_support_file("wrong.txt", &wrong_text)?;
    let recovery_out = scratch.fresh_support_path("recovery.txt");

    // 1. Non-interactive `cozy new` without credential must refuse with `vault_credential`.
    let no_cred = runner.run_expect_fail(
        "new without credential refused",
        &["new", &proj_str, "--no-open", "--json"],
        &scratch.support_dir,
    )?;
    if let Some(code) = refusal_code(&no_cred)
        && code != "vault_credential"
    {
        return Err(JourneyError::Assertion(format!(
            "expected vault_credential refusal, got {code}"
        )));
    }

    // 2. `--recovery-out` inside the project directory must be refused.
    let bad_recovery = scratch.path.join("recovery-inside.txt");
    let bad_rec = runner.run_expect_fail(
        "recovery-out inside project refused",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--recovery-out",
            &bad_recovery.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    if scratch.path.exists() {
        return Err(JourneyError::Assertion(format!(
            "refused --recovery-out still created project directory (stderr: {})",
            bad_rec.stderr
        )));
    }

    // 3. Create encrypted project with recovery secret saved outside.
    let created = runner.run_json(
        "create encrypted project",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--recovery-out",
            &recovery_out.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    if created.get("created").and_then(Value::as_bool) != Some(true) {
        return Err(JourneyError::Assertion(format!(
            "expected created=true, got {created}"
        )));
    }
    let on_disk = config_on_disk(&scratch.path)?;
    let code = created
        .get("code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| JourneyError::Assertion(format!("missing project code in {created}")))?
        .to_owned();
    let id = created.get("id").and_then(Value::as_str).ok_or_else(|| JourneyError::Assertion(format!("missing project id in {created}")))?;
    let recovery_secret = std::fs::read_to_string(&recovery_out)?;
    let recovery_trimmed = recovery_secret.trim();
    if !recovery_trimmed.starts_with("cozy1") {
        return Err(JourneyError::Assertion(format!(
            "recovery secret did not start with cozy1: {:?}",
            &recovery_trimmed[..recovery_trimmed.len().min(12)]
        )));
    }

    // 4. Verify status + vault status while unlocked.
    let status = runner.run_json("project status unlocked", &["status", "--json"], &scratch.path)?;
    if status.get("health").and_then(Value::as_str) != Some("ready") {
        return Err(JourneyError::Assertion(format!(
            "expected health=ready on fresh project, got {status}"
        )));
    }
    let vault_unlocked = runner.run_json(
        "vault status unlocked",
        &["vault", "status", "--json"],
        &scratch.path,
    )?;
    if vault_unlocked.get("encrypted").and_then(Value::as_bool) != Some(true)
        || vault_unlocked.get("state").and_then(Value::as_str) != Some("unlocked")
    {
        return Err(JourneyError::Assertion(format!(
            "expected encrypted+unlocked vault status, got {vault_unlocked}"
        )));
    }

    let view_of = |status: &Value| status["view"].as_str().map(std::path::PathBuf::from).ok_or_else(|| JourneyError::Assertion(format!("no view: {status}")));
    let view = view_of(&vault_unlocked)?;

    // 5. Write a real plaintext canary text node into the encrypted project.
    let canary_yaml = format!("secret_note:\n  kind: text\n  text: \"{canary}\"\n");
    runner.run_ok_stdin(
        "apply canary text node",
        &["apply", "-f", "-", "--json"],
        &scratch.path,
        &canary_yaml,
    )?;

    only_its_folder_in_the_index(runner, &scratch.path, &[id, &code], "open")?;
    if scan_dir_for_plaintext(&view, canary.as_bytes())?.is_empty() {
        return Err(JourneyError::Assertion("the canary isn't found in the open view: the search proves nothing".into()));
    }
    let readable = scan_dir_for_plaintext(&scratch.path, canary.as_bytes())?;
    if !readable.is_empty() {
        return Err(JourneyError::Assertion(format!("an open project can be read in its own folder: {readable:?}")));
    }

    // 6. Lock the project, confirm `project_locked` refusal, unmounted view, and ZERO plaintext on disk.
    runner.run_json("lock project", &["lock", "--json"], &scratch.path)?;
    let vault_locked = runner.run_json(
        "vault status locked",
        &["vault", "status", "--json"],
        &scratch.path,
    )?;
    if vault_locked.get("state").and_then(Value::as_str) != Some("locked") {
        return Err(JourneyError::Assertion(format!(
            "expected vault state=locked, got {vault_locked}"
        )));
    }
    if vault_locked.get("view").and_then(Value::as_str).is_some() {
        return Err(JourneyError::Assertion(format!(
            "locked vault still reported mounted view: {vault_locked}"
        )));
    }
    let locked_get = runner.run_expect_fail(
        "get refused while locked",
        &["get", "--json"],
        &scratch.path,
    )?;
    let locked_code = refusal_code(&locked_get).unwrap_or_default();
    if locked_code != "project_locked" {
        return Err(JourneyError::Assertion(format!(
            "expected project_locked refusal on locked `cozy get`, got code={locked_code:?} stdout={:?} stderr={:?}",
            locked_get.stdout, locked_get.stderr
        )));
    }
    let mut leaked_files = scan_dir_for_plaintext(&scratch.path, canary.as_bytes())?;
    leaked_files.extend(scan_ended_view(&view, canary.as_bytes())?);
    if !leaked_files.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "plaintext canary leaked by the locked encrypted project: {leaked_files:?}"
        )));
    }
    only_its_folder_in_the_index(runner, &scratch.path, &[id, &code], "locked")?;

    // 7. Wrong passphrase must fail with `vault_unlock_failed`.
    let bad_unlock = runner.run_expect_fail(
        "wrong passphrase refused",
        &[
            "unlock",
            "--passphrase-file",
            &wrong.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    let bad_code = refusal_code(&bad_unlock).unwrap_or_default();
    if bad_code != "vault_unlock_failed" {
        return Err(JourneyError::Assertion(format!(
            "expected vault_unlock_failed for wrong passphrase, got code={bad_code:?}"
        )));
    }

    // 8. Unlock with passphrase and verify canary node is readable again.
    runner.run_json(
        "unlock with passphrase",
        &[
            "unlock",
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--idle",
            "0",
            "--max-duration",
            "3600",
            "--json",
        ],
        &scratch.path,
    )?;
    let times = |step| -> Result<(Option<i64>, Option<i64>), JourneyError> {
        let status = runner.run_json(step, &["vault", "status", "--json"], &scratch.path)?;
        Ok((status.get("idle_timeout_s").and_then(Value::as_i64), status.get("expires_at_ms").and_then(Value::as_i64)))
    };
    let opened = times("times it was opened with")?;
    std::thread::sleep(std::time::Duration::from_secs(5));
    runner.run_json("unlock it again while it's open", &["unlock", "--passphrase-file", &pass1.to_string_lossy(), "--json"], &scratch.path)?;
    let kept = |now: (Option<i64>, Option<i64>), how: &str| match opened.1.zip(now.1) {
        Some((a, b)) if (opened.0, now.0) == (Some(0), Some(0)) && (a - b).abs() < 2000 => Ok(()),
        _ => Err(JourneyError::Assertion(format!("opened with {opened:?}, and {how} it has {now:?}"))),
    };
    kept(times("times after it was unlocked again")?, "unlocked again")?;
    let recovery_rotated = scratch.fresh_support_path("recovery-rotated.txt");
    runner.run_json(
        "another key while it's open",
        &["vault", "rotate", "--passphrase-file", &pass1.to_string_lossy(), "--recovery-out", &recovery_rotated.to_string_lossy(), "--json"],
        &scratch.path,
    )?;
    kept(times("times with another key")?, "with another key")?;
    let nodes = runner.run_json("get nodes after passphrase unlock", &["get", "--all", "--json"], &scratch.path)?;
    let roundtrip = nodes
        .get("nodes")
        .and_then(|n| n.get("secret_note"))
        .and_then(|n| n.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if roundtrip != canary {
        return Err(JourneyError::Assertion(format!(
            "canary text mismatch after passphrase unlock: got {roundtrip:?}"
        )));
    }

    // 9. Lock again and unlock via `cozy1...` recovery key.
    runner.run_json("lock before recovery unlock", &["lock", "--json"], &scratch.path)?;
    runner.run_json(
        "unlock with recovery secret",
        &[
            "unlock",
            "--recovery-file",
            &recovery_rotated.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;

    let anew = times("times out of a lock")?;
    if anew.0 != Some(1800) {
        return Err(JourneyError::Assertion(format!("out of a lock it has {anew:?}")));
    }

    // 10. Rotate passphrase, lock, verify old passphrase fails and new passphrase succeeds.
    runner.run_json(
        "rotate passphrase",
        &[
            "vault",
            "passphrase",
            "--passphrase-file",
            &pass2.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    runner.run_json("lock after passphrase rotation", &["lock", "--json"], &scratch.path)?;
    runner.run_expect_fail(
        "old passphrase rejected after rotation",
        &[
            "unlock",
            "--passphrase-file",
            &pass1.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;
    runner.run_json(
        "new passphrase unlocks after rotation",
        &[
            "unlock",
            "--passphrase-file",
            &pass2.to_string_lossy(),
            "--json",
        ],
        &scratch.path,
    )?;

    // 11. `cozy open --json` returns a live HTTP 200 `/p/<code>` URL.
    let opened = runner.run_json("cozy open --json", &["open", "--json"], &scratch.path)?;
    let url = opened
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| JourneyError::Assertion(format!("missing url in cozy open: {opened}")))?;
    if !url.contains(&format!("/p/{code}")) {
        return Err(JourneyError::Assertion(format!(
            "expected open URL to contain /p/{code}, got {url}"
        )));
    }
    let resp = http_client()?
        .get(url)
        .send()
        .await
        .map_err(|e| JourneyError::Assertion(format!("HTTP GET {url} failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(JourneyError::Assertion(format!(
            "HTTP GET {url} returned status {}",
            resp.status()
        )));
    }

    // 12. Its records live in the project's own database, which must be let go before the view can unmount.
    // `echo` is called through a built package's folder, and `spin` through a module with nothing beside it.
    let wasm = wat::parse_str(include_str!("echo.wat")).map_err(|e| JourneyError::Assertion(e.to_string()))?;
    let (package, bare) = (scratch.support_dir.join("echo"), scratch.support_dir.join("bare.wasm"));
    std::fs::create_dir(&package)?;
    std::fs::write(package.join("module.wasm"), &wasm)?;
    std::fs::write(&bare, &wasm)?;
    std::fs::write(package.join("cozy.toml"), ECHO_TOML)?;
    let package = package.to_string_lossy();
    runner.run_json("build a package", &["package", "build", &package, "--json"], &scratch.support_dir)?;
    let (echo, spin) = (format!("{package}/echo"), format!("{}/spin", bare.display()));
    let said = format!("COZY_J1_RUN_CANARY_{}", random_hex(8));
    let input = format!("input={said}");
    let unlock = |label: &str| runner.run_json(label, &["unlock", "--passphrase-file", &pass2.to_string_lossy(), "--json"], &scratch.path);
    let record = |label: &str, run: &str| runner.run_ok(label, &["run", "watch", run, "--once", "--json"], &scratch.path).map(|rec| rec.stdout);
    runner.run_json("run without a GPU", &["run", &echo, &input, "--json"], &scratch.path)?;
    let view = view_of(&runner.run_json("the view of a run", &["vault", "status", "--json"], &scratch.path)?)?;
    runner.run_json("lock right after a run", &["lock", "--json"], &scratch.path)?;
    let mut leaked = scan_dir_for_plaintext(&scratch.path, said.as_bytes())?;
    leaked.extend(scan_ended_view(&view, said.as_bytes())?);
    if !leaked.is_empty() {
        return Err(JourneyError::Assertion(format!("a run's text can be read of the locked project: {leaked:?}")));
    }
    unlock("unlock after a run")?;
    let first = record("the run, unlocked", "1")?;
    if !first.contains(&said) {
        return Err(JourneyError::Assertion(format!("the run's record lost its text: {first}")));
    }

    // 13.
    runner.run_json("start a run that goes on", &["run", &spin, &input, "--detach", "--json"], &scratch.path)?;
    loop {
        let going = runner.run_json("wait until it runs", &["run", "show", "2", "--json"], &scratch.path)?;
        match (going["status"].as_str(), going["machine_state"].as_str()) {
            (Some("in_progress"), Some("running")) => break,
            (Some("queued" | "in_progress"), _) => tokio::time::sleep(std::time::Duration::from_millis(100)).await,
            _ => return Err(JourneyError::Assertion(format!("expected a run still going, got {going}"))),
        }
    }
    runner.run_json("lock with a run still going", &["lock", "--json"], &scratch.path)?;
    unlock("unlock after ending a run")?;
    let ended = runner.run_raw("the run the lock ended", &["run", "show", "2", "--json"], &scratch.path)?;
    if parse_last_json(&ended.stdout).ok().is_none_or(|run| run["status"] != "canceled") {
        return Err(JourneyError::Assertion(format!("expected the lock to cancel the run, got {}", ended.stdout)));
    }
    runner.run_json("run again", &["run", &echo, &input, "--json"], &scratch.path)?;
    if record("the first run, after both locks", "1")? != first {
        return Err(JourneyError::Assertion("the first run's record changed across a lock".into()));
    }

    // 14.
    if cfg!(target_os = "linux") {
        let vault = runner.run_json("where it's readable", &["vault", "status", "--json"], &scratch.path)?;
        let view = vault["view"].as_str().ok_or_else(|| JourneyError::Assertion(format!("no view in {vault}")))?;
        let page = as_a_page(runner, id).await?;
        for name in ["first", "second", "third"] {
            let node = format!("{name}:\n  kind: text\n  text: \"{}\"\n", "words ".repeat(900));
            runner.run_ok_stdin("a save before the power goes", &["apply", "-f", "-", "--json"], &scratch.path, &node)?;
        }
        let (copy, away) = (scratch.support_dir.join("copy"), scratch.support_dir.join("away"));
        as_a_power_loss_leaves_it(&scratch, std::path::Path::new(view), &copy)?;
        drop(page);
        runner.run_json("lock before the power loss", &["lock", "--json"], &scratch.path)?;
        std::fs::rename(&scratch.path, away)?;
        std::fs::rename(copy, &scratch.path)?;
        unlock("unlock after a power loss")?;
        let nodes = runner.run_json("get nodes after a power loss", &["get", "--all", "--json"], &scratch.path)?;
        let there = |name: &str| nodes["nodes"].get(name).is_some();
        if !["secret_note", "first", "second"].into_iter().all(there) {
            return Err(JourneyError::Assertion(format!("a save before the last one is gone after a power loss: {nodes}")));
        }
        let status = runner.run_json("what it says after a power loss", &["status", "--json"], &scratch.path)?;
        if !status["warnings"].to_string().contains("damaged the end of") {
            return Err(JourneyError::Assertion(format!("nothing says that a save was damaged: {status}")));
        }
    }

    scratch.mark_succeeded();
    Ok(json!({
        "project_code": code,
        "open_url": url,
        "open_http_status": resp.status().as_u16(),
        "plaintext_leaks_on_disk": 0,
        "vault_config_on_disk": on_disk,
    }))
}
