//! J11 (asked for by name) — An ordinary project on one's own computer is as it was with the program before (`COZY_JOURNEY_BEFORE`).
//!
//! Each program has a home and a project of its own, and they take turns, each time started anew: the same pictures come out, with the time
//! and the memory they took. Then a project made with the one before is used by this one and by the one before again, in one home, as an
//! update and a step back do.
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}},
    time::Duration,
};

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::j8_rental_disk::{User, failed};
use super::j10_kept_projects::{has_card, hub, picture, text, turn, within};
use crate::harness::{CozyEnv, CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, free_loopback_port, random_hex};

/// Starts of each program.
const ROUNDS: usize = 4;

/// Whether it runs still: one that ended and nobody has asked about doesn't.
fn alive(pid: u64) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/status")).is_ok_and(|status| !status.lines().any(|line| line.starts_with("State:") && line.contains('Z')))
}

/// What the Cozy that runs in `home` says of itself.
fn holder(home: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(home.join(".cozy/run/calcifer.lock.holder")).ok()?).ok()
}

fn version(program: &Path) -> Result<String, JourneyError> {
    let said = Command::new(program).arg("--version").output()?;
    Ok(String::from_utf8_lossy(&said.stdout).trim().trim_start_matches("cozy ").to_owned())
}

/// Puts `program` where a home has its Cozy, as an update does: a home runs only the one at the path it recorded.
fn install(program: &Path, at: &Path) -> Result<(), JourneyError> {
    let next = at.with_extension("next");
    std::fs::copy(program, &next)?;
    std::fs::set_permissions(&next, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
    Ok(std::fs::rename(next, at)?)
}

/// Ends the Cozy that has `home`, and waits until it and what it held of the card are gone.
fn stop(home: &Path, free: u64) -> Result<(), JourneyError> {
    let Some(pid) = holder(home).and_then(|said| said["pid"].as_u64()).filter(|pid| alive(*pid)) else { return Ok(()) };
    let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).status();
    within(Duration::from_secs(120), "the end of a Cozy", || Ok(!alive(pid)))?;
    within(Duration::from_secs(60), "the card, given back", || Ok(card_mib().is_none_or(|used| used <= free + 64))).map(drop)
}

/// `env`'s program with its home.
fn start(env: &CozyEnv) -> Result<(), JourneyError> {
    let home = env.isolated_root.clone().unwrap_or_default();
    let opened = env.build_command(&["open", "--port", &free_loopback_port()?.to_string(), "--json"], &home).output()?;
    if !opened.status.success() { return Err(failed(format!("cozy open: {}", String::from_utf8_lossy(&opened.stderr)))); }
    runs(&home, &env.cozy_bin)
}

/// The Cozy that runs in `home` is `program`, and no other.
fn runs(home: &Path, program: &Path) -> Result<(), JourneyError> {
    let (is, wanted) = (holder(home).map(|said| text(&said["version"])).unwrap_or_default(), version(program)?);
    match is == wanted {
        true => Ok(()),
        false => Err(failed(format!("{is} runs in place of {wanted}"))),
    }
}

/// What is in use of the card, in MiB.
fn card_mib() -> Option<u64> {
    let said = Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&said.stdout).trim().parse().ok()
}

/// The RAM that all of Cozy's processes have, in MiB.
fn ram_mib() -> u64 {
    let of = |path: PathBuf| -> Option<u64> {
        let status = std::fs::read_to_string(path.join("status")).ok()?;
        let line = |name: &str| status.lines().find_map(|line| line.strip_prefix(name)).map(|rest| rest.trim().to_owned());
        let program = std::fs::read(path.join("cmdline")).ok()?;
        let named = Path::new(std::str::from_utf8(program.split(|byte| *byte == 0).next()?).ok()?).file_name()? == "cozy";
        line("VmRSS:").filter(|_| named)?.split(' ').next()?.parse().ok()
    };
    std::fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|entry| of(entry.path())).sum::<u64>() >> 10
}

/// The most of card and RAM in use while `work` goes on.
fn at_most<T>(work: impl FnOnce() -> T) -> (T, u64, u64) {
    let (over, card, ram) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let looks = std::thread::spawn({
        let (over, card, ram) = (over.clone(), card.clone(), ram.clone());
        move || while !over.load(Ordering::Relaxed) {
            card.fetch_max(card_mib().unwrap_or(0), Ordering::Relaxed);
            ram.fetch_max(ram_mib(), Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    let done = work();
    over.store(true, Ordering::Relaxed);
    let _ = looks.join();
    (done, card.load(Ordering::Relaxed), ram.load(Ordering::Relaxed))
}

fn secret(project: &Path) -> Result<Option<String>, JourneyError> {
    let db = rusqlite::Connection::open_with_flags(project.join("project.db"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| failed(e.to_string()))?;
    match db.query_row("SELECT value FROM meta WHERE key = 'store_secret'", [], |row| row.get(0)) {
        Ok(secret) => Ok(Some(secret)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(error) => Err(failed(error.to_string())),
    }
}

struct Side<'a> {
    name: &'static str,
    env: CozyEnv,
    user: User<'a>,
}

impl Side<'_> {
    /// The picture `from` without its background: its file, how long that took on the machine and in all, and the memory in use.
    fn makes(&self, from: &Path, to: &Path) -> Result<Value, JourneyError> {
        let (file, out) = (format!("image={}", from.display()), to.to_string_lossy().into_owned());
        let (ran, card, ram) = at_most(|| self.user.runner.run_ok("a picture here",
            &["run", "birefnet/remove_background", "output_mode=white", "--file", &file, "--on", "local", "--json", "-o", &out], &self.user.folder));
        let ran = ran?;
        let last: Value = ran.stdout.lines().rev().find_map(|line| serde_json::from_str(line).ok()).unwrap_or_default();
        let made: Vec<_> = std::fs::read_dir(to)?.flatten().map(|file| file.path()).collect();
        let [made] = &made[..] else { return Err(failed(format!("one picture should come out: {made:?}"))) };
        Ok(json!({"sha256": hex::encode(Sha256::digest(std::fs::read(made)?)), "on_the_machine_ms": last["run"]["execution_ms"], "in_all_ms": ran.duration_ms, "card_mib": card, "ram_mib": ram}))
    }

    /// The box says `text` from now on, changed from what it says.
    fn says(&self, text: &str, tool: &str) -> Result<(), JourneyError> {
        let held = self.user.runner.run_raw("the box as it is", &["get", "cube"], &self.user.folder)?;
        let next = match held.exit_code {
            0 => held.stdout.lines().map(|line| match line.trim_start().strip_prefix("prompt:") {
                Some(_) => format!("{}prompt: \"{text}\"\n", &line[..line.len() - line.trim_start().len()]),
                None => format!("{line}\n"),
            }).collect(),
            _ => format!("cube:\n  kind: image\n  {tool}:\n    prompt: \"{text}\"\n"),
        };
        self.user.runner.run_ok_stdin("a box", &["apply", "-f", "-"], &self.user.folder, &next).map(drop)
    }

    fn reads(&self, text: &str) -> Result<(), JourneyError> {
        let read = self.user.runner.run_ok("the box", &["get", "cube"], &self.user.folder)?.stdout;
        match read.contains(text) {
            true => Ok(()),
            false => Err(failed(format!("{} doesn't read {text:?}: {read}", self.name))),
        }
    }

    fn works(&self) -> Result<(), JourneyError> {
        match self.user.run(&format!("./echo-{}/echo", self.user.package), &format!("input={}", random_hex(6)), &[])? {
            true => Ok(()),
            false => Err(failed(format!("a package's run failed with {}", self.name))),
        }
    }

    fn runs(&self) -> Result<Vec<String>, JourneyError> {
        Ok(self.user.cozy(&["run", "ls"])?["runs"].as_array().into_iter().flatten().map(|run| format!("{} {}", text(&run["name"]), text(&run["status"]))).collect())
    }
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let before = std::env::var_os("COZY_JOURNEY_BEFORE").map(PathBuf::from).ok_or_else(|| failed("COZY_JOURNEY_BEFORE names the program before"))?;
    let settings = format!("hub_url = \"{}\"\n", hub().await?);
    let free = card_mib().unwrap_or(0);
    // Each installed at a place of its own, with the image's kernels and libraries beside it if there are any.
    let place = tempfile::Builder::new().prefix("_journey_programs_").tempdir()?;
    let mut installed = vec![];
    for (name, program) in [("before", &before), ("now", &config.cozy_bin)] {
        let bin = place.path().join(name).join("bin");
        std::fs::create_dir_all(&bin)?;
        std::os::unix::fs::symlink("/usr/local/lib", place.path().join(name).join("lib"))?;
        install(program, &bin.join("cozy"))?;
        installed.push(bin.join("cozy"));
    }
    let homes = [IsolatedHome::start_with_config(&installed[0], Some(&settings))?, IsolatedHome::start_with_config(&installed[1], Some(&settings))?];
    let runners = homes.each_ref().map(|home| runner.at(home.env()));
    let mut projects = vec![];
    let mut sides = vec![];
    for ((name, home), runner) in ["before", "now"].into_iter().zip(&homes).zip(&runners) {
        runs(home.path(), &home.env().cozy_bin)?;
        let project = ScratchProject::allocate(&format!("j11_{name}"), home.env(), config.keep_on_failure)?;
        let made = runner.run_json("new", &["new", &project.path.to_string_lossy(), "--unencrypted", "--no-open", "--json"], home.path())?;
        let user = User { runner, id: text(&made["id"]), folder: project.path.clone(), marker: format!("m{}", random_hex(12)), files: String::new(), package: format!("q{}", random_hex(4)), on: "local" };
        user.packages()?;
        let side = Side { name, env: home.env(), user };
        // A live preview in each.
        side.user.previewed().await?;
        side.works()?;
        projects.push(project);
        sides.push(side);
        stop(home.path(), u64::MAX >> 1)?;
    }
    let programs = [version(&before)?, version(&config.cozy_bin)?];
    if secret(&sides[0].user.folder)?.is_some() || secret(&sides[1].user.folder)?.is_none() { return Err(failed("only this program should have given its project a secret")); }

    // In turns, each started anew, two pictures at a time that neither has seen: the first loads the model.
    let mut rows = vec![];
    if has_card() {
        for round in 0..ROUNDS {
            let mut made = [vec![], vec![]];
            for side in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                let (home, side) = (&homes[side], &sides[side]);
                turn(config)?;
                start(&side.env)?;
                for n in 0..2 {
                    let (seed, given) = (100 + (round * 2 + n) as u32, side.user.folder.join(format!("given-{round}-{n}.png")));
                    picture(&given, seed, true)?;
                    let to = config.artifacts_dir.join(format!("{}-{round}-{n}", side.name));
                    std::fs::create_dir_all(&to)?;
                    made[usize::from(side.name == "now")].push(side.makes(&given, &to)?);
                }
                stop(home.path(), free)?;
                // The model comes once: what the first home fetched, the second has too.
                if round == 0 && side.name == "before" {
                    let stores = homes.each_ref().map(|home| home.path().join("cache/tensorfs"));
                    let stores = if stores[0].is_dir() { stores } else { homes.each_ref().map(|home| home.path().join(".cache/tensorfs")) };
                    if stores[1].exists() { std::fs::remove_dir_all(&stores[1])?; }
                    let copied = Command::new("cp").arg("-a").args(&stores).output()?;
                    if !copied.status.success() { return Err(failed(String::from_utf8_lossy(&copied.stderr).into_owned())); }
                }
            }
            for n in 0..2 {
                let same = made[0][n]["sha256"] == made[1][n]["sha256"];
                rows.push(json!({"round": round, "loads": n == 0, "before": made[0][n], "now": made[1][n], "same_picture": same}));
                eprintln!("    round {round}, picture {n}: same {same}, {} ms / {} ms", made[0][n]["on_the_machine_ms"], made[1][n]["on_the_machine_ms"]);
                if !same { return Err(failed(format!("another picture came out: {}", rows.last().cloned().unwrap_or_default()))); }
            }
        }
    }

    // One home and one project, made with the program before: updated, used, stepped back, used, and updated again.
    let (one, home, at, tool) = (&sides[0], homes[0].path(), &installed[0], &config.image_tool);
    let given = || secret(&one.user.folder);
    let in_turn = |program: &Path, reads: Option<&str>, says: &str| -> Result<(Option<String>, Vec<String>), JourneyError> {
        install(program, at)?;
        start(&one.env)?;
        if let Some(reads) = reads { one.reads(reads)?; }
        one.says(says, tool)?;
        one.works()?;
        let runs = one.runs()?;
        stop(home, free)?;
        Ok((given()?, runs))
    };
    let (none, _) = in_turn(&before, None, "a cube, said by the one before")?;
    let (first, runs) = in_turn(&config.cozy_bin, Some("said by the one before"), "a cube, said by this one")?;
    if none.is_some() || first.is_none() { return Err(failed("the project should get its secret from this program, as it's opened")); }
    let (back, after) = in_turn(&before, Some("said by this one"), "a cube, said by the one before again")?;
    if !runs.iter().all(|run| after.contains(run)) { return Err(failed(format!("runs are missing after the step back: {runs:?}, {after:?}"))); }
    let (last, _) = in_turn(&config.cozy_bin, Some("said by the one before again"), "a cube, said by this one again")?;
    if back != first || last != first { return Err(failed("the project's secret changed on the way back or forth")); }

    for project in &mut projects { project.mark_succeeded(); }
    Ok(json!({"programs": programs, "previews": 2, "pictures": rows, "stepped_back_and_forth": true, "runs_kept": after.len()}))
}
