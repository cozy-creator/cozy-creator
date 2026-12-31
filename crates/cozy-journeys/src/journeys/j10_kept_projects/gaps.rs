//! The computer vanishes without a word for half a minute, and then for longer than a rental waits for it. Each project has runs in line on J10's
//! rental and on one that keeps no projects, both with one place for them.
use super::*;

const FORGETS: &str = "forgets";
const SHORT: Duration = Duration::from_secs(30);
/// A rental has taken the computer for gone by then.
const LONG: Duration = Duration::from_secs(120);

/// Packets come again, however this ends.
struct Vanished;

impl Vanished {
    fn now() -> Result<Self, JourneyError> {
        match vanishes(true) {
            true => Ok(Self),
            false => Err(failed("the computer's packets can't be dropped here")),
        }
    }
}

impl Drop for Vanished {
    fn drop(&mut self) {
        vanishes(false);
    }
}

pub(super) async fn run(
    config: &HarnessConfig, home: &IsolatedHome, hub: &str, driver: &Path, users: &[User<'_>], closed: &impl Fn() -> Result<u64, JourneyError>,
) -> Result<Value, JourneyError> {
    let at = home.path().join(FORGETS);
    std::fs::create_dir(&at)?;
    Rental::prepare(&at, &owner(home)?)?;
    std::fs::write(at.join(".cozy/config.toml"), format!("local_origins = [\"{hub}\"]\n[machine]\nroot = \"{}\"\n", at.join("root").display()))?;
    let mut rental = Rental {
        cozy: &config.cozy_bin, at: &at, driver: driver.to_owned(), port: free_loopback_port()?.to_string(), flags: vec!["--fixed-build".into()], engine: None,
    };
    rental.start()?;
    let way = Way::to(format!("127.0.0.1:{}", rental.port).parse().map_err(|_| failed("the rental's address"))?).await?;
    knows(home, FORGETS, &way.address, &pin(&rental.certificate()?)?)?;
    let there: Vec<User> = users.iter().map(|user| User {
        runner: user.runner, id: user.id.clone(), folder: user.folder.clone(), marker: user.marker.clone(), files: user.files.clone(),
        package: user.package.clone(), on: FORGETS,
    }).collect();
    let long = |user: &User| format!("./echo-{}/long", user.package);

    let began = Instant::now();
    if !there[0].run(&long(&there[0]), &format!("input={} first", there[0].marker), &[])? { return Err(failed("a long run failed")); }
    let one = began.elapsed();
    // Enough for both gaps and what's between them.
    let each = ((SHORT + LONG * 2).as_secs() / one.as_secs().max(1) + 4) as usize;
    let mut lines = [vec![], vec![]];
    for n in 0..each {
        for (line, of) in lines.iter_mut().zip([users, &there[..]]) {
            let user = &of[n % of.len()];
            let word = format!("{} {n} {}", user.marker, user.on);
            line.push((user, user.send(&long(user), &format!("input={word}"), &[])?, word));
        }
    }
    let show = |user: &User, name: &str| user.cozy(&["run", "show", name]).map(|shown| match shown.get("run") {
        Some(run) => run.clone(),
        None => shown,
    });
    let started = |line: &[(&User, String, String)]| line.iter().map(|(user, name, _)| Ok(show(user, name)?["started_at_ms"].as_i64())).collect::<Result<Vec<_>, JourneyError>>().map(|all| all.into_iter().flatten().collect::<Vec<_>>());
    within(Duration::from_secs(60), "a run on each rental", || Ok(!started(&lines[0])?.is_empty() && !started(&lines[1])?.is_empty()))?;

    let gone = Vanished::now()?;
    let began = Instant::now();
    while began.elapsed() < SHORT {
        if closed()? != 0 { return Err(failed(format!("a project closed {} s into a short gap", began.elapsed().as_secs()))); }
        std::thread::sleep(Duration::from_secs(1));
    }
    drop(gone);
    let back = now_ms();
    let heard_after_short = within(Duration::from_secs(180), "word of runs that began after a short gap", || {
        if closed()? != 0 { return Err(failed("a project closed after a short gap")); }
        Ok(lines.iter().map(|line| started(line)).collect::<Result<Vec<_>, _>>()?.iter().all(|line| line.iter().any(|at| *at > back)))
    })?;

    let gone = Vanished::now()?;
    let gone_at = now_ms();
    let closes_after = within(LONG + one, "the projects closed after a silence", || Ok(closed()? == users.len() as u64))?;
    let closed_at = now_ms();
    // Three of its probes at least, 20 s apart, however short the time since the gap before.
    if closes_after < 60 { return Err(failed(format!("the projects closed {closes_after} s into a silence"))); }
    // Long enough for the next run in line to begin where one does.
    std::thread::sleep(one * 2 + Duration::from_secs(10));
    let back_at = now_ms();
    drop(gone);

    let mut found = vec![];
    for line in &lines {
        for (user, name, word) in line {
            let mut run = Value::Null;
            within(Duration::from_secs(400), &format!("the end of {name}"), || { run = show(user, name)?; Ok(!run["settled_at_ms"].is_null()) })?;
            if run["status"] != "completed" || !run["retry"].is_null() || !run["result"].to_string().contains(word.as_str()) {
                return Err(failed(format!("a run in line should end well, without a retry, with its answer here: {run}")));
            }
        }
        let started = started(line)?;
        found.push([gone_at..closed_at, closed_at..back_at, back_at..i64::MAX].map(|time| started.iter().filter(|at| time.contains(*at)).count()));
    }
    let [keeps, forgets] = found[..] else { unreachable!("two rentals") };
    if keeps[1] != 0 || keeps[2] == 0 { return Err(failed(format!("a closed project's line should wait for its computer: {keeps:?} began until it closed, until the computer was back, and then"))); }
    if forgets[1] == 0 { return Err(failed(format!("a rental that keeps no projects should work on: {forgets:?}"))); }
    Ok(json!({
        "a_run_s": one.as_secs(), "in_each_line": each, "heard_after_a_short_gap_s": heard_after_short, "closed_after_silence_s": closes_after,
        "began_until_closed_until_back_and_then": {"keeps": keeps, "forgets": forgets},
    }))
}
