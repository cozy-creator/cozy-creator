//! J9 (`cpu`) — A run waits for its rental.
//!
//! A rental's engine runs here, and a Hub that says where the rental is. It starts again under a run: that starts again there too, once, asked
//! on it by name or not. A run asked on it while it starts waits as long as that takes, and says so. One asked on a rental that's asleep wakes
//! it, and the Hub is asked for it only as long as the run waits. Once the rental has ended, it fails.
use std::{
    sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}},
    time::Duration,
};

use api::machine::capability::{ML_DSA_65_ALG, MlDsa65Keypair};
use axum::{Json, Router, http::StatusCode, routing::{get, post}};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::net::TcpListener;

use super::j8_rental_disk::{RENTAL, Rental, User, card, failed, until};
use crate::harness::{CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, free_loopback_port, random_hex};

/// A rental takes only a Hub behind TLS. None answers here.
const NO_HUB: &str = "https://hub.invalid";

/// A Hub whose one rental is what `says` holds. `asks` counts how often it was asked for its machine.
async fn hub(says: Arc<Mutex<Value>>, asks: Arc<AtomicU64>) -> Result<String, JourneyError> {
    let listen = TcpListener::bind("127.0.0.1:0").await?;
    let at = format!("http://{}", listen.local_addr()?);
    let (one, all, resource) = (says.clone(), says, at.clone());
    let routes = Router::new()
        .route("/v1/rentals", get(move || async move { Json(json!({"rentals": [all.lock().expect("the Hub's word").clone()]})) }))
        .route("/v1/rentals/{id}", get(move || async move { Json(one.lock().expect("the Hub's word").clone()) }))
        .route("/v1/rentals/{id}/wake", post(move || async move { asks.fetch_add(1, Ordering::Relaxed); StatusCode::ACCEPTED }))
        .route("/v1/accounts/current", get(|| async { Json(json!({"name": "a", "user_id": "u", "orgs": []})) }))
        .route("/v1/execution-environment", get(|| async { Json(json!({"environment": {"TENSORHUB_ORIGIN": NO_HUB, "TENSORHUB_PUBLIC_ORIGIN": NO_HUB}})) }))
        .route("/.well-known/oauth-protected-resource", get(move || async move { Json(json!({"resource": resource, "authorization_servers": [], "authorization_details_types_supported": []})) }));
    tokio::spawn(async move { axum::serve(listen, routes).await });
    Ok(at)
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let says = Arc::new(Mutex::new(Value::Null));
    let asks = Arc::new(AtomicU64::new(0));
    let origin = hub(says.clone(), asks.clone()).await?;
    let key = MlDsa65Keypair::generate().map_err(|e| failed(e.to_string()))?;
    let home = IsolatedHome::start_prepared(&config.cozy_bin, Some(&format!("hub_url = \"{origin}\"\n")), |root| {
        // Signed in there.
        let (keys, name) = (root.join(".cozy/keys"), hex::encode(Sha256::digest(origin.as_bytes())));
        let private = key.to_pkcs8().map_err(|e| failed(e.to_string()))?;
        std::fs::create_dir_all(&keys)?;
        std::fs::write(keys.join(format!("device-{name}.json")), json!({
            "version": 2, "algorithm": ML_DSA_65_ALG, "hub": origin, "email": "a@example.test", "device_key_id": "dk_test", "private_key": URL_SAFE_NO_PAD.encode(private.as_slice()),
        }).to_string())?;
        std::fs::write(keys.join(format!("device-{name}.bearer.json")), json!({"token": "test", "expires": u32::MAX, "device_key_id": "dk_test"}).to_string())?;
        // Empty until the first engine serves.
        *says.lock().expect("the Hub's word") = json!({"rental_id": "r-journey", "name": RENTAL, "machine_name": RENTAL, "state": "acquiring"});
        Ok(())
    })?;
    let runner = runner.at(home.env());
    let driver = home.path().join("driver");
    card(&driver)?;
    let at = home.path().join("rental");
    std::fs::create_dir(&at)?;
    Rental::prepare(&at, &key)?;
    let mut rental = Rental { cozy: &config.cozy_bin, at: &at, driver, port: free_loopback_port()?.to_string(), engine: None };
    rental.start()?;
    let (address, certificate) = (format!("127.0.0.1:{}", rental.port), rental.certificate()?);
    let is = |state: &str| {
        *says.lock().expect("the Hub's word") = json!({
            "rental_id": "r-journey", "name": RENTAL, "machine_name": RENTAL, "state": state, "worker_id": "w-journey", "worker_address": address, "cert_pem": certificate,
        });
    };
    is("ready");

    let mut project = ScratchProject::allocate("j9", home.env(), config.keep_on_failure)?;
    let made = runner.run_json("new", &["new", &project.path.to_string_lossy(), "--unencrypted", "--no-open", "--json"], home.path())?;
    let marker = format!("m{}", random_hex(12));
    let user = User { runner: &runner, id: made["id"].as_str().unwrap_or_default().to_owned(), folder: project.path.clone(), files: marker.clone(), package: format!("p{}", random_hex(4)), marker };
    user.packages()?;
    let (echo, spin, given) = (format!("./echo-{}/echo", user.package), format!("./echo-{}/spin", user.package), format!("input={}", user.marker));
    until("the rental", || {
        let listed = runner.run_raw("machine ls", &["machine", "ls", "--json"], home.path())?;
        Ok(listed.stdout.contains(RENTAL) && runner.run_json("machine show", &["machine", "show", RENTAL, "--json"], home.path())?["status"].is_object())
    })?;
    let row = |name: &str| user.cozy(&["run", "ls"]).map(|listed| listed["runs"].as_array().into_iter().flatten().find(|run| run["name"] == name).cloned().unwrap_or_default());
    let goes = |name: &str, attempt: u64| row(name).map(|run| run["status"] == "in_progress" && !run["started_at_ms"].is_null() && run["retry"]["attempt"].as_u64().unwrap_or(1) == attempt);
    let fails = |name: &str, why: &str| row(name).map(|run| run["status"] == "failed" && run["reason"].to_string().contains(why));

    // It starts again under a run, twice.
    let asked = user.send(&spin, &given, &[])?;
    until("a run that goes", || goes(&asked, 1))?;
    rental.kill();
    rental.start()?;
    until("the run, started again there", || Ok(goes(&asked, 2)? && row(&asked)?["machine"] == RENTAL))?;
    rental.kill();
    rental.start()?;
    until("the end of the run after the second time", || fails(&asked, "machine_stopped"))?;

    // The same for one that wasn't asked on it by name.
    runner.run_ok("its machine", &["machine", "use", RENTAL], &user.folder)?;
    runner.run_ok("a run on the project's machine", &["run", &spin, &given, "--detach", "--json"], &user.folder)?;
    let any = user.states()?[0].0.clone();
    until("a run that goes", || goes(&any, 1))?;
    rental.kill();
    rental.start()?;
    until("the run, started again", || goes(&any, 2))?;
    user.cozy(&["run", "cancel", &any])?;

    // Asked while it starts, and the Hub calls it ready long before it answers.
    rental.kill();
    is("acquiring");
    let waits = user.send(&echo, &given, &[])?;
    is("ready");
    until("the run's word that it waits", || row(&waits).map(|run| run["waiting"].as_str().is_some_and(|waiting| waiting.contains("may be starting again"))))?;
    rental.start()?;
    until("the run that waited", || row(&waits).map(|run| run["status"] == "completed" && run["machine"] == RENTAL))?;

    // Asleep, it's woken by a run, asked on it by name or not, and nobody asks for it once none waits any more.
    rental.kill();
    let sleeps = || {
        is("ready");
        says.lock().expect("the Hub's word")["parked"] = json!(true);
    };
    sleeps();
    let wakes = user.send(&echo, &given, &[])?;
    let waits_for_it = |name: &str| row(name).map(|run| run["waiting"].as_str().is_some_and(|waiting| waiting.contains("to wake up")));
    until("the run's word that it wakes the rental", || waits_for_it(&wakes))?;
    until("the Hub to be asked for the rental", || Ok(asks.load(Ordering::Relaxed) == 1))?;
    tokio::time::sleep(Duration::from_secs(70)).await;
    if asks.load(Ordering::Relaxed) != 2 {
        return Err(failed(format!("asked {} times in 70 s for a rental that a run waits for", asks.load(Ordering::Relaxed))));
    }
    user.cozy(&["run", "cancel", &wakes])?;
    tokio::time::sleep(Duration::from_secs(70)).await;
    if asks.load(Ordering::Relaxed) != 2 {
        return Err(failed("the Hub is still asked for a rental that no run waits for"));
    }
    runner.run_ok("a run on the project's machine", &["run", &echo, &given, "--detach", "--json"], &user.folder)?;
    let woken = user.states()?[0].0.clone();
    until("that run's word that it wakes the rental", || waits_for_it(&woken))?;
    until("the Hub to be asked again", || Ok(asks.load(Ordering::Relaxed) == 3))?;
    // The Hub calls it ready before it answers. The run stays with it.
    is("ready");
    tokio::time::sleep(Duration::from_secs(20)).await;
    let still = row(&woken)?;
    if !waits_for_it(&woken)? || still["machine"] != RENTAL {
        return Err(failed(format!("the run left the rental that it woke: {still}")));
    }
    rental.start()?;
    until("the run that woke it", || row(&woken).map(|run| run["status"] == "completed" && run["machine"] == RENTAL))?;

    // Its engine crashes with a run going and one in its line, and it's put to sleep. The first wakes it and starts again there. The other is
    // cancelled while it sleeps: its engine hears of that before anything else, and doesn't make it.
    let going = (0..std::thread::available_parallelism()?.get().div_ceil(4)).map(|_| user.send(&spin, &given, &[])).collect::<Result<Vec<_>, _>>()?;
    let crashed = going[0].clone();
    until("the runs that go", || going.iter().try_fold(true, |all, name| Ok(goes(name, 1)? && all)))?;
    let given_up = user.send(&spin, &given, &[])?;
    until("a run in the engine's line", || Ok(user.states()?.iter().any(|(name, state)| *name == given_up && state == "waits")))?;
    rental.kill();
    sleeps();
    until("the crashed run's word that it wakes the rental", || waits_for_it(&crashed))?;
    user.cozy(&["run", "cancel", &given_up])?;
    until("the cancelled run's word", || row(&given_up).map(|run| run["waiting"].as_str().is_some_and(|waiting| waiting.contains("canceled"))))?;
    rental.start()?;
    is("ready");
    until("the end of the cancelled run", || row(&given_up).map(|run| run["status"] == "canceled"))?;
    until("the crashed run, started again there", || Ok(goes(&crashed, 2)? && row(&crashed)?["machine"] == RENTAL))?;
    for name in &going {
        user.cozy(&["run", "cancel", name])?;
    }
    until("their end", || going.iter().try_fold(true, |all, name| Ok(row(name)?["status"] == "canceled" && all)))?;

    // Its Hub moves it to another host for that. The first order there comes to nothing, so it's asked for again.
    rental.kill();
    sleeps();
    let moves = user.send(&echo, &given, &[])?;
    until("the run's word that it wakes the rental", || waits_for_it(&moves))?;
    let ordered = json!({"rental_id": "r-journey", "name": RENTAL, "machine_name": RENTAL, "state": "acquiring", "boot": {"attempt": 2, "replanned_from": {"failure_code": "rental.moved"}}});
    *says.lock().expect("the Hub's word") = ordered.clone();
    until("the rental to have no address", || runner.run_json("machine show", &["machine", "show", RENTAL, "--json"], home.path()).map(|shown| shown["state"] == "booting"))?;
    let before = asks.load(Ordering::Relaxed);
    let mut nothing = ordered.clone();
    (nothing["state"], nothing["parked"]) = (json!("pending_acquisition"), json!(true));
    *says.lock().expect("the Hub's word") = nothing;
    until("the Hub to be asked again after the order", || Ok(asks.load(Ordering::Relaxed) > before))?;
    if !waits_for_it(&moves)? {
        return Err(failed(format!("the run left the rental that moves for it: {}", row(&moves)?)));
    }
    rental.start()?;
    is("ready");
    until("the run on the rental that moved", || row(&moves).map(|run| run["status"] == "completed" && run["machine"] == RENTAL))?;

    // One that doesn't come back.
    rental.kill();
    is("acquiring");
    let last = user.send(&echo, &given, &[])?;
    is("ready");
    until("the run's word that it waits", || row(&last).map(|run| run["waiting"].is_string()))?;
    is("released");
    until("the end of the run with its rental", || fails(&last, RENTAL))?;
    project.mark_succeeded();
    Ok(json!({"started_again": [asked, any], "waited": waits, "woke": woken, "crashed": crashed, "cancelled": row(&given_up)?, "moved": moves, "ended": last}))
}
