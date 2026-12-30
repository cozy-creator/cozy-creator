//! J9 (`cpu`) — Cozy remembers a rental's certificate.
//!
//! Two rentals' engines run here, and a Hub that says where the rental is. Moved before anything was sent to it, it's followed, and so
//! it is after a restart at another address with its key. Once the Hub names the other engine for it, nobody connects to that one: a run
//! and a render wait until its person takes it as a new machine, and go on there.
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};

use api::machine::capability::{ML_DSA_65_ALG, MlDsa65Keypair};
use axum::{Json, Router, extract::Path, routing::get};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::net::{TcpListener, TcpStream};

use super::j1_vault::calcifer;
use super::j8_rental_disk::{RENTAL, Rental, User, card, failed, install, until};
use crate::harness::{CozyRunner, HarnessConfig, IsolatedHome, JourneyError, ScratchProject, free_loopback_port, http_client, random_hex, scan_dir_for_plaintext};

/// A rental takes only a Hub behind TLS. None answers here.
const NO_HUB: &str = "https://hub.invalid";
const CHANGED: &str = "came back as a new machine";

/// The release of Qwen4 that every rental is told to fetch.
fn qwen4() -> Option<String> {
    let ask = api::builtins::find("qwen4")?.interface().callables.into_iter().find(|callable| callable.name == "ask")?;
    let checkpoint = ask.models.into_iter().find(|slot| slot.param == "model")?.default?;
    checkpoint.split_once('@').map(|(_, release)| release.to_owned())
}

/// A Hub whose one rental is what `says` holds. Its models are public.
async fn hub(says: Arc<Mutex<Value>>) -> Result<String, JourneyError> {
    let listen = TcpListener::bind("127.0.0.1:0").await?;
    let at = format!("http://{}", listen.local_addr()?);
    let (one, all, resource) = (says.clone(), says, at.clone());
    let routes = Router::new()
        .route("/v1/rentals", get(move || async move { Json(json!({"rentals": [all.lock().expect("the Hub's word").clone()]})) }))
        .route("/v1/models/{org}/{name}", get(|Path((org, name)): Path<(String, String)>| async move { Json(json!({"model": {"org": org, "name": name}, "releases": qwen4().into_iter().map(|version| json!({"version": version, "visibility": "public"})).collect::<Vec<_>>()})) }))
        .route("/v1/rentals/{id}", get(move || async move { Json(one.lock().expect("the Hub's word").clone()) }))
        .route("/v1/accounts/current", get(|| async { Json(json!({"name": "a", "user_id": "u", "orgs": []})) }))
        .route("/v1/execution-environment", get(|| async { Json(json!({"environment": {"TENSORHUB_ORIGIN": NO_HUB, "TENSORHUB_PUBLIC_ORIGIN": NO_HUB}})) }))
        .route("/.well-known/oauth-protected-resource", get(move || async move { Json(json!({"resource": resource, "authorization_servers": [], "authorization_details_types_supported": []})) }));
    tokio::spawn(async move { axum::serve(listen, routes).await });
    Ok(at)
}

/// A way to `port` that counts who comes.
async fn counted(port: String) -> Result<(String, Arc<AtomicUsize>), JourneyError> {
    let listen = TcpListener::bind("127.0.0.1:0").await?;
    let (at, came) = (listen.local_addr()?.to_string(), Arc::new(AtomicUsize::new(0)));
    let counts = came.clone();
    tokio::spawn(async move {
        while let Ok((mut from, _)) = listen.accept().await {
            counts.fetch_add(1, Ordering::SeqCst);
            let to = format!("127.0.0.1:{port}");
            tokio::spawn(async move {
                if let Ok(mut to) = TcpStream::connect(to).await {
                    let _ = tokio::io::copy_bidirectional(&mut from, &mut to).await;
                }
            });
        }
    });
    Ok((at, came))
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let says = Arc::new(Mutex::new(Value::Null));
    let origin = hub(says.clone()).await?;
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
    let folders = ["first", "second"].map(|name| home.path().join(name));
    let mut engines = vec![];
    for at in &folders {
        std::fs::create_dir(at)?;
        Rental::prepare(at, &key)?;
        let mut engine = Rental { cozy: &config.cozy_bin, at, driver: driver.clone(), port: free_loopback_port()?.to_string(), engine: None };
        engine.start()?;
        engines.push(engine);
    }
    let [first, second] = &mut engines[..] else { return Err(failed("two engines")) };
    let serves = |address: String, certificate: String| {
        *says.lock().expect("the Hub's word") = json!({
            "rental_id": "r-journey", "name": RENTAL, "machine_name": RENTAL, "state": "ready", "worker_id": "w-journey", "worker_address": address, "cert_pem": certificate,
        });
    };
    let shown = || runner.run_json("machine show", &["machine", "show", RENTAL, "--json"], home.path());
    let listed = || runner.run_raw("machine ls", &["machine", "ls", "--json"], home.path()).map(|list| list.stdout.contains(RENTAL));

    // Its Hub moves it before anything was sent to it: followed without a question.
    serves(format!("127.0.0.1:{}", second.port), second.certificate()?);
    until("the rental", || Ok(listed()? && shown()?["status"].is_object()))?;
    second.kill();
    *says.lock().expect("the Hub's word") = json!({
        "rental_id": "r-journey", "name": RENTAL, "machine_name": RENTAL, "state": "acquiring",
        "boot": {"attempt": 2, "state": "replanning", "replanned_from": {"attempt": 1, "failure_code": "host_link_slow"}},
    });
    until("word that it moves", || Ok(shown()?["state"] == "booting"))?;
    second.start()?;
    let known = first.certificate()?;
    serves(format!("127.0.0.1:{}", first.port), known.clone());

    let mut project = ScratchProject::allocate("j9", home.env(), config.keep_on_failure)?;
    let made = runner.run_json("new", &["new", &project.path.to_string_lossy(), "--unencrypted", "--no-open", "--json"], home.path())?;
    let marker = format!("m{}", random_hex(12));
    let user = User { runner: &runner, id: made["id"].as_str().unwrap_or_default().to_owned(), folder: project.path.clone(), files: marker.clone(), package: format!("p{}", random_hex(4)), marker };
    user.packages()?;
    let (echo, spin, given) = (format!("./echo-{}/echo", user.package), format!("./echo-{}/spin", user.package), format!("input={}", user.marker));
    let echoes = |when: &str| match user.run(&echo, &given, &[])? {
        true => Ok(()),
        false => Err(failed(format!("a run {when} didn't end well"))),
    };
    until("the rental at its new host", || {
        let now = shown()?;
        Ok(now["status"].is_object() && now["broken"].is_null())
    })?;
    echoes("on the rental")?;

    // Parked and woken, or restarted: another address, its own key.
    first.kill();
    first.port = free_loopback_port()?.to_string();
    first.start()?;
    if first.certificate()? != known {
        return Err(failed("a rental that starts again has another certificate"));
    }
    serves(format!("127.0.0.1:{}", first.port), known);
    echoes("after a restart at another address")?;

    // A box of a project that uses the rental.
    install(&home, &runner).await?;
    runner.run_ok("its machine", &["machine", "use", RENTAL], &user.folder)?;
    runner.run_ok_stdin("a box", &["apply", "-f", "-"], &user.folder, "lantern:\n  kind: image\n  journeys/shown/paint:\n    prompt: a paper lantern on a pier\n")?;
    let made = || user.cozy(&["get", "lantern", "--takes"]).map(|got| got.to_string().contains("\"file\":"));

    let held = user.send(&spin, &given, &[])?;
    let is = |wanted: &str| user.states().map(|runs| runs.iter().any(|(name, state)| *name == held && state == wanted));
    until("a run that goes", || is("in_progress"))?;
    let (address, came) = counted(second.port.clone()).await?;
    first.kill();
    serves(address, second.certificate()?);
    until("word of another machine", || Ok(shown()?["broken"]["code"] == "machine_changed"))?;
    let refused = runner.run_raw("a run for it", &["run", &echo, &given, "--on", RENTAL, "--json"], &user.folder)?;
    let said = format!("{}{}", refused.stdout, refused.stderr);
    if refused.exit_code != 6 || !said.contains(CHANGED) || !said.contains("cozy machine accept") {
        return Err(failed(format!("a run for it should be refused, with what to do: {} {said}", refused.exit_code)));
    }
    let waits = || user.cozy(&["run", "ls"]).map(|listed| listed["runs"].as_array().into_iter().flatten().any(|run| run["name"] == held.as_str() && run["waiting"].as_str().is_some_and(|waiting| waiting.contains(CHANGED))));
    until("the waiting run's word of it", waits)?;
    runner.run_ok("a render that waits", &["render", "lantern", "--detach"], &user.folder)?;
    let (calcifer, token) = calcifer(&runner)?;
    let waits = tokio::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let asked = http_client()?.get(format!("{calcifer}/v1/projects/{}", user.id)).bearer_auth(&token).send().await.map_err(|e| failed(e.to_string()))?;
        let project: Value = asked.json().await.map_err(|e| failed(e.to_string()))?;
        match &project["queue"][0]["no_machine"]["line"] {
            Value::String(line) if line.contains(CHANGED) => break,
            _ if tokio::time::Instant::now() > waits => return Err(failed(format!("the waiting render doesn't say so: {}", project["queue"]))),
            _ => tokio::time::sleep(std::time::Duration::from_millis(200)).await,
        }
    }
    let (came_before, found) = (came.load(Ordering::SeqCst), scan_dir_for_plaintext(second.at, user.marker.as_bytes())?);
    if came_before != 0 || !found.is_empty() || made()? {
        return Err(failed(format!("the other machine should have heard nothing: {came_before} connections, {found:?}")));
    }

    runner.run_ok("use it as a new machine", &["machine", "accept", RENTAL], home.path())?;
    until("the waiting run, on the new machine", || is("in_progress"))?;
    if came.load(Ordering::SeqCst) == 0 || !shown()?["broken"].is_null() {
        return Err(failed("the run doesn't go on the new machine"));
    }
    until("the waiting render", made)?;
    user.cozy(&["run", "cancel", &held])?;
    echoes("on the new machine")?;
    project.mark_succeeded();
    Ok(json!({"connections_before": came_before, "connections_after": came.load(Ordering::SeqCst)}))
}
