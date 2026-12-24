//! The owner's API keys (cl-1464): what an app that speaks OpenAI's API keeps in its settings, as the lock record's bearer is new at every
//! start. One opens `/v1/openai` and nothing else (`loopback::admitted`). Each has a name, so one app's is revoked alone, and the one
//! project it works in, as such an app names none. `~/.cozy/keys/api-keys.json` (0600) holds each one's SHA-256 digest, never the key, and is
//! read whenever one is brought, so one revoked is refused from then on.
use std::{
    io::ErrorKind,
    sync::{Arc, Mutex},
};

use ::api::{
    calcifer::{ApiKey, ApiKeyList, CreatedApiKey, NewApiKey},
    error::Error,
};
use aws_lc_rs::constant_time::verify_slices_are_equal;
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use platform::{durable, paths::Home};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use tracing::warn;

use crate::api::{Api, Refusal, parse};

/// A key as its file holds it.
#[derive(Serialize, Deserialize)]
struct Held {
    #[serde(flatten)]
    key: ApiKey,
    sha256: String,
}

/// One change at a time: each reads the file and writes it whole.
static CHANGING: Mutex<()> = Mutex::new(());

fn digest(key: &str) -> String {
    hex::encode(Sha256::digest(key))
}

/// The keys, oldest first.
fn read(home: &Home) -> Result<Vec<Held>, Error> {
    let path = home.api_keys();
    let unreadable =
        |why: String| Error::internal("api_keys_unreadable", format!("{}: {why}", path.display()));
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| unreadable(e.to_string())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(vec![]),
        Err(e) => Err(unreadable(e.to_string())),
    }
}

/// Carries out `change` and keeps what it leaves; one refused changes nothing.
fn change<T>(
    home: &Home,
    change: impl FnOnce(&mut Vec<Held>) -> Result<T, Error>,
) -> Result<T, Error> {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let mut held = read(home)?;
    let done = change(&mut held)?;
    let path = home.api_keys();
    let bytes = serde_json::to_vec_pretty(&held).expect("API keys serialize");
    durable::private_dir(&home.keys())
        .and_then(|()| durable::replace(&path, &bytes, 0o600))
        .map_err(|e| Error::internal("api_keys_unwritable", format!("{}: {e}", path.display())))?;
    Ok(done)
}

/// `work` on the keys' file, away from the threads that answer requests.
async fn on_disk<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Error> + Send + 'static,
) -> Result<T, Refusal> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|e| Err(Error::internal("api_keys_task", e.to_string())))
        .map_err(Refusal)
}

/// The project of the key `presented` is; None when it's none of them, or their file can't be read.
pub(crate) async fn project(home: &Home, presented: &str) -> Option<String> {
    let home = home.clone();
    let held = on_disk(move || read(&home))
        .await
        .inspect_err(|e| warn!(code = %e.0.code, "no API key is admitted: {}", e.0.message))
        .ok()?;
    let presented = digest(presented);
    held.into_iter()
        .find(|held| verify_slices_are_equal(presented.as_bytes(), held.sha256.as_bytes()).is_ok())
        .map(|held| held.key.project)
}

/// `key` as a client lists it, its project's name with it.
fn listed(api: &Api, key: ApiKey) -> ApiKey {
    let project_name = crate::project::known(api, &key.project)
        .ok()
        .map(|project| project.name);
    ApiKey {
        project_name,
        ..key
    }
}

/// `GET /v1/api-keys`.
pub(crate) async fn list(State(api): State<Arc<Api>>) -> Result<Json<ApiKeyList>, Refusal> {
    let api_keys = on_disk(move || {
        let held = read(api.machines.hubs.home())?.into_iter().rev();
        Ok(held.map(|held| listed(&api, held.key)).collect())
    });
    Ok(Json(ApiKeyList {
        api_keys: api_keys.await?,
    }))
}

/// `POST /v1/api-keys`: the one answer that says the key.
pub(crate) async fn create(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<CreatedApiKey>, Refusal> {
    let asked: NewApiKey = parse(&body?)?;
    Ok(Json(on_disk(move || make(&api, &asked)).await?))
}

fn make(api: &Api, asked: &NewApiKey) -> Result<CreatedApiKey, Error> {
    let name = asked.name.trim();
    // A letter or digit: a URL can't name `..`, so nothing could revoke it.
    if name.chars().count() > 64
        || name.contains(char::is_control)
        || !name.contains(char::is_alphanumeric)
    {
        return Err(Error::validation(
            "api_key_name_invalid",
            "An API key's name is one line of up to 64 characters, with a letter or a digit in it.",
        ));
    }
    let project = crate::project::known(api, asked.project.trim())?;
    let address = api
        .browser_address
        .get()
        .ok_or_else(|| Error::unavailable("calcifer_starting", "Calcifer isn't listening yet."))?;
    let mut random = [0; 32];
    getrandom::fill(&mut random).expect("the OS provides randomness");
    // `sk-`: some apps take no OpenAI key without it.
    let key = format!("sk-cozy-{}", hex::encode(random));
    let made = ApiKey {
        name: name.to_owned(),
        project: project.id,
        project_name: None,
        created_at_ms: crate::store::now_ms(),
    };
    change(api.machines.hubs.home(), |held| {
        if held.iter().any(|held| held.key.name == made.name) {
            return Err(Error::conflict(
                "api_key_exists",
                format!("There's already an API key called {name}."),
            )
            .remedy("Revoke it, or pick another name. A key can't be shown again.")
            .next("cozy api-key ls"));
        }
        held.push(Held {
            key: made.clone(),
            sha256: digest(&key),
        });
        Ok(())
    })?;
    let api_key = ApiKey {
        project_name: Some(project.name),
        ..made
    };
    Ok(CreatedApiKey {
        api_key,
        key,
        base_url: format!("http://{address}{}", crate::responses::BASE),
    })
}

/// `DELETE /v1/api-keys/{name}`: the key it was.
pub(crate) async fn revoke(
    State(api): State<Arc<Api>>,
    Path(name): Path<String>,
) -> Result<Json<ApiKey>, Refusal> {
    let revoked = on_disk(move || {
        let revoked = change(api.machines.hubs.home(), |held| {
            match held.iter().position(|held| held.key.name == name) {
                Some(at) => Ok(held.remove(at).key),
                None => Err(Error::not_found(
                    "api_key_not_found",
                    format!("There's no API key called {name}."),
                )
                .next("cozy api-key ls")),
            }
        })?;
        Ok(listed(&api, revoked))
    });
    Ok(Json(revoked.await?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use serde_json::{Value, json};

    /// An API key opens OpenAI's routes, for its project; every other route refuses it word for word as it does a wrong bearer.
    #[tokio::test]
    async fn an_api_key_opens_openai_alone() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = ::api::config::Config::default();
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home.clone(),
            dir.path(),
            &config,
            false,
        );
        let api = Api::new(calcifer, machines, "the lock record's bearer");
        let made = ApiKey {
            name: "an app".into(),
            project: "its-project".into(),
            project_name: None,
            created_at_ms: 1,
        };
        change(&home, |held| {
            held.push(Held {
                key: made,
                sha256: digest("the key"),
            });
            Ok(())
        })
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app =
            crate::api::router(api).into_make_service_with_connect_info::<crate::loopback::Peer>();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let ask = async |method: &str, path: &str, bearer: &str| {
            let request = client
                .request(method.parse().unwrap(), format!("{base}{path}"))
                .bearer_auth(bearer);
            let answer = request
                .json(&json!({"model": "a/b", "input": "hi"}))
                .send()
                .await
                .unwrap();
            (answer.status(), answer.json::<Value>().await.unwrap())
        };

        let (_, answered) = ask("POST", "/v1/openai/responses", "the key").await;
        assert_eq!(answered["error"]["code"], "project_unknown", "{answered}");
        assert!(
            answered["error"]["message"]
                .as_str()
                .unwrap()
                .contains("its-project"),
            "{answered}"
        );
        for (method, path) in [
            ("GET", "/v1/projects"),
            ("GET", "/v1/runs"),
            ("POST", "/v1/runs"),
            ("GET", "/v1/models"),
            ("GET", "/v1/api-keys"),
            ("POST", "/v1/api-keys"),
            ("DELETE", "/v1/api-keys/an%20app"),
            ("GET", "/v1/settings"),
            ("GET", "/v1/events"),
            ("POST", "/v1/maintenance/source"),
            ("POST", "/v1/down"),
        ] {
            let refused = ask(method, path, "the key").await;
            assert_eq!(refused.0, StatusCode::UNAUTHORIZED, "{method} {path}");
            assert_eq!(
                refused,
                ask(method, path, "a wrong bearer").await,
                "{method} {path}"
            );
        }

        change(&home, |held| {
            held.clear();
            Ok(())
        })
        .unwrap();
        let (status, answered) = ask("POST", "/v1/openai/responses", "the key").await;
        assert_eq!(
            (status, answered["error"]["code"].as_str()),
            (StatusCode::UNAUTHORIZED, Some("unauthenticated"))
        );
        server.abort();
    }
}
