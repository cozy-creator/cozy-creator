//! The disk a run asks for with a machine it rents itself (cl-1753). A machine with no GPU comes in sizes, each with its disk,
//! processors and memory, so the disk asked for is the size bought. Whoever rents one sees what it is; a run says what it needs.
use std::collections::BTreeSet;

use ::api::{
    interface::RECIPES,
    machine::{ModelChoice, RunKind, RunSpec},
    model_ref::ModelId,
    release::newest_listed,
};
use tensorfs::hf_remote;

use crate::machines::Machines;

/// More than any size has: the Hub gives the largest.
const LARGEST_GB: u32 = 300;

/// What the disk holds beside a job's models, as the Hub reckons it (`plannedWorkloadFixedOverheadGB`).
const FIXED_GB: u64 = 21;

/// The disk for a run of which nothing is known: the largest size of a machine with no GPU, and the Hub's default with one.
pub(crate) fn unsized_gb(sku: &str) -> Option<u32> {
    sku.eq_ignore_ascii_case("cpu").then_some(LARGEST_GB)
}

impl Machines {
    /// The disk for run `spec` on a new `sku`, whose machine is also written `staged` bytes: for a model job, what it reads and what it
    /// writes.
    pub(crate) async fn disk_gb(&self, hub: &str, sku: &str, spec: &RunSpec, staged: u64) -> Option<u32> {
        let largest = unsized_gb(sku)?;
        // A model job names its models here. A package's installation and a warm set name none.
        if spec.models.is_empty() || spec.kind != RunKind::Warm && !spec.entrypoint.starts_with(RECIPES) {
            return Some(largest);
        }
        let Some(read) = self.read_bytes(hub, spec).await else { return Some(largest) };
        let read = read + staged;
        // A model kept as it is is on the disk once. A converted one is written beside its source, at its size and a hundredth.
        let kept = spec.kind == RunKind::Warm && spec.weights_destination.is_empty() && spec.models.iter().all(|m| m.source.is_empty());
        let written = if kept { 0 } else { read + read / 100 };
        let needed = (read + written).div_ceil(1_000_000_000) + FIXED_GB;
        Some(u32::try_from(needed).map_or(largest, |needed| needed.min(largest)))
    }

    /// The bytes of the models `spec` names; none if one's aren't known before it runs.
    async fn read_bytes(&self, hub: &str, spec: &RunSpec) -> Option<u64> {
        let (mut bytes, mut seen) = (0, BTreeSet::new());
        for model in &spec.models {
            if !model.adapters.is_empty() {
                return None;
            }
            // What is written to the machine is `staged`.
            if model.source.starts_with("input://") || model.source.starts_with("object://") {
                continue;
            }
            if seen.insert((&model.source, &model.model, &model.release, &model.lane, &model.manifest)) {
                bytes += match model.source.is_empty() {
                    true => self.hub_bytes(hub, model).await?,
                    false => self.provider_bytes(&model.source).await?,
                };
            }
        }
        Some(bytes)
    }

    async fn hub_bytes(&self, hub: &str, model: &ModelChoice) -> Option<u64> {
        let id = ModelId::parse(&model.model).ok().filter(|id| id.org != "local")?;
        let card = self.hubs.reader(hub).ok()?.get_model(&id.org, &id.name).await.ok()?;
        let lanes = || card.releases.iter().flat_map(|release| release.lanes.values());
        let bytes = match (model.manifest.as_str(), model.release.as_str()) {
            ("", version) => {
                let release = match version {
                    "" => newest_listed(&card.releases, |r| &r.version),
                    version => card.releases.iter().find(|r| r.version == version),
                }?;
                // No lane named: its machine picks.
                release.lanes.iter().filter(|(lane, _)| model.lane.is_empty() || **lane == model.lane).map(|(_, lane)| lane.bytes).max()
            }
            (id, _) => card.checkpoints.iter().find(|c| c.id == id).map(|c| c.bytes).or_else(|| lanes().find(|l| l.checkpoint == id).map(|l| l.bytes)),
        }?;
        u64::try_from(bytes).ok().filter(|bytes| *bytes > 0)
    }

    async fn provider_bytes(&self, source: &str) -> Option<u64> {
        let spec = hf_remote::parse(source).ok()?;
        let mut access = hf_remote::Access::from_env();
        if let Some(token) = self.providers.as_ref().map(|p| p.huggingface.trim()).filter(|token| !token.is_empty()) {
            access.huggingface_token = format!("bearer {token}");
        }
        let listed = tokio::task::spawn_blocking(move || hf_remote::list(&spec, &access)).await.ok()?.ok()?;
        listed.members.iter().map(|member| member.length).sum()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use ::api::{calcifer::SubmitRun, config};
    use axum::{Json, Router, extract::Path, http::StatusCode, routing::{get, post}};
    use serde_json::{Value, json};

    use super::*;

    /// Asking too little, a run gets the size with 4 GB of memory, and a disk its models don't fit.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_run_on_its_own_machine_with_no_gpu_asks_for_the_disk_it_needs() {
        let asked = Arc::<Mutex<Value>>::default();
        let heard = asked.clone();
        let app = Router::new()
            .route("/v1/rental-skus", get(|| async { Json(json!([])) }))
            .route("/v1/rental-skus/{name}", get(|| async { Json(json!({"known": true, "offered": true})) }))
            .route("/v1/models/{org}/{name}", get(|Path((org, name)): Path<(String, String)>| async move {
                let gigabytes = match name.as_str() {
                    "small" => 5,
                    "large" => 40,
                    _ => return (StatusCode::NOT_FOUND, Json(json!({"error": {"kind": "not_found", "code": "model.not_found", "message": "No model"}}))),
                };
                let lane = |bytes: u64| json!({"checkpoint": format!("sha256:{}", "a".repeat(64)), "length": 9, "bytes": bytes, "header": {"sha256": "b".repeat(64), "length": 9}});
                let lanes = json!({"bf16": lane(gigabytes * 1_000_000_000), "fp8": lane(gigabytes * 500_000_000)});
                (StatusCode::OK, Json(json!({"model": {"org": org, "name": name}, "releases": [{"version": "1.0", "lanes": lanes}]})))
            }))
            .route("/v1/rental-quotes", post(move |Json(body): Json<Value>| async move {
                *heard.lock().unwrap() = body["container_disk_gb"].clone();
                Json(json!({"price_usd_micros_per_hour": 1, "container_disk_gb": 30, "expected_price": {}}))
            }));
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = config::Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let served = tokio::spawn(async move { axum::serve(listen, app).await.unwrap() }).abort_handle();
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        crate::runs::tests::signed_in(&home, &hub);
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = config::Config { hub_url: hub.clone(), ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &cfg, false);

        let model = |name: &str| ModelChoice { model: format!("acme/{name}"), ..Default::default() };
        let warm = |models, to: &str| RunSpec { kind: RunKind::Warm, models, weights_destination: to.into(), ..Default::default() };
        let held = ModelChoice { source: format!("object://sha256:{}/x.safetensors", "c".repeat(64)), ..Default::default() };
        let call = |entrypoint: &str| RunSpec { entrypoint: entrypoint.into(), models: vec![model("small")], ..Default::default() };
        for (what, on, spec, staged, disk) in [
            ("a download", "cpu", warm(vec![model("small")], ""), 0, json!(26)),
            ("a larger one", "cpu", warm(vec![model("large")], ""), 0, json!(61)),
            ("a copy to another model", "cpu", warm(vec![model("small")], "acme/copy"), 0, json!(32)),
            ("a file of 8 GB, converted", "cpu", warm(vec![held], "acme/file"), 8_000_000_000, json!(38)),
            ("a quantization, its model in two slots", "cpu", RunSpec { models: vec![model("small"), model("small")], ..call("quantize") }, 0, json!(32)),
            ("a model of unknown size", "cpu", warm(vec![model("gone")], ""), 0, json!(300)),
            ("any other function", "cpu", call("generate"), 0, json!(300)),
            ("a package's installation", "cpu", RunSpec { entrypoint: "generate".into(), ..warm(vec![], "") }, 0, json!(300)),
            ("a warm set", "cpu", RunSpec { set: Some(Default::default()), ..warm(vec![], "") }, 0, json!(300)),
            ("a card", "rtx-4090", warm(vec![model("large")], ""), 0, Value::Null),
        ] {
            let mut submit: SubmitRun = serde_json::from_value(json!({"on": format!("new:{on}"), "hub": hub.as_str(), "kind": "warm", "target": "x", "spec": spec})).unwrap();
            if staged > 0 {
                submit.inputs = vec![::api::calcifer::StagedInput { path: "x".into(), digest: ::api::ids::Digest::of(b"x"), length: staged }];
            }
            machines.run_quote(&submit).await.unwrap();
            assert_eq!(*asked.lock().unwrap(), disk, "{what}");
        }
        served.abort();
        machines.close();
        calcifer.close();
    }
}
