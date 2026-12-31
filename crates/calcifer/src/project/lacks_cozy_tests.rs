//! cl-978: what a run of a package that says it needs a newer cozy says of that when it fails.
use ::api::{hub::release::Release, machine as v1};
use serde_json::json;

use super::{copied_tests::asked_as, migrate_tests::build_test_api};
use crate::{packages_store::InstallInput, store::RunJournal as _};

/// Going back to an older cozy leaves a package that needs the newer one. It runs, and only a failure that can come from that says so.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failure_names_the_needed_cozy_only_where_it_can_be_why() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api(temp.path());
    let dir = temp.path().join("causeway");
    std::fs::create_dir(&dir).unwrap();
    let root = super::made_new(&api, &dir, "causeway", false).unwrap();
    let function = json!({"name": "paint", "tool": {"label": "Paint"}, "module": "shown", "export": "paint", "request": {"fields": []},
        "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}});
    let installed = |name: &str, cozy: &str| {
        let interface_doc = json!({"format": "cozy.package/1", "package": format!("acme/{name}"), "release": "1.0.0", "cozy": cozy, "functions": [function]});
        let input = InstallInput { package: format!("acme/{name}"), version: "1.0.0".into(), summary: name.into(), wasm_bytes: b"\0asm\x01\0\0\0".to_vec(),
            expected_sha256: None, interface_doc, wit_version: None, signature: None, origin: None };
        api.packages.install(input).unwrap();
    };
    installed("lantern", ">=0.1.0");
    installed("kite", ">=0.1.0");
    let mut at = vec![api.packages.root().to_owned()];
    while let Some(dir) = at.pop() {
        for path in std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path()) {
            if path.is_dir() { at.push(path); continue; }
            // As its release would be had it said so when it was installed.
            if !path.ends_with("acme/lantern/release.json") { continue; }
            let kept: Release = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let checked = kept.check("").unwrap();
            let mut manifest = checked.interface;
            manifest["cozy"] = json!(">=99.0.0");
            std::fs::write(&path, serde_json::to_vec(&Release::own(&manifest, checked.module.as_ref())).unwrap()).unwrap();
        }
    }
    let api = { api.machines.close(); api.calcifer.close(); drop(api); build_test_api(temp.path()) };
    let run = asked_as(&api, &root, None, None, vec![]);
    let project = api.projects.open(&api, &root).unwrap();
    let row = super::RunOwner::of(&project, &api.calcifer).store().unwrap().run(run.as_str()).unwrap().unwrap();
    let said = |name: &str, status: &str, code: &str| {
        let row = crate::store::RunRow { target: format!("acme/{name}/paint@1.0.0"), ..row.clone() };
        let mut outcome = v1::Outcome { status: status.into(), reason: Some(v1::Reason { code: code.into(), message: "It ended.".into(), ..Default::default() }), ..Default::default() };
        api.calcifer.says_what_cozy_it_lacks(&row, &mut outcome);
        let reason = outcome.reason.unwrap();
        (reason.message, reason.detail)
    };
    let lacks = format!("acme/lantern says it needs Cozy 99.0.0 or newer, and this is Cozy {}", ::api::release());
    let unchanged = ("It ended.".to_owned(), String::new());
    assert_eq!(said("lantern", "failed", "wasm_instantiate_failed"), (format!("{lacks}."), "It ended.".into()));
    assert_eq!(said("lantern", "failed", "wasm_trap"), (format!("It crashed. {lacks}, which may be why."), "It ended.".into()));
    for (status, code) in [("failed", "wasm_guest_error"), ("failed", "machine_disk_full"), ("failed", "device_out_of_memory"), ("failed", "input_damaged"), ("canceled", "wasm_trap")] {
        assert_eq!(said("lantern", status, code), unchanged, "{status} {code}");
    }
    assert_eq!(said("kite", "failed", "wasm_instantiate_failed"), unchanged);
    api.machines.close();
    api.calcifer.close();
}
