use super::*;

#[test]
fn retired_python_local_code_returns_loud_refusal() {
    let err = retired_error();
    assert_eq!(err.code, "legacy_python_local_code_retired");
    assert!(err.message.contains("pyproject.toml"));
    assert!(err.message.contains(".wasm"));
}

#[test]
fn installed_errors_name_specific_machine() {
    let failed_run: Run = serde_json::from_value(serde_json::json!({
        "id": "r_00000000000000000000000000",
        "number": 42,
        "kind": "here",
        "target": "demo",
        "hub": "https://tensorhub.com",
        "machine": "amagi",
        "status": "failed",
        "created_at_ms": 0,
        "reason": {
            "code": "legacy_python_local_code_retired",
            "message": "retired"
        }
    }))
    .unwrap();
    let err = installed(failed_run).unwrap_err();
    assert_eq!(err.code, "local_install_failed");
    assert!(
        err.message.starts_with("amagi couldn't install this code:"),
        "expected machine name `amagi` in error message, got: {}",
        err.message
    );
    assert!(!err.message.contains("The machine"));

    let lost_run: Run = serde_json::from_value(serde_json::json!({
        "id": "r_00000000000000000000000001",
        "number": 43,
        "kind": "here",
        "target": "demo",
        "hub": "https://tensorhub.com",
        "machine": "local",
        "status": "failed",
        "created_at_ms": 0,
        "reason": {
            "code": ::api::calcifer::MACHINE_LOST,
            "message": "disconnected"
        }
    }))
    .unwrap();
    let err = installed(lost_run).unwrap_err();
    assert_eq!(err.code, "machine_ended");
    assert!(
        err.message.starts_with("local ended before it installed this code:"),
        "expected machine name `local` in error message, got: {}",
        err.message
    );
}
