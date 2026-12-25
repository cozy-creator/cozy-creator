//! Static author-boundary invariant for `qwen-lm`: every source file under `src/` must forbid
//! unsafe code and import ZERO raw backend / scheduler / VMM types.

#![forbid(unsafe_code)]

#[test]
fn zero_raw_backend_imports_in_qwen_lm_src() {
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let strassen_internal = concat!("strassen::", "internal");
    let forbidden = [
        "Engine",
        "CudaExecBackend",
        "LiveExecBackend",
        "varena",
        "cuda_ffi",
        "AuthorSession",
        "SessionRequestHost",
        "DeviceTensorStore",
        "HardwareBudget",
        "PlanLadder",
        "strassen::exec",
        strassen_internal,
        "DispatchToken",
    ];
    let mut checked = 0usize;
    for entry in std::fs::read_dir(&src_dir).expect("read crates/models/qwen-lm/src") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        checked += 1;
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(
            content.contains("#![forbid(unsafe_code)]"),
            "{} must declare #![forbid(unsafe_code)]",
            path.display()
        );
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for bad in forbidden {
                assert!(
                    !trimmed.contains(bad),
                    "forbidden raw backend reference '{bad}' in {}: {trimmed}",
                    path.display()
                );
            }
        }
    }
    assert!(checked >= 2, "expected at least lib.rs and qwen3.rs");
}
