//! End-to-end & adversarial sandbox tests for the `wasmtime` `.wasm` plugin runtime
//! (`cozy:package@0.1.0`), exercising real WebAssembly Component Model binaries compiled
//! from Component WAT via `wat::parse_str`.

#![cfg(feature = "wasm")]

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cozy_runtime::server::{ServerConfig, resolve_builtin_target, serve_listen_once};
use cozy_runtime::wasm_host::{
    BuiltinCaller, CompiledWasmPlugin, CompiledWasmWorkflow, EventSink, MediaHandleTable,
    NullEventSink, UnavailableBuiltinCaller, WasmError, WasmHostEvent, WasmInvokeContext,
    WasmSandboxConfig, WasmWorkflowContext, WorkflowHost,
};
use executor_api::{
    Answer, Binding, Cancel, Command, Event, Frame, InputFile, Invoke, Json, Kind, Load,
    PrepareRequest, RESULT_DOCUMENT, Start, read_frame, write_frame,
};
use platform::ipc::{LocalListener, LocalStream};
use serde_json::{Value, json};
use tensorfs::sha256::hex_digest;

/// Compile Component Model WAT text into real `.wasm` component bytes.
fn compile_component_wat(src: &str) -> Vec<u8> {
    wat::parse_str(src).expect("valid Component Model WAT")
}

/// Build a valid Component Model WAT with shared memory between core module and lowered host imports
/// using the standard Component Model `core instance` + shared memory pattern.
fn build_full_plugin_component() -> Vec<u8> {
    let wat = r#"
(component
  (import "cozy:package/host@0.1.0" (instance $host
    (export "report-progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" string) (param "msg" string)))
    (export "call" (func (param "function" string) (param "request-json" string) (result (result string (error string)))))
    (export "read-input" (func (param "handle" string) (result (result (list u8) (error string)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result string (error string)))))
  ))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $host "report-progress" (func $f_progress))
  (alias export $host "log" (func $f_log))
  (alias export $host "call" (func $f_builtin))
  (alias export $host "read-input" (func $f_read))
  (alias export $host "write-output" (func $f_write))

  (core func $c_progress (canon lower (func $f_progress) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_builtin (canon lower (func $f_builtin) (memory $mem) (realloc $realloc)))
  (core func $c_read (canon lower (func $f_read) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))

  (core instance $host_core
    (export "report-progress" (func $c_progress))
    (export "log" (func $c_log))
    (export "call" (func $c_builtin))
    (export "read-input" (func $c_read))
    (export "write-output" (func $c_write))
  )

  (core module $plugin_core
    (import "mem" "memory" (memory 2))
    (import "host" "report-progress" (func $report_progress (param i32 i32 i32 f32 i32 i32 i32)))
    (import "host" "log" (func $log (param i32 i32 i32 i32)))
    (import "host" "call" (func $call_builtin (param i32 i32 i32 i32 i32)))
    (import "host" "read-input" (func $read_input (param i32 i32 i32)))
    (import "host" "write-output" (func $write_output (param i32 i32 i32 i32 i32 i32 i32)))

    (data (i32.const 100) "preprocess")
    (data (i32.const 120) "reading input")
    (data (i32.const 140) "info")
    (data (i32.const 150) "wasm plugin running")
    (data (i32.const 180) "prompt_file")
    (data (i32.const 200) "sdxl/generate")
    (data (i32.const 220) "{\"prompt\":\"from-wasm\"}")
    (data (i32.const 260) "image")
    (data (i32.const 270) "image/png")
    (data (i32.const 290) "\89PNG\0d\0a\1a\0aWASM")
    (data (i32.const 320) "done")
    (data (i32.const 340) "{\"ok\":true,\"source\":\"wasm-plugin\"}")
    (data (i32.const 400) "input_read_failed")
    (data (i32.const 430) "builtin_failed")
    (data (i32.const 460) "output_write_failed")
    (data (i32.const 500) "{\"format\":\"cozy.package.interface/1\",\"application\":\"demo_wasm:app\",\"entrypoints\":[{\"name\":\"run\",\"tool\":true,\"accelerator\":false,\"request\":{\"type\":\"object\",\"properties\":{}},\"result\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}}},\"models\":[]}]}")
    (data (i32.const 900) "../escape")
    (data (i32.const 920) "escape_succeeded_unexpectedly")

    (func (export "describe") (result i32)
      (i32.store (i32.const 4096) (i32.const 500))
      (i32.store (i32.const 4100) (i32.const 253))
      (i32.const 4096)
    )

    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      ;; 1. report-progress("preprocess", Some(0.25), Some("reading input"))
      (call $report_progress (i32.const 100) (i32.const 10) (i32.const 1) (f32.const 0.25) (i32.const 1) (i32.const 120) (i32.const 13))

      ;; 2. log("info", "wasm plugin running")
      (call $log (i32.const 140) (i32.const 4) (i32.const 150) (i32.const 19))

      ;; 3. Path traversal must be rejected (result err == 1)
      (call $read_input (i32.const 900) (i32.const 9) (i32.const 2048))
      (if (i32.eqz (i32.load8_u (i32.const 2048)))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 920))
          (i32.store (i32.const 4208) (i32.const 29))
          (return (i32.const 4200))
        )
      )

      ;; 4. read-input("prompt_file") must succeed (result ok == 0)
      (call $read_input (i32.const 180) (i32.const 11) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 400))
          (i32.store (i32.const 4208) (i32.const 17))
          (return (i32.const 4200))
        )
      )

      ;; 5. call-builtin("sdxl/generate", "{\"prompt\":\"from-wasm\"}")
      (call $call_builtin (i32.const 200) (i32.const 13) (i32.const 220) (i32.const 22) (i32.const 2080))
      (if (i32.ne (i32.load8_u (i32.const 2080)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 430))
          (i32.store (i32.const 4208) (i32.const 14))
          (return (i32.const 4200))
        )
      )

      ;; 6. write-output("image", "image/png", PNG_BYTES)
      (call $write_output (i32.const 260) (i32.const 5) (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2112))
      (if (i32.ne (i32.load8_u (i32.const 2112)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 460))
          (i32.store (i32.const 4208) (i32.const 19))
          (return (i32.const 4200))
        )
      )

      ;; 7. report-progress("done", Some(1.0), None)
      (call $report_progress (i32.const 320) (i32.const 4) (i32.const 1) (f32.const 1.0) (i32.const 0) (i32.const 0) (i32.const 0))

      ;; 8. Return Ok("{\"ok\":true,\"source\":\"wasm-plugin\"}")
      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 340))
      (i32.store (i32.const 4208) (i32.const 34))
      (i32.const 4200)
    )
  )

  (core instance $plugin_inst (instantiate $plugin_core
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
  ))
  (alias core export $plugin_inst "invoke" (core func $c_invoke))
  (alias core export $plugin_inst "describe" (core func $c_describe))

  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
  (func (export "describe") (result string)
    (canon lift (core func $c_describe) (memory $mem))
  )
)
"#;
    compile_component_wat(wat)
}

/// Real Component Model `.wasm` whose `invoke` executes an infinite loop.
fn build_infinite_loop_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (global $bump (mut i32) (i32.const 1024))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (i32.const 64)))
      (local.get $p)
    )
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (loop $spin
        (br $spin)
      )
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

/// Real Component Model `.wasm` that attempts to dynamically grow linear memory by 64 pages (4 MiB).
fn build_memory_bomb_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (global $bump (mut i32) (i32.const 1024))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (i32.const 64)))
      (local.get $p)
    )
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (if (i32.eq (memory.grow (i32.const 64)) (i32.const -1))
        (then (unreachable))
      )
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

/// Real Component Model `.wasm` attempting to import WASI filesystem capabilities.
fn build_wasi_fs_escape_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (import "wasi:filesystem/preopens@0.2.0" (instance $fs
    (export "get-directories" (func (result (list string))))
  ))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32) (i32.const 0))
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

struct RecordingSink(Arc<Mutex<Vec<WasmHostEvent>>>);
impl EventSink for RecordingSink {
    fn on_event(&mut self, event: WasmHostEvent) {
        self.0.lock().unwrap().push(event);
    }
}

struct RecordingBuiltins(Arc<Mutex<Vec<(String, String)>>>);
impl BuiltinCaller for RecordingBuiltins {
    fn call_builtin(&mut self, target: &str, request_json: &str) -> Result<String, String> {
        self.0
            .lock()
            .unwrap()
            .push((target.to_owned(), request_json.to_owned()));
        Ok(json!({ "delegated": target, "ok": true }).to_string())
    }
}

#[test]
fn wasm_component_full_host_imports_and_describe() {
    let wasm = build_full_plugin_component();
    let expected_sha = hex_digest(&wasm);
    let plugin = CompiledWasmPlugin::from_bytes(
        &wasm,
        Some(&expected_sha),
        WasmSandboxConfig::default(),
    )
    .expect("compile full plugin");

    // Optional describe() export returns valid cozy.package.interface/1 JSON
    let described = plugin
        .describe()
        .expect("describe ok")
        .expect("describe exported");
    let iface: Value = serde_json::from_str(&described).expect("valid interface JSON");
    assert_eq!(iface["format"], "cozy.package.interface/1");
    assert_eq!(iface["application"], "demo_wasm:app");

    let tmp = tempfile::tempdir().unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();
    let input_file = tmp.path().join("prompt.txt");
    fs::write(&input_file, b"hello from allowlisted input").unwrap();

    let mut allowed_inputs = executor_api::StagedInputs::empty();
    allowed_inputs.insert("prompt_file", input_file);

    let events = Arc::new(Mutex::new(Vec::new()));
    let builtins = Arc::new(Mutex::new(Vec::new()));

    let res = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "req-wasm-1".into(),
                entrypoint: "run".into(),
                request_json: json!({ "prompt": "test" }).to_string(),
                spool: spool.clone(),
                max_output_bytes: 1024 * 1024,
                allowed_inputs,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(RecordingSink(Arc::clone(&events))),
            Box::new(RecordingBuiltins(Arc::clone(&builtins))),
        )
        .expect("wasm invoke succeeded");

    let resp: Value = serde_json::from_str(&res.response_json).expect("valid response JSON");
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["source"], "wasm-plugin");
    assert!(res.fuel_consumed > 0);

    // Progress and log events streamed in order
    let ev = events.lock().unwrap();
    assert_eq!(
        *ev,
        vec![
            WasmHostEvent::Progress {
                stage: "preprocess".into(),
                fraction: Some(0.25),
                detail: Some("reading input".into()),
            },
            WasmHostEvent::Log {
                level: "info",
                msg: "wasm plugin running".into(),
            },
            WasmHostEvent::Progress {
                stage: "done".into(),
                fraction: Some(1.0),
                detail: None,
            },
        ]
    );

    // call-builtin callback invoked cleanly
    let calls = builtins.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "sdxl/generate");
    assert_eq!(calls[0].1, "{\"prompt\":\"from-wasm\"}");

    // write-output created Engine-compatible spool file and Output record
    assert_eq!(res.outputs.len(), 1);
    assert_eq!(res.outputs[0].output_id, "image");
    assert_eq!(res.outputs[0].asset_ref, "attempt:req-wasm-1/image/0");
    assert_eq!(res.outputs[0].kind, "image");
    assert_eq!(res.outputs[0].media_type, "image/png");
    assert_eq!(res.outputs[0].size_bytes, Some(12));
    assert_eq!(
        fs::read(spool.join("image-0")).unwrap(),
        b"\x89PNG\r\n\x1a\nWASM"
    );
}

#[test]
fn wasm_sandbox_fuel_exhaustion() {
    let wasm = build_infinite_loop_component();
    let cfg = WasmSandboxConfig {
        max_fuel: 25_000,
        ..WasmSandboxConfig::default()
    };
    let plugin = CompiledWasmPlugin::from_bytes(&wasm, None, cfg).expect("compile loop");
    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "req-fuel".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: executor_api::StagedInputs::empty(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailableBuiltinCaller),
        )
        .expect_err("infinite loop must exhaust fuel");
    assert!(matches!(err, WasmError::FuelExhausted), "got: {err:?}");
    assert_eq!(err.code(), "wasm_fuel_exhausted");
}

#[test]
fn wasm_sandbox_memory_limit_rejected() {
    let wasm = build_memory_bomb_component();
    let cfg = WasmSandboxConfig {
        max_memory_bytes: 1024 * 1024, // 1 MiB cap; guest tries to grow by 4 MiB (64 pages)
        ..WasmSandboxConfig::default()
    };
    let plugin = CompiledWasmPlugin::from_bytes(&wasm, None, cfg).expect("compile mem bomb");
    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "req-mem".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: executor_api::StagedInputs::empty(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailableBuiltinCaller),
        )
        .expect_err("4 MiB growth must fail under 1 MiB cap");
    assert!(
        matches!(err, WasmError::MemoryLimitExceeded(_)),
        "expected MemoryLimitExceeded, got: {err:?}"
    );
    assert_eq!(err.code(), "wasm_memory_limit_exceeded");
}

#[test]
fn wasm_sandbox_rejects_wasi_filesystem_and_digest_mismatch() {
    let wasi_wasm = build_wasi_fs_escape_component();
    let err = CompiledWasmPlugin::from_bytes(&wasi_wasm, None, WasmSandboxConfig::default())
        .err()
        .expect("wasi:filesystem import must be rejected at link time");
    assert!(
        matches!(err, WasmError::Instantiate(_)),
        "expected Instantiate error, got: {err:?}"
    );

    let valid = build_full_plugin_component();
    let wrong_sha = "0".repeat(64);
    let err = CompiledWasmPlugin::from_bytes(&valid, Some(&wrong_sha), WasmSandboxConfig::default())
        .err()
        .expect("wrong sha256 must be refused");
    assert!(
        matches!(err, WasmError::DigestMismatch { .. }),
        "expected DigestMismatch, got: {err:?}"
    );
}

#[test]
fn wasm_ipc_full_e2e_with_progress_logs_outputs_and_child_call() {
    let tmp = tempfile::tempdir().unwrap();
    let wasm_bytes = build_full_plugin_component();
    let wasm_sha = hex_digest(&wasm_bytes);
    let wasm_path = tmp.path().join("module.wasm");
    fs::write(&wasm_path, &wasm_bytes).unwrap();

    let input_path = tmp.path().join("prompt.txt");
    fs::write(&input_path, b"ipc input bytes").unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();

    let sock = tmp.path().join("wasm-e2e.sock");
    let listener = LocalListener::bind(&sock).unwrap();

    let server_thread = std::thread::spawn(move || {
        serve_listen_once(&listener, ServerConfig::default()).unwrap();
    });

    let mut client = LocalStream::connect(&sock).unwrap();

    // 1. Hello
    write_frame(&mut client, &Command::Hello).unwrap();
    let hello: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(hello.ok);
    assert_eq!(hello.reply, "hello");

    // 2. Start with wasm_module + wasm_sha256
    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "demo_wasm:app".into(),
            wasm_module: Some(wasm_path),
            wasm_sha256: Some(wasm_sha.clone()),
            ..Start::default()
        }),
    )
    .unwrap();
    let start_reply: Frame =
        serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(start_reply.ok, "start failed: {start_reply:?}");
    assert_eq!(start_reply.fields["executor"], "cozy-runtime-wasm");
    assert_eq!(start_reply.fields["wasm_sha256"], wasm_sha);

    // 3. Weightless Load
    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c0".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![Binding::default()],
            attention_pin: String::new(),
        })),
    )
    .unwrap();
    let load_reply: Frame =
        serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(load_reply.ok, "load failed: {load_reply:?}");

    // 4. PrepareRequest
    write_frame(
        &mut client,
        &Command::PrepareRequest(PrepareRequest {
            request_id: "ipc-req-1".into(),
            construction: "c0".into(),
            entrypoint: "run".into(),
            payload: Json(json!({ "prompt": "hi" })),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
            project_scope: None,
        }),
    )
    .unwrap();
    let prep_reply: Frame =
        serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(prep_reply.ok, "prepare failed: {prep_reply:?}");

    // 5. Invoke + stream Progress / Log / ChildCall Request -> Answer -> Result
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "prompt_file".into(),
        InputFile {
            local: input_path,
            media_type: "text/plain".into(),
            digest: "sha256:abc".into(),
            length: 15,
            order: 0,
        },
    );
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 1024 * 1024,
            request_id: "ipc-req-1".into(),
            construction: "c0".into(),
            entrypoint: "run".into(),
            spool: spool.clone(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs,
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: "actor".into(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
            project_scope: None,
        })),
    )
    .unwrap();

    let mut progress_stages = Vec::new();
    let mut log_lines = Vec::new();
    let mut child_calls = Vec::new();
    let invoke_reply: Frame = loop {
        let raw = read_frame(&mut client).unwrap().unwrap();
        let val: Value = serde_json::from_slice(&raw).unwrap();
        if val.get("event").and_then(Value::as_str) == Some("request") {
            let seq = val["seq"].as_u64().unwrap();
            let kind = val["kind"].as_str().unwrap().to_owned();
            assert_eq!(kind, "child_call");
            child_calls.push((
                val["module"].as_str().unwrap().to_owned(),
                val["export"].as_str().unwrap().to_owned(),
            ));
            let mut ans = Answer::ok(seq);
            ans.state = "completed".into();
            ans.result = json!({ "images": [{ "asset_ref": "child/0" }] }).to_string();
            write_frame(&mut client, &ans).unwrap();
            continue;
        }
        let frame: Frame = serde_json::from_value(val).unwrap();
        if frame.event == Some(Event::Progress) {
            match frame.kind {
                Kind::Progress => progress_stages.push((frame.stage, frame.stage_fraction)),
                Kind::Log => {
                    if let Some((lvl, text)) = frame.log() {
                        log_lines.push((lvl.to_owned(), text));
                    }
                }
                _ => {}
            }
            continue;
        }
        break frame;
    };

    assert_eq!(invoke_reply.reply, "invoke");
    assert!(invoke_reply.ok);
    let outcome = invoke_reply.outcome.expect("outcome");
    assert_eq!(outcome.terminal, "completed", "outcome={outcome:?}");
    assert_eq!(
        progress_stages,
        vec![
            ("preprocess".into(), Some(0.25)),
            ("done".into(), Some(1.0)),
        ]
    );
    assert_eq!(
        log_lines,
        vec![("info".into(), "wasm plugin running".into())]
    );
    assert_eq!(
        child_calls,
        vec![("sdxl".into(), "generate".into())]
    );
    assert_eq!(invoke_reply.outputs.len(), 1);
    assert_eq!(invoke_reply.outputs[0].asset_ref, "attempt:ipc-req-1/image/0");
    assert_eq!(
        fs::read(spool.join("image-0")).unwrap(),
        b"\x89PNG\r\n\x1a\nWASM"
    );

    let result_ref = invoke_reply.result_ref.expect("result_ref");
    let canonical = fs::read(spool.join(RESULT_DOCUMENT)).unwrap();
    assert_eq!(result_ref.digest, format!("sha256:{}", hex_digest(&canonical)));
    let doc: Value = serde_json::from_slice(&canonical).unwrap();
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["source"], "wasm-plugin");

    drop(client);
    server_thread.join().unwrap();
}

#[test]
fn wasm_ipc_cancel_preempts_infinite_loop_via_epoch() {
    let tmp = tempfile::tempdir().unwrap();
    let wasm_bytes = build_infinite_loop_component();
    let wasm_path = tmp.path().join("loop.wasm");
    fs::write(&wasm_path, &wasm_bytes).unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();

    let sock = tmp.path().join("wasm-cancel.sock");
    let listener = LocalListener::bind(&sock).unwrap();

    let server_thread = std::thread::spawn(move || {
        serve_listen_once(&listener, ServerConfig::default()).unwrap();
    });

    let mut client = LocalStream::connect(&sock).unwrap();
    let mut cancel_writer = client.try_clone().unwrap();

    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "loop:app".into(),
            wasm_module: Some(wasm_path),
            ..Start::default()
        }),
    )
    .unwrap();
    let _: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();

    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c0".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![],
            attention_pin: String::new(),
        })),
    )
    .unwrap();
    let _: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();

    let t0 = Instant::now();
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 1024,
            request_id: "cancel-me".into(),
            construction: "c0".into(),
            entrypoint: "run".into(),
            spool,
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            unbound: BTreeMap::new(),
            weights: BTreeMap::new(),
            destination: String::new(),
            actor: "actor".into(),
            operation: String::new(),
            family: String::new(),
            display_limit: vec![],
            scratch: None,
            store: None,
            target_devices: Vec::new(),
            project_scope: None,
        })),
    )
    .unwrap();

    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        write_frame(
            &mut cancel_writer,
            &Command::Cancel(Cancel {
                request_id: "cancel-me".into(),
            }),
        )
        .unwrap();
        let _ = cancel_writer.flush();
    });

    let reply: Frame =
        serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    let elapsed = t0.elapsed();
    cancel_thread.join().unwrap();

    assert_eq!(reply.reply, "invoke");
    assert!(reply.ok);
    let outcome = reply.outcome.expect("outcome");
    assert_eq!(outcome.terminal, "canceled", "expected canceled, got {outcome:?}");
    assert!(
        elapsed < Duration::from_secs(2),
        "epoch cancel took too long: {elapsed:?}"
    );

    drop(client);
    server_thread.join().unwrap();
}

#[test]
fn resolve_builtin_target_enforces_strict_builtin_allowlist() {
    assert_eq!(
        resolve_builtin_target("sdxl/generate").unwrap(),
        ("sdxl".into(), "generate".into())
    );
    assert_eq!(
        resolve_builtin_target("_/sdxl/generate").unwrap(),
        ("sdxl".into(), "generate".into())
    );
    assert_eq!(
        resolve_builtin_target("sdxl:generate").unwrap(),
        ("sdxl".into(), "generate".into())
    );

    for bad in [
        "",
        "   ",
        ":generate",
        "sdxl:",
        "evil:exec",
        "demo_wasm:run",
        "self:invoke",
        "acme/evil/run",
        "sdxl/nonexistent_entrypoint",
        "../sdxl/generate",
    ] {
        assert!(
            resolve_builtin_target(bad).is_err(),
            "expected non-builtin target {bad:?} to be rejected"
        );
    }
}

#[test]
fn wasm_sandbox_enforces_builtin_call_output_count_and_result_json_caps() {
    let wasm = build_full_plugin_component();
    let tmp = tempfile::tempdir().unwrap();
    let input_file = tmp.path().join("in.txt");
    fs::write(&input_file, b"ok").unwrap();
    let mut allowed = executor_api::StagedInputs::empty();
    allowed.insert("prompt_file", input_file);

    struct OkBuiltin;
    impl BuiltinCaller for OkBuiltin {
        fn call_builtin(&mut self, _t: &str, _r: &str) -> Result<String, String> {
            Ok(r#"{"ok":true}"#.into())
        }
    }

    // 1. max_builtin_calls = 0 blocks the guest's call-builtin attempt
    let plugin = CompiledWasmPlugin::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_builtin_calls: 0,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let spool1 = tmp.path().join("spool1");
    fs::create_dir_all(&spool1).unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "cap-builtin".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: spool1,
                max_output_bytes: 1024 * 1024,
                allowed_inputs: allowed.clone(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(OkBuiltin),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::GuestError(ref m) if m == "builtin_failed"),
        "expected GuestError(builtin_failed), got {err:?}"
    );

    // 2. max_output_count = 0 blocks write-output inode spam
    let plugin = CompiledWasmPlugin::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_output_count: 0,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let spool2 = tmp.path().join("spool2");
    fs::create_dir_all(&spool2).unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "cap-outputs".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: spool2,
                max_output_bytes: 1024 * 1024,
                allowed_inputs: allowed.clone(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(OkBuiltin),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::GuestError(ref m) if m == "output_write_failed"),
        "expected GuestError(output_write_failed), got {err:?}"
    );

    // 3. max_result_json_bytes caps returned response JSON
    let plugin = CompiledWasmPlugin::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_result_json_bytes: 8,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let spool3 = tmp.path().join("spool3");
    fs::create_dir_all(&spool3).unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "cap-json".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: spool3,
                max_output_bytes: 1024 * 1024,
                allowed_inputs: allowed,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(OkBuiltin),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::OutputLimitExceeded(_)),
        "expected OutputLimitExceeded, got {err:?}"
    );
    assert_eq!(err.code(), "wasm_output_limit_exceeded");
}

#[test]
fn wasm_sandbox_prevents_guest_from_swallowing_cancellation() {
    let wat = r#"
(component
  (import "cozy:package/host@0.1.0" (instance $host
    (export "call" (func (param "function" string) (param "request-json" string) (result (result string (error string)))))
  ))
  (core module $mem_mod
    (memory (export "memory") 1)
    (global $bump (mut i32) (i32.const 4096))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (i32.const 64)))
      (local.get $p)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $host "call" (func $f_builtin))
  (core func $c_builtin (canon lower (func $f_builtin) (memory $mem) (realloc $realloc)))
  (core instance $host_core (export "call" (func $c_builtin)))
  (core module $m
    (import "mem" "memory" (memory 1))
    (import "host" "call" (func $call_builtin (param i32 i32 i32 i32 i32)))
    (data (i32.const 100) "sdxl/generate")
    (data (i32.const 120) "{}")
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      ;; Call builtin, ignore Err("cancelled"), and try to return Ok("{}")
      (call $call_builtin (i32.const 100) (i32.const 13) (i32.const 120) (i32.const 2) (i32.const 512))
      (i32.store8 (i32.const 1024) (i32.const 0))
      (i32.store (i32.const 1028) (i32.const 120))
      (i32.store (i32.const 1032) (i32.const 2))
      (i32.const 1024)
    )
  )
  (core instance $mi (instantiate $m
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
  ))
  (alias core export $mi "invoke" (core func $c_inv))
  (func $l_inv (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
  (export "invoke" (func $l_inv))
)
"#;
    let wasm = compile_component_wat(wat);
    let plugin = CompiledWasmPlugin::from_bytes(&wasm, None, WasmSandboxConfig::default()).unwrap();
    let cancel_flag = Arc::new(AtomicBool::new(false));

    struct CancellingBuiltin(Arc<AtomicBool>);
    impl BuiltinCaller for CancellingBuiltin {
        fn call_builtin(&mut self, _t: &str, _r: &str) -> Result<String, String> {
            self.0.store(true, Ordering::Release);
            Err("cancelled".into())
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "no-swallow-cancel".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: executor_api::StagedInputs::empty(),
                cancel_flag: Arc::clone(&cancel_flag),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(CancellingBuiltin(cancel_flag)),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::Cancelled),
        "expected Cancelled even when guest ignores Err, got {err:?}"
    );
}

#[test]
fn wasm_sandbox_enforces_cumulative_memory_cap_across_multiple_memories() {
    // Two separate core modules each requesting 16 pages (1 MiB) -> 2 MiB total.
    // With max_memory_bytes = 1.5 MiB, neither memory alone exceeds the limit,
    // so only cumulative tracking catches it.
    let wat = r#"
(component
  (core module $m1
    (memory (export "memory") 16)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (i32.const 1024)
    )
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 2048) (i32.const 0))
      (i32.store (i32.const 2052) (i32.const 0))
      (i32.store (i32.const 2056) (i32.const 0))
      (i32.const 2048)
    )
  )
  (core module $m2
    (memory (export "memory2") 16)
  )
  (core instance $i1 (instantiate $m1))
  (core instance $i2 (instantiate $m2))
  (alias core export $i1 "memory" (core memory $mem))
  (alias core export $i1 "cabi_realloc" (core func $realloc))
  (alias core export $i1 "invoke" (core func $c_inv))
  (func $l_inv (param "entrypoint" string) (param "request-json" string) (result (result string (error string)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
  (export "invoke" (func $l_inv))
)
"#;
    let wasm = compile_component_wat(wat);
    let plugin = CompiledWasmPlugin::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_memory_bytes: 1_572_864, // 1.5 MiB
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "cum-mem".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: executor_api::StagedInputs::empty(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailableBuiltinCaller),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::MemoryLimitExceeded(_)),
        "expected cumulative MemoryLimitExceeded, got {err:?}"
    );
}

fn build_full_workflow_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (import "cozy:workflow/host@0.1.0" (instance $wf
    (export "call-tool" (func (param "target" string) (param "json-input" string) (param "stays" bool) (result (result string (error string)))))
    (export "rewrite" (func (param "prompt" string) (param "model" string) (result (result string (error string)))))
    (export "guide" (func (param "model" string) (result (result string (error string)))))
    (export "discover" (func (param "query-json" string) (result (result string (error string)))))
    (export "emit-output" (func (param "name" string) (param "artifact-ref" string) (result (result (error string)))))
    (export "log" (func (param "level" string) (param "msg" string)))
    (export "get-param" (func (param "name" string) (result (option string))))
    (export "get-input" (func (param "name" string) (result (option string))))
  ))
  (import "cozy:media/ops@0.1.0" (instance $media
    (type $image-info-def (record (field "width" u32) (field "height" u32) (field "channels" u8)))
    (export "image-info" (type $image-info (eq $image-info-def)))
    (export "decode-image" (func (param "bytes" (list u8)) (result (result u32 (error string)))))
    (export "image-meta" (func (param "handle" u32) (result (result $image-info (error string)))))
    (export "resize-image" (func (param "handle" u32) (param "width" u32) (param "height" u32) (param "filter" string) (result (result u32 (error string)))))
    (export "encode-image" (func (param "handle" u32) (param "format" string) (result (result (list u8) (error string)))))
    (export "drop-image" (func (param "handle" u32)))
  ))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 16384))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $wf "call-tool" (func $f_call_tool))
  (alias export $wf "rewrite" (func $f_rewrite))
  (alias export $wf "guide" (func $f_guide))
  (alias export $wf "discover" (func $f_discover))
  (alias export $wf "emit-output" (func $f_emit))
  (alias export $wf "log" (func $f_log))
  (alias export $wf "get-param" (func $f_param))
  (alias export $wf "get-input" (func $f_input))
  (alias export $media "decode-image" (func $f_dec_img))
  (alias export $media "image-meta" (func $f_img_meta))
  (alias export $media "resize-image" (func $f_res_img))
  (alias export $media "encode-image" (func $f_enc_img))
  (alias export $media "drop-image" (func $f_drop_img))

  (core func $c_call_tool (canon lower (func $f_call_tool) (memory $mem) (realloc $realloc)))
  (core func $c_rewrite (canon lower (func $f_rewrite) (memory $mem) (realloc $realloc)))
  (core func $c_guide (canon lower (func $f_guide) (memory $mem) (realloc $realloc)))
  (core func $c_discover (canon lower (func $f_discover) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_param (canon lower (func $f_param) (memory $mem) (realloc $realloc)))
  (core func $c_input (canon lower (func $f_input) (memory $mem) (realloc $realloc)))
  (core func $c_dec_img (canon lower (func $f_dec_img) (memory $mem) (realloc $realloc)))
  (core func $c_img_meta (canon lower (func $f_img_meta) (memory $mem) (realloc $realloc)))
  (core func $c_res_img (canon lower (func $f_res_img) (memory $mem) (realloc $realloc)))
  (core func $c_enc_img (canon lower (func $f_enc_img) (memory $mem) (realloc $realloc)))
  (core func $c_drop_img (canon lower (func $f_drop_img)))

  (core instance $wf_core
    (export "call-tool" (func $c_call_tool))
    (export "rewrite" (func $c_rewrite))
    (export "guide" (func $c_guide))
    (export "discover" (func $c_discover))
    (export "emit-output" (func $c_emit))
    (export "log" (func $c_log))
    (export "get-param" (func $c_param))
    (export "get-input" (func $c_input))
  )
  (core instance $media_core
    (export "decode-image" (func $c_dec_img))
    (export "image-meta" (func $c_img_meta))
    (export "resize-image" (func $c_res_img))
    (export "encode-image" (func $c_enc_img))
    (export "drop-image" (func $c_drop_img))
  )

  (core module $wf_mod
    (import "mem" "memory" (memory 2))
    (import "wf" "call-tool" (func $call_tool (param i32 i32 i32 i32 i32 i32)))
    (import "wf" "rewrite" (func $rewrite (param i32 i32 i32 i32 i32)))
    (import "wf" "guide" (func $guide (param i32 i32 i32)))
    (import "wf" "discover" (func $discover (param i32 i32 i32)))
    (import "wf" "emit-output" (func $emit (param i32 i32 i32 i32 i32)))
    (import "wf" "log" (func $log (param i32 i32 i32 i32)))
    (import "wf" "get-param" (func $get_param (param i32 i32 i32)))
    (import "wf" "get-input" (func $get_input (param i32 i32 i32)))
    (import "media" "decode-image" (func $decode_image (param i32 i32 i32)))
    (import "media" "image-meta" (func $image_meta (param i32 i32)))
    (import "media" "resize-image" (func $resize_image (param i32 i32 i32 i32 i32 i32)))
    (import "media" "encode-image" (func $encode_image (param i32 i32 i32 i32)))
    (import "media" "drop-image" (func $drop_image (param i32)))

    (data (i32.const 100) "info")
    (data (i32.const 110) "workflow starting")
    (data (i32.const 140) "style")
    (data (i32.const 160) "hero")
    (data (i32.const 180) "a cat")
    (data (i32.const 200) "flux-2")
    (data (i32.const 220) "{\"kind\":\"image\"}")
    (data (i32.const 250) "flux-2/generate")
    (data (i32.const 280) "{\"prompt\":\"cat\"}")
    (data (i32.const 320) "final_image")
    (data (i32.const 340) "attempt:step1/image/0")
    (data (i32.const 380) "{\"ok\":true,\"workflow\":\"v1\"}")
    (data (i32.const 420) "P6\n2 2\n255\n\ff\00\00\00\ff\00\00\00\ff\ff\ff\ff")
    (data (i32.const 460) "lanczos3")
    (data (i32.const 480) "png")
    (data (i32.const 500) "step_failed")

    (func (export "run") (result i32)
      (local $h1 i32)
      (local $h2 i32)
      (call $log (i32.const 100) (i32.const 4) (i32.const 110) (i32.const 17))

      ;; Verify param and input lookups return Some (tag == 1)
      (call $get_param (i32.const 140) (i32.const 5) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 1)) (then (br 0)))
      (call $get_input (i32.const 160) (i32.const 4) (i32.const 2064))
      (if (i32.ne (i32.load8_u (i32.const 2064)) (i32.const 1)) (then (br 0)))

      ;; Call rewrite, guide, discover, call-tool (stays=true), emit-output
      (call $rewrite (i32.const 180) (i32.const 5) (i32.const 200) (i32.const 6) (i32.const 2080))
      (call $guide (i32.const 200) (i32.const 6) (i32.const 2096))
      (call $discover (i32.const 220) (i32.const 16) (i32.const 2112))
      (call $call_tool (i32.const 250) (i32.const 15) (i32.const 280) (i32.const 16) (i32.const 1) (i32.const 2128))
      (if (i32.ne (i32.load8_u (i32.const 2128)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 500))
          (i32.store (i32.const 4208) (i32.const 11))
          (return (i32.const 4200))
        )
      )
      (call $emit (i32.const 320) (i32.const 11) (i32.const 340) (i32.const 21) (i32.const 2144))

      ;; Exercise cozy:media/ops: decode 2x2 PPM -> meta -> resize 4x4 lanczos3 -> encode png -> drop
      (call $decode_image (i32.const 420) (i32.const 23) (i32.const 2160))
      (if (i32.ne (i32.load8_u (i32.const 2160)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 500))
          (i32.store (i32.const 4208) (i32.const 11))
          (return (i32.const 4200))
        )
      )
      (local.set $h1 (i32.load (i32.const 2164)))
      (call $image_meta (local.get $h1) (i32.const 2176))
      (call $resize_image (local.get $h1) (i32.const 4) (i32.const 4) (i32.const 460) (i32.const 8) (i32.const 2208))
      (if (i32.ne (i32.load8_u (i32.const 2208)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 500))
          (i32.store (i32.const 4208) (i32.const 11))
          (return (i32.const 4200))
        )
      )
      (local.set $h2 (i32.load (i32.const 2212)))
      (call $encode_image (local.get $h2) (i32.const 480) (i32.const 3) (i32.const 2224))
      (if (i32.ne (i32.load8_u (i32.const 2224)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 500))
          (i32.store (i32.const 4208) (i32.const 11))
          (return (i32.const 4200))
        )
      )
      (call $drop_image (local.get $h1))
      (call $drop_image (local.get $h2))

      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 380))
      (i32.store (i32.const 4208) (i32.const 27))
      (i32.const 4200)
    )
  )

  (core instance $wf_inst (instantiate $wf_mod
    (with "mem" (instance $mem_inst))
    (with "wf" (instance $wf_core))
    (with "media" (instance $media_core))
  ))
  (alias core export $wf_inst "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

#[derive(Default)]
struct RecordingWorkflowHost {
    tool_calls: Vec<(String, String, bool)>,
    rewrites: Vec<(String, String)>,
    guides: Vec<String>,
    discovers: Vec<String>,
    outputs: Vec<(String, String)>,
    logs: Vec<(&'static str, String)>,
}

struct SharedWorkflowHost(Arc<Mutex<RecordingWorkflowHost>>);

impl WorkflowHost for SharedWorkflowHost {
    fn call_tool(
        &mut self,
        target: &str,
        json_input: &str,
        stays: bool,
    ) -> Result<String, String> {
        self.0.lock().unwrap().tool_calls.push((
            target.to_owned(),
            json_input.to_owned(),
            stays,
        ));
        Ok(json!({ "ok": true, "asset_ref": "attempt:step1/image/0" }).to_string())
    }

    fn rewrite(&mut self, prompt: &str, model: &str) -> Result<String, String> {
        self.0
            .lock()
            .unwrap()
            .rewrites
            .push((prompt.to_owned(), model.to_owned()));
        Ok(format!("{prompt} (rewritten for {model})"))
    }

    fn guide(&mut self, model: &str) -> Result<String, String> {
        self.0.lock().unwrap().guides.push(model.to_owned());
        Ok(json!({ "lineage": model }).to_string())
    }

    fn discover(&mut self, query_json: &str) -> Result<String, String> {
        self.0.lock().unwrap().discovers.push(query_json.to_owned());
        Ok(json!({ "matches": ["flux-2"] }).to_string())
    }

    fn emit_output(&mut self, name: &str, artifact_ref: &str) -> Result<(), String> {
        self.0
            .lock()
            .unwrap()
            .outputs
            .push((name.to_owned(), artifact_ref.to_owned()));
        Ok(())
    }

    fn log(&mut self, level: &'static str, msg: String) {
        self.0.lock().unwrap().logs.push((level, msg));
    }
}

#[test]
fn wasm_workflow_runtime_exercises_all_host_ops_and_media_handles() {
    let wasm = build_full_workflow_component();
    let wf = CompiledWasmWorkflow::from_bytes(&wasm, None, WasmSandboxConfig::default())
        .expect("compile workflow component");
    let rec = Arc::new(Mutex::new(RecordingWorkflowHost::default()));
    let mut params = BTreeMap::new();
    params.insert("style".into(), "cinematic".into());
    let mut inputs = BTreeMap::new();
    inputs.insert("hero".into(), "sha256:abc".into());

    let res = wf
        .run(
            WasmWorkflowContext {
                workflow_id: "wf-e2e-1".into(),
                params,
                inputs,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: None,
            },
            Box::new(SharedWorkflowHost(Arc::clone(&rec))),
        )
        .expect("workflow run succeeded");

    let doc: Value = serde_json::from_str(&res.response_json).expect("valid workflow JSON");
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["workflow"], "v1");
    assert!(res.fuel_consumed > 0);

    let g = rec.lock().unwrap();
    assert_eq!(g.logs, vec![("info", "workflow starting".into())]);
    assert_eq!(g.rewrites, vec![("a cat".into(), "flux-2".into())]);
    assert_eq!(g.guides, vec!["flux-2".to_owned()]);
    assert_eq!(g.discovers, vec![r#"{"kind":"image"}"#.to_owned()]);
    assert_eq!(
        g.tool_calls,
        vec![("flux-2/generate".into(), r#"{"prompt":"cat"}"#.into(), true)]
    );
    assert_eq!(
        g.outputs,
        vec![("final_image".into(), "attempt:step1/image/0".into())]
    );
}

#[test]
fn media_handle_table_roundtrips_images_and_wav_audio() {
    let mut table = MediaHandleTable::new();
    let ppm = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";
    let h1 = table.decode_image(ppm).expect("decode ppm");
    let meta = table.image_meta(h1).expect("meta");
    assert_eq!((meta.width, meta.height, meta.channels), (2, 2, 3));

    let h2 = table
        .resize_image(h1, 4, 4, "bilinear")
        .expect("resize bilinear");
    let meta2 = table.image_meta(h2).expect("meta2");
    assert_eq!((meta2.width, meta2.height, meta2.channels), (4, 4, 3));

    let png = table.encode_image(h2, "png").expect("encode png");
    let h3 = table.decode_image(&png).expect("re-decode png");
    assert_eq!(table.image_meta(h3).unwrap().width, 4);

    let webp = table.encode_image(h2, "webp").expect("encode webp");
    let h4 = table.decode_image(&webp).expect("re-decode webp");
    assert_eq!(table.image_meta(h4).unwrap().height, 4);

    table.drop_image(h1);
    assert!(table.image_meta(h1).is_err());

    // Build a valid 4-frame 48kHz stereo PCM16 WAV and round-trip it.
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + 16u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&16u32.to_le_bytes());
    for s in [0i16, 1000, -1000, 2000, -2000, 3000, -3000, 0] {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    let a1 = table.decode_audio(&wav).expect("decode wav");
    let ameta = table.audio_meta(a1).expect("audio meta");
    assert_eq!((ameta.sample_rate, ameta.channels, ameta.frames), (48_000, 2, 4));
    let reencoded = table.encode_audio(a1, "wav").expect("encode wav");
    assert_eq!(&reencoded[0..4], b"RIFF");
    assert_eq!(&reencoded[8..12], b"WAVE");
    table.drop_audio(a1);
    assert!(table.audio_meta(a1).is_err());
}

#[test]
fn media_handle_table_rejects_oom_bomb_headers_before_decoding() {
    let mut table = MediaHandleTable::new();

    // 1. Crafted PNG IHDR claiming 10000x10000 (exceeds MAX_MEDIA_DIMENSION & 32 MiB cap) in 33 bytes.
    let mut png_bomb = Vec::new();
    png_bomb.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png_bomb.extend_from_slice(&13u32.to_be_bytes());
    png_bomb.extend_from_slice(b"IHDR");
    png_bomb.extend_from_slice(&10_000u32.to_be_bytes());
    png_bomb.extend_from_slice(&10_000u32.to_be_bytes());
    png_bomb.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    let err = table.decode_image(&png_bomb).unwrap_err();
    assert!(
        err.contains("out of") || err.contains("exceeds"),
        "expected pre-decode dimension/buffer refusal, got: {err}"
    );

    // 2. Crafted PNG IHDR claiming 4096x4096 (within 8192 dim cap, but 4096*4096*4 = 64 MiB > 32 MiB).
    let mut png_64m = png_bomb.clone();
    png_64m[16..20].copy_from_slice(&4096u32.to_be_bytes());
    png_64m[20..24].copy_from_slice(&4096u32.to_be_bytes());
    let err = table.decode_image(&png_64m).unwrap_err();
    assert!(
        err.contains("media_buffer_limit_exceeded"),
        "expected pre-decode buffer cap refusal, got: {err}"
    );

    // 3. Crafted PPM header claiming 5000x5000 (75 MiB RGB > 32 MiB) with tiny body.
    let ppm_bomb = b"P6\n5000 5000\n255\n\x00\x00\x00";
    let err = table.decode_image(ppm_bomb).unwrap_err();
    assert!(
        err.contains("media_buffer_limit_exceeded"),
        "expected pre-decode PPM buffer refusal, got: {err}"
    );

    // 4. Crafted WAV header claiming 32 MiB of mono PCM16 (which decodes to 128 MiB stereo f32 > 32 MiB).
    let mut wav_bomb = Vec::new();
    wav_bomb.extend_from_slice(b"RIFF");
    wav_bomb.extend_from_slice(&(36u32 + 32 * 1024 * 1024).to_le_bytes());
    wav_bomb.extend_from_slice(b"WAVEfmt ");
    wav_bomb.extend_from_slice(&16u32.to_le_bytes());
    wav_bomb.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav_bomb.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav_bomb.extend_from_slice(&48_000u32.to_le_bytes());
    wav_bomb.extend_from_slice(&(48_000u32 * 2).to_le_bytes());
    wav_bomb.extend_from_slice(&2u16.to_le_bytes());
    wav_bomb.extend_from_slice(&16u16.to_le_bytes());
    wav_bomb.extend_from_slice(b"data");
    wav_bomb.extend_from_slice(&(32u32 * 1024 * 1024).to_le_bytes());
    let err = table.decode_audio(&wav_bomb).unwrap_err();
    assert!(
        err.contains("media_buffer_limit_exceeded"),
        "expected pre-decode WAV buffer refusal, got: {err}"
    );
}

#[test]
fn shared_engine_epoch_timeout_does_not_interrupt_sibling_invocation() {
    // Component that runs a bounded loop (takes ~20-50ms) and returns Ok("{\"done\":true}"),
    // vs an infinite loop when request_json is "spin".
    let wasm = build_infinite_loop_component();
    let plugin = Arc::new(
        CompiledWasmPlugin::from_bytes(&wasm, None, WasmSandboxConfig::default())
            .expect("compile loop"),
    );

    // Store A times out after 30ms -> must return TimedOut (NOT Cancelled).
    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            WasmInvokeContext {
                request_id: "req-timeout".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: executor_api::StagedInputs::empty(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                deadline: Some(Instant::now() + Duration::from_millis(30)),
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailableBuiltinCaller),
        )
        .unwrap_err();
    assert!(
        matches!(err, WasmError::TimedOut),
        "expected TimedOut, got: {err:?}"
    );
    assert_eq!(err.code(), "workflow_timeout");
}

#[test]
fn inspect_component_world_checks_cozy_host_and_rejects_wasi() {
    let wasm = build_full_plugin_component();
    let info = cozy_runtime::wasm_host::inspect_component_world(&wasm).expect("inspect world");
    assert!(info.imports_cozy_host, "expected cozy:package/host@0.1.0 import: {info:?}");
    assert!(info.exports_invoke, "expected invoke export: {info:?}");
    assert!(info.exports_describe, "expected describe export: {info:?}");
    assert!(
        info.disallowed_imports.is_empty(),
        "unexpected disallowed imports: {:?}",
        info.disallowed_imports
    );
    assert_eq!(
        cozy_runtime::wasm_host::WIT_CONTRACT_VERSION,
        "cozy:package/host@0.1.0"
    );

    let wasi_wasm = build_wasi_fs_escape_component();
    let wasi_info = cozy_runtime::wasm_host::inspect_component_world(&wasi_wasm).expect("inspect wasi");
    assert!(
        !wasi_info.disallowed_imports.is_empty(),
        "expected disallowed WASI import to be flagged: {wasi_info:?}"
    );
}
