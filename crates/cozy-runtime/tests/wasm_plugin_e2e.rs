//! End-to-end IPC server tests for `cozy-runtime` hosting `cozy:package@0.3.0` components
//! via `cozy-wasm-host`, including multi-module SHA-256 caching across `Start` switches.

#![cfg(feature = "wasm")]

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::time::{Duration, Instant};

use cozy_model_catalog::models::qwen3_5::AskInput;
use cozy_plugin_spec::ModelInputs;
use cozy_runtime::server::{ServerConfig, parse_child_call_target, serve_listen_once};
use cozy_wasm_host::WIT_PACKAGE_CONTRACT_VERSION;
use executor_api::{
    Answer, Binding, CallInterface, Cancel, Command, Event, ForgetProject, Frame, GiveBackRam, InputFile, Invoke, Json, Kind,
    Load, PrepareRequest, RESULT_DOCUMENT, Start, read_frame, write_frame,
};
use platform::ipc::{LocalListener, LocalStream};
use serde_json::{Value, json};
use tensorfs::sha256::hex_digest;

fn compile_component_wat(src: &str) -> Vec<u8> {
    wat::parse_str(src).expect("valid Component Model WAT")
}

fn build_full_package_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (export "[method]artifact.read-bytes" (func (param "self" (borrow $art)) (result (result (list u8) (error $err)))))
    (type $call_spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $call_spec (eq $call_spec_t)))
    (type $call_out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $call_out (eq $call_out_t)))
    (export "progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "call" (func (param "spec" $call_spec) (result (result $call_out (error $err)))))
    (export "get-input" (func (param "name" string) (result (option (own $art)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))
    (type $llm_req_t (record
      (field "model" (option string)) (field "system" (option string)) (field "prompt" string) (field "images" (list string))
      (field "max-tokens" (option u32)) (field "temperature" (option f32)) (field "json-schema" (option string))))
    (export "llm-request" (type $llm_req (eq $llm_req_t)))
    (type $llm_resp_t (record (field "text" string) (field "model" string) (field "finish-reason" (option string))))
    (export "llm-response" (type $llm_resp (eq $llm_resp_t)))
    (export "llm-ask" (func (param "req" $llm_req) (result (result $llm_resp (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))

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

  (alias export $host "progress" (func $f_progress))
  (alias export $host "log" (func $f_log))
  (alias export $host "call" (func $f_call))
  (alias export $host "get-input" (func $f_get_input))
  (alias export $host "[method]artifact.read-bytes" (func $f_art_read))
  (alias export $host "write-output" (func $f_write))
  (alias export $host "llm-ask" (func $f_llm))

  (core func $c_progress (canon lower (func $f_progress) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core func $c_get_input (canon lower (func $f_get_input) (memory $mem)))
  (core func $c_art_read (canon lower (func $f_art_read) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_llm (canon lower (func $f_llm) (memory $mem) (realloc $realloc)))
  (core func $c_art_drop (canon resource.drop $hart))

  (core instance $host_core
    (export "progress" (func $c_progress))
    (export "log" (func $c_log))
    (export "call" (func $c_call))
    (export "get-input" (func $c_get_input))
    (export "art-read" (func $c_art_read))
    (export "write-output" (func $c_write))
    (export "llm-ask" (func $c_llm))
    (export "art-drop" (func $c_art_drop))
  )

  (core module $pkg_core
    (import "mem" "memory" (memory 2))
    (import "host" "progress" (func $progress (param i32 i32 i32 f32 i32 i32 i32)))
    (import "host" "log" (func $log (param i32 i32 i32)))
    (import "host" "call" (func $call_builtin (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "get-input" (func $get_input (param i32 i32 i32)))
    (import "host" "art-read" (func $art_read (param i32 i32)))
    (import "host" "write-output" (func $write_output (param i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "llm-ask" (func $llm_ask (param i32 i32)))
    (import "host" "art-drop" (func $art_drop (param i32)))

    (data (i32.const 100) "preprocess")
    (data (i32.const 120) "reading input")
    (data (i32.const 150) "wasm package running")
    (data (i32.const 180) "prompt_file")
    (data (i32.const 1180) "flux.3-klein/generate")
    (data (i32.const 220) "{\"prompt\":\"from-wasm\"}")
    (data (i32.const 260) "image")
    (data (i32.const 270) "image/png")
    (data (i32.const 290) "\89PNG\0d\0a\1a\0aWASM")
    (data (i32.const 320) "done")
    (data (i32.const 340) "{\"ok\":true,\"source\":\"wasm-package\"}")
    (data (i32.const 400) "err")
    (data (i32.const 500) "{\"format\":\"cozy.package/1\",\"package\":\"acme/demo_wasm\",\"release\":\"0.3.0\",\"functions\":[]}")
    (data (i32.const 900) "../escape")
    (data (i32.const 1000) "what is it?")
    (data (i32.const 1020) "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    (data (i32.const 1100) "{\"type\":\"object\"}")

    (func (export "describe") (result i32)
      (i32.store (i32.const 4096) (i32.const 500))
      (i32.store (i32.const 4100) (i32.const 87))
      (i32.const 4096)
    )

    (func $fail (result i32)
      (i32.store8 (i32.const 4200) (i32.const 1))
      (i32.store (i32.const 4204) (i32.const 400))
      (i32.store (i32.const 4208) (i32.const 3))
      (i32.store (i32.const 4212) (i32.const 400))
      (i32.store (i32.const 4216) (i32.const 3))
      (i32.store8 (i32.const 4220) (i32.const 0))
      (i32.const 4200)
    )

    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      (local $in_art i32)
      (call $progress (i32.const 100) (i32.const 10) (i32.const 1) (f32.const 0.25) (i32.const 1) (i32.const 120) (i32.const 13))
      (call $log (i32.const 1) (i32.const 150) (i32.const 20))

      ;; Path traversal handle must return None (tag 0).
      (call $get_input (i32.const 900) (i32.const 9) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; Allowlisted staged input must return Some(artifact) (tag 1) and read-bytes -> Ok (tag 0).
      (call $get_input (i32.const 180) (i32.const 11) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 1))
        (then (return (call $fail)))
      )
      (local.set $in_art (i32.load (i32.const 2052)))
      (call $art_read (local.get $in_art) (i32.const 2060))
      (call $art_drop (local.get $in_art))
      (if (i32.ne (i32.load8_u (i32.const 2060)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; call(call-spec { target, input-json, memo-key: none })
      (call $call_builtin (i32.const 1180) (i32.const 21) (i32.const 220) (i32.const 22) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2080))
      (if (i32.ne (i32.load8_u (i32.const 2080)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; llm-ask of no named model, with an image (its list at 3100) and a schema; what it answers is logged.
      (i32.store (i32.const 3024) (i32.const 1000))
      (i32.store (i32.const 3028) (i32.const 11))
      (i32.store (i32.const 3100) (i32.const 1020))
      (i32.store (i32.const 3104) (i32.const 71))
      (i32.store (i32.const 3032) (i32.const 3100))
      (i32.store (i32.const 3036) (i32.const 1))
      (i32.store (i32.const 3056) (i32.const 1))
      (i32.store (i32.const 3060) (i32.const 1100))
      (i32.store (i32.const 3064) (i32.const 17))
      (call $llm_ask (i32.const 3000) (i32.const 3200))
      (if (i32.ne (i32.load8_u (i32.const 3200)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $log (i32.const 1) (i32.load (i32.const 3204)) (i32.load (i32.const 3208)))

      (call $write_output (i32.const 260) (i32.const 5) (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2120))
      (if (i32.ne (i32.load8_u (i32.const 2120)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $art_drop (i32.load (i32.const 2124)))

      (call $progress (i32.const 320) (i32.const 4) (i32.const 1) (f32.const 1.0) (i32.const 0) (i32.const 0) (i32.const 0))

      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 340))
      (i32.store (i32.const 4208) (i32.const 35))
      (i32.const 4200)
    )
  )

  (core instance $pkg_inst (instantiate $pkg_core
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
  ))

  (alias core export $pkg_inst "invoke" (core func $c_invoke))
  (alias core export $pkg_inst "describe" (core func $c_describe))

  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
  (func (export "describe") (result string)
    (canon lift (core func $c_describe) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

fn build_constant_response_component(tag: &str) -> Vec<u8> {
    let payload = format!(r#"{{"pkg":"{tag}"}}"#);
    let len = payload.len();
    let escaped = payload.replace('"', "\\\"");
    compile_component_wat(&format!(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m
    (memory (export "memory") 1)
    (data (i32.const 128) "{escaped}")
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 512) (i32.const 0))
      (i32.store (i32.const 516) (i32.const 128))
      (i32.store (i32.const 520) (i32.const {len}))
      (i32.const 512)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#
    ))
}

fn build_infinite_loop_component() -> Vec<u8> {
    compile_component_wat(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (loop $spin (br $spin))
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

fn make_invoke(request_id: &str, construction: &str, spool: std::path::PathBuf, inputs: BTreeMap<String, InputFile>) -> Invoke {
    Invoke {
        tensorfs: None,
        max_output_bytes: 1024 * 1024,
        request_id: request_id.into(),
        construction: construction.into(),
        entrypoint: "run".into(),
        spool,
        deadline_s: None,
        attention_kernel: String::new(),
        attention_capture: String::new(),
        bits: 0,
        inputs,
        trees: BTreeMap::new(),
        sources: BTreeMap::new(),
        strengths: BTreeMap::new(),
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
        attempt_id: None,
        scope_id: None,
        worker_incarnation: 0,
        gpus: Vec::new(),
        group_generation: 0,
        vram_budget: None,
        host_ram_credit_bytes: None,
        nccl_bootstrap: None,
        store_leases: Vec::new(),
        resume_checkpoint: false,
    }
}

#[test]
fn wasm_ipc_full_e2e_with_progress_logs_outputs_and_child_call() {
    let tmp = tempfile::tempdir().unwrap();
    let wasm_bytes = build_full_package_component();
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

    write_frame(&mut client, &Command::Hello).unwrap();
    let hello: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(hello.ok);
    assert_eq!(hello.reply, "hello");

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
    assert_eq!(start_reply.fields["wasm_wit"], WIT_PACKAGE_CONTRACT_VERSION);
    assert_eq!(start_reply.fields["wasm_cache_hit"], false);

    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c0".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![Binding::default()],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        })),
    )
    .unwrap();
    let load_reply: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event == Some(Event::ResidencyReport) {
            continue;
        }
        break f;
    };
    assert!(load_reply.ok, "load failed: {load_reply:?}");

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

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "prompt_file".into(),
        InputFile {
            local: input_path,
            media_type: "text/plain".into(),
            digest: "sha256:abc".into(),
            length: 15,
            order: 0,
            ..InputFile::default()
        },
    );
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(make_invoke("ipc-req-1", "c0", spool.clone(), inputs))),
    )
    .unwrap();

    let mut progress_stages = Vec::new();
    let mut log_lines = Vec::new();
    let mut child_calls = Vec::new();
    let mut asked = None;
    let invoke_reply: Frame = loop {
        let raw = read_frame(&mut client).unwrap().unwrap();
        let val: Value = serde_json::from_slice(&raw).unwrap();
        if val.get("event").and_then(Value::as_str) == Some("request") {
            let seq = val["seq"].as_u64().unwrap();
            assert_eq!(val["kind"].as_str().unwrap(), "child_call");
            let (module, export) = (
                val["module"].as_str().unwrap().to_owned(),
                val["export"].as_str().unwrap().to_owned(),
            );
            let mut ans = Answer::ok(seq);
            ans.state = "completed".into();
            ans.result = json!({ "images": [{ "asset_ref": "child/0" }] }).to_string();
            if export == "ask" {
                let call: Value = serde_json::from_str(val["payload"].as_str().unwrap()).unwrap();
                asked = Some(
                    AskInput::from_wire_value(call["payload"].clone())
                        .expect("`ask` takes what llm-ask sends"),
                );
                ans.result = json!({ "texts": ["{\"it\":\"a fox\"}"] }).to_string();
            }
            child_calls.push((module, export));
            write_frame(&mut client, &ans).unwrap();
            continue;
        }
        let frame: Frame = serde_json::from_value(val).unwrap();
        if frame.event == Some(Event::ResidencyReport) {
            continue;
        }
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
    assert_eq!(outcome.terminal, "succeeded", "outcome={outcome:?}");
    assert_eq!(
        progress_stages,
        vec![("preprocess".into(), Some(0.25)), ("done".into(), Some(1.0))]
    );
    assert_eq!(
        log_lines,
        vec![
            ("info".into(), "wasm package running".into()),
            ("info".into(), r#"{"it":"a fox"}"#.into()),
        ]
    );
    assert_eq!(
        child_calls,
        vec![
            ("flux_3_klein".into(), "generate".into()),
            ("qwen3_5".into(), "ask".into())
        ]
    );
    let asked = asked.expect("llm-ask reached `ask`");
    assert_eq!(
        (asked.prompt.as_str(), asked.images.len()),
        ("what is it?", 1)
    );
    assert_eq!(asked.schema, Some(json!({ "type": "object" })));
    assert_eq!(invoke_reply.outputs.len(), 1);
    assert_eq!(invoke_reply.outputs[0].asset_ref, "attempt:ipc-req-1/image/0");
    assert_eq!(
        fs::read(spool.join("image-0")).unwrap(),
        b"\x89PNG\r\n\x1a\nWASM"
    );

    let result_ref = invoke_reply.result_ref.expect("result_ref");
    let canonical = fs::read(spool.join(RESULT_DOCUMENT)).unwrap();
    assert_eq!(
        result_ref.digest,
        format!("sha256:{}", hex_digest(&canonical))
    );
    let doc: Value = serde_json::from_slice(&canonical).unwrap();
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["source"], "wasm-package");

    drop(client);
    server_thread.join().unwrap();
}

#[test]
fn wasm_ipc_caches_multiple_compiled_packages_by_sha256_across_start_switches() {
    let tmp = tempfile::tempdir().unwrap();
    let wasm_a = build_constant_response_component("alpha");
    let sha_a = hex_digest(&wasm_a);
    let path_a = tmp.path().join("alpha.wasm");
    fs::write(&path_a, &wasm_a).unwrap();

    let wasm_b = build_constant_response_component("beta");
    let sha_b = hex_digest(&wasm_b);
    let path_b = tmp.path().join("beta.wasm");
    fs::write(&path_b, &wasm_b).unwrap();

    let sock = tmp.path().join("wasm-multi.sock");
    let listener = LocalListener::bind(&sock).unwrap();
    let server_thread = std::thread::spawn(move || {
        serve_listen_once(&listener, ServerConfig::default()).unwrap();
    });
    let mut client = LocalStream::connect(&sock).unwrap();

    // Start + Load alpha (cold compile)
    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "alpha:app".into(),
            wasm_module: Some(path_a.clone()),
            wasm_sha256: Some(sha_a.clone()),
            ..Start::default()
        }),
    )
    .unwrap();
    let s1: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(s1.ok);
    assert_eq!(s1.fields["wasm_cache_hit"], false);

    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c-alpha".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        })),
    )
    .unwrap();
    let l1: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event != Some(Event::ResidencyReport) {
            break f;
        }
    };
    assert!(l1.ok && !l1.reused);

    // Switch Start + Load beta (cold compile, must NOT wipe c-alpha!)
    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "beta:app".into(),
            wasm_module: Some(path_b.clone()),
            wasm_sha256: Some(sha_b.clone()),
            ..Start::default()
        }),
    )
    .unwrap();
    let s2: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(s2.ok);
    assert_eq!(s2.fields["wasm_cache_hit"], false);

    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c-beta".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        })),
    )
    .unwrap();
    let l2: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event != Some(Event::ResidencyReport) {
            break f;
        }
    };
    assert!(l2.ok && !l2.reused);

    // Invoke c-alpha directly while beta is the most recent Start -> still loaded & returns alpha!
    let spool_a = tmp.path().join("spool-a");
    fs::create_dir_all(&spool_a).unwrap();
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(make_invoke("req-a", "c-alpha", spool_a.clone(), BTreeMap::new()))),
    )
    .unwrap();
    let r_a: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event != Some(Event::ResidencyReport) {
            break f;
        }
    };
    assert_eq!(r_a.outcome.as_ref().unwrap().terminal, "succeeded");
    let doc_a: Value = serde_json::from_slice(&fs::read(spool_a.join(RESULT_DOCUMENT)).unwrap()).unwrap();
    assert_eq!(doc_a["pkg"], "alpha");

    // Switch Start back to alpha -> cache hit!
    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "alpha:app".into(),
            wasm_module: Some(path_a),
            wasm_sha256: Some(sha_a),
            ..Start::default()
        }),
    )
    .unwrap();
    let s3: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(s3.ok);
    assert_eq!(s3.fields["wasm_cache_hit"], true);

    // Invoke c-beta -> still loaded & returns beta!
    let spool_b = tmp.path().join("spool-b");
    fs::create_dir_all(&spool_b).unwrap();
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(make_invoke("req-b", "c-beta", spool_b.clone(), BTreeMap::new()))),
    )
    .unwrap();
    let r_b: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event != Some(Event::ResidencyReport) {
            break f;
        }
    };
    assert_eq!(r_b.outcome.as_ref().unwrap().terminal, "succeeded");
    let doc_b: Value = serde_json::from_slice(&fs::read(spool_b.join(RESULT_DOCUMENT)).unwrap()).unwrap();
    assert_eq!(doc_b["pkg"], "beta");

    drop(client);
    server_thread.join().unwrap();
}

/// A worker over a real socket, with a package loaded as `c0` whose call never ends by itself.
fn worker_with_an_endless_call(dir: &std::path::Path) -> (LocalStream, std::thread::JoinHandle<()>) {
    let wasm_bytes = build_infinite_loop_component();
    let wasm_path = dir.join("loop.wasm");
    fs::write(&wasm_path, &wasm_bytes).unwrap();
    let sock = dir.join("wasm-cancel.sock");
    let listener = LocalListener::bind(&sock).unwrap();

    let server_thread = std::thread::spawn(move || {
        serve_listen_once(&listener, ServerConfig::default()).unwrap();
    });

    let mut client = LocalStream::connect(&sock).unwrap();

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
            store_leases: Vec::new(),
        })),
    )
    .unwrap();
    let load_r: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event == Some(Event::ResidencyReport) {
            continue;
        }
        break f;
    };
    assert!(load_r.ok);
    (client, server_thread)
}

/// The next reply, past what the worker says of itself.
fn next_reply(client: &mut LocalStream) -> Frame {
    loop {
        let frame: Frame = serde_json::from_slice(&read_frame(&mut *client).unwrap().unwrap()).unwrap();
        if frame.event != Some(Event::ResidencyReport) {
            return frame;
        }
    }
}

/// A project that is locked and other programs that need RAM don't wait for the call that runs.
#[test]
fn saved_chats_leave_ram_while_a_call_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut client, server_thread) = worker_with_an_endless_call(tmp.path());
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();
    const CHAT: usize = 1 << 20;
    for project in ["locked", "open"] {
        strassen::author::leave_a_chat(project, CHAT);
    }
    let left = |bytes: usize| {
        let since = Instant::now();
        while strassen::author::saved_chats_bytes() != bytes as u64 {
            assert!(since.elapsed() < Duration::from_secs(20), "{} bytes are left", strassen::author::saved_chats_bytes());
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    write_frame(&mut client, &Command::Invoke(Box::new(make_invoke("endless", "c0", spool, BTreeMap::new())))).unwrap();
    write_frame(&mut client, &Command::ForgetProject(ForgetProject { project: "locked".into() })).unwrap();
    left(CHAT);
    write_frame(&mut client, &Command::GiveBackRam(GiveBackRam { bytes: CHAT as u64, needed: 0 })).unwrap();
    left(0);
    write_frame(&mut client, &Command::Cancel(Cancel { request_id: "endless".into() })).unwrap();
    // The call was still running: what came after it is answered after it.
    let ended = next_reply(&mut client);
    assert_eq!((ended.reply.as_str(), ended.outcome.expect("outcome").terminal.as_str()), ("invoke", "canceled"));
    assert_eq!(next_reply(&mut client).reply, "forget_project");
    drop(client);
    server_thread.join().unwrap();
}

#[test]
fn wasm_ipc_cancel_preempts_infinite_loop_via_epoch() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut client, server_thread) = worker_with_an_endless_call(tmp.path());
    let mut cancel_writer = client.try_clone().unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();

    let t0 = Instant::now();
    write_frame(
        &mut client,
        &Command::Invoke(Box::new(make_invoke("cancel-me", "c0", spool, BTreeMap::new()))),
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

    let reply: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event == Some(Event::ResidencyReport) {
            continue;
        }
        break f;
    };
    let elapsed = t0.elapsed();
    cancel_thread.join().unwrap();

    assert_eq!(reply.reply, "invoke");
    assert!(reply.ok);
    let outcome = reply.outcome.expect("outcome");
    assert_eq!(
        outcome.terminal, "canceled",
        "expected canceled, got {outcome:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "epoch cancel took too long: {elapsed:?}"
    );

    drop(client);
    server_thread.join().unwrap();
}

#[test]
fn parse_child_call_target_accepts_builtins_and_wasm_packages_while_rejecting_malformed() {
    let wasm_child_hash = "0123456789abcdef";
    let call_interfaces = vec![CallInterface {
        module: "acme/child-filter".into(),
        export: "apply".into(),
        package: "acme/child-filter".into(),
        schema_hash: wasm_child_hash.into(),
        self_call: false,
        builtin: None,
    }];

    // Built-ins still normalize cleanly and carry verified non-zero schema hashes.
    for target in [
        "flux.3-klein/generate",
        "_/flux.3-klein/generate",
        "flux-3-klein/generate",
        "flux_3_klein:generate",
    ] {
        let (module, export, hash) = parse_child_call_target(target, &call_interfaces, None, "run")
            .unwrap_or_else(|e| panic!("expected {target:?} to parse: {e}"));
        assert_eq!((module.as_str(), export.as_str()), ("flux_3_klein", "generate"));
        assert_ne!(hash, 0, "built-in target {target:?} must carry verified schema_hash");
    }

    // `.wasm` targets in `Start.call_interfaces` resolve with their canonical schema_hash.
    let (m, e, h) = parse_child_call_target("acme/child-filter/apply", &call_interfaces, None, "run")
        .expect("wasm target in call_interfaces must parse");
    assert_eq!((m.as_str(), e.as_str()), ("acme/child-filter", "apply"));
    assert_eq!(format!("{h:016x}"), wasm_child_hash);

    // Caller-pinned `calls[].schema_hash` is scoped strictly to the active caller entrypoint.
    let pkg_iface = json!({
        "format": "cozy.package/1",
        "package": "acme/multi",
        "release": "0.1.0",
        "functions": [
            {
                "name": "entry_a",
                "calls": [{ "package": "acme/child-filter", "function": "apply", "schema_hash": "aaaaaaaaaaaaaaaa" }]
            },
            {
                "name": "entry_b",
                "calls": [{ "package": "acme/child-filter", "function": "apply", "schema_hash": "bbbbbbbbbbbbbbbb" }]
            },
            {
                "name": "entry_unpinned"
            }
        ]
    });
    let (_, _, h_a) = parse_child_call_target("acme/child-filter/apply", &call_interfaces, Some(&pkg_iface), "entry_a").unwrap();
    let (_, _, h_b) = parse_child_call_target("acme/child-filter/apply", &call_interfaces, Some(&pkg_iface), "entry_b").unwrap();
    let (_, _, h_u) = parse_child_call_target("acme/child-filter/apply", &call_interfaces, Some(&pkg_iface), "entry_unpinned").unwrap();
    assert_eq!(format!("{h_a:016x}"), "aaaaaaaaaaaaaaaa");
    assert_eq!(format!("{h_b:016x}"), "bbbbbbbbbbbbbbbb");
    assert_eq!(format!("{h_u:016x}"), wasm_child_hash, "unpinned entrypoint must not inherit sibling entrypoint pin");

    // Non-builtin `.wasm` targets outside `describe::default_registry()` are forwarded uniformly
    // to Engine (never refused locally by a builtin-only allowlist).
    let (m2, e2, _) = parse_child_call_target("acme/other-wasm/transform", &[], None, "run")
        .expect("non-builtin wasm target must pass through to Engine");
    assert_eq!((m2.as_str(), e2.as_str()), ("acme/other-wasm", "transform"));

    let (m3, e3, _) = parse_child_call_target("acme/other-wasm:transform", &[], None, "run")
        .expect("colon-form non-builtin target must pass through to Engine");
    assert_eq!((m3.as_str(), e3.as_str()), ("acme/other-wasm", "transform"));

    // Syntactically malformed or traversal targets are rejected loudly.
    for bad in [
        "",
        "   ",
        ":generate",
        "flux_3_klein:",
        "bare_no_separator",
        "a/b/c/d",
        "../flux.3-klein/generate",
        "acme/../evil/run",
        "acme/child/..",
        "acme/child/with space",
    ] {
        assert!(
            parse_child_call_target(bad, &call_interfaces, None, "run").is_err(),
            "expected malformed target {bad:?} to be rejected"
        );
    }
}

#[test]
fn wasm_to_wasm_child_call_dispatches_via_ipc_child_dispatcher_with_schema_hash() {
    let child_hash = "fedcba9876543210";
    let wasm_bytes = compile_component_wat(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (type $call_spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $call_spec (eq $call_spec_t)))
    (type $call_out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $call_out (eq $call_out_t)))
    (export "call" (func (param "spec" $call_spec) (result (result $call_out (error $err)))))
  ))
  (alias export $host "error" (type $herr))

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

  (alias export $host "call" (func $f_call))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $host_core (export "call" (func $c_call)))

  (core module $plugin_core
    (import "mem" "memory" (memory 2))
    (import "host" "call" (func $call_child (param i32 i32 i32 i32 i32 i32 i32 i32)))

    (data (i32.const 100) "acme/child-wasm/apply")
    (data (i32.const 200) "{\"strength\":0.5}")
    (data (i32.const 400) "err")

    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      (call $call_child (i32.const 100) (i32.const 21) (i32.const 200) (i32.const 16) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2080))
      (if (i32.ne (i32.load8_u (i32.const 2080)) (i32.const 0))
        (then
          (i32.store8 (i32.const 4200) (i32.const 1))
          (i32.store (i32.const 4204) (i32.const 400))
          (i32.store (i32.const 4208) (i32.const 3))
          (i32.store (i32.const 4212) (i32.const 400))
          (i32.store (i32.const 4216) (i32.const 3))
          (i32.store8 (i32.const 4220) (i32.const 0))
          (return (i32.const 4200))
        )
      )
      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.load (i32.const 2084)))
      (i32.store (i32.const 4208) (i32.load (i32.const 2088)))
      (i32.const 4200)
    )
  )

  (core instance $plugin_inst (instantiate $plugin_core
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
  ))
  (alias core export $plugin_inst "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    );

    let tmp = tempfile::tempdir().unwrap();
    let wasm_path = tmp.path().join("parent.wasm");
    fs::write(&wasm_path, &wasm_bytes).unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();

    let sock = tmp.path().join("wasm-to-wasm.sock");
    let listener = LocalListener::bind(&sock).unwrap();
    let server_thread = std::thread::spawn(move || {
        serve_listen_once(&listener, ServerConfig::default()).unwrap();
    });

    let mut client = LocalStream::connect(&sock).unwrap();
    write_frame(
        &mut client,
        &Command::Start(Start {
            application: "wasm:app".into(),
            wasm_module: Some(wasm_path),
            call_interfaces: vec![CallInterface {
                module: "acme/child-wasm".into(),
                export: "apply".into(),
                package: "acme/child-wasm".into(),
                schema_hash: child_hash.into(),
                self_call: false,
                builtin: None,
            }],
            ..Start::default()
        }),
    )
    .unwrap();
    let start_r: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
    assert!(start_r.ok, "start failed: {start_r:?}");

    write_frame(
        &mut client,
        &Command::Load(Box::new(Load {
            construction: "c0".into(),
            tensorfs: None,
            actor: "actor".into(),
            devices: String::new(),
            models: vec![],
            attention_pin: String::new(),
            store_leases: Vec::new(),
        })),
    )
    .unwrap();
    let load_r: Frame = loop {
        let f: Frame = serde_json::from_slice(&read_frame(&mut client).unwrap().unwrap()).unwrap();
        if f.event == Some(Event::ResidencyReport) { continue; }
        break f;
    };
    assert!(load_r.ok);

    write_frame(
        &mut client,
        &Command::Invoke(Box::new(Invoke {
            tensorfs: None,
            max_output_bytes: 1024 * 1024,
            request_id: "w2w-req-1".into(),
            construction: "c0".into(),
            entrypoint: "run".into(),
            spool: spool.clone(),
            deadline_s: None,
            attention_kernel: String::new(),
            attention_capture: String::new(),
            bits: 0,
            inputs: BTreeMap::new(),
            trees: BTreeMap::new(),
            sources: BTreeMap::new(),
            strengths: BTreeMap::new(),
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
            attempt_id: None,
            scope_id: None,
            worker_incarnation: 0,
            gpus: Vec::new(),
            group_generation: 0,
            vram_budget: None,
            host_ram_credit_bytes: None,
            nccl_bootstrap: None,
            store_leases: Vec::new(),
            resume_checkpoint: false,
        })),
    )
    .unwrap();

    let mut observed_call: Option<Value> = None;
    let invoke_reply: Frame = loop {
        let raw = read_frame(&mut client).unwrap().unwrap();
        let val: Value = serde_json::from_slice(&raw).unwrap();
        if val.get("event").and_then(Value::as_str) == Some("request") {
            let seq = val["seq"].as_u64().unwrap();
            assert_eq!((val["kind"].as_str(), val["request_id"].as_str()), (Some("child_call"), Some("w2w-req-1")));
            observed_call = Some(val);
            let mut ans = Answer::ok(seq);
            ans.state = "succeeded".into();
            ans.result = json!({ "from": "acme/child-wasm", "ok": true }).to_string();
            write_frame(&mut client, &ans).unwrap();
            continue;
        }
        let frame: Frame = serde_json::from_value(val).unwrap();
        if frame.event == Some(Event::ResidencyReport) { continue; }
        break frame;
    };

    let call = observed_call.expect("parent wasm must emit child_call via IpcChildDispatcher");
    assert_eq!(call["module"].as_str(), Some("acme/child-wasm"));
    assert_eq!(call["export"].as_str(), Some("apply"));
    assert_eq!(call["typed"].as_bool(), Some(true));
    assert_eq!(call["schema_hash"].as_str(), Some(child_hash));

    assert!(invoke_reply.ok);
    let outcome = invoke_reply.outcome.expect("outcome");
    assert_eq!(outcome.terminal, "succeeded", "outcome={outcome:?}");
    let doc: Value = serde_json::from_slice(&fs::read(spool.join(RESULT_DOCUMENT)).unwrap()).unwrap();
    assert_eq!(doc["from"], "acme/child-wasm");
    assert_eq!(doc["ok"], true);

    drop(client);
    server_thread.join().unwrap();
}
