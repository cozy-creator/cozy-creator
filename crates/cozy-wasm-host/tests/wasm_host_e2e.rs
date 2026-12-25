//! Comprehensive Component Model E2E & adversarial sandbox tests for `cozy-wasm-host`
//! (`cozy:plugin@0.2.0`, `cozy:workflow@0.2.0`, `cozy:media@0.2.0`).

#![cfg(feature = "wasm")]

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cozy_wasm_host::{
    ArtifactDescriptor, CallOutput, CallSpec, CancelSignal, CompiledPlugin, CompiledWorkflow,
    EventSink, HostError, LlmRequest, LlmResponse, LogLevel, MediaHandleTable, NullEventSink,
    PluginHostBackend, PluginInvokeContext, RewriteRequest, RewriteResponse,
    UnavailablePluginBackend, WIT_MEDIA_CONTRACT_VERSION, WIT_PLUGIN_CONTRACT_VERSION,
    WIT_WORKFLOW_CONTRACT_VERSION, WasmError, WasmHostEvent, WasmSandboxConfig,
    WorkflowHostBackend, WorkflowRunContext, inspect_component_world,
};
use executor_api::{InputFile, StagedInputs};

fn wat_bytes(src: &str) -> Vec<u8> {
    wat::parse_str(src).expect("valid Component Model WAT")
}

/// Build a full `cozy:plugin@0.2.0` component exercising:
/// `progress`, `log`, `read-input` (+ traversal refusal), `call`, `llm-ask`, `report-preview`,
/// `write-output` -> RAII `artifact` (`id`, `media-type`, `read-bytes`, `resource.drop`), and `describe`.
fn build_full_plugin_component() -> Vec<u8> {
    wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (export "[method]artifact.id" (func (param "self" (borrow $art)) (result string)))
    (export "[method]artifact.media-type" (func (param "self" (borrow $art)) (result string)))
    (export "[method]artifact.read-bytes" (func (param "self" (borrow $art)) (result (result (list u8) (error $err)))))
    (type $llm_req_t (record
      (field "model" (option string))
      (field "system" (option string))
      (field "prompt" string)
      (field "images" (list string))
      (field "max-tokens" (option u32))
      (field "temperature" (option f32))
      (field "json-schema" (option string))
    ))
    (export "llm-request" (type $llm_req (eq $llm_req_t)))
    (type $llm_resp_t (record
      (field "text" string)
      (field "model" string)
      (field "finish-reason" (option string))
    ))
    (export "llm-response" (type $llm_resp (eq $llm_resp_t)))
    (export "progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "call" (func (param "function" string) (param "request-json" string) (result (result string (error $err)))))
    (export "llm-ask" (func (param "req" $llm_req) (result (result $llm_resp (error $err)))))
    (export "read-input" (func (param "handle" string) (result (result (list u8) (error $err)))))
    (export "report-preview" (func (param "mime" string) (param "bytes" (list u8)) (result (result (error $err)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 12288))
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
  (alias export $host "llm-ask" (func $f_llm))
  (alias export $host "read-input" (func $f_read))
  (alias export $host "report-preview" (func $f_preview))
  (alias export $host "write-output" (func $f_write))
  (alias export $host "[method]artifact.id" (func $f_art_id))
  (alias export $host "[method]artifact.media-type" (func $f_art_mt))
  (alias export $host "[method]artifact.read-bytes" (func $f_art_bytes))

  (core func $c_progress (canon lower (func $f_progress) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core func $c_llm (canon lower (func $f_llm) (memory $mem) (realloc $realloc)))
  (core func $c_read (canon lower (func $f_read) (memory $mem) (realloc $realloc)))
  (core func $c_preview (canon lower (func $f_preview) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_art_id (canon lower (func $f_art_id) (memory $mem) (realloc $realloc)))
  (core func $c_art_mt (canon lower (func $f_art_mt) (memory $mem) (realloc $realloc)))
  (core func $c_art_bytes (canon lower (func $f_art_bytes) (memory $mem) (realloc $realloc)))
  (core func $c_art_drop (canon resource.drop $hart))

  (core instance $host_core
    (export "progress" (func $c_progress))
    (export "log" (func $c_log))
    (export "call" (func $c_call))
    (export "llm-ask" (func $c_llm))
    (export "read-input" (func $c_read))
    (export "report-preview" (func $c_preview))
    (export "write-output" (func $c_write))
    (export "art-id" (func $c_art_id))
    (export "art-mt" (func $c_art_mt))
    (export "art-bytes" (func $c_art_bytes))
    (export "art-drop" (func $c_art_drop))
  )

  (core module $plugin_core
    (import "mem" "memory" (memory 2))
    (import "host" "progress" (func $progress (param i32 i32 i32 f32 i32 i32 i32)))
    (import "host" "log" (func $log (param i32 i32 i32)))
    (import "host" "call" (func $call (param i32 i32 i32 i32 i32)))
    ;; llm-ask takes 17 flat i32/f32 values -> indirect via ptr (area) + retptr
    (import "host" "llm-ask" (func $llm_ask (param i32 i32)))
    (import "host" "read-input" (func $read_input (param i32 i32 i32)))
    (import "host" "report-preview" (func $report_preview (param i32 i32 i32 i32 i32)))
    (import "host" "write-output" (func $write_output (param i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "art-id" (func $art_id (param i32 i32)))
    (import "host" "art-mt" (func $art_mt (param i32 i32)))
    (import "host" "art-bytes" (func $art_bytes (param i32 i32)))
    (import "host" "art-drop" (func $art_drop (param i32)))

    (data (i32.const 100) "preprocess")
    (data (i32.const 120) "reading input")
    (data (i32.const 150) "wasm plugin v0.2.0 running")
    (data (i32.const 180) "prompt_file")
    (data (i32.const 200) "sdxl/generate")
    (data (i32.const 220) "{\"prompt\":\"from-wasm\"}")
    (data (i32.const 260) "image")
    (data (i32.const 270) "image/png")
    (data (i32.const 290) "\89PNG\0d\0a\1a\0aWASM")
    (data (i32.const 320) "done")
    (data (i32.const 340) "{\"ok\":true,\"wit\":\"cozy:plugin@0.2.0\"}")
    (data (i32.const 400) "err_code")
    (data (i32.const 420) "failed")
    (data (i32.const 430) "builtin_failed")
    (data (i32.const 450) "output_write_failed")
    (data (i32.const 500) "{\"format\":\"cozy.package/1\",\"package\":\"acme/demo\",\"release\":\"0.2.0\",\"functions\":[]}")
    (data (i32.const 900) "../escape")
    (data (i32.const 950) "describe this image")

    (func (export "describe") (result i32)
      (i32.store (i32.const 4096) (i32.const 500))
      (i32.store (i32.const 4100) (i32.const 82))
      (i32.const 4096)
    )

    (func $fail_with (param $code_ptr i32) (param $code_len i32) (result i32)
      (i32.store8 (i32.const 4200) (i32.const 1))
      (i32.store (i32.const 4204) (local.get $code_ptr))
      (i32.store (i32.const 4208) (local.get $code_len))
      (i32.store (i32.const 4212) (i32.const 420))
      (i32.store (i32.const 4216) (i32.const 6))
      (i32.store8 (i32.const 4220) (i32.const 0))
      (i32.const 4200)
    )

    (func $fail (result i32)
      (call $fail_with (i32.const 400) (i32.const 8))
    )

    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      (local $art i32)
      ;; 1. progress("preprocess", Some(0.25), Some("reading input"))
      (call $progress (i32.const 100) (i32.const 10) (i32.const 1) (f32.const 0.25) (i32.const 1) (i32.const 120) (i32.const 13))

      ;; 2. log(info=1, "wasm plugin v0.2.0 running")
      (call $log (i32.const 1) (i32.const 150) (i32.const 26))

      ;; 3. Traversal handle must fail (discriminant == 1)
      (call $read_input (i32.const 900) (i32.const 9) (i32.const 2048))
      (if (i32.eqz (i32.load8_u (i32.const 2048)))
        (then (return (call $fail)))
      )

      ;; 4. Allowlisted input handle must succeed (discriminant == 0)
      (call $read_input (i32.const 180) (i32.const 11) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 5. call("sdxl/generate", "{\"prompt\":\"from-wasm\"}")
      (call $call (i32.const 200) (i32.const 13) (i32.const 220) (i32.const 22) (i32.const 2100))
      (if (i32.ne (i32.load8_u (i32.const 2100)) (i32.const 0))
        (then (return (call $fail_with (i32.const 430) (i32.const 14))))
      )

      ;; 6. llm-ask({ model: None, system: None, prompt: "describe this image", images: [], max-tokens: None, temperature: None, json-schema: None })
      ;; Record layout at 3000 (align 4):
      ;;   +0: model (option<string>): tag=0 (12 bytes: +0 tag, +4 ptr, +8 len)
      ;;   +12: system (option<string>): tag=0 (12 bytes)
      ;;   +24: prompt (string): ptr=950, len=19 (8 bytes)
      ;;   +32: images (list<string>): ptr=0, len=0 (8 bytes)
      ;;   +40: max-tokens (option<u32>): tag=0 (8 bytes)
      ;;   +48: temperature (option<f32>): tag=0 (8 bytes)
      ;;   +56: json-schema (option<string>): tag=0 (12 bytes)
      (i32.store (i32.const 3000) (i32.const 0))
      (i32.store (i32.const 3012) (i32.const 0))
      (i32.store (i32.const 3024) (i32.const 950))
      (i32.store (i32.const 3028) (i32.const 19))
      (i32.store (i32.const 3032) (i32.const 0))
      (i32.store (i32.const 3036) (i32.const 0))
      (i32.store (i32.const 3040) (i32.const 0))
      (i32.store (i32.const 3048) (i32.const 0))
      (i32.store (i32.const 3056) (i32.const 0))
      (call $llm_ask (i32.const 3000) (i32.const 2160))
      (if (i32.ne (i32.load8_u (i32.const 2160)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 7. report-preview("image/png", "\x89PNG\r\n\x1a\nWASM")
      (call $report_preview (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2220))
      (if (i32.ne (i32.load8_u (i32.const 2220)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 8. write-output("image", "image/png", bytes) -> owned artifact resource handle
      (call $write_output (i32.const 260) (i32.const 5) (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2260))
      (if (i32.ne (i32.load8_u (i32.const 2260)) (i32.const 0))
        (then (return (call $fail_with (i32.const 450) (i32.const 19))))
      )
      (local.set $art (i32.load (i32.const 2264)))
      ;; Exercise RAII artifact methods: id(), media-type(), read-bytes(), then drop!
      (call $art_id (local.get $art) (i32.const 2300))
      (if (i32.eqz (i32.load (i32.const 2304)))
        (then (return (call $fail)))
      )
      (call $art_mt (local.get $art) (i32.const 2320))
      (if (i32.ne (i32.load (i32.const 2324)) (i32.const 9))
        (then (return (call $fail)))
      )
      (call $art_bytes (local.get $art) (i32.const 2340))
      (if (i32.ne (i32.load8_u (i32.const 2340)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2348)) (i32.const 12))
        (then (return (call $fail)))
      )
      (call $art_drop (local.get $art))

      ;; 9. progress("done", Some(1.0), None)
      (call $progress (i32.const 320) (i32.const 4) (i32.const 1) (f32.const 1.0) (i32.const 0) (i32.const 0) (i32.const 0))

      ;; Return Ok("{\"ok\":true,\"wit\":\"cozy:plugin@0.2.0\"}")
      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 340))
      (i32.store (i32.const 4208) (i32.const 37))
      (i32.const 4200)
    )
  )

  (core instance $plugin_inst (instantiate $plugin_core
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
  ))

  (alias core export $plugin_inst "invoke" (core func $c_invoke))
  (alias core export $plugin_inst "describe" (core func $c_describe))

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

/// Build a full `cozy:workflow@0.2.0` + `cozy:media@0.2.0` component exercising:
/// `run(params-json)`, `params-json()`, `call-batch` (parallel fan-out), `memo-put`/`memo-get`,
/// `get-input` -> RAII `artifact`, `emit-output`, RAII `artifact` drop on un-emitted intermediate,
/// `progress`, `log`, `discover`, `guide`, and `cozy:media/ops@0.2.0` native RAII `image` resource!
fn build_full_workflow_component() -> Vec<u8> {
    wat_bytes(
        r#"
(component
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (export "[method]artifact.id" (func (param "self" (borrow $art)) (result string)))
    (export "[method]artifact.read-bytes" (func (param "self" (borrow $art)) (result (result (list u8) (error $err)))))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call-batch" (func (param "specs" (list $spec)) (result (result (list (result $out (error $err))) (error $err)))))
    (export "memo-get" (func (param "key" string) (result (result (option (list u8)) (error $err)))))
    (export "memo-put" (func (param "key" string) (param "value" (list u8)) (result (result (error $err)))))
    (export "params-json" (func (result string)))
    (export "get-input" (func (param "name" string) (result (option (own $art)))))
    (export "emit-output" (func (param "name" string) (param "art" (borrow $art)) (result (result (error $err)))))
    (export "progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "discover" (func (param "query-json" string) (result (result string (error $err)))))
    (export "guide" (func (param "model" string) (result (result string (error $err)))))
  ))
  (import "cozy:media/ops@0.2.0" (instance $media
    (type $img_info_t (record (field "width" u32) (field "height" u32) (field "channels" u8)))
    (export "image-info" (type $img_info (eq $img_info_t)))
    (export "image" (type $img (sub resource)))
    (export "decode-image" (func (param "bytes" (list u8)) (result (result (own $img) (error string)))))
    (export "image-meta" (func (param "img" (borrow $img)) (result (result $img_info (error string)))))
    (export "resize-image" (func (param "img" (borrow $img)) (param "width" u32) (param "height" u32) (param "filter" string) (result (result (own $img) (error string)))))
    (export "encode-image" (func (param "img" (borrow $img)) (param "format" string) (result (result (list u8) (error string)))))
  ))
  (alias export $wf "error" (type $werr))
  (alias export $wf "artifact" (type $wart))
  (alias export $media "image" (type $mimg))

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

  (alias export $wf "call-batch" (func $f_batch))
  (alias export $wf "memo-get" (func $f_mget))
  (alias export $wf "memo-put" (func $f_mput))
  (alias export $wf "params-json" (func $f_params))
  (alias export $wf "get-input" (func $f_get_input))
  (alias export $wf "emit-output" (func $f_emit))
  (alias export $wf "progress" (func $f_progress))
  (alias export $wf "log" (func $f_log))
  (alias export $wf "discover" (func $f_discover))
  (alias export $wf "guide" (func $f_guide))
  (alias export $wf "[method]artifact.read-bytes" (func $f_art_read))
  (alias export $media "decode-image" (func $f_decode))
  (alias export $media "image-meta" (func $f_meta))
  (alias export $media "resize-image" (func $f_resize))
  (alias export $media "encode-image" (func $f_encode))

  (core func $c_batch (canon lower (func $f_batch) (memory $mem) (realloc $realloc)))
  (core func $c_mget (canon lower (func $f_mget) (memory $mem) (realloc $realloc)))
  (core func $c_mput (canon lower (func $f_mput) (memory $mem) (realloc $realloc)))
  (core func $c_params (canon lower (func $f_params) (memory $mem) (realloc $realloc)))
  (core func $c_get_input (canon lower (func $f_get_input) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_progress (canon lower (func $f_progress) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_discover (canon lower (func $f_discover) (memory $mem) (realloc $realloc)))
  (core func $c_guide (canon lower (func $f_guide) (memory $mem) (realloc $realloc)))
  (core func $c_art_read (canon lower (func $f_art_read) (memory $mem) (realloc $realloc)))
  (core func $c_art_drop (canon resource.drop $wart))
  (core func $c_decode (canon lower (func $f_decode) (memory $mem) (realloc $realloc)))
  (core func $c_meta (canon lower (func $f_meta) (memory $mem) (realloc $realloc)))
  (core func $c_resize (canon lower (func $f_resize) (memory $mem) (realloc $realloc)))
  (core func $c_encode (canon lower (func $f_encode) (memory $mem) (realloc $realloc)))
  (core func $c_img_drop (canon resource.drop $mimg))

  (core instance $wf_core
    (export "call-batch" (func $c_batch))
    (export "memo-get" (func $c_mget))
    (export "memo-put" (func $c_mput))
    (export "params-json" (func $c_params))
    (export "get-input" (func $c_get_input))
    (export "emit-output" (func $c_emit))
    (export "progress" (func $c_progress))
    (export "log" (func $c_log))
    (export "discover" (func $c_discover))
    (export "guide" (func $c_guide))
    (export "art-read" (func $c_art_read))
    (export "art-drop" (func $c_art_drop))
  )
  (core instance $media_core
    (export "decode-image" (func $c_decode))
    (export "image-meta" (func $c_meta))
    (export "resize-image" (func $c_resize))
    (export "encode-image" (func $c_encode))
    (export "img-drop" (func $c_img_drop))
  )

  (core module $wf_mod
    (import "mem" "memory" (memory 2))
    (import "wf" "call-batch" (func $call_batch (param i32 i32 i32)))
    (import "wf" "memo-get" (func $memo_get (param i32 i32 i32)))
    (import "wf" "memo-put" (func $memo_put (param i32 i32 i32 i32 i32)))
    (import "wf" "params-json" (func $params_json (param i32)))
    (import "wf" "get-input" (func $get_input (param i32 i32 i32)))
    (import "wf" "emit-output" (func $emit_output (param i32 i32 i32 i32)))
    (import "wf" "progress" (func $progress (param i32 i32 i32 f32 i32 i32 i32)))
    (import "wf" "log" (func $log (param i32 i32 i32)))
    (import "wf" "discover" (func $discover (param i32 i32 i32)))
    (import "wf" "guide" (func $guide (param i32 i32 i32)))
    (import "wf" "art-read" (func $art_read (param i32 i32)))
    (import "wf" "art-drop" (func $art_drop (param i32)))
    (import "media" "decode-image" (func $decode_image (param i32 i32 i32)))
    (import "media" "image-meta" (func $image_meta (param i32 i32)))
    (import "media" "resize-image" (func $resize_image (param i32 i32 i32 i32 i32 i32)))
    (import "media" "encode-image" (func $encode_image (param i32 i32 i32 i32)))
    (import "media" "img-drop" (func $img_drop (param i32)))

    (data (i32.const 100) "fanout")
    (data (i32.const 120) "running batch")
    (data (i32.const 150) "flux-2/generate")
    (data (i32.const 180) "{\"seed\":1}")
    (data (i32.const 200) "{\"seed\":2}")
    (data (i32.const 220) "step-cache:v1")
    (data (i32.const 240) "cached-value")
    (data (i32.const 260) "hero")
    (data (i32.const 280) "final")
    (data (i32.const 300) "flux-2")
    (data (i32.const 320) "{\"q\":\"flux\"}")
    (data (i32.const 340) "lanczos3")
    (data (i32.const 360) "png")
    ;; Valid 2x2 RGB PPM P6 image (header 11 bytes + 12 RGB bytes = 23 bytes)
    (data (i32.const 400) "P6\0a2 2\0a255\0a\ff\00\00\00\ff\00\00\00\ff\ff\ff\ff")
    (data (i32.const 460) "wf_fail")
    (data (i32.const 480) "assertion failed")
    (data (i32.const 520) "{\"ok\":true,\"batch\":2,\"media\":\"png\"}")

    (func $fail (result i32)
      (i32.store8 (i32.const 8000) (i32.const 1))
      (i32.store (i32.const 8004) (i32.const 460))
      (i32.store (i32.const 8008) (i32.const 7))
      (i32.store (i32.const 8012) (i32.const 480))
      (i32.store (i32.const 8016) (i32.const 16))
      (i32.store8 (i32.const 8020) (i32.const 0))
      (i32.const 8000)
    )

    (func (export "run") (param $p_ptr i32) (param $p_len i32) (result i32)
      (local $list_ptr i32)
      (local $art0 i32)
      (local $art1 i32)
      (local $in_art i32)
      (local $img1 i32)
      (local $img2 i32)

      ;; 1. Verify params-json() matches run(params-json) length
      (call $params_json (i32.const 2000))
      (if (i32.ne (i32.load (i32.const 2004)) (local.get $p_len))
        (then (return (call $fail)))
      )

      ;; 2. Emit progress & log
      (call $progress (i32.const 100) (i32.const 6) (i32.const 1) (f32.const 0.5) (i32.const 1) (i32.const 120) (i32.const 13))
      (call $log (i32.const 1) (i32.const 120) (i32.const 13))

      ;; 3. Exercise memo-put + memo-get
      (call $memo_put (i32.const 220) (i32.const 13) (i32.const 240) (i32.const 12) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $memo_get (i32.const 220) (i32.const 13) (i32.const 2080))
      ;; result<option<list<u8>>, error>: +0 ok(0), +4 some(1), +8 ptr, +12 len(12)
      (if (i32.ne (i32.load8_u (i32.const 2080)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load8_u (i32.const 2084)) (i32.const 1))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2092)) (i32.const 12))
        (then (return (call $fail)))
      )

      ;; 4. Exercise get-input("hero") -> read-bytes() -> drop
      (call $get_input (i32.const 260) (i32.const 4) (i32.const 2120))
      (if (i32.ne (i32.load8_u (i32.const 2120)) (i32.const 1))
        (then (return (call $fail)))
      )
      (local.set $in_art (i32.load (i32.const 2124)))
      (call $art_read (local.get $in_art) (i32.const 2140))
      (if (i32.ne (i32.load8_u (i32.const 2140)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $art_drop (local.get $in_art))

      ;; 5. Exercise call-batch with 2 call-spec records (each 28 bytes: target(8) + input(8) + option<string>(12))
      ;; Spec 0 at 3000
      (i32.store (i32.const 3000) (i32.const 150))
      (i32.store (i32.const 3004) (i32.const 15))
      (i32.store (i32.const 3008) (i32.const 180))
      (i32.store (i32.const 3012) (i32.const 10))
      (i32.store (i32.const 3016) (i32.const 0))
      ;; Spec 1 at 3028
      (i32.store (i32.const 3028) (i32.const 150))
      (i32.store (i32.const 3032) (i32.const 15))
      (i32.store (i32.const 3036) (i32.const 200))
      (i32.store (i32.const 3040) (i32.const 10))
      (i32.store (i32.const 3044) (i32.const 0))

      (call $call_batch (i32.const 3000) (i32.const 2) (i32.const 2200))
      ;; Outer result: +0 ok(0), +4 list_ptr, +8 list_len(2)
      (if (i32.ne (i32.load8_u (i32.const 2200)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2208)) (i32.const 2))
        (then (return (call $fail)))
      )
      ;; Each element in list<result<call-output, error>> has size 24 bytes:
      ;;   +0 disc(0=ok), +4 res_ptr, +8 res_len, +12 arts_ptr, +16 arts_len
      (local.set $list_ptr (i32.load (i32.const 2204)))
      ;; Item 0 artifact -> drop WITHOUT emitting (must trigger RAII lease release!)
      (local.set $art0 (i32.load (i32.load (i32.add (local.get $list_ptr) (i32.const 12)))))
      (call $art_drop (local.get $art0))
      ;; Item 1 artifact -> emit as "final", THEN drop (emitted!)
      (local.set $art1 (i32.load (i32.load (i32.add (local.get $list_ptr) (i32.const 36)))))
      (call $emit_output (i32.const 280) (i32.const 5) (local.get $art1) (i32.const 2260))
      (if (i32.ne (i32.load8_u (i32.const 2260)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $art_drop (local.get $art1))

      ;; 6. Exercise discover + guide
      (call $discover (i32.const 320) (i32.const 12) (i32.const 2300))
      (if (i32.ne (i32.load8_u (i32.const 2300)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $guide (i32.const 300) (i32.const 6) (i32.const 2340))
      (if (i32.ne (i32.load8_u (i32.const 2340)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 7. Exercise cozy:media/ops@0.2.0 native RAII image resource!
      (call $decode_image (i32.const 400) (i32.const 23) (i32.const 2400))
      (if (i32.ne (i32.load8_u (i32.const 2400)) (i32.const 0))
        (then (return (call $fail)))
      )
      (local.set $img1 (i32.load (i32.const 2404)))
      (call $image_meta (local.get $img1) (i32.const 2440))
      (if (i32.ne (i32.load (i32.const 2444)) (i32.const 2))
        (then (return (call $fail)))
      )
      (call $resize_image (local.get $img1) (i32.const 4) (i32.const 4) (i32.const 340) (i32.const 8) (i32.const 2480))
      (if (i32.ne (i32.load8_u (i32.const 2480)) (i32.const 0))
        (then (return (call $fail)))
      )
      (local.set $img2 (i32.load (i32.const 2484)))
      (call $encode_image (local.get $img2) (i32.const 360) (i32.const 3) (i32.const 2520))
      (if (i32.ne (i32.load8_u (i32.const 2520)) (i32.const 0))
        (then (return (call $fail)))
      )
      ;; Automatic Component Model drop on both image resources
      (call $img_drop (local.get $img1))
      (call $img_drop (local.get $img2))

      ;; Return Ok("{\"ok\":true,\"batch\":2,\"media\":\"png\"}")
      (i32.store8 (i32.const 8000) (i32.const 0))
      (i32.store (i32.const 8004) (i32.const 520))
      (i32.store (i32.const 8008) (i32.const 35))
      (i32.const 8000)
    )
  )

  (core instance $wf_inst (instantiate $wf_mod
    (with "mem" (instance $mem_inst))
    (with "wf" (instance $wf_core))
    (with "media" (instance $media_core))
  ))
  (alias core export $wf_inst "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
    )
}

#[test]
fn plugin_0_2_0_exercises_all_host_imports_raii_artifact_and_describe() {
    let wasm = build_full_plugin_component();
    let plugin = CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig::default())
        .expect("compile cozy:plugin@0.2.0");

    let described = plugin.describe().expect("describe").expect("some doc");
    let doc: serde_json::Value = serde_json::from_str(&described).expect("valid JSON");
    assert_eq!(doc["format"], "cozy.package/1");
    assert_eq!(doc["package"], "acme/demo");

    let tmp = tempfile::tempdir().unwrap();
    let input_path = tmp.path().join("prompt.txt");
    fs::write(&input_path, b"hello from staged input").unwrap();
    let spool = tmp.path().join("spool");
    fs::create_dir_all(&spool).unwrap();

    struct RecordingSink(Arc<Mutex<Vec<WasmHostEvent>>>);
    impl EventSink for RecordingSink {
        fn on_event(&mut self, event: WasmHostEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    struct RecordingBackend {
        calls: Arc<Mutex<Vec<(String, String)>>>,
        llms: Arc<Mutex<Vec<String>>>,
    }
    impl PluginHostBackend for RecordingBackend {
        fn call(&mut self, function: &str, request_json: &str) -> Result<String, HostError> {
            self.calls
                .lock()
                .unwrap()
                .push((function.to_owned(), request_json.to_owned()));
            Ok(r#"{"image":"attempt:child/image/0"}"#.into())
        }
        fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError> {
            self.llms.lock().unwrap().push(req.prompt);
            Ok(LlmResponse {
                text: "a neon cat".into(),
                model: "_/qwen3.6/ask".into(),
                finish_reason: Some("stop".into()),
            })
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let llms = Arc::new(Mutex::new(Vec::new()));

    let mut input_map = BTreeMap::new();
    input_map.insert(
        "prompt_file".into(),
        InputFile {
            local: input_path,
            digest: "sha256:abc".into(),
            media_type: "text/plain".into(),
            length: 23,
            order: 0,
            ..InputFile::default()
        },
    );
    let allowed_inputs = StagedInputs::from_invoke(&input_map);

    let result = plugin
        .invoke(
            PluginInvokeContext {
                request_id: "req-v020".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: spool.clone(),
                max_output_bytes: 1024 * 1024,
                allowed_inputs,
                cancel: CancelSignal::new(),
                deadline: None,
                previews_enabled: true,
            },
            Box::new(RecordingSink(Arc::clone(&events))),
            Box::new(RecordingBackend {
                calls: Arc::clone(&calls),
                llms: Arc::clone(&llms),
            }),
        )
        .expect("invoke plugin@0.2.0");

    assert_eq!(result.response_json, r#"{"ok":true,"wit":"cozy:plugin@0.2.0"}"#);
    assert!(result.fuel_consumed > 0);
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(result.outputs[0].output_id, "image");
    assert_eq!(result.outputs[0].asset_ref, "attempt:req-v020/image/0");
    assert_eq!(fs::read(spool.join("image-0")).unwrap(), b"\x89PNG\r\n\x1a\nWASM");

    let recorded_calls = calls.lock().unwrap();
    assert_eq!(recorded_calls.len(), 1);
    assert_eq!(recorded_calls[0].0, "sdxl/generate");
    assert_eq!(*llms.lock().unwrap(), vec!["describe this image".to_owned()]);

    let evs = events.lock().unwrap();
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Progress { stage, .. } if stage == "preprocess")));
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Log { level: "info", msg } if msg.contains("v0.2.0"))));
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Preview { mime, .. } if mime == "image/png")));
}

#[test]
fn workflow_0_2_0_exercises_call_batch_memo_raii_artifact_drop_and_media_resources() {
    let wasm = build_full_workflow_component();
    let wf = CompiledWorkflow::from_bytes(&wasm, None, WasmSandboxConfig::default())
        .expect("compile cozy:workflow@0.2.0");

    struct TestWorkflowBackend {
        batch_calls: Arc<Mutex<Vec<Vec<CallSpec>>>>,
        memo: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        emitted: Arc<Mutex<Vec<(String, String)>>>,
        dropped: Arc<Mutex<Vec<(String, bool)>>>,
        progress: Arc<Mutex<Vec<String>>>,
        logs: Arc<Mutex<Vec<(LogLevel, String)>>>,
    }

    impl WorkflowHostBackend for TestWorkflowBackend {
        fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError> {
            Ok(CallOutput {
                result_json: format!(r#"{{"target":"{}"}}"#, spec.target),
                artifacts: vec![ArtifactDescriptor {
                    id: "run:single/outputs/image".into(),
                    media_type: "image/png".into(),
                }],
            })
        }

        fn call_batch(
            &mut self,
            specs: Vec<CallSpec>,
            _max_concurrency: usize,
        ) -> Result<Vec<Result<CallOutput, HostError>>, HostError> {
            self.batch_calls.lock().unwrap().push(specs.clone());
            Ok(specs
                .into_iter()
                .enumerate()
                .map(|(i, spec)| {
                    Ok(CallOutput {
                        result_json: format!(r#"{{"idx":{i},"target":"{}"}}"#, spec.target),
                        artifacts: vec![ArtifactDescriptor {
                            id: format!("run:batch-{i}/outputs/image"),
                            media_type: "image/png".into(),
                        }],
                    })
                })
                .collect())
        }

        fn llm_ask(&mut self, _req: LlmRequest) -> Result<LlmResponse, HostError> {
            Ok(LlmResponse {
                text: "ok".into(),
                model: "_/qwen3.6/ask".into(),
                finish_reason: Some("stop".into()),
            })
        }

        fn rewrite(&mut self, req: RewriteRequest) -> Result<RewriteResponse, HostError> {
            Ok(RewriteResponse {
                prompt: req.prompt,
                negative_prompt: None,
                model: req.model,
            })
        }

        fn memo_get(&mut self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
            Ok(self.memo.lock().unwrap().get(key).cloned())
        }

        fn memo_put(&mut self, key: &str, value: &[u8]) -> Result<(), HostError> {
            self.memo
                .lock()
                .unwrap()
                .insert(key.to_owned(), value.to_vec());
            Ok(())
        }

        fn get_input(&mut self, name: &str) -> Option<ArtifactDescriptor> {
            (name == "hero").then(|| ArtifactDescriptor {
                id: "artifact:sha256:0000000000000000000000000000000000000000000000000000000000000000".into(),
                media_type: "image/png".into(),
            })
        }

        fn read_artifact_bytes(
            &mut self,
            _artifact_id: &str,
            _max_bytes: usize,
        ) -> Result<Vec<u8>, HostError> {
            Ok(b"hero-bytes".to_vec())
        }

        fn emit_output(&mut self, name: &str, artifact_id: &str) -> Result<String, HostError> {
            self.emitted
                .lock()
                .unwrap()
                .push((name.to_owned(), artifact_id.to_owned()));
            Ok(artifact_id.to_owned())
        }

        fn on_artifact_dropped(&mut self, artifact_id: &str, was_emitted: bool) {
            self.dropped
                .lock()
                .unwrap()
                .push((artifact_id.to_owned(), was_emitted));
        }

        fn progress(&mut self, stage: String, _fraction: Option<f32>, _detail: Option<String>) {
            self.progress.lock().unwrap().push(stage);
        }

        fn log(&mut self, level: LogLevel, msg: String) {
            self.logs.lock().unwrap().push((level, msg));
        }

        fn discover(&mut self, _query_json: &str) -> Result<String, HostError> {
            Ok(r#"{"models":["flux-2"]}"#.into())
        }

        fn guide(&mut self, _model: &str) -> Result<String, HostError> {
            Ok(r#"{"lineage":"flux-2"}"#.into())
        }
    }

    let batch_calls = Arc::new(Mutex::new(Vec::new()));
    let memo = Arc::new(Mutex::new(BTreeMap::new()));
    let emitted = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let progress = Arc::new(Mutex::new(Vec::new()));
    let logs = Arc::new(Mutex::new(Vec::new()));

    let res = wf
        .run(
            WorkflowRunContext {
                workflow_id: "wf-v020".into(),
                params_json: r#"{"steps":20,"cfg":3.5,"fast":true}"#.into(),
                cancel: CancelSignal::new(),
                timed_out: Arc::new(AtomicBool::new(false)),
                deadline: None,
                on_timeout: None,
            },
            Box::new(TestWorkflowBackend {
                batch_calls: Arc::clone(&batch_calls),
                memo: Arc::clone(&memo),
                emitted: Arc::clone(&emitted),
                dropped: Arc::clone(&dropped),
                progress: Arc::clone(&progress),
                logs: Arc::clone(&logs),
            }),
        )
        .expect("workflow run@0.2.0");

    assert_eq!(res.response_json, r#"{"ok":true,"batch":2,"media":"png"}"#);
    assert!(res.fuel_consumed > 0);
    assert_eq!(batch_calls.lock().unwrap().len(), 1);
    assert_eq!(batch_calls.lock().unwrap()[0].len(), 2);
    assert_eq!(
        memo.lock().unwrap().get("step-cache:v1").map(Vec::as_slice),
        Some(b"cached-value".as_slice())
    );
    assert_eq!(
        *emitted.lock().unwrap(),
        vec![("final".to_owned(), "run:batch-1/outputs/image".to_owned())]
    );
    let dropped_list = dropped.lock().unwrap();
    // batch-0 dropped with was_emitted=false; batch-1 dropped with was_emitted=true!
    assert!(dropped_list.contains(&("run:batch-0/outputs/image".to_owned(), false)));
    assert!(dropped_list.contains(&("run:batch-1/outputs/image".to_owned(), true)));
    assert_eq!(*progress.lock().unwrap(), vec!["fanout".to_owned()]);
    assert_eq!(*logs.lock().unwrap(), vec![(LogLevel::Info, "running batch".to_owned())]);
}

#[test]
fn inspect_component_world_validates_0_2_0_and_rejects_wasi_and_legacy_0_1_0() {
    assert_eq!(WIT_PLUGIN_CONTRACT_VERSION, "cozy:plugin@0.2.0");
    assert_eq!(WIT_WORKFLOW_CONTRACT_VERSION, "cozy:workflow@0.2.0");
    assert_eq!(WIT_MEDIA_CONTRACT_VERSION, "cozy:media/ops@0.2.0");

    let plugin_wasm = build_full_plugin_component();
    let p_info = inspect_component_world(&plugin_wasm).expect("inspect plugin");
    assert!(p_info.imports_plugin_host);
    assert!(p_info.exports_invoke);
    assert!(p_info.exports_describe);
    assert!(p_info.disallowed_imports.is_empty(), "{p_info:?}");

    let wf_wasm = build_full_workflow_component();
    let w_info = inspect_component_world(&wf_wasm).expect("inspect workflow");
    assert!(w_info.imports_workflow_host);
    assert!(w_info.imports_cozy_media);
    assert!(w_info.exports_run);
    assert!(w_info.disallowed_imports.is_empty(), "{w_info:?}");

    // WASI import is rejected both by inspect_component_world and at compile/link time.
    let wasi_wasm = wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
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
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    );
    let wasi_info = inspect_component_world(&wasi_wasm).expect("inspect wasi");
    assert_eq!(wasi_info.disallowed_imports, vec!["wasi:filesystem/preopens@0.2.0"]);
    let err = CompiledPlugin::from_bytes(&wasi_wasm, None, WasmSandboxConfig::default())
        .err()
        .expect("wasi plugin must fail link");
    assert_eq!(err.code(), "wasm_instantiate_failed");

    // Legacy 0.1.0 WIT import is strictly rejected (zero backwards compatibility!).
    let legacy_wasm = wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.1.0" (instance $host
    (export "log" (func (param "level" string) (param "msg" string)))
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
    );
    let legacy_info = inspect_component_world(&legacy_wasm).expect("inspect legacy");
    assert!(!legacy_info.disallowed_imports.is_empty());
    let err = CompiledPlugin::from_bytes(&legacy_wasm, None, WasmSandboxConfig::default())
        .err()
        .expect("legacy 0.1.0 plugin must fail link");
    assert_eq!(err.code(), "wasm_instantiate_failed");
}

#[test]
fn sandbox_enforces_fuel_memory_condvar_cancel_and_timeout() {
    let spin_wasm = wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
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
    );
    let tmp = tempfile::tempdir().unwrap();

    // 1. Fuel exhaustion
    let plugin_fuel = CompiledPlugin::from_bytes(
        &spin_wasm,
        None,
        WasmSandboxConfig {
            max_fuel: 20_000,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let err = plugin_fuel
        .invoke(
            PluginInvokeContext {
                request_id: "req-fuel".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: StagedInputs::empty(),
                cancel: CancelSignal::new(),
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailablePluginBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::FuelExhausted), "{err:?}");

    // 2. Condvar-woken cooperative cancellation
    let plugin_cancel =
        CompiledPlugin::from_bytes(&spin_wasm, None, WasmSandboxConfig::default()).unwrap();
    let cancel = CancelSignal::new();
    let cancel_trigger = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        cancel_trigger.cancel();
    });
    let err = plugin_cancel
        .invoke(
            PluginInvokeContext {
                request_id: "req-cancel".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: StagedInputs::empty(),
                cancel,
                deadline: None,
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailablePluginBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::Cancelled), "{err:?}");

    // 3. Deadline timeout
    let err = plugin_cancel
        .invoke(
            PluginInvokeContext {
                request_id: "req-timeout".into(),
                entrypoint: "run".into(),
                request_json: "{}".into(),
                spool: tmp.path().to_path_buf(),
                max_output_bytes: 1024,
                allowed_inputs: StagedInputs::empty(),
                cancel: CancelSignal::new(),
                deadline: Some(Instant::now() + Duration::from_millis(30)),
                previews_enabled: false,
            },
            Box::new(NullEventSink),
            Box::new(UnavailablePluginBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::TimedOut), "{err:?}");
}

#[test]
fn media_handle_table_roundtrips_images_audio_and_rejects_oom_bombs() {
    let mut table = MediaHandleTable::new();

    // Valid 2x2 PPM P6 -> meta -> resize -> encode PNG/WebP -> drop frees all bytes
    let ppm = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";
    let h1 = table.decode_image(ppm).expect("decode ppm");
    let info = table.image_meta(h1).expect("meta");
    assert_eq!((info.width, info.height, info.channels), (2, 2, 3));
    let h2 = table.resize_image(h1, 4, 4, "lanczos3").expect("resize");
    let png = table.encode_image(h2, "png").expect("encode png");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    let webp = table.encode_image(h2, "webp").expect("encode webp");
    assert!(webp.starts_with(b"RIFF") && &webp[8..12] == b"WEBP");
    table.drop_image(h1);
    table.drop_image(h2);
    assert_eq!(table.live_handle_count(), 0);
    assert_eq!(table.total_bytes(), 0);

    // Valid 4-frame stereo PCM16 WAV roundtrip
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + 16).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&44_100u32.to_le_bytes());
    wav.extend_from_slice(&(44_100u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&[0u8; 16]);
    let ah = table.decode_audio(&wav).expect("decode wav");
    let ainfo = table.audio_meta(ah).expect("audio meta");
    assert_eq!((ainfo.sample_rate, ainfo.channels, ainfo.frames), (44_100, 2, 4));
    let encoded_wav = table.encode_audio(ah, "wav").expect("encode wav");
    assert!(encoded_wav.starts_with(b"RIFF"));
    table.drop_audio(ah);
    assert_eq!(table.total_bytes(), 0);

    // Pre-decode OOM bomb refusal (PNG, PPM, WAV)
    let mut png_bomb = Vec::new();
    png_bomb.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png_bomb.extend_from_slice(&13u32.to_be_bytes());
    png_bomb.extend_from_slice(b"IHDR");
    png_bomb.extend_from_slice(&4096u32.to_be_bytes());
    png_bomb.extend_from_slice(&4096u32.to_be_bytes());
    png_bomb.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    assert!(table.decode_image(&png_bomb).unwrap_err().contains("media_buffer_limit_exceeded"));
    assert!(table.decode_image(b"P6\n5000 5000\n255\n\x00\x00\x00").unwrap_err().contains("media_buffer_limit_exceeded"));
}

fn test_invoke_ctx(request_id: &str, entrypoint: &str, spool: std::path::PathBuf) -> PluginInvokeContext {
    PluginInvokeContext {
        request_id: request_id.into(),
        entrypoint: entrypoint.into(),
        request_json: "{}".into(),
        spool,
        max_output_bytes: 1024 * 1024,
        allowed_inputs: StagedInputs::empty(),
        cancel: CancelSignal::new(),
        deadline: None,
        previews_enabled: false,
    }
}

/// Real Component Model `.wasm` (`cozy:plugin@0.2.0`) that attempts to dynamically grow linear
/// memory by 64 pages (4 MiB) and traps if growth is denied.
fn build_memory_bomb_component() -> Vec<u8> {
    wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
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
      (if (i32.eq (memory.grow (i32.const 64)) (i32.const -1)) (then (unreachable)))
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

#[test]
fn wasm_sandbox_memory_limit_rejected() {
    let wasm = build_memory_bomb_component();
    let cfg = WasmSandboxConfig {
        max_memory_bytes: 1024 * 1024, // 1 MiB cap; guest tries to grow by 4 MiB (64 pages)
        ..WasmSandboxConfig::default()
    };
    let plugin = CompiledPlugin::from_bytes(&wasm, None, cfg).expect("compile mem bomb");
    let tmp = tempfile::tempdir().unwrap();
    let err = plugin
        .invoke(
            test_invoke_ctx("req-mem", "run", tmp.path().to_path_buf()),
            Box::new(NullEventSink),
            Box::new(UnavailablePluginBackend),
        )
        .expect_err("4 MiB growth must fail under 1 MiB cap");
    assert!(matches!(err, WasmError::MemoryLimitExceeded(_)), "expected MemoryLimitExceeded, got: {err:?}");
    assert_eq!(err.code(), "wasm_memory_limit_exceeded");
}

#[test]
fn wasm_sandbox_enforces_cumulative_memory_cap_across_multiple_memories() {
    // Two separate core modules each requesting 16 pages (1 MiB) -> 2 MiB total.
    // With max_memory_bytes = 1.5 MiB, neither memory alone exceeds the limit,
    // so only cumulative tracking catches it.
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m1
    (memory (export "memory") 16)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 2048) (i32.const 0))
      (i32.store (i32.const 2052) (i32.const 0))
      (i32.store (i32.const 2056) (i32.const 0))
      (i32.const 2048)
    )
  )
  (core module $m2 (memory (export "memory2") 16))
  (core instance $i1 (instantiate $m1))
  (core instance $i2 (instantiate $m2))
  (alias core export $i1 "memory" (core memory $mem))
  (alias core export $i1 "cabi_realloc" (core func $realloc))
  (alias core export $i1 "invoke" (core func $c_inv))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#,
    );
    let plugin = CompiledPlugin::from_bytes(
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
            test_invoke_ctx("cum-mem", "run", tmp.path().to_path_buf()),
            Box::new(NullEventSink),
            Box::new(UnavailablePluginBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::MemoryLimitExceeded(_)), "expected cumulative MemoryLimitExceeded, got {err:?}");
    assert_eq!(err.code(), "wasm_memory_limit_exceeded");
}

#[test]
fn wasm_sandbox_prevents_guest_from_swallowing_cancellation() {
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "call" (func (param "function" string) (param "request-json" string) (result (result string (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (core module $mem_mod
    (memory (export "memory") 1)
    (global $bump (mut i32) (i32.const 4096))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $p)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $host "call" (func $f_call))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $host_core (export "call" (func $c_call)))
  (core module $m
    (import "mem" "memory" (memory 1))
    (import "host" "call" (func $call_builtin (param i32 i32 i32 i32 i32)))
    (data (i32.const 100) "sdxl/generate")
    (data (i32.const 120) "{}")
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      ;; Call host, ignore Err(cancelled), and try to return Ok("{}")
      (call $call_builtin (i32.const 100) (i32.const 13) (i32.const 120) (i32.const 2) (i32.const 512))
      (i32.store8 (i32.const 1024) (i32.const 0))
      (i32.store (i32.const 1028) (i32.const 120))
      (i32.store (i32.const 1032) (i32.const 2))
      (i32.const 1024)
    )
  )
  (core instance $mi (instantiate $m (with "mem" (instance $mem_inst)) (with "host" (instance $host_core))))
  (alias core export $mi "invoke" (core func $c_inv))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#,
    );
    let plugin = CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig::default()).unwrap();
    let cancel = CancelSignal::new();

    struct CancellingBackend(CancelSignal);
    impl PluginHostBackend for CancellingBackend {
        fn call(&mut self, _function: &str, _request_json: &str) -> Result<String, HostError> {
            self.0.cancel();
            Err(HostError::cancelled())
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let mut ctx = test_invoke_ctx("no-swallow-cancel", "run", tmp.path().to_path_buf());
    ctx.cancel = cancel.clone();
    let err = plugin
        .invoke(ctx, Box::new(NullEventSink), Box::new(CancellingBackend(cancel)))
        .unwrap_err();
    assert!(matches!(err, WasmError::Cancelled), "expected Cancelled even when guest ignores Err, got {err:?}");
    assert_eq!(err.code(), "cancelled");
}

#[test]
fn wasm_sandbox_enforces_builtin_call_output_count_and_result_json_caps() {
    let wasm = build_full_plugin_component();
    let tmp = tempfile::tempdir().unwrap();
    let input_file = tmp.path().join("in.txt");
    fs::write(&input_file, b"ok").unwrap();
    let mut input_map = BTreeMap::new();
    input_map.insert(
        "prompt_file".into(),
        InputFile {
            local: input_file,
            digest: "sha256:abc".into(),
            media_type: "text/plain".into(),
            length: 2,
            order: 0,
            ..InputFile::default()
        },
    );
    let allowed = StagedInputs::from_invoke(&input_map);

    struct OkBackend;
    impl PluginHostBackend for OkBackend {
        fn call(&mut self, _f: &str, _r: &str) -> Result<String, HostError> {
            Ok(r#"{"ok":true}"#.into())
        }
        fn llm_ask(&mut self, _req: LlmRequest) -> Result<LlmResponse, HostError> {
            Ok(LlmResponse { text: "ok".into(), model: "_/qwen3.6/ask".into(), finish_reason: Some("stop".into()) })
        }
    }

    // 1. max_tool_calls = 0 blocks the guest's `call` attempt
    let plugin = CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig { max_tool_calls: 0, ..WasmSandboxConfig::default() }).unwrap();
    let spool1 = tmp.path().join("spool1");
    fs::create_dir_all(&spool1).unwrap();
    let mut ctx1 = test_invoke_ctx("cap-builtin", "run", spool1);
    ctx1.allowed_inputs = allowed.clone();
    let err = plugin.invoke(ctx1, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::GuestError { ref code, .. } if code == "builtin_failed"), "expected GuestError(builtin_failed), got {err:?}");

    // 2. max_output_count = 0 blocks write-output inode spam
    let plugin = CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig { max_output_count: 0, ..WasmSandboxConfig::default() }).unwrap();
    let spool2 = tmp.path().join("spool2");
    fs::create_dir_all(&spool2).unwrap();
    let mut ctx2 = test_invoke_ctx("cap-outputs", "run", spool2);
    ctx2.allowed_inputs = allowed.clone();
    let err = plugin.invoke(ctx2, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::GuestError { ref code, .. } if code == "output_write_failed"), "expected GuestError(output_write_failed), got {err:?}");

    // 3. max_result_json_bytes caps returned response JSON
    let plugin = CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig { max_result_json_bytes: 8, ..WasmSandboxConfig::default() }).unwrap();
    let spool3 = tmp.path().join("spool3");
    fs::create_dir_all(&spool3).unwrap();
    let mut ctx3 = test_invoke_ctx("cap-json", "run", spool3);
    ctx3.allowed_inputs = allowed;
    let err = plugin.invoke(ctx3, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::OutputLimitExceeded(_)), "expected OutputLimitExceeded, got {err:?}");
    assert_eq!(err.code(), "wasm_output_limit_exceeded");
}

#[test]
fn shared_engine_epoch_timeout_does_not_interrupt_sibling_invocation() {
    // Component sharing one compiled Engine across concurrent stores:
    // - entrypoint "spin" executes an infinite loop (timed out by Store A's deadline)
    // - entrypoint "work" parks in `call` while Store A triggers engine.increment_epoch(),
    //   then resumes a 100k-iteration Wasm loop that crosses the bumped engine epoch and MUST
    //   continue via its per-store callback to return Ok("{\"done\":true}").
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:plugin/host@0.2.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "call" (func (param "function" string) (param "request-json" string) (result (result string (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (core module $mem_mod
    (memory (export "memory") 1)
    (global $bump (mut i32) (i32.const 4096))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $p)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $host "call" (func $f_call))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $host_core (export "call" (func $c_call)))
  (core module $m
    (import "mem" "memory" (memory 1))
    (import "host" "call" (func $call_host (param i32 i32 i32 i32 i32)))
    (data (i32.const 100) "wait_a")
    (data (i32.const 120) "{}")
    (data (i32.const 140) "{\"done\":true}")
    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      (local $i i32)
      (if (i32.and (i32.gt_u (local.get $ep_len) (i32.const 0)) (i32.eq (i32.load8_u (local.get $ep_ptr)) (i32.const 115)))
        (then (loop $spin (br $spin)))
      )
      (call $call_host (i32.const 100) (i32.const 6) (i32.const 120) (i32.const 2) (i32.const 512))
      (local.set $i (i32.const 0))
      (loop $work
        (i32.store (i32.const 600) (local.get $i))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br_if $work (i32.lt_u (local.get $i) (i32.const 100000)))
      )
      (i32.store8 (i32.const 1024) (i32.const 0))
      (i32.store (i32.const 1028) (i32.const 140))
      (i32.store (i32.const 1032) (i32.const 13))
      (i32.const 1024)
    )
  )
  (core instance $mi (instantiate $m (with "mem" (instance $mem_inst)) (with "host" (instance $host_core))))
  (alias core export $mi "invoke" (core func $c_inv))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#,
    );
    let plugin = Arc::new(CompiledPlugin::from_bytes(&wasm, None, WasmSandboxConfig::default()).expect("compile shared-engine component"));
    let tmp = tempfile::tempdir().unwrap();
    let sync = Arc::new((Mutex::new((false, false)), Condvar::new()));

    struct SiblingSyncBackend(Arc<(Mutex<(bool, bool)>, Condvar)>);
    impl PluginHostBackend for SiblingSyncBackend {
        fn call(&mut self, _f: &str, _r: &str) -> Result<String, HostError> {
            let (lock, cv) = &*self.0;
            let mut state = lock.lock().unwrap();
            state.0 = true;
            cv.notify_all();
            while !state.1 {
                state = cv.wait(state).unwrap();
            }
            Ok(r#"{"proceed":true}"#.into())
        }
    }

    let plugin_b = Arc::clone(&plugin);
    let sync_b = Arc::clone(&sync);
    let spool_b = tmp.path().join("spool-b");
    fs::create_dir_all(&spool_b).unwrap();
    let handle_b = std::thread::spawn(move || {
        let mut ctx = test_invoke_ctx("req-sibling", "work", spool_b);
        ctx.deadline = Some(Instant::now() + Duration::from_secs(10));
        plugin_b.invoke(ctx, Box::new(NullEventSink), Box::new(SiblingSyncBackend(sync_b)))
    });

    {
        let (lock, cv) = &*sync;
        let mut state = lock.lock().unwrap();
        while !state.0 {
            state = cv.wait(state).unwrap();
        }
    }

    // Store A times out after 30ms on the SAME shared Engine -> must return TimedOut (NOT Cancelled).
    let spool_a = tmp.path().join("spool-a");
    fs::create_dir_all(&spool_a).unwrap();
    let mut ctx_a = test_invoke_ctx("req-timeout", "spin", spool_a);
    ctx_a.deadline = Some(Instant::now() + Duration::from_millis(30));
    let err = plugin.invoke(ctx_a, Box::new(NullEventSink), Box::new(UnavailablePluginBackend)).unwrap_err();
    assert!(matches!(err, WasmError::TimedOut), "expected TimedOut, got: {err:?}");
    assert_eq!(err.code(), "workflow_timeout");

    {
        let (lock, cv) = &*sync;
        let mut state = lock.lock().unwrap();
        state.1 = true;
        cv.notify_all();
    }

    let sibling_res = handle_b
        .join()
        .expect("sibling thread must not panic")
        .expect("Store A's epoch timeout must not interrupt sibling Store B");
    assert_eq!(sibling_res.response_json, r#"{"done":true}"#);
    assert!(sibling_res.fuel_consumed > 0);
}
