//! Comprehensive Component Model E2E & adversarial sandbox tests for `cozy-wasm-host`
//! (`cozy:package@0.3.0`, `cozy:media@0.2.0`).

#![cfg(feature = "wasm")]

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cozy_wasm_host::{
    ArtifactDescriptor, CallOutput, CallSpec, CancelSignal, CompiledPackage, EventSink, HostError,
    LlmRequest, LlmResponse, MediaHandleTable, NullEventSink, PackageHostBackend,
    PackageInvokeContext, UnavailablePackageBackend, WIT_MEDIA_CONTRACT_VERSION,
    WIT_PACKAGE_CONTRACT_VERSION, WasmError, WasmHostEvent, WasmSandboxConfig,
    inspect_component_world,
};
use executor_api::{InputFile, StagedInputs};

fn wat_bytes(src: &str) -> Vec<u8> {
    wat::parse_str(src).expect("valid Component Model WAT")
}

/// Build a full `cozy:package@0.3.0` + `cozy:media@0.2.0` component exercising EVERY host import:
/// `progress`, `log`, `get-input` (+ traversal refusal), `call`, `call-batch`, `llm-ask`,
/// `memo-put`/`memo-get`, `report-preview`, `write-output` -> RAII `artifact`, `emit-output` +
/// RAII drop on un-emitted intermediate, `discover`, `guide`, `cozy:media/ops@0.2.0`, and `describe`.
fn build_full_package_component() -> Vec<u8> {
    wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (export "[method]artifact.id" (func (param "self" (borrow $art)) (result string)))
    (export "[method]artifact.media-type" (func (param "self" (borrow $art)) (result string)))
    (export "[method]artifact.read-bytes" (func (param "self" (borrow $art)) (result (result (list u8) (error $err)))))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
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
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
    (export "call-batch" (func (param "specs" (list $spec)) (result (result (list (result $out (error $err))) (error $err)))))
    (export "llm-ask" (func (param "req" $llm_req) (result (result $llm_resp (error $err)))))
    (export "memo-get" (func (param "key" string) (result (result (option (list u8)) (error $err)))))
    (export "memo-put" (func (param "key" string) (param "value" (list u8)) (result (result (error $err)))))
    (export "get-input" (func (param "name" string) (result (option (own $art)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))
    (export "emit-output" (func (param "name" string) (param "art" (borrow $art)) (result (result (error $err)))))
    (export "progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "report-preview" (func (param "mime" string) (param "bytes" (list u8)) (result (result (error $err)))))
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
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))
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

  (alias export $host "call" (func $f_call))
  (alias export $host "call-batch" (func $f_batch))
  (alias export $host "llm-ask" (func $f_llm))
  (alias export $host "memo-get" (func $f_mget))
  (alias export $host "memo-put" (func $f_mput))
  (alias export $host "get-input" (func $f_get_input))
  (alias export $host "write-output" (func $f_write))
  (alias export $host "emit-output" (func $f_emit))
  (alias export $host "progress" (func $f_progress))
  (alias export $host "log" (func $f_log))
  (alias export $host "report-preview" (func $f_preview))
  (alias export $host "discover" (func $f_discover))
  (alias export $host "guide" (func $f_guide))
  (alias export $host "[method]artifact.id" (func $f_art_id))
  (alias export $host "[method]artifact.media-type" (func $f_art_mt))
  (alias export $host "[method]artifact.read-bytes" (func $f_art_bytes))
  (alias export $media "decode-image" (func $f_decode))
  (alias export $media "image-meta" (func $f_meta))
  (alias export $media "resize-image" (func $f_resize))
  (alias export $media "encode-image" (func $f_encode))

  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core func $c_batch (canon lower (func $f_batch) (memory $mem) (realloc $realloc)))
  (core func $c_llm (canon lower (func $f_llm) (memory $mem) (realloc $realloc)))
  (core func $c_mget (canon lower (func $f_mget) (memory $mem) (realloc $realloc)))
  (core func $c_mput (canon lower (func $f_mput) (memory $mem) (realloc $realloc)))
  (core func $c_get_input (canon lower (func $f_get_input) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_progress (canon lower (func $f_progress) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_preview (canon lower (func $f_preview) (memory $mem) (realloc $realloc)))
  (core func $c_discover (canon lower (func $f_discover) (memory $mem) (realloc $realloc)))
  (core func $c_guide (canon lower (func $f_guide) (memory $mem) (realloc $realloc)))
  (core func $c_art_id (canon lower (func $f_art_id) (memory $mem) (realloc $realloc)))
  (core func $c_art_mt (canon lower (func $f_art_mt) (memory $mem) (realloc $realloc)))
  (core func $c_art_bytes (canon lower (func $f_art_bytes) (memory $mem) (realloc $realloc)))
  (core func $c_art_drop (canon resource.drop $hart))
  (core func $c_decode (canon lower (func $f_decode) (memory $mem) (realloc $realloc)))
  (core func $c_meta (canon lower (func $f_meta) (memory $mem) (realloc $realloc)))
  (core func $c_resize (canon lower (func $f_resize) (memory $mem) (realloc $realloc)))
  (core func $c_encode (canon lower (func $f_encode) (memory $mem) (realloc $realloc)))
  (core func $c_img_drop (canon resource.drop $mimg))

  (core instance $host_core
    (export "call" (func $c_call))
    (export "call-batch" (func $c_batch))
    (export "llm-ask" (func $c_llm))
    (export "memo-get" (func $c_mget))
    (export "memo-put" (func $c_mput))
    (export "get-input" (func $c_get_input))
    (export "write-output" (func $c_write))
    (export "emit-output" (func $c_emit))
    (export "progress" (func $c_progress))
    (export "log" (func $c_log))
    (export "report-preview" (func $c_preview))
    (export "discover" (func $c_discover))
    (export "guide" (func $c_guide))
    (export "art-id" (func $c_art_id))
    (export "art-mt" (func $c_art_mt))
    (export "art-bytes" (func $c_art_bytes))
    (export "art-drop" (func $c_art_drop))
  )
  (core instance $media_core
    (export "decode-image" (func $c_decode))
    (export "image-meta" (func $c_meta))
    (export "resize-image" (func $c_resize))
    (export "encode-image" (func $c_encode))
    (export "img-drop" (func $c_img_drop))
  )

  (core module $pkg_core
    (import "mem" "memory" (memory 2))
    ;; call(spec: call-spec) flattens to 7 i32 args + retptr = 8 i32 params
    (import "host" "call" (func $call (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "call-batch" (func $call_batch (param i32 i32 i32)))
    (import "host" "llm-ask" (func $llm_ask (param i32 i32)))
    (import "host" "memo-get" (func $memo_get (param i32 i32 i32)))
    (import "host" "memo-put" (func $memo_put (param i32 i32 i32 i32 i32)))
    (import "host" "get-input" (func $get_input (param i32 i32 i32)))
    (import "host" "write-output" (func $write_output (param i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "emit-output" (func $emit_output (param i32 i32 i32 i32)))
    (import "host" "progress" (func $progress (param i32 i32 i32 f32 i32 i32 i32)))
    (import "host" "log" (func $log (param i32 i32 i32)))
    (import "host" "report-preview" (func $report_preview (param i32 i32 i32 i32 i32)))
    (import "host" "discover" (func $discover (param i32 i32 i32)))
    (import "host" "guide" (func $guide (param i32 i32 i32)))
    (import "host" "art-id" (func $art_id (param i32 i32)))
    (import "host" "art-mt" (func $art_mt (param i32 i32)))
    (import "host" "art-bytes" (func $art_bytes (param i32 i32)))
    (import "host" "art-drop" (func $art_drop (param i32)))
    (import "media" "decode-image" (func $decode_image (param i32 i32 i32)))
    (import "media" "image-meta" (func $image_meta (param i32 i32)))
    (import "media" "resize-image" (func $resize_image (param i32 i32 i32 i32 i32 i32)))
    (import "media" "encode-image" (func $encode_image (param i32 i32 i32 i32)))
    (import "media" "img-drop" (func $img_drop (param i32)))

    (data (i32.const 100) "preprocess")
    (data (i32.const 120) "reading input")
    (data (i32.const 150) "wasm package v0.3.0 running")
    (data (i32.const 180) "prompt_file")
    (data (i32.const 200) "sdxl/generate")
    (data (i32.const 220) "{\"prompt\":\"from-wasm\"}")
    (data (i32.const 260) "image")
    (data (i32.const 270) "image/png")
    (data (i32.const 290) "\89PNG\0d\0a\1a\0aWASM")
    (data (i32.const 320) "done")
    (data (i32.const 340) "{\"ok\":true,\"wit\":\"cozy:package@0.3.0\"}")
    (data (i32.const 400) "err_code")
    (data (i32.const 420) "failed")
    (data (i32.const 430) "builtin_failed")
    (data (i32.const 450) "output_write_failed")
    (data (i32.const 500) "{\"format\":\"cozy.package/1\",\"package\":\"acme/demo\",\"release\":\"0.3.0\",\"functions\":[]}")
    (data (i32.const 600) "flux-2/generate")
    (data (i32.const 620) "{\"seed\":1}")
    (data (i32.const 640) "{\"seed\":2}")
    (data (i32.const 660) "step-cache:v1")
    (data (i32.const 680) "cached-value")
    (data (i32.const 700) "final")
    (data (i32.const 720) "flux.3-klein")
    (data (i32.const 740) "{\"q\":\"flux\"}")
    (data (i32.const 760) "lanczos3")
    (data (i32.const 780) "png")
    ;; Valid 2x2 RGB PPM P6 image (header 11 bytes + 12 RGB bytes = 23 bytes)
    (data (i32.const 800) "P6\0a2 2\0a255\0a\ff\00\00\00\ff\00\00\00\ff\ff\ff\ff")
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
      (local $in_art i32)
      (local $out_art i32)
      (local $list_ptr i32)
      (local $art0 i32)
      (local $art1 i32)
      (local $img1 i32)
      (local $img2 i32)

      ;; 1. progress("preprocess", Some(0.25), Some("reading input"))
      (call $progress (i32.const 100) (i32.const 10) (i32.const 1) (f32.const 0.25) (i32.const 1) (i32.const 120) (i32.const 13))

      ;; 2. log(info=1, "wasm package v0.3.0 running")
      (call $log (i32.const 1) (i32.const 150) (i32.const 27))

      ;; 3. Traversal handle must return None (discriminant == 0)
      (call $get_input (i32.const 900) (i32.const 9) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 4. Allowlisted input handle ("prompt_file") must return Some(artifact) & read bytes
      (call $get_input (i32.const 180) (i32.const 11) (i32.const 2048))
      (if (i32.ne (i32.load8_u (i32.const 2048)) (i32.const 1))
        (then (return (call $fail)))
      )
      (local.set $in_art (i32.load (i32.const 2052)))
      (call $art_bytes (local.get $in_art) (i32.const 2064))
      (if (i32.ne (i32.load8_u (i32.const 2064)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $art_drop (local.get $in_art))

      ;; 5. call({ target: "sdxl/generate", input-json: "{\"prompt\":\"from-wasm\"}", memo-key: None })
      (call $call
        (i32.const 200) (i32.const 13)
        (i32.const 220) (i32.const 22)
        (i32.const 0) (i32.const 0) (i32.const 0)
        (i32.const 2100))
      (if (i32.ne (i32.load8_u (i32.const 2100)) (i32.const 0))
        (then (return (call $fail_with (i32.const 430) (i32.const 14))))
      )

      ;; 6. memo-put + memo-get
      (call $memo_put (i32.const 660) (i32.const 13) (i32.const 680) (i32.const 12) (i32.const 2140))
      (if (i32.ne (i32.load8_u (i32.const 2140)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $memo_get (i32.const 660) (i32.const 13) (i32.const 2160))
      (if (i32.ne (i32.load8_u (i32.const 2160)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load8_u (i32.const 2164)) (i32.const 1))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2172)) (i32.const 12))
        (then (return (call $fail)))
      )

      ;; 7. call-batch with 2 call-spec items (28 bytes each)
      ;; Spec 0 at 3200
      (i32.store (i32.const 3200) (i32.const 600))
      (i32.store (i32.const 3204) (i32.const 15))
      (i32.store (i32.const 3208) (i32.const 620))
      (i32.store (i32.const 3212) (i32.const 10))
      (i32.store (i32.const 3216) (i32.const 0))
      ;; Spec 1 at 3228
      (i32.store (i32.const 3228) (i32.const 600))
      (i32.store (i32.const 3232) (i32.const 15))
      (i32.store (i32.const 3236) (i32.const 640))
      (i32.store (i32.const 3240) (i32.const 10))
      (i32.store (i32.const 3244) (i32.const 0))
      (call $call_batch (i32.const 3200) (i32.const 2) (i32.const 2200))
      (if (i32.ne (i32.load8_u (i32.const 2200)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2208)) (i32.const 2))
        (then (return (call $fail)))
      )
      (local.set $list_ptr (i32.load (i32.const 2204)))
      ;; Item 0 artifact -> drop WITHOUT emitting (triggers RAII lease release with was_emitted=false)
      (local.set $art0 (i32.load (i32.load (i32.add (local.get $list_ptr) (i32.const 12)))))
      (call $art_drop (local.get $art0))
      ;; Item 1 artifact -> emit as "final", then drop (was_emitted=true)
      (local.set $art1 (i32.load (i32.load (i32.add (local.get $list_ptr) (i32.const 36)))))
      (call $emit_output (i32.const 700) (i32.const 5) (local.get $art1) (i32.const 2260))
      (if (i32.ne (i32.load8_u (i32.const 2260)) (i32.const 0))
        (then (return (call $fail_with (i32.const 450) (i32.const 19))))
      )
      (call $art_drop (local.get $art1))

      ;; 8. llm-ask
      (i32.store (i32.const 3000) (i32.const 0))
      (i32.store (i32.const 3012) (i32.const 0))
      (i32.store (i32.const 3024) (i32.const 950))
      (i32.store (i32.const 3028) (i32.const 19))
      (i32.store (i32.const 3032) (i32.const 0))
      (i32.store (i32.const 3036) (i32.const 0))
      (i32.store (i32.const 3040) (i32.const 0))
      (i32.store (i32.const 3048) (i32.const 0))
      (i32.store (i32.const 3056) (i32.const 0))
      (call $llm_ask (i32.const 3000) (i32.const 2300))
      (if (i32.ne (i32.load8_u (i32.const 2300)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 9. report-preview("image/png", "\x89PNG\r\n\x1a\nWASM")
      (call $report_preview (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2360))
      (if (i32.ne (i32.load8_u (i32.const 2360)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 10. write-output("image", "image/png", bytes) -> owned artifact resource handle
      (call $write_output (i32.const 260) (i32.const 5) (i32.const 270) (i32.const 9) (i32.const 290) (i32.const 12) (i32.const 2400))
      (if (i32.ne (i32.load8_u (i32.const 2400)) (i32.const 0))
        (then (return (call $fail_with (i32.const 450) (i32.const 19))))
      )
      (local.set $out_art (i32.load (i32.const 2404)))
      (call $art_id (local.get $out_art) (i32.const 2440))
      (if (i32.eqz (i32.load (i32.const 2444)))
        (then (return (call $fail)))
      )
      (call $art_mt (local.get $out_art) (i32.const 2460))
      (if (i32.ne (i32.load (i32.const 2464)) (i32.const 9))
        (then (return (call $fail)))
      )
      (call $art_bytes (local.get $out_art) (i32.const 2480))
      (if (i32.ne (i32.load8_u (i32.const 2480)) (i32.const 0))
        (then (return (call $fail)))
      )
      (if (i32.ne (i32.load (i32.const 2488)) (i32.const 12))
        (then (return (call $fail)))
      )
      (call $art_drop (local.get $out_art))

      ;; 11. discover + guide
      (call $discover (i32.const 740) (i32.const 12) (i32.const 2520))
      (if (i32.ne (i32.load8_u (i32.const 2520)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $guide (i32.const 720) (i32.const 12) (i32.const 2560))
      (if (i32.ne (i32.load8_u (i32.const 2560)) (i32.const 0))
        (then (return (call $fail)))
      )

      ;; 12. cozy:media/ops@0.2.0 native RAII image resource
      (call $decode_image (i32.const 800) (i32.const 23) (i32.const 2600))
      (if (i32.ne (i32.load8_u (i32.const 2600)) (i32.const 0))
        (then (return (call $fail)))
      )
      (local.set $img1 (i32.load (i32.const 2604)))
      (call $image_meta (local.get $img1) (i32.const 2640))
      (if (i32.ne (i32.load (i32.const 2644)) (i32.const 2))
        (then (return (call $fail)))
      )
      (call $resize_image (local.get $img1) (i32.const 4) (i32.const 4) (i32.const 760) (i32.const 8) (i32.const 2680))
      (if (i32.ne (i32.load8_u (i32.const 2680)) (i32.const 0))
        (then (return (call $fail)))
      )
      (local.set $img2 (i32.load (i32.const 2684)))
      (call $encode_image (local.get $img2) (i32.const 780) (i32.const 3) (i32.const 2720))
      (if (i32.ne (i32.load8_u (i32.const 2720)) (i32.const 0))
        (then (return (call $fail)))
      )
      (call $img_drop (local.get $img1))
      (call $img_drop (local.get $img2))

      ;; 13. progress("done", Some(1.0), None)
      (call $progress (i32.const 320) (i32.const 4) (i32.const 1) (f32.const 1.0) (i32.const 0) (i32.const 0) (i32.const 0))

      ;; Return Ok("{\"ok\":true,\"wit\":\"cozy:package@0.3.0\"}")
      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 340))
      (i32.store (i32.const 4208) (i32.const 38))
      (i32.const 4200)
    )
  )

  (core instance $pkg_inst (instantiate $pkg_core
    (with "mem" (instance $mem_inst))
    (with "host" (instance $host_core))
    (with "media" (instance $media_core))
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

fn test_invoke_ctx(
    request_id: &str,
    entrypoint: &str,
    spool: std::path::PathBuf,
) -> PackageInvokeContext {
    PackageInvokeContext {
        request_id: request_id.into(),
        entrypoint: entrypoint.into(),
        request_json: "{}".into(),
        spool,
        max_output_bytes: 1024 * 1024,
        allowed_inputs: StagedInputs::empty(),
        cancel: CancelSignal::new(),
        timed_out: Arc::new(AtomicBool::new(false)),
        deadline: None,
        previews_enabled: false,
        on_timeout: None,
    }
}

#[test]
fn package_0_3_0_exercises_all_unified_host_imports_raii_artifacts_media_and_describe() {
    let wasm = build_full_package_component();
    let pkg = CompiledPackage::from_bytes(&wasm, None, WasmSandboxConfig::default())
        .expect("compile cozy:package@0.3.0");

    let described = pkg.describe().expect("describe").expect("some doc");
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
        calls: Arc<Mutex<Vec<CallSpec>>>,
        batch_calls: Arc<Mutex<Vec<Vec<CallSpec>>>>,
        llms: Arc<Mutex<Vec<String>>>,
        memo: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        emitted: Arc<Mutex<Vec<(String, String)>>>,
        dropped: Arc<Mutex<Vec<(String, bool)>>>,
    }
    impl PackageHostBackend for RecordingBackend {
        fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError> {
            self.calls.lock().unwrap().push(spec);
            Ok(CallOutput {
                result_json: r#"{"image":"attempt:child/image/0"}"#.into(),
                artifacts: vec![],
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
        fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError> {
            self.llms.lock().unwrap().push(req.prompt);
            Ok(LlmResponse {
                text: "a neon cat".into(),
                model: "_/qwen4/ask".into(),
                finish_reason: Some("stop".into()),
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
        fn emit_output(
            &mut self,
            name: &str,
            artifact_id: &str,
            _media_type: &str,
        ) -> Result<String, HostError> {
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
        fn discover(&mut self, _query_json: &str) -> Result<String, HostError> {
            Ok(r#"{"models":["flux-2"]}"#.into())
        }
        fn guide(&mut self, _model: &str) -> Result<String, HostError> {
            Ok(r#"{"lineage":"flux-2"}"#.into())
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let batch_calls = Arc::new(Mutex::new(Vec::new()));
    let llms = Arc::new(Mutex::new(Vec::new()));
    let memo = Arc::new(Mutex::new(BTreeMap::new()));
    let emitted = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(Mutex::new(Vec::new()));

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

    let mut ctx = test_invoke_ctx("req-v030", "run", spool.clone());
    ctx.allowed_inputs = allowed_inputs;
    ctx.previews_enabled = true;

    let result = pkg
        .invoke(
            ctx,
            Box::new(RecordingSink(Arc::clone(&events))),
            Box::new(RecordingBackend {
                calls: Arc::clone(&calls),
                batch_calls: Arc::clone(&batch_calls),
                llms: Arc::clone(&llms),
                memo: Arc::clone(&memo),
                emitted: Arc::clone(&emitted),
                dropped: Arc::clone(&dropped),
            }),
        )
        .expect("invoke package@0.3.0");

    assert_eq!(result.response_json, r#"{"ok":true,"wit":"cozy:package@0.3.0"}"#);
    assert!(result.fuel_consumed > 0);
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(result.outputs[0].output_id, "image");
    assert_eq!(result.outputs[0].asset_ref, "attempt:req-v030/image/0");
    assert_eq!(fs::read(spool.join("image-0")).unwrap(), b"\x89PNG\r\n\x1a\nWASM");
    assert_eq!(result.emitted_outputs.len(), 1);
    assert_eq!(result.emitted_outputs[0].name, "final");
    assert_eq!(result.emitted_outputs[0].artifact_ref, "run:batch-1/outputs/image");

    assert_eq!(calls.lock().unwrap().len(), 1);
    assert_eq!(calls.lock().unwrap()[0].target, "sdxl/generate");
    assert_eq!(batch_calls.lock().unwrap().len(), 1);
    assert_eq!(batch_calls.lock().unwrap()[0].len(), 2);
    assert_eq!(*llms.lock().unwrap(), vec!["describe this image".to_owned()]);
    assert_eq!(
        memo.lock().unwrap().get("step-cache:v1").map(Vec::as_slice),
        Some(b"cached-value".as_slice())
    );
    assert_eq!(
        *emitted.lock().unwrap(),
        vec![("final".to_owned(), "run:batch-1/outputs/image".to_owned())]
    );
    let dropped_list = dropped.lock().unwrap();
    assert!(dropped_list.contains(&("run:batch-0/outputs/image".to_owned(), false)));
    assert!(dropped_list.contains(&("run:batch-1/outputs/image".to_owned(), true)));

    let evs = events.lock().unwrap();
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Progress { stage, .. } if stage == "preprocess")));
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Log { level: "info", msg } if msg.contains("v0.3.0"))));
    assert!(evs.iter().any(|e| matches!(e, WasmHostEvent::Preview { mime, .. } if mime == "image/png")));
}

#[test]
fn inspect_component_world_validates_0_3_0_and_rejects_wasi_and_legacy_worlds() {
    assert_eq!(WIT_PACKAGE_CONTRACT_VERSION, "cozy:package@0.3.0");
    assert_eq!(WIT_MEDIA_CONTRACT_VERSION, "cozy:media/ops@0.2.0");

    let pkg_wasm = build_full_package_component();
    let info = inspect_component_world(&pkg_wasm).expect("inspect package");
    assert!(info.imports_package_host);
    assert!(info.imports_cozy_media);
    assert!(info.exports_invoke);
    assert!(info.exports_describe);
    assert!(info.disallowed_imports.is_empty(), "{info:?}");

    // WASI import is rejected both by inspect_component_world and at compile/link time.
    let wasi_wasm = wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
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
    let err = CompiledPackage::from_bytes(&wasi_wasm, None, WasmSandboxConfig::default())
        .err()
        .expect("wasi package must fail link");
    assert_eq!(err.code(), "wasm_instantiate_failed");

    // Legacy 0.2.0 plugin/workflow worlds are strictly rejected (zero backwards compatibility!).
    for legacy_iface in ["cozy:plugin/host@0.2.0", "cozy:workflow/host@0.2.0", "cozy:package/host@0.1.0"] {
        let legacy_wasm = wat_bytes(&format!(
            r#"
(component
  (import "{legacy_iface}" (instance $host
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
"#
        ));
        let legacy_info = inspect_component_world(&legacy_wasm).expect("inspect legacy");
        assert!(
            legacy_info.disallowed_imports.contains(&legacy_iface.to_owned()),
            "expected {legacy_iface} to be disallowed: {legacy_info:?}"
        );
        let err = CompiledPackage::from_bytes(&legacy_wasm, None, WasmSandboxConfig::default())
            .err()
            .expect("legacy package must fail link");
        assert_eq!(err.code(), "wasm_instantiate_failed");
    }
}

#[test]
fn sandbox_enforces_fuel_memory_condvar_cancel_and_timeout() {
    let spin_wasm = wat_bytes(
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
    );
    let tmp = tempfile::tempdir().unwrap();

    // 1. Fuel exhaustion
    let pkg_fuel = CompiledPackage::from_bytes(
        &spin_wasm,
        None,
        WasmSandboxConfig {
            max_fuel: 20_000,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let err = pkg_fuel
        .invoke(
            test_invoke_ctx("req-fuel", "run", tmp.path().to_path_buf()),
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::FuelExhausted), "{err:?}");

    // 2. Condvar-woken cooperative cancellation
    let pkg_cancel =
        CompiledPackage::from_bytes(&spin_wasm, None, WasmSandboxConfig::default()).unwrap();
    let cancel = CancelSignal::new();
    let cancel_trigger = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        cancel_trigger.cancel();
    });
    let mut ctx_cancel = test_invoke_ctx("req-cancel", "run", tmp.path().to_path_buf());
    ctx_cancel.cancel = cancel;
    let err = pkg_cancel
        .invoke(
            ctx_cancel,
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::Cancelled), "{err:?}");

    // 3. Deadline timeout
    let mut ctx_timeout = test_invoke_ctx("req-timeout", "run", tmp.path().to_path_buf());
    ctx_timeout.deadline = Some(Instant::now() + Duration::from_millis(30));
    let err = pkg_cancel
        .invoke(
            ctx_timeout,
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::TimedOut), "{err:?}");
}

#[test]
fn media_handle_table_roundtrips_images_audio_and_rejects_oom_bombs() {
    let mut table = MediaHandleTable::new();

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

fn build_memory_bomb_component() -> Vec<u8> {
    wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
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
        max_memory_bytes: 1024 * 1024,
        ..WasmSandboxConfig::default()
    };
    let pkg = CompiledPackage::from_bytes(&wasm, None, cfg).expect("compile mem bomb");
    let tmp = tempfile::tempdir().unwrap();
    let err = pkg
        .invoke(
            test_invoke_ctx("req-mem", "run", tmp.path().to_path_buf()),
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
        )
        .expect_err("4 MiB growth must fail under 1 MiB cap");
    assert!(matches!(err, WasmError::MemoryLimitExceeded(_)), "expected MemoryLimitExceeded, got: {err:?}");
    assert_eq!(err.code(), "wasm_memory_limit_exceeded");
}

#[test]
fn wasm_sandbox_enforces_cumulative_memory_cap_across_multiple_memories() {
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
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
    let pkg = CompiledPackage::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_memory_bytes: 1_572_864,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let err = pkg
        .invoke(
            test_invoke_ctx("cum-mem", "run", tmp.path().to_path_buf()),
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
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
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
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
    (import "host" "call" (func $call_builtin (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (data (i32.const 100) "sdxl/generate")
    (data (i32.const 120) "{}")
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (call $call_builtin (i32.const 100) (i32.const 13) (i32.const 120) (i32.const 2) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 512))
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
    let pkg = CompiledPackage::from_bytes(&wasm, None, WasmSandboxConfig::default()).unwrap();
    let cancel = CancelSignal::new();

    struct CancellingBackend(CancelSignal);
    impl PackageHostBackend for CancellingBackend {
        fn call(&mut self, _spec: CallSpec) -> Result<CallOutput, HostError> {
            self.0.cancel();
            Err(HostError::cancelled())
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let mut ctx = test_invoke_ctx("no-swallow-cancel", "run", tmp.path().to_path_buf());
    ctx.cancel = cancel.clone();
    let err = pkg
        .invoke(ctx, Box::new(NullEventSink), Box::new(CancellingBackend(cancel)))
        .unwrap_err();
    assert!(matches!(err, WasmError::Cancelled), "expected Cancelled even when guest ignores Err, got {err:?}");
    assert_eq!(err.code(), "cancelled");
}

#[test]
fn wasm_sandbox_enforces_builtin_call_output_count_and_result_json_caps() {
    let wasm = build_full_package_component();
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
    impl PackageHostBackend for OkBackend {
        fn call(&mut self, _spec: CallSpec) -> Result<CallOutput, HostError> {
            Ok(CallOutput {
                result_json: r#"{"ok":true}"#.into(),
                artifacts: vec![ArtifactDescriptor {
                    id: "run:c/outputs/img".into(),
                    media_type: "image/png".into(),
                }],
            })
        }
        fn llm_ask(&mut self, _req: LlmRequest) -> Result<LlmResponse, HostError> {
            Ok(LlmResponse {
                text: "ok".into(),
                model: "_/qwen4/ask".into(),
                finish_reason: Some("stop".into()),
            })
        }
        fn memo_get(&mut self, _key: &str) -> Result<Option<Vec<u8>>, HostError> {
            Ok(Some(b"cached-value".to_vec()))
        }
    }

    // 1. max_tool_calls = 0 blocks the guest's `call` attempt
    let pkg = CompiledPackage::from_bytes(
        &wasm,
        None,
        WasmSandboxConfig {
            max_tool_calls: 0,
            ..WasmSandboxConfig::default()
        },
    )
    .unwrap();
    let spool1 = tmp.path().join("spool1");
    fs::create_dir_all(&spool1).unwrap();
    let mut ctx1 = test_invoke_ctx("cap-builtin", "run", spool1);
    ctx1.allowed_inputs = allowed.clone();
    let err = pkg.invoke(ctx1, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::GuestError { ref code, .. } if code == "builtin_failed"), "expected GuestError(builtin_failed), got {err:?}");

    // 2. max_output_count = 0 blocks emit-output / write-output spam
    let pkg = CompiledPackage::from_bytes(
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
    let mut ctx2 = test_invoke_ctx("cap-outputs", "run", spool2);
    ctx2.allowed_inputs = allowed.clone();
    let err = pkg.invoke(ctx2, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::GuestError { ref code, .. } if code == "output_write_failed"), "expected GuestError(output_write_failed), got {err:?}");

    // 3. max_result_json_bytes caps returned response JSON
    let pkg = CompiledPackage::from_bytes(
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
    let mut ctx3 = test_invoke_ctx("cap-json", "run", spool3);
    ctx3.allowed_inputs = allowed;
    let err = pkg.invoke(ctx3, Box::new(NullEventSink), Box::new(OkBackend)).unwrap_err();
    assert!(matches!(err, WasmError::OutputLimitExceeded(_)), "expected OutputLimitExceeded, got {err:?}");
    assert_eq!(err.code(), "wasm_output_limit_exceeded");
}

#[test]
fn shared_engine_epoch_timeout_does_not_interrupt_sibling_invocation() {
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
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
    (import "host" "call" (func $call_host (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (data (i32.const 100) "wait_a")
    (data (i32.const 120) "{}")
    (data (i32.const 140) "{\"done\":true}")
    (func (export "invoke") (param $ep_ptr i32) (param $ep_len i32) (param $req_ptr i32) (param $req_len i32) (result i32)
      (local $i i32)
      (if (i32.and (i32.gt_u (local.get $ep_len) (i32.const 0)) (i32.eq (i32.load8_u (local.get $ep_ptr)) (i32.const 115)))
        (then (loop $spin (br $spin)))
      )
      (call $call_host (i32.const 100) (i32.const 6) (i32.const 120) (i32.const 2) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 512))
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
    let pkg = Arc::new(
        CompiledPackage::from_bytes(&wasm, None, WasmSandboxConfig::default())
            .expect("compile shared-engine component"),
    );
    let tmp = tempfile::tempdir().unwrap();
    let sync = Arc::new((Mutex::new((false, false)), Condvar::new()));

    struct SiblingSyncBackend(Arc<(Mutex<(bool, bool)>, Condvar)>);
    impl PackageHostBackend for SiblingSyncBackend {
        fn call(&mut self, _spec: CallSpec) -> Result<CallOutput, HostError> {
            let (lock, cv) = &*self.0;
            let mut state = lock.lock().unwrap();
            state.0 = true;
            cv.notify_all();
            while !state.1 {
                state = cv.wait(state).unwrap();
            }
            Ok(CallOutput {
                result_json: r#"{"proceed":true}"#.into(),
                artifacts: vec![],
            })
        }
    }

    let pkg_b = Arc::clone(&pkg);
    let sync_b = Arc::clone(&sync);
    let spool_b = tmp.path().join("spool-b");
    fs::create_dir_all(&spool_b).unwrap();
    let handle_b = std::thread::spawn(move || {
        let mut ctx = test_invoke_ctx("req-sibling", "work", spool_b);
        ctx.deadline = Some(Instant::now() + Duration::from_secs(10));
        pkg_b.invoke(
            ctx,
            Box::new(NullEventSink),
            Box::new(SiblingSyncBackend(sync_b)),
        )
    });

    {
        let (lock, cv) = &*sync;
        let mut state = lock.lock().unwrap();
        while !state.0 {
            state = cv.wait(state).unwrap();
        }
    }

    let spool_a = tmp.path().join("spool-a");
    fs::create_dir_all(&spool_a).unwrap();
    let mut ctx_a = test_invoke_ctx("req-timeout", "spin", spool_a);
    ctx_a.deadline = Some(Instant::now() + Duration::from_millis(30));
    let err = pkg
        .invoke(
            ctx_a,
            Box::new(NullEventSink),
            Box::new(UnavailablePackageBackend),
        )
        .unwrap_err();
    assert!(matches!(err, WasmError::TimedOut), "expected TimedOut, got: {err:?}");
    assert_eq!(err.code(), "wasm_timeout");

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

#[test]
fn convert_call_output_overflow_drops_all_returned_artifacts_including_uninserted_tail() {
    let wasm = wat_bytes(
        r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (alias export $host "call" (func $f_call))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $hc (export "call" (func $c_call)))

  (core module $core
    (import "mem" "memory" (memory 2))
    (import "h" "call" (func $call (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (data (i32.const 100) "acme/many/run")
    (data (i32.const 120) "{}")
    (data (i32.const 140) "{\"overflow\":true}")
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (call $call (i32.const 100) (i32.const 13) (i32.const 120) (i32.const 2) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2000))
      (i32.store8 (i32.const 4200) (i32.const 0))
      (i32.store (i32.const 4204) (i32.const 140))
      (i32.store (i32.const 4208) (i32.const 17))
      (i32.const 4200)
    )
  )
  (core instance $ci (instantiate $core (with "mem" (instance $mem_inst)) (with "h" (instance $hc))))
  (alias core export $ci "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
    );
    let pkg = CompiledPackage::from_bytes(&wasm, None, WasmSandboxConfig::default()).unwrap();
    let dropped = Arc::new(Mutex::new(Vec::<String>::new()));

    struct OverflowBackend(Arc<Mutex<Vec<String>>>);
    impl PackageHostBackend for OverflowBackend {
        fn call(&mut self, _spec: CallSpec) -> Result<CallOutput, HostError> {
            let total = cozy_wasm_host::MAX_ARTIFACT_HANDLES + 3;
            let artifacts = (0..total)
                .map(|i| ArtifactDescriptor {
                    id: format!("run:overflow/outputs/a{i}"),
                    media_type: "image/png".into(),
                })
                .collect();
            Ok(CallOutput {
                result_json: "{}".into(),
                artifacts,
            })
        }
        fn on_artifact_dropped(&mut self, artifact_id: &str, _was_emitted: bool) {
            self.0.lock().unwrap().push(artifact_id.to_owned());
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let ctx = test_invoke_ctx("req-overflow", "run", tmp.path().to_path_buf());
    let res = pkg
        .invoke(
            ctx,
            Box::new(NullEventSink),
            Box::new(OverflowBackend(Arc::clone(&dropped))),
        )
        .unwrap();
    assert_eq!(res.response_json, r#"{"overflow":true}"#);
    let dropped = dropped.lock().unwrap();
    let expected = cozy_wasm_host::MAX_ARTIFACT_HANDLES + 3;
    assert_eq!(
        dropped.len(),
        expected,
        "rollback must notify on_artifact_dropped for inserted, failing, and remaining uninserted artifacts"
    );
}
