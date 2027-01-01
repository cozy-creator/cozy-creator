;; `echo` answers its request and logs it; `long` works for half a minute or so before, and `spin` on until it is stopped.
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "log" (func (param "level" $lvl) (param "msg" string)))))
  (alias export $host "error" (type $error))
  (alias export $host "log" (func $log))
  (core module $memory
    (memory (export "memory") 4)
    (global $next (mut i32) (i32.const 1024))
    (func (export "realloc") (param i32 i32 i32 i32) (result i32)
      (local $at i32)
      (local.set $at (global.get $next))
      (global.set $next (i32.and (i32.add (i32.add (local.get $at) (local.get 3)) (i32.const 7)) (i32.const -8)))
      (local.get $at)))
  (core instance $mem (instantiate $memory))
  (alias core export $mem "memory" (core memory $m))
  (alias core export $mem "realloc" (core func $realloc))
  (core func $log_core (canon lower (func $log) (memory $m)))
  (core module $code
    (import "mem" "memory" (memory 1))
    (import "host" "log" (func $log (param i32 i32 i32)))
    (func (export "invoke") (param $name i32) (param $name_len i32) (param $request i32) (param $request_len i32) (result i32)
      (local $x f64)
      (local $left i64)
      (call $log (i32.const 1) (local.get $request) (local.get $request_len))
      (if (i32.eq (i32.load8_u (local.get $name)) (i32.const 108)) (then (local.set $left (i64.const 175000000)))) ;; "l"
      (if (i32.eq (i32.load8_u (local.get $name)) (i32.const 115)) (then (local.set $left (i64.const -1)))) ;; "s"
      (if (i64.ne (local.get $left) (i64.const 0))
        (then
          (local.set $x (f64.const 2))
          (loop $on
            (local.set $x (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (f64.sqrt (local.get $x))))))))))))))))))))))))))))))))))
            (br_if $on (i64.ne (local.tee $left (i64.sub (local.get $left) (i64.const 1))) (i64.const 0))))))
      ;; Used, so that no compiler leaves the work out.
      (f64.store (i32.const 16) (local.get $x))
      (i32.store (i32.const 0) (i32.const 0))
      (i32.store (i32.const 4) (local.get $request))
      (i32.store (i32.const 8) (local.get $request_len))
      (i32.const 0)))
  (core instance $host_core (export "log" (func $log_core)))
  (core instance $run (instantiate $code (with "mem" (instance $mem)) (with "host" (instance $host_core))))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $error)))
    (canon lift (core func $run "invoke") (memory $m) (realloc $realloc))))
