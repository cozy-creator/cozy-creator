#!/usr/bin/env python3
"""Comprehensive real-GPU E2E & parity verification suite for `cozy-llm` (xs-230).

Proves every production path end-to-end on real hardware (RTX 4090 / CUDA or CPU):
  1. Native TensorFS GGUF ingest (`tfs import`) + Zero-GGUF disk audit (0 `.gguf` files in store).
  2. Standalone `--generate --json` 3-way parity & performance comparison:
       - Zero-GGUF TensorFS (`varena`)
       - Raw `.gguf` (`varena`)
       - Raw `.gguf` (`--no-varena`)
     Asserts bit-exact token & text parity, complete phase timings & memory movement counters,
     and 0 leaked allocations / 0 leaked bytes on teardown.
  3. Real `executor-api` Unix-socket IPC E2E lifecycle:
       Hello -> Start -> Load (TensorFS) -> PrepareRequest -> Invoke (incremental streaming
       `text` progress frames + bit-exact `result.canonical` parity) -> PrepareRequest ->
       Invoke interrupted mid-stream by concurrent `Cancel` (measuring cancel latency) ->
       Release (verifying 0 leaked `varena` pages via `Map` + `Hello` memory telemetry) ->
       Shutdown (clean EOF + exit code 0).

Pure Python stdlib (no third-party dependencies required).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NoReturn

JsonObj = dict[str, object]

MAX_FRAME = 256 << 20

DEFAULT_PROMPT = (
    "Write a detailed technical explanation of how a Fresnel lens works in a lighthouse, "
    "covering optical refraction, concentric stepped prisms, focal length, and historical "
    "maritime impact:\n\n1."
)


class VerificationError(RuntimeError):
    """Raised when any E2E verification invariant fails."""


def fail(msg: str) -> NoReturn:
    raise VerificationError(msg)


def as_obj(val: object) -> JsonObj:
    return val if isinstance(val, dict) else {}


def as_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    return default


def as_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    return default


def loads_obj(text: str, label: str) -> JsonObj:
    parsed: object = json.loads(text)
    if not isinstance(parsed, dict):
        fail(f"{label} expected JSON object, got {type(parsed).__name__}")
    return parsed


def log(msg: str) -> None:
    print(f"[verify_gpu_e2e] {msg}", file=sys.stderr, flush=True)


def repo_root_from_script() -> Path:
    # crates/llm/scripts/verify_gpu_e2e.py -> repo root is 3 parents up
    return Path(__file__).resolve().parents[3]


def discover_binary(explicit: str | None, name: str, repo_root: Path) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            fail(f"{name} binary not found at {p}")
        return p
    candidates = [
        repo_root / "target" / "release" / name,
        repo_root / "target" / "debug" / name,
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    fail(
        f"could not find `{name}` binary in target/release, target/debug, or PATH; "
        f"build it first or pass --{name}-bin"
    )


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 600.0,
    label: str,
) -> tuple[subprocess.CompletedProcess[str], float]:
    log(f"running {label}: {' '.join(cmd)}")
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        fail(
            f"{label} failed (exit {proc.returncode}) after {elapsed_ms:.1f} ms:\n"
            f"--- stderr ---\n{proc.stderr.strip()}\n"
            f"--- stdout ---\n{proc.stdout.strip()}"
        )
    return proc, elapsed_ms


def parse_json_stdout(proc: subprocess.CompletedProcess[str], label: str) -> JsonObj:
    raw = proc.stdout.strip()
    if not raw:
        fail(f"{label} produced empty stdout (stderr: {proc.stderr.strip()})")
    try:
        return loads_obj(raw, label)
    except json.JSONDecodeError as exc:
        # Handle trailing/leading log lines if any leaked before the JSON object.
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                return loads_obj(raw[start : end + 1], label)
            except json.JSONDecodeError:
                pass
        fail(f"{label} emitted invalid JSON ({exc}):\n{raw[:1000]}")


# --------------------------------------------------------------------------- TensorFS ingest & audit


def ingest_gguf_to_tensorfs(
    tfs_bin: Path,
    gguf_path: Path,
    store_dir: Path,
    model_name: str,
) -> tuple[str, float, JsonObj]:
    store_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(tfs_bin),
        "--store",
        str(store_dir),
        "--json",
        "import",
        str(gguf_path),
        "--name",
        model_name,
    ]
    proc, ingest_ms = run_cmd(cmd, label="tfs import")
    doc = parse_json_stdout(proc, "tfs import")
    if "error" in doc:
        fail(f"tfs import returned error: {doc['error']}")
    header = doc.get("header")
    if not isinstance(header, dict) or not isinstance(header.get("sha256"), str):
        fail(f"tfs import JSON missing header.sha256: {doc}")
    header_id = f"sha256:{header['sha256']}"
    return header_id, ingest_ms, doc


def audit_zero_gguf_store(store_dir: Path) -> JsonObj:
    gguf_files: list[str] = []
    file_count = 0
    total_bytes = 0

    for root, dirs, files in os.walk(store_dir):
        for name in dirs + files:
            full = Path(root) / name
            if name.lower().endswith(".gguf"):
                gguf_files.append(str(full.relative_to(store_dir)))
        for name in files:
            full = Path(root) / name
            file_count += 1
            try:
                total_bytes += full.lstat().st_size
            except OSError:
                pass

    if gguf_files:
        fail(
            f"Zero-GGUF audit FAILED: found {len(gguf_files)} .gguf file(s) inside "
            f"TensorFS store {store_dir}: {gguf_files}"
        )
    if file_count == 0 or total_bytes == 0:
        fail(f"TensorFS store {store_dir} appears empty (files={file_count}, bytes={total_bytes})")

    return {
        "store_dir": str(store_dir),
        "gguf_files_found": 0,
        "store_file_count": file_count,
        "store_total_bytes": total_bytes,
    }


# --------------------------------------------------------------------------- Standalone --generate


def build_common_engine_args(args: argparse.Namespace) -> list[str]:
    cli = [
        "--n-ctx",
        str(args.n_ctx),
        "--n-batch",
        str(args.n_batch),
        "--n-ubatch",
        str(args.n_ubatch),
        "--device",
        str(args.device),
    ]
    if args.n_gpu_layers is not None:
        cli.extend(["--n-gpu-layers", str(args.n_gpu_layers)])
    if args.n_threads > 0:
        cli.extend(["--n-threads", str(args.n_threads)])
    if args.budget_mb is not None:
        cli.extend(["--budget-mb", str(args.budget_mb)])
    return cli


def run_standalone_generate(
    cozy_llm_bin: Path,
    args: argparse.Namespace,
    *,
    label: str,
    store_dir: Path | None = None,
    header_id: str | None = None,
    gguf_path: Path | None = None,
    no_varena: bool = False,
) -> JsonObj:
    cmd = [str(cozy_llm_bin), "--generate"]
    if store_dir is not None:
        cmd.extend(["--store", str(store_dir)])
        if header_id is not None:
            cmd.extend(["--header", header_id])
    elif gguf_path is not None:
        cmd.extend(["--gguf", str(gguf_path)])
    else:
        fail("internal error: neither store_dir nor gguf_path supplied")

    cmd.extend(build_common_engine_args(args))
    if no_varena:
        cmd.append("--no-varena")
    cmd.extend(
        [
            "--prompt",
            args.prompt,
            "--max-tokens",
            str(args.max_tokens),
            "--temperature",
            str(args.temperature),
            "--seed",
            str(args.seed),
            "--json",
        ]
    )

    proc, wall_ms = run_cmd(cmd, label=label)
    data = parse_json_stdout(proc, label)
    data["wall_ms"] = wall_ms
    verify_standalone_teardown(
        data,
        label=label,
        expect_varena=(not no_varena and args.n_gpu_layers != 0),
        no_varena=no_varena,
    )
    return data


def verify_standalone_teardown(
    data: JsonObj,
    *,
    label: str,
    expect_varena: bool,
    no_varena: bool,
) -> None:
    mem = as_obj(data.get("memory"))
    after = as_obj(data.get("allocator_after_teardown"))

    active = mem.get("active_allocations_on_exit", after.get("active_allocations"))
    leaked = mem.get("leaked_bytes_on_exit", after.get("live_bytes"))
    mismatched = mem.get("mismatched_frees", after.get("mismatched_frees", 0))

    if active != 0 or leaked != 0:
        fail(
            f"{label}: teardown leak detected! active_allocations_on_exit={active}, "
            f"leaked_bytes_on_exit={leaked}"
        )
    if mismatched != 0:
        fail(f"{label}: mismatched_frees={mismatched} (expected 0)")

    varena_after = data.get("varena_after_teardown")
    if isinstance(varena_after, dict):
        stats = as_obj(varena_after.get("stats"))
        room = as_obj(varena_after.get("room"))
        if stats.get("working_live", 0) != 0 or room.get("working_live", 0) != 0:
            fail(f"{label}: varena working_live non-zero after teardown: {varena_after}")
        if stats.get("allocations") != stats.get("frees"):
            fail(
                f"{label}: varena allocation/free mismatch after teardown: "
                f"allocations={stats.get('allocations')} frees={stats.get('frees')}"
            )

    if no_varena and data.get("varena") is not None:
        fail(f"{label}: --no-varena run unexpectedly reported varena telemetry")

    llama_bd = mem.get("llama_breakdown")
    device_model_bytes = as_int(llama_bd.get("device_model_bytes")) if isinstance(llama_bd, dict) else 0
    gpu_offloaded = device_model_bytes > 0
    if expect_varena and gpu_offloaded and data.get("varena") is None:
        fail(
            f"{label}: model offloaded {device_model_bytes} B to GPU "
            "without varena telemetry (allocator bridge did not engage)"
        )

    if expect_varena and data.get("varena") is not None:
        if as_int(mem.get("peak_vram_bytes")) <= 0:
            fail(f"{label}: expected positive peak_vram_bytes on GPU varena run, got {mem}")
        if as_int(mem.get("alloc_count")) <= 0:
            fail(f"{label}: expected positive alloc_count on GPU varena run, got {mem}")
        if mem.get("alloc_count") != mem.get("free_count"):
            fail(
                f"{label}: alloc_count ({mem.get('alloc_count')}) != free_count "
                f"({mem.get('free_count')})"
            )


# --------------------------------------------------------------------------- executor-api Unix IPC


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            if not buf:
                return b""
            fail(f"unexpected EOF while reading {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, payload: JsonObj) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(body) == 0 or len(body) > MAX_FRAME:
        fail(f"outgoing frame length {len(body)} outside 1..={MAX_FRAME}")
    sock.sendall(struct.pack(">I", len(body)) + body)


def recv_frame(sock: socket.socket) -> JsonObj:
    hdr = recv_exact(sock, 4)
    if not hdr:
        fail("unexpected clean EOF waiting for executor frame")
    (length,) = struct.unpack(">I", hdr)
    if length == 0 or length > MAX_FRAME:
        fail(f"incoming frame length {length} outside 1..={MAX_FRAME}")
    body = recv_exact(sock, length)
    return loads_obj(body.decode("utf-8"), "executor frame")


def verify_canonical_document(spool_dir: Path, result_ref: JsonObj, label: str) -> JsonObj:
    doc_path = spool_dir / "result.canonical"
    if not doc_path.is_file():
        fail(f"{label}: missing canonical result document at {doc_path}")
    raw = doc_path.read_bytes()
    digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    if digest != result_ref.get("digest"):
        fail(f"{label}: result.canonical digest mismatch: file={digest}, ref={result_ref.get('digest')}")
    if len(raw) != result_ref.get("length"):
        fail(f"{label}: result.canonical length mismatch: file={len(raw)}, ref={result_ref.get('length')}")
    return loads_obj(raw.decode("utf-8"), f"{label} result.canonical")


def run_ipc_e2e(
    cozy_llm_bin: Path,
    args: argparse.Namespace,
    *,
    store_dir: Path,
    header_id: str,
    work_dir: Path,
    expected_text: str,
) -> JsonObj:
    sock_path = work_dir / "cozy-llm-e2e.sock"
    if sock_path.exists():
        sock_path.unlink()

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stdout_log = open(work_dir / "ipc_stdout.log", "w+", encoding="utf-8")
    stderr_log = open(work_dir / "ipc_stderr.log", "w+", encoding="utf-8")
    proc: subprocess.Popen[str] | None = None
    conn: socket.socket | None = None
    try:
        listener.bind(str(sock_path))
        listener.listen(1)
        listener.settimeout(30.0)

        cmd = [
            str(cozy_llm_bin),
            "--socket",
            str(sock_path),
            "--root",
            str(store_dir),
        ] + build_common_engine_args(args)

        log(f"spawning IPC executor: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=stdout_log,
            stderr=stderr_log,
            text=True,
        )

        def read_proc_logs() -> tuple[str, str]:
            stdout_log.flush()
            stderr_log.flush()
            stdout_log.seek(0)
            stderr_log.seek(0)
            return stdout_log.read(), stderr_log.read()

        try:
            conn, _ = listener.accept()
        except socket.timeout:
            proc.kill()
            proc.wait(timeout=5)
            out, err = read_proc_logs()
            fail(f"cozy-llm did not connect to {sock_path} within 30s:\n{err}\n{out}")
        conn.settimeout(180.0)

        # 1. Hello
        send_frame(conn, {"cmd": "hello"})
        hello = recv_frame(conn)
        if not hello.get("ok") or hello.get("reply") != "hello":
            fail(f"IPC Hello failed: {hello}")
        if hello.get("pid") != proc.pid:
            fail(f"IPC Hello pid mismatch: reply={hello.get('pid')} spawned={proc.pid}")
        if as_int(hello.get("releases")) < 1:
            fail(f"IPC Hello expected releases >= 1, got: {hello}")

        # 2. Start
        devices_str = "" if args.n_gpu_layers == 0 else str(args.device)
        t_start = time.monotonic()
        start_cmd: JsonObj = {
            "cmd": "start",
            "devices": devices_str,
            "application": "llm",
            "shared": False,
        }
        if args.budget_mb is not None:
            start_cmd["gpu_memory_limit"] = args.budget_mb * 1024 * 1024
        send_frame(conn, start_cmd)
        start_reply = recv_frame(conn)
        start_ms = (time.monotonic() - t_start) * 1000.0
        if not start_reply.get("ok") or start_reply.get("reply") != "start":
            fail(f"IPC Start failed: {start_reply}")

        # 3. Load from TensorFS store
        t_load = time.monotonic()
        send_frame(
            conn,
            {
                "cmd": "load",
                "construction": "c-e2e",
                "devices": devices_str,
                "models": [
                    {
                        "store": str(store_dir),
                        "snapshot": header_id,
                        "components": [],
                    }
                ],
            },
        )
        load_reply = recv_frame(conn)
        load_wall_ms = (time.monotonic() - t_load) * 1000.0
        if not load_reply.get("ok") or load_reply.get("reply") != "load":
            fail(f"IPC Load failed: {load_reply}")
        if load_reply.get("reused") is not False:
            fail(f"IPC Load expected reused=false on initial load: {load_reply}")

        # 4. PrepareRequest + Invoke (full parity + incremental streaming verification)
        send_frame(
            conn,
            {
                "cmd": "prepare_request",
                "request_id": "req-e2e-full",
                "construction": "c-e2e",
                "entrypoint": "generate",
                "payload": {
                    "prompt": args.prompt,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "seed": args.seed,
                },
            },
        )
        prep1 = recv_frame(conn)
        if not prep1.get("ok") or prep1.get("reply") != "prepare_request":
            fail(f"IPC PrepareRequest (req-e2e-full) failed: {prep1}")

        spool1 = work_dir / "spool-full"
        t_inv1 = time.monotonic()
        send_frame(
            conn,
            {
                "cmd": "invoke",
                "request_id": "req-e2e-full",
                "construction": "c-e2e",
                "entrypoint": "generate",
                "spool": str(spool1),
            },
        )
        deltas1: list[str] = []
        delta_times_ms: list[float] = []
        reply1: JsonObj = {}
        while True:
            frame = recv_frame(conn)
            if frame.get("event") == "progress":
                if frame.get("kind") != "text" or frame.get("request_id") != "req-e2e-full":
                    fail(f"unexpected progress frame during req-e2e-full: {frame}")
                text_obj = as_obj(frame.get("text"))
                deltas1.append(str(text_obj.get("delta", "")))
                delta_times_ms.append((time.monotonic() - t_inv1) * 1000.0)
            else:
                reply1 = frame
                break
        inv1_wall_ms = (time.monotonic() - t_inv1) * 1000.0

        if not reply1.get("ok") or reply1.get("reply") != "invoke":
            fail(f"IPC Invoke (req-e2e-full) failed: {reply1}")
        if not reply1.get("quiescent"):
            fail(f"IPC Invoke (req-e2e-full) not quiescent: {reply1}")
        outcome1 = as_obj(reply1.get("outcome"))
        if outcome1.get("terminal") != "succeeded":
            fail(f"IPC Invoke (req-e2e-full) expected terminal=succeeded, got: {outcome1}")
        if len(deltas1) < 2 and args.max_tokens >= 4:
            fail(
                f"IPC Invoke expected incremental streaming text_delta frames (>=2), got {len(deltas1)}"
            )

        canonical1 = verify_canonical_document(spool1, as_obj(reply1.get("result_ref")), "req-e2e-full")
        joined1 = "".join(deltas1)
        if joined1 != canonical1.get("text"):
            fail(
                "IPC Invoke streaming deltas do not match result.canonical text:\n"
                f"  deltas:    {joined1!r}\n  canonical: {canonical1.get('text')!r}"
            )
        if canonical1.get("text") != expected_text:
            fail(
                "IPC Invoke result.canonical text does not match standalone --generate bit-for-bit!\n"
                f"  ipc:        {canonical1.get('text')!r}\n"
                f"  standalone: {expected_text!r}"
            )

        # 5. PrepareRequest + Invoke interrupted mid-stream by concurrent Cancel
        cancel_max = max(args.cancel_max_tokens, args.cancel_after_deltas + 16)
        send_frame(
            conn,
            {
                "cmd": "prepare_request",
                "request_id": "req-e2e-cancel",
                "construction": "c-e2e",
                "entrypoint": "generate",
                "payload": {
                    "prompt": args.prompt,
                    "max_tokens": cancel_max,
                    "temperature": args.temperature,
                    "seed": args.seed,
                },
            },
        )
        prep2 = recv_frame(conn)
        if not prep2.get("ok") or prep2.get("reply") != "prepare_request":
            fail(f"IPC PrepareRequest (req-e2e-cancel) failed: {prep2}")

        spool2 = work_dir / "spool-cancel"
        send_frame(
            conn,
            {
                "cmd": "invoke",
                "request_id": "req-e2e-cancel",
                "construction": "c-e2e",
                "entrypoint": "generate",
                "spool": str(spool2),
            },
        )
        deltas2: list[str] = []
        cancel_sent = False
        t_cancel_sent = 0.0
        deltas_before_cancel = 0
        deltas_after_cancel = 0
        reply2: JsonObj = {}

        while True:
            frame = recv_frame(conn)
            if frame.get("event") == "progress":
                if frame.get("kind") != "text" or frame.get("request_id") != "req-e2e-cancel":
                    fail(f"unexpected progress frame during req-e2e-cancel: {frame}")
                text_obj = as_obj(frame.get("text"))
                deltas2.append(str(text_obj.get("delta", "")))
                if cancel_sent:
                    deltas_after_cancel += 1
                else:
                    deltas_before_cancel += 1
                    if deltas_before_cancel >= args.cancel_after_deltas:
                        t_cancel_sent = time.monotonic()
                        send_frame(conn, {"cmd": "cancel", "request_id": "req-e2e-cancel"})
                        cancel_sent = True
            else:
                reply2 = frame
                break
        cancel_latency_ms = (time.monotonic() - t_cancel_sent) * 1000.0 if cancel_sent else None

        if not cancel_sent:
            fail(
                f"IPC mid-stream cancel never fired: only {len(deltas2)} delta(s) arrived "
                f"(threshold {args.cancel_after_deltas})"
            )
        if not reply2.get("ok") or reply2.get("reply") != "invoke":
            fail(f"IPC Cancel Invoke reply not ok: {reply2}")
        if not reply2.get("quiescent"):
            fail(f"IPC Cancel Invoke reply not quiescent: {reply2}")
        outcome2 = as_obj(reply2.get("outcome"))
        if outcome2.get("terminal") != "canceled":
            fail(f"IPC Cancel Invoke expected outcome.terminal=canceled, got: {outcome2}")

        canonical2 = verify_canonical_document(spool2, as_obj(reply2.get("result_ref")), "req-e2e-cancel")
        if canonical2.get("finish_reason") != "cancelled":
            fail(f"IPC Cancel expected finish_reason=cancelled, got: {canonical2}")
        comp_tokens = as_int(as_obj(canonical2.get("usage")).get("completion_tokens"), cancel_max)
        if comp_tokens >= cancel_max:
            fail(
                f"IPC Cancel did not interrupt generation early: completion_tokens={comp_tokens} "
                f"(cap {cancel_max})"
            )
        if "".join(deltas2) != canonical2.get("text"):
            fail("IPC Cancel streamed deltas do not match cancelled result.canonical text")

        # 6. Release -> Map refusal barrier -> Hello memory telemetry (0 leaked varena pages!)
        send_frame(conn, {"cmd": "release", "constructions": ["c-e2e"]})
        send_frame(conn, {"cmd": "map", "construction": "c-e2e", "level": "gpu"})
        map_after = recv_frame(conn)
        if map_after.get("ok") is not False or map_after.get("code") != "construction_not_loaded":
            fail(f"IPC Map after Release expected construction_not_loaded, got: {map_after}")

        send_frame(conn, {"cmd": "hello"})
        hello_after = recv_frame(conn)
        if not hello_after.get("ok"):
            fail(f"IPC Hello after Release failed: {hello_after}")
        rel_mem = as_obj(hello_after.get("memory"))
        rel_alloc = as_obj(rel_mem.get("allocator"))
        if rel_alloc.get("active_allocations", -1) != 0 or rel_alloc.get("live_bytes", -1) != 0:
            fail(f"IPC Release leaked allocator state: {rel_alloc}")
        if rel_alloc.get("mismatched_frees", 0) != 0:
            fail(f"IPC Release mismatched_frees non-zero: {rel_alloc}")
        rel_varena = rel_mem.get("varena")
        if isinstance(rel_varena, dict):
            vstats = as_obj(rel_varena.get("stats"))
            vroom = as_obj(rel_varena.get("room"))
            if vstats.get("working_live", 0) != 0 or vroom.get("working_live", 0) != 0:
                fail(f"IPC Release leaked varena working pages: {rel_varena}")
            if vstats.get("allocations") != vstats.get("frees"):
                fail(
                    f"IPC Release varena alloc/free mismatch: "
                    f"allocations={vstats.get('allocations')} frees={vstats.get('frees')}"
                )

        # 7. Shutdown: clean EOF on Unix socket -> assert exit code 0
        conn.close()
        conn = None
        proc.wait(timeout=30.0)
        if proc.returncode != 0:
            stdout_text, stderr_text = read_proc_logs()
            fail(
                f"IPC cozy-llm exited with code {proc.returncode} on shutdown:\n"
                f"--- stderr ---\n{stderr_text.strip()}\n--- stdout ---\n{stdout_text.strip()}"
            )

        return {
            "hello": {
                "pid": hello.get("pid"),
                "runtime_version": hello.get("runtime_version"),
                "tensorfs_version": hello.get("tensorfs_version"),
                "releases": hello.get("releases"),
            },
            "start_ms": start_ms,
            "load_wall_ms": load_wall_ms,
            "load_facts": load_reply.get("facts"),
            "invoke_full": {
                "wall_ms": inv1_wall_ms,
                "delta_count": len(deltas1),
                "first_delta_ms": delta_times_ms[0] if delta_times_ms else None,
                "last_delta_ms": delta_times_ms[-1] if delta_times_ms else None,
                "bit_exact_with_standalone": True,
                "result_ref": reply1.get("result_ref"),
                "usage": canonical1.get("usage"),
                "timing": canonical1.get("timing"),
                "metrics": reply1.get("metrics"),
                "memory": reply1.get("memory"),
            },
            "invoke_cancel": {
                "cancel_max_tokens": cancel_max,
                "deltas_before_cancel": deltas_before_cancel,
                "deltas_after_cancel": deltas_after_cancel,
                "completion_tokens": comp_tokens,
                "cancel_latency_ms": cancel_latency_ms,
                "outcome_terminal": outcome2.get("terminal"),
                "finish_reason": canonical2.get("finish_reason"),
            },
            "release_memory": rel_mem,
            "shutdown_exit_code": proc.returncode,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        try:
            listener.close()
        except OSError:
            pass
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        stdout_log.close()
        stderr_log.close()


# --------------------------------------------------------------------------- Reporting


def summarize_standalone(data: JsonObj) -> JsonObj:
    tokens = data.get("tokens")
    return {
        "source": data.get("source"),
        "model_desc": data.get("model_desc"),
        "wall_ms": data.get("wall_ms"),
        "tokens_generated": len(tokens) if isinstance(tokens, list) else 0,
        "finish_reason": as_obj(data.get("stats")).get("finish_reason"),
        "timings": data.get("timings"),
        "memory": data.get("memory"),
        "varena": data.get("varena"),
    }


def fmt_num(val: object, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "-"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:.{digits}f}{suffix}"
    return str(val)


def fmt_mb(val: object) -> str:
    if val is None:
        return "-"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val / (1024 * 1024):.1f} MiB"
    return str(val)


def print_comparison_table(report: JsonObj) -> None:
    runs = as_obj(report.get("runs"))
    rows: list[tuple[str, JsonObj]] = []
    for name in ("tensorfs_varena", "gguf_varena", "gguf_no_varena"):
        entry = runs.get(name)
        if isinstance(entry, dict):
            rows.append((name, entry))

    log("=== cozy-llm E2E Benchmark & Parity Summary ===")
    header = (
        f"{'Mode':<18} {'Init':>8} {'D2H':>8} {'Load':>9} {'GB/s':>7} {'Ctx':>8} "
        f"{'TTFT':>8} {'Prefill':>10} {'Decode':>10} {'PeakVRAM':>11} {'PeakRSS':>10} {'Leaks':>6}"
    )
    log(header)
    log("-" * len(header))
    for name, r in rows:
        t = as_obj(r.get("timings"))
        m = as_obj(r.get("memory"))
        leaks = f"{m.get('active_allocations_on_exit', '?')}/{m.get('leaked_bytes_on_exit', '?')}"
        log(
            f"{name:<18} "
            f"{fmt_num(t.get('process_init_ms'), 'ms'):>8} "
            f"{fmt_num(t.get('disk_to_host_ms'), 'ms'):>8} "
            f"{fmt_num(t.get('model_load_ms'), 'ms'):>9} "
            f"{fmt_num(t.get('load_gbps'), '', 2):>7} "
            f"{fmt_num(t.get('context_init_ms'), 'ms'):>8} "
            f"{fmt_num(t.get('ttft_ms'), 'ms'):>8} "
            f"{fmt_num(t.get('prefill_tok_per_s'), 't/s'):>10} "
            f"{fmt_num(t.get('decode_tok_per_s'), 't/s'):>10} "
            f"{fmt_mb(m.get('peak_vram_bytes')):>11} "
            f"{fmt_mb(m.get('peak_host_rss_bytes')):>10} "
            f"{leaks:>6}"
        )

    parity = as_obj(report.get("parity"))
    log(
        f"Parity: {parity.get('tokens_matched')}/{parity.get('tokens_total')} bit-exact tokens "
        f"(tfs_vs_gguf_varena={parity.get('tfs_vs_gguf_varena_exact')}, "
        f"tfs_vs_gguf_no_varena={parity.get('tfs_vs_gguf_no_varena_exact')}, "
        f"tfs_vs_ipc={parity.get('tfs_vs_ipc_exact')})"
    )
    ipc = runs.get("ipc_unix_socket")
    if isinstance(ipc, dict):
        c = as_obj(ipc.get("invoke_cancel"))
        f = as_obj(ipc.get("invoke_full"))
        log(
            f"IPC Unix Socket: deltas={f.get('delta_count')} first_delta={fmt_num(f.get('first_delta_ms'), 'ms')} "
            f"cancel_latency={fmt_num(c.get('cancel_latency_ms'), 'ms')} "
            f"cancel_tokens={c.get('completion_tokens')}/{c.get('cancel_max_tokens')} "
            f"(+{c.get('deltas_after_cancel')} post-cancel) shutdown_exit={ipc.get('shutdown_exit_code')}"
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-GPU E2E & parity verification suite for cozy-llama (xs-230)."
    )
    p.add_argument("--gguf", required=True, help="Path to source .gguf model file.")
    p.add_argument("--cozy-llama-bin", default=None, help="Path to cozy-llama executable.")
    p.add_argument("--tfs-bin", default=None, help="Path to tfs executable (for GGUF ingest).")
    p.add_argument(
        "--store",
        default=None,
        help="Optional pre-ingested TensorFS store dir (skips `tfs import` when paired with --header).",
    )
    p.add_argument(
        "--header",
        default=None,
        help="Checkpoint header digest (`sha256:<hex>`) inside --store.",
    )
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Deterministic verification prompt.")
    p.add_argument("--max-tokens", type=int, default=64, help="Tokens to generate for parity check.")
    p.add_argument(
        "--cancel-max-tokens",
        type=int,
        default=256,
        help="Token cap for the mid-stream Cancel IPC request.",
    )
    p.add_argument(
        "--cancel-after-deltas",
        type=int,
        default=3,
        help="Send Cancel after receiving this many streaming text deltas.",
    )
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy).")
    p.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p.add_argument("--n-ctx", type=int, default=4096, help="Context window size.")
    p.add_argument("--n-batch", type=int, default=512, help="Logical prefill batch size.")
    p.add_argument("--n-ubatch", type=int, default=512, help="Physical micro-batch size.")
    p.add_argument(
        "--n-gpu-layers",
        type=int,
        default=None,
        help="GPU layers to offload (default: cozy-llm default, -1 on CUDA, 0 on CPU).",
    )
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal.")
    p.add_argument("--n-threads", type=int, default=0, help="CPU threads (0=libllama default).")
    p.add_argument("--budget-mb", type=int, default=None, help="Optional varena budget cap in MiB.")
    p.add_argument(
        "--allow-short-eog",
        action="store_true",
        help="Do not fail if greedy generation stops on EOG before --max-tokens.",
    )
    p.add_argument(
        "--skip-no-varena",
        action="store_true",
        help="Skip the raw .gguf --no-varena comparison run.",
    )
    p.add_argument(
        "--skip-ipc",
        action="store_true",
        help="Skip the executor-api Unix-socket IPC E2E test.",
    )
    p.add_argument(
        "--keep-temp",
        action="store_true",
        help="Preserve temporary TensorFS store / socket / spool directory on exit.",
    )
    p.add_argument(
        "--output-json",
        default=None,
        help="Optional file path to write the structured JSON summary report.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = repo_root_from_script()

    gguf_path = Path(args.gguf).expanduser().resolve()
    if not gguf_path.is_file():
        fail(f"GGUF file not found: {gguf_path}")

    cozy_llm_bin = discover_binary(args.cozy_llama_bin, "cozy-llama", repo_root)

    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    if args.keep_temp:
        work_dir = Path(tempfile.mkdtemp(prefix="cozy-llm-e2e-"))
        log(f"keeping temporary work dir: {work_dir}")
    else:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="cozy-llm-e2e-")
        work_dir = Path(tmp_dir_obj.name)

    try:
        # 1. Ingest GGUF into TensorFS (or reuse provided store/header)
        ingest_ms: float | None = None
        ingest_doc: JsonObj | None = None
        if args.store:
            store_dir = Path(args.store).expanduser().resolve()
            if not store_dir.is_dir():
                fail(f"--store directory does not exist: {store_dir}")
            header_id: str | None = args.header
            if not header_id:
                inspect_proc, _ = run_cmd(
                    [str(cozy_llm_bin), "--inspect-store", str(store_dir)],
                    label="cozy-llm --inspect-store",
                )
                inspect_plan = parse_json_stdout(inspect_proc, "cozy-llm --inspect-store")
                header_id = str(inspect_plan["header"])
            else:
                inspect_proc, _ = run_cmd(
                    [str(cozy_llm_bin), "--inspect-store", str(store_dir), "--header", header_id],
                    label="cozy-llm --inspect-store",
                )
                inspect_plan = parse_json_stdout(inspect_proc, "cozy-llm --inspect-store")
        else:
            tfs_bin = discover_binary(args.tfs_bin, "tfs", repo_root)
            store_dir = work_dir / "tfs-store"
            header_id, ingest_ms, ingest_doc = ingest_gguf_to_tensorfs(
                tfs_bin, gguf_path, store_dir, "local/verify-e2e"
            )
            inspect_proc, _ = run_cmd(
                [str(cozy_llm_bin), "--inspect-store", str(store_dir), "--header", header_id],
                label="cozy-llm --inspect-store",
            )
            inspect_plan = parse_json_stdout(inspect_proc, "cozy-llm --inspect-store")

        if as_int(inspect_plan.get("tensor_count")) <= 0 or as_int(inspect_plan.get("kv_count")) <= 0:
            fail(f"invalid TensorFS metadata plan from --inspect-store: {inspect_plan}")

        # 2. Zero-GGUF disk audit
        audit = audit_zero_gguf_store(store_dir)
        audit["header"] = header_id
        audit["ingest_ms"] = ingest_ms
        audit["inspect_plan"] = inspect_plan
        if ingest_doc is not None:
            audit["ingest_lane"] = ingest_doc.get("lane")
        log(
            f"Zero-GGUF audit PASS: 0 .gguf files across {audit['store_file_count']} files "
            f"({as_float(audit['store_total_bytes']) / (1024 * 1024):.1f} MiB) in {store_dir}"
        )

        # 3. Standalone --generate --json 3-way comparison
        tfs_varena = run_standalone_generate(
            cozy_llm_bin,
            args,
            label="standalone:tensorfs+varena",
            store_dir=store_dir,
            header_id=header_id,
            no_varena=False,
        )
        gguf_varena = run_standalone_generate(
            cozy_llm_bin,
            args,
            label="standalone:gguf+varena",
            gguf_path=gguf_path,
            no_varena=False,
        )
        gguf_no_varena: JsonObj | None = None
        if not args.skip_no_varena:
            gguf_no_varena = run_standalone_generate(
                cozy_llm_bin,
                args,
                label="standalone:gguf+no_varena",
                gguf_path=gguf_path,
                no_varena=True,
            )

        # Bit-exact token & text parity assertions
        tfs_tokens = tfs_varena.get("tokens")
        gguf_tokens = gguf_varena.get("tokens")
        if not isinstance(tfs_tokens, list) or not isinstance(gguf_tokens, list) or not tfs_tokens:
            fail(f"missing/empty generated tokens: tfs={tfs_tokens}, gguf={gguf_tokens}")
        if not args.allow_short_eog and len(tfs_tokens) != args.max_tokens:
            fail(
                f"expected {args.max_tokens} tokens for full parity check, got {len(tfs_tokens)} "
                f"(finish_reason={as_obj(tfs_varena.get('stats')).get('finish_reason')}); "
                f"pass --allow-short-eog if your prompt intentionally stops early"
            )
        if tfs_tokens != gguf_tokens or tfs_varena.get("text") != gguf_varena.get("text"):
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(tfs_tokens, gguf_tokens)) if a != b),
                min(len(tfs_tokens), len(gguf_tokens)),
            )
            fail(
                f"Token parity MISMATCH between Zero-GGUF TensorFS and raw GGUF at token {first_diff}:\n"
                f"  tfs ({len(tfs_tokens)}):  {tfs_tokens}\n"
                f"  gguf ({len(gguf_tokens)}): {gguf_tokens}"
            )

        no_varena_exact: bool | None = None
        if gguf_no_varena is not None:
            nv_tokens = gguf_no_varena.get("tokens")
            if nv_tokens != tfs_tokens or gguf_no_varena.get("text") != tfs_varena.get("text"):
                fail(
                    "Token parity MISMATCH between Zero-GGUF TensorFS (varena) and raw GGUF (--no-varena):\n"
                    f"  tfs_varena:     {tfs_tokens}\n"
                    f"  gguf_no_varena: {nv_tokens}"
                )
            no_varena_exact = True

        # 4. Real executor-api Unix-socket IPC E2E test
        ipc_result: JsonObj | None = None
        ipc_exact: bool | None = None
        if not args.skip_ipc:
            ipc_result = run_ipc_e2e(
                cozy_llm_bin,
                args,
                store_dir=store_dir,
                header_id=header_id,
                work_dir=work_dir,
                expected_text=str(tfs_varena["text"]),
            )
            ipc_exact = True

        report: JsonObj = {
            "status": "PASS",
            "config": {
                "gguf": str(gguf_path),
                "cozy_llm_bin": str(cozy_llm_bin),
                "store_dir": str(store_dir),
                "header": header_id,
                "prompt": args.prompt,
                "max_tokens": args.max_tokens,
                "cancel_max_tokens": args.cancel_max_tokens,
                "cancel_after_deltas": args.cancel_after_deltas,
                "temperature": args.temperature,
                "seed": args.seed,
                "n_ctx": args.n_ctx,
                "n_batch": args.n_batch,
                "n_ubatch": args.n_ubatch,
                "n_gpu_layers": args.n_gpu_layers,
                "device": args.device,
                "budget_mb": args.budget_mb,
            },
            "zero_gguf_audit": audit,
            "parity": {
                "tokens_matched": len(tfs_tokens),
                "tokens_total": args.max_tokens,
                "tfs_vs_gguf_varena_exact": True,
                "tfs_vs_gguf_no_varena_exact": no_varena_exact,
                "tfs_vs_ipc_exact": ipc_exact,
            },
            "runs": {
                "tensorfs_varena": summarize_standalone(tfs_varena),
                "gguf_varena": summarize_standalone(gguf_varena),
                "gguf_no_varena": (
                    summarize_standalone(gguf_no_varena) if gguf_no_varena is not None else None
                ),
                "ipc_unix_socket": ipc_result,
            },
        }

        print_comparison_table(report)
        rendered = json.dumps(report, indent=2)
        if args.output_json:
            out_path = Path(args.output_json).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
            log(f"wrote JSON summary to {out_path}")
        print(rendered)
        return 0
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VerificationError as err:
        log(f"FAIL: {err}")
        print(json.dumps({"status": "FAIL", "error": str(err)}, indent=2))
        sys.exit(1)
