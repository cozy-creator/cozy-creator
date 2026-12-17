"""End-to-end unit tests for the pure-Python Cozy SDK against loopback mock Calcifer + TensorHub."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import cozy  # noqa: E402
from cozy.types import JsonObject, JsonValue  # noqa: E402


class MockCalciferState:
    """Shared state recorded by the loopback mock Calcifer server."""

    def __init__(self, expected_token: str = "test-bearer-token") -> None:
        self.expected_token = expected_token
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []
        self.uploaded_files: dict[str, bytes] = {}
        self.projects: list[JsonObject] = [
            {
                "id": "proj-default",
                "name": "Default Project",
                "path": "/tmp/cozy-default",
                "code": "DEF",
                "key": "DEF",
                "busy": False,
                "used_at_ms": 1700000000000,
            }
        ]
        self.runs: dict[str, JsonObject] = {}
        self.run_events: dict[str, list[tuple[int | None, JsonObject]]] = {}
        self.outputs: dict[tuple[str, str, int], bytes] = {}
        self.released: list[JsonObject] = []
        self.upcoming: JsonObject | None = None
        self.drop_first_stream_for: set[str] = set()
        self.malformed_sse_for: set[str] = set()
        self.prepare_remaining_by_key: dict[str, int] = {}
        self.rewrite_mode: str = "sse"
        self.run_counter = 0
        self.lock = threading.Lock()

    def next_run_id(self) -> str:
        with self.lock:
            self.run_counter += 1
            return f"run_{self.run_counter:04d}"


class MockHubState:
    """Shared state recorded by the loopback mock TensorHub server."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.lock = threading.Lock()


def _make_hub_handler(hub_state: MockHubState) -> type[http.server.BaseHTTPRequestHandler]:
    class HubHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: JsonValue) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            headers = {k.lower(): v for k, v in self.headers.items()}
            with hub_state.lock:
                hub_state.requests.append(("GET", self.path, headers))
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/v1/guides":
                lineage = qs.get("lineage", [""])[0]
                guides: list[JsonValue] = [
                    {
                        "lineage": "qwen-image-2",
                        "family": "qwen-image-2",
                        "summary": "Natural-language photographic generation and typography.",
                        "capabilities": ["t2i", "edit", "typography"],
                        "styles": ["realistic", "cinematic"],
                        "prompting": {
                            "dialect": "natural",
                            "rules": "Describe subject, framing, lighting, and lens clearly.",
                            "supports_negative_prompt": False,
                            "avoid": ["quality tag spam"],
                        },
                        "recommended": {
                            "cfg": 4.0,
                            "steps": 28,
                            "megapixels": 1.0,
                            "aspect_ratios": ["16:9", "1:1"],
                        },
                    }
                ]
                if lineage and lineage != "qwen-image-2":
                    guides = []
                self._send_json(200, {"schema": "cozy.lineage.guides/1", "version": 1, "guides": guides})
                return

            if parsed.path == "/v1/discover":
                q = qs.get("q", [""])[0]
                self._send_json(
                    200,
                    {
                        "models": [
                            {
                                "org": "cozy",
                                "name": "cinematic-lighting-lora",
                                "model": "cozy/cinematic-lighting-lora",
                                "kind": "lora",
                                "family": "qwen-image-2",
                                "lineage": "qwen-image-2",
                                "summary": "Dramatic golden-hour rim lighting.",
                                "capabilities": ["t2i"],
                                "styles": ["cinematic"],
                                "triggers": ["golden rim light"],
                                "strength": 0.75,
                                "score": 0.94,
                            }
                        ],
                        "total": 1,
                        "limit": int(qs.get("limit", ["20"])[0]),
                        "query": q,
                    },
                )
                return

            if parsed.path == "/v1/routing":
                self._send_json(
                    200,
                    {
                        "scores": [
                            {
                                "capability": qs.get("capability", ["t2i"])[0],
                                "style": qs.get("style", ["realistic"])[0],
                                "model_ref": "cozy/qwen-image-2-pro",
                                "tool": "qwen-image-2/image",
                                "lineage": "qwen-image-2",
                                "score": 0.97,
                                "min_vram_gb": 16,
                            }
                        ],
                        "total": 1,
                        "limit": int(qs.get("limit", ["10"])[0]),
                    },
                )
                return

            self._send_json(404, {"error": {"kind": "not_found", "code": "unknown_route", "message": "Not found"}})

    return HubHandler


def _make_handler(state: MockCalciferState) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: JsonValue) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_error_envelope(
            self,
            status: int,
            kind: str,
            code: str,
            message: str,
            *,
            remedy: str | None = None,
            retry_after_s: int | None = None,
        ) -> None:
            err: JsonObject = {"kind": kind, "code": code, "message": message}
            if remedy is not None:
                err["remedy"] = remedy
            if retry_after_s is not None:
                err["retry_after_s"] = retry_after_s
            self._send_json(status, {"error": err})

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {state.expected_token}":
                self._send_error_envelope(
                    401,
                    "credential",
                    "unauthenticated",
                    "Missing or invalid Calcifer bearer token.",
                    remedy="Check calcifer.lock.holder or COZY_API_TOKEN.",
                )
                return False
            return True

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length")
            length = int(raw_len) if raw_len and raw_len.isdigit() else 0
            return self.rfile.read(length) if length > 0 else b""

        def _record(self, method: str, body: bytes) -> None:
            headers = {k.lower(): v for k, v in self.headers.items()}
            with state.lock:
                state.requests.append((method, self.path, headers, body))

        def do_GET(self) -> None:
            self._record("GET", b"")
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/v1/status":
                self._send_json(200, {"version": "0.29.0", "os": "linux", "local_usable": True})
                return

            if path == "/v1/projects":
                limit = int(qs.get("limit", ["50"])[0])
                items: list[JsonValue] = list(state.projects[:limit])
                self._send_json(200, {"projects": items, "older": max(0, len(state.projects) - len(items))})
                return

            if path.endswith("/events"):
                parts = path.strip("/").split("/")
                run_id = parts[-2]
                starting_after = int(qs.get("starting_after", ["0"])[0])
                last_id_hdr = self.headers.get("Last-Event-ID", "0")
                if last_id_hdr.isdigit():
                    starting_after = max(starting_after, int(last_id_hdr))
                events = state.run_events.get(run_id)
                if events is None:
                    self._send_error_envelope(404, "not_found", "run_not_found", f"No run {run_id}.")
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()

                if run_id in state.malformed_sse_for:
                    self.wfile.write(b"data: {not-json\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return

                drop_early = False
                with state.lock:
                    if run_id in state.drop_first_stream_for:
                        state.drop_first_stream_for.remove(run_id)
                        drop_early = True

                sent_count = 0
                try:
                    for seq, payload in events:
                        if seq is not None and seq <= starting_after:
                            continue
                        lines: list[str] = []
                        if seq is not None:
                            lines.append(f"id: {seq}")
                        lines.append(f"data: {json.dumps(payload)}")
                        chunk = ("\n".join(lines) + "\n\n").encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        sent_count += 1
                        if drop_early and sent_count >= 2:
                            break
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True
                return

            if "/outputs/" in path:
                parts = path.strip("/").split("/")
                out_name = urllib.parse.unquote(parts[-1])
                run_id = parts[-3]
                idx = int(qs.get("index", ["0"])[0])
                blob = state.outputs.get((run_id, out_name, idx))
                if blob is None:
                    self._send_error_envelope(404, "not_found", "output_not_found", "Missing output.")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            if "/runs/" in path:
                run_id = path.strip("/").split("/")[-1]
                run = state.runs.get(run_id)
                if run is None:
                    self._send_error_envelope(404, "not_found", "run_not_found", f"No run {run_id}.")
                    return
                self._send_json(200, run)
                return

            self._send_error_envelope(404, "not_found", "unknown_route", f"No GET {path}")

        def do_PUT(self) -> None:
            body = self._read_body()
            self._record("PUT", body)
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path.startswith("/v1/files/") or path.startswith("/v1/project-files/"):
                digest = urllib.parse.unquote(path.rsplit("/", 1)[-1])
                computed = f"sha256:{hashlib.sha256(body).hexdigest()}"
                if digest != computed:
                    self._send_error_envelope(400, "validation", "file_digest_mismatch", "Digest mismatch.")
                    return
                state.uploaded_files[digest] = body
                self._send_json(
                    201,
                    {
                        "digest": digest,
                        "length": len(body),
                        "media_type": self.headers.get("Content-Type", "application/octet-stream"),
                    },
                )
                return

            if path == "/v1/upcoming":
                parsed_upcoming = json.loads(body.decode("utf-8"))
                state.upcoming = parsed_upcoming if isinstance(parsed_upcoming, dict) else {}
                raw_models = state.upcoming.get("models")
                queued: list[JsonValue] = (
                    [m for m in raw_models if isinstance(m, str)] if isinstance(raw_models, list) else []
                )
                machine = str(state.upcoming.get("on") or "gpu-box-1")
                self._send_json(200, {"machine": machine, "queued": queued})
                return

            self._send_error_envelope(404, "not_found", "unknown_route", f"No PUT {path}")

        def do_DELETE(self) -> None:
            body = self._read_body()
            self._record("DELETE", body)
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            self._send_error_envelope(404, "not_found", "unknown_route", f"No DELETE {parsed.path}")

        def do_POST(self) -> None:
            body = self._read_body()
            self._record("POST", body)
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            data: JsonObject = json.loads(body.decode("utf-8")) if body else {}

            if path == "/v1/artifacts/release":
                state.released.append(data)
                ref = str(data.get("reference", ""))
                machine = str(data.get("machine") or "gpu-box-1")
                lease_id = ref if ref.startswith("lease-") else f"lease-{len(state.released)}"
                artifact = ref if ref.startswith("artifact:") else None
                lease: JsonObject = {"lease_id": lease_id, "machine": machine}
                if artifact is not None:
                    lease["artifact"] = artifact
                self._send_json(200, {"released": [lease]})
                return

            if path == "/v1/projects":
                proj_path = str(data.get("path", ""))
                existing = next((p for p in state.projects if p.get("path") == proj_path), None)
                if existing is not None:
                    self._send_error_envelope(409, "conflict", "project_exists", f"{proj_path} is already a project.")
                    return
                new_id = f"proj-{len(state.projects) + 1}"
                entry: JsonObject = {
                    "id": new_id,
                    "name": Path(proj_path).name,
                    "path": proj_path,
                    "code": "NEW",
                    "key": "NEW",
                    "busy": False,
                    "used_at_ms": 1700000001000,
                }
                state.projects.insert(0, entry)
                self._send_json(201, entry)
                return

            if path == "/v1/prompts/route":
                prompt = str(data.get("prompt", ""))
                self._send_json(
                    200,
                    {
                        "model": "qwen-image-2/image",
                        "tool": "qwen-image-2/image",
                        "model_key": "qwen-image-2/image",
                        "checkpoint": "cozy/qwen-image-2-pro",
                        "loras": [{"model": "cozy/cinematic-lighting-lora", "strength": 0.7, "triggers": ["rim light"]}],
                        "params": {"aspect_ratio": "16:9", "steps": 28},
                        "positive_prompt": f"Cinematic 35mm shot: {prompt}",
                        "negative_prompt": None,
                        "rationale": "Top photorealistic T2I benchmark score.",
                        "router_model": "qwen4-35b",
                        "warnings": [],
                    },
                )
                return

            # Live Calcifer ONLY serves project-scoped rewrite at POST /v1/projects/{id}/rewrite.
            if path.startswith("/v1/projects/") and path.endswith("/rewrite"):
                prompt = str(data.get("prompt", ""))
                if state.rewrite_mode == "bad_sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"event: delta\ndata: {broken-json\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return

                if state.rewrite_mode == "json":
                    self._send_json(
                        200,
                        {
                            "prompt": f"Expanded: {prompt}",
                            "negative_prompt": "blurry, deformed",
                            "profile": "qwen-image-2",
                            "profile_label": "Qwen Image 2",
                            "model_key": "qwen-image-2/image",
                            "supports_negative": True,
                            "warnings": [],
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                frames = [
                    ("delta", {"delta": "Expanded: "}),
                    ("delta", {"delta": prompt}),
                    (
                        "done",
                        {
                            "text": f"Expanded: {prompt}",
                            "prompt": f"Expanded: {prompt}",
                            "negative_prompt": None,
                            "profile": "qwen-image-2",
                            "profile_label": "Qwen Image 2",
                            "model_key": "qwen-image-2/image",
                            "supports_negative": False,
                            "warnings": [],
                        },
                    ),
                ]
                for ev_name, payload in frames:
                    chunk = f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                self.close_connection = True
                return

            if path.endswith("/cancel"):
                run_id = path.strip("/").split("/")[-2]
                run = state.runs.get(run_id)
                if run is None:
                    self._send_error_envelope(404, "not_found", "run_not_found", f"No run {run_id}.")
                    return
                updated = dict(run)
                updated["status"] = "canceled"
                updated["cancel_requested"] = True
                state.runs[run_id] = updated
                self._send_json(202, updated)
                return

            if path == "/v1/runs" or (path.startswith("/v1/projects/") and path.endswith("/runs/submit")):
                idem_key = self.headers.get("Idempotency-Key")
                if not idem_key:
                    self._send_error_envelope(
                        400,
                        "usage",
                        "idempotency_key_required",
                        "This request needs an Idempotency-Key header.",
                    )
                    return
                target = str(data.get("target", ""))
                # Live Calcifer refuses POST /v1/runs for regular function calls without warm/maintenance.
                if path == "/v1/runs" and data.get("warm") is None and not target.startswith("cozy/"):
                    self._send_error_envelope(
                        400,
                        "usage",
                        "not_in_a_project",
                        "Runs belong to a project. Submit via /v1/projects/{id}/runs/submit.",
                    )
                    return

                if target == "unavailable/service":
                    self._send_error_envelope(
                        503,
                        "unavailable",
                        "calcifer_stopping",
                        "Cozy is stopping.",
                        remedy="Try again once it's back.",
                        retry_after_s=5,
                    )
                    return

                # Simulate Submitted.preparing = true (local code install / warm-up run).
                remaining_prepares = state.prepare_remaining_by_key.get(idem_key, 0)
                if remaining_prepares > 0:
                    state.prepare_remaining_by_key[idem_key] = remaining_prepares - 1
                    prep_id = state.next_run_id()
                    prep_run: JsonObject = {
                        "id": prep_id,
                        "number": 0,
                        "kind": "here",
                        "target": "cozy/install",
                        "hub": "https://tensorhub.com",
                        "machine": "gpu-box-1",
                        "status": "queued",
                        "output": [],
                        "created_at_ms": 1700000000000,
                    }
                    prep_done = dict(prep_run)
                    prep_done["status"] = "completed"
                    state.runs[prep_id] = prep_done
                    state.run_events[prep_id] = [
                        (1, {"type": "run.created", "sequence_number": 1, "run": prep_run}),
                        (2, {"type": "run.completed", "sequence_number": 2, "run": prep_done}),
                    ]
                    self._send_json(
                        202,
                        {
                            "run": prep_run,
                            "replay": False,
                            "notes": [{"level": "info", "message": "installing package before running"}],
                            "preparing": True,
                        },
                    )
                    return

                run_id = state.next_run_id()
                stays_raw = data.get("stays", False)
                stays_flag = bool(stays_raw)
                raw_inp = data.get("input")
                inp: JsonObject = raw_inp if isinstance(raw_inp, dict) else {}
                created_run: JsonObject = {
                    "id": run_id,
                    "number": 1,
                    "kind": "warm" if data.get("warm") else "call",
                    "target": target,
                    "hub": "https://tensorhub.com",
                    "machine": "gpu-box-1",
                    "status": "queued",
                    "output": [],
                    "created_at_ms": 1700000000000,
                }
                state.runs[run_id] = created_run

                if target == "broken/fail":
                    failed_run = dict(created_run)
                    failed_run["status"] = "failed"
                    failed_run["reason"] = {
                        "code": "cuda_oom",
                        "message": "CUDA out of memory while allocating tensor.",
                        "remedy": "Lower resolution or run on a larger GPU.",
                        "traceback": "Traceback: line 42",
                    }
                    state.runs[run_id] = failed_run
                    state.run_events[run_id] = [
                        (1, {"type": "run.created", "sequence_number": 1, "run": created_run}),
                        (2, {"type": "run.failed", "sequence_number": 2, "run": failed_run}),
                    ]
                elif target == "broken/cancel":
                    canceled_run = dict(created_run)
                    canceled_run["status"] = "canceled"
                    canceled_run["cancel_requested"] = True
                    state.runs[run_id] = canceled_run
                    state.run_events[run_id] = [
                        (1, {"type": "run.created", "sequence_number": 1, "run": created_run}),
                        (2, {"type": "run.canceled", "sequence_number": 2, "run": canceled_run}),
                    ]
                elif target == "qwen4/ask":
                    if inp.get("bad_json") is True:
                        text_out = "not valid json at all"
                    elif inp.get("fenced_json") is True:
                        text_out = '```json\n{"passed": true, "score": 9.5, "feedback": "sharp focus"}\n```'
                    else:
                        text_out = json.dumps({"passed": True, "score": 9.2, "feedback": "great framing"})
                    completed_run = dict(created_run)
                    completed_run["status"] = "completed"
                    completed_run["result"] = {"text": text_out}
                    state.runs[run_id] = completed_run
                    state.run_events[run_id] = [
                        (1, {"type": "run.created", "sequence_number": 1, "run": created_run}),
                        (None, {"type": "output_text.delta", "output_index": 0, "item_id": "text", "delta": text_out[:10]}),
                        (None, {"type": "output_text.delta", "output_index": 0, "item_id": "text", "delta": text_out[10:]}),
                        (2, {"type": "run.completed", "sequence_number": 2, "run": completed_run}),
                    ]
                else:
                    fake_png = b"\x89PNG\r\n\x1a\nfake-image-bytes-" + run_id.encode("ascii")
                    digest = f"sha256:{hashlib.sha256(fake_png).hexdigest()}"
                    state.outputs[(run_id, "image", 0)] = fake_png
                    item: JsonObject = {
                        "id": "1/image",
                        "name": "image",
                        "index": 0,
                        "rev": 1,
                        "length": len(fake_png),
                        "media_type": "image/png",
                        "status": "completed",
                        "sha256": digest,
                        "stays": stays_flag,
                        "width": 1024,
                        "height": 576,
                    }
                    if stays_flag:
                        item["artifact"] = f"artifact:{digest}"
                        item["run_ref"] = f"run:{run_id}/image"
                        item["lease_id"] = f"lease-{run_id}"
                        item["lease_expires_at_ms"] = 1700003600000
                    else:
                        item["url"] = f"/v1/runs/{run_id}/outputs/image"
                    in_progress = dict(created_run)
                    in_progress["status"] = "in_progress"
                    completed_run = dict(created_run)
                    completed_run["status"] = "completed"
                    completed_run["output"] = [item]
                    completed_run["result"] = {"image": digest}
                    state.runs[run_id] = completed_run
                    ev_list: list[tuple[int | None, JsonObject]] = [
                        (1, {"type": "run.created", "sequence_number": 1, "run": created_run}),
                        (2, {"type": "run.in_progress", "sequence_number": 2, "run": in_progress}),
                        (None, {"type": "run.progress", "progress": {"stage": "denoise", "completed": 14, "total": 28, "fraction": 0.5}}),
                        (3, {"type": "output_item.done", "sequence_number": 3, "output_index": 0, "item": item}),
                        (4, {"type": "run.completed", "sequence_number": 4, "run": completed_run}),
                    ]
                    if not stays_flag:
                        ev_list.append(
                            (5, {"type": "output_item.landed", "sequence_number": 5, "output_index": 0, "item": item})
                        )
                    state.run_events[run_id] = ev_list

                self._send_json(
                    202,
                    {
                        "run": created_run,
                        "replay": False,
                        "notes": [{"level": "info", "message": "placed on gpu-box-1"}],
                        "preparing": False,
                    },
                )
                return

            self._send_error_envelope(404, "not_found", "unknown_route", f"No POST {path}")

    return Handler


class CozySdkTests(unittest.TestCase):
    server: http.server.ThreadingHTTPServer
    thread: threading.Thread
    hub_server: http.server.ThreadingHTTPServer
    hub_thread: threading.Thread
    state: MockCalciferState
    hub_state: MockHubState
    base_url: str
    hub_url: str

    def setUp(self) -> None:
        self.state = MockCalciferState()
        self.hub_state = MockHubState()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        host_raw, port = self.server.server_address[:2]
        host = host_raw.decode("ascii") if isinstance(host_raw, bytes) else str(host_raw)
        self.base_url = f"http://{host}:{port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.thread.start()

        self.hub_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_hub_handler(self.hub_state))
        hub_host_raw, hub_port = self.hub_server.server_address[:2]
        hub_host = hub_host_raw.decode("ascii") if isinstance(hub_host_raw, bytes) else str(hub_host_raw)
        self.hub_url = f"http://{hub_host}:{hub_port}"
        self.hub_thread = threading.Thread(
            target=self.hub_server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.hub_thread.start()
        cozy.reset_default_client()

    def tearDown(self) -> None:
        cozy.reset_default_client()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self.hub_server.shutdown()
        self.hub_server.server_close()
        self.hub_thread.join(timeout=2.0)

    def _client(self, *, project: str | None = "proj-default", project_dir: Path | None = None) -> cozy.CozyClient:
        return cozy.CozyClient(
            base_url=self.base_url,
            token=self.state.expected_token,
            hub_url=self.hub_url,
            project=project,
            project_dir=project_dir,
        )

    def test_target_normalization_and_url_scheme_validation(self) -> None:
        self.assertEqual(cozy.normalize_target("qwen-image-2/image"), "qwen-image-2/image")
        self.assertEqual(cozy.normalize_target("_/Qwen-Image-2/image"), "qwen-image-2/image")
        self.assertEqual(cozy.normalize_target("Acme/Upscaler/upscale@1.2.0"), "acme/upscaler/upscale@1.2.0")
        self.assertEqual(cozy.normalize_target("qwen4/ask@latest"), "qwen4/ask")
        self.assertEqual(cozy.normalize_target("./my_workflow.py"), "./my_workflow.py")
        with self.assertRaises(cozy.CozyError) as ctx:
            cozy.normalize_target("a/b/c/d")
        self.assertEqual(ctx.exception.code, "target_malformed")

        for bad_url in ("file:///etc/passwd", "javascript:alert(1)", "ftp://example.com"):
            with self.assertRaises(cozy.CozyError) as url_ctx:
                cozy.CozyClient(base_url=bad_url, token="x")
            self.assertEqual(url_ctx.exception.code, "invalid_url")
            with self.assertRaises(cozy.CozyError) as hub_ctx:
                cozy.CozyClient(base_url=self.base_url, token="x", hub_url=bad_url)
            self.assertEqual(hub_ctx.exception.code, "invalid_url")

    def test_lock_holder_env_discovery_and_secret_repr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            holder_path = Path(tmp) / "calcifer.lock.holder"
            host_raw, port = self.server.server_address[:2]
            host = host_raw.decode("ascii") if isinstance(host_raw, bytes) else str(host_raw)
            holder_path.write_text(
                json.dumps(
                    {
                        "address": f"{host}:{port}",
                        "token": self.state.expected_token,
                        "pid": 4242,
                        "version": "0.29.0",
                        "started_at_ms": 1700000000000,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            holder = cozy.read_holder(holder_path)
            # P2: HolderInfo.__repr__ must never expose the bearer token.
            self.assertNotIn(self.state.expected_token, repr(holder))

            old_url = os.environ.pop("COZY_API_URL", None)
            old_tok = os.environ.pop("COZY_API_TOKEN", None)
            try:
                client = cozy.CozyClient(holder_path=holder_path, hub_url=self.hub_url)
                status = client.status()
                self.assertEqual(status["version"], "0.29.0")

                os.environ["COZY_API_URL"] = self.base_url
                os.environ["COZY_API_TOKEN"] = self.state.expected_token
                env_client = cozy.CozyClient(hub_url=self.hub_url)
                self.assertEqual(env_client.status()["os"], "linux")

                os.environ.pop("COZY_API_URL", None)
                os.environ.pop("COZY_API_TOKEN", None)
                with self.assertRaises(cozy.CozyUnavailableError):
                    cozy.CozyClient(holder_path=Path(tmp) / "missing.holder")
            finally:
                if old_url is not None:
                    os.environ["COZY_API_URL"] = old_url
                if old_tok is not None:
                    os.environ["COZY_API_TOKEN"] = old_tok

    def test_default_holder_path_probe_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cozy_home = os.environ.pop("COZY_HOME", None)
            old_xdg = os.environ.pop("XDG_RUNTIME_DIR", None)
            try:
                # Explicit COZY_HOME probes <COZY_HOME>/run first, falling back to legacy <COZY_HOME>/calcifer.
                cozy_home = root / "sandbox"
                os.environ["COZY_HOME"] = str(cozy_home)
                os.environ["XDG_RUNTIME_DIR"] = str(root / "xdg")
                legacy = cozy_home / "calcifer" / "calcifer.lock.holder"
                legacy.parent.mkdir(parents=True)
                legacy.write_text("{}", encoding="utf-8")
                self.assertEqual(cozy.default_holder_path(), legacy)

                primary = cozy_home / "run" / "calcifer.lock.holder"
                primary.parent.mkdir(parents=True)
                primary.write_text("{}", encoding="utf-8")
                self.assertEqual(cozy.default_holder_path(), primary)

                # On Linux with COZY_HOME unset, $XDG_RUNTIME_DIR/cozy wins when present.
                if sys.platform.startswith("linux"):
                    os.environ.pop("COZY_HOME", None)
                    xdg_holder = root / "xdg" / "cozy" / "calcifer.lock.holder"
                    xdg_holder.parent.mkdir(parents=True)
                    xdg_holder.write_text("{}", encoding="utf-8")
                    self.assertEqual(cozy.default_holder_path(), xdg_holder)
            finally:
                if old_cozy_home is not None:
                    os.environ["COZY_HOME"] = old_cozy_home
                else:
                    os.environ.pop("COZY_HOME", None)
                if old_xdg is not None:
                    os.environ["XDG_RUNTIME_DIR"] = old_xdg
                else:
                    os.environ.pop("XDG_RUNTIME_DIR", None)

    def test_project_resolution_project_required_and_warm_non_project_run(self) -> None:
        # Auto-discover project via GET /v1/projects when project=None.
        auto_client = self._client(project=None)
        res = auto_client.run("qwen-image-2/image", prompt="auto project")
        self.assertEqual(res.status, "completed")
        submit_paths = [p for m, p, _h, _b in self.state.requests if m == "POST" and p.endswith("/runs/submit")]
        self.assertEqual(submit_paths[-1], "/v1/projects/proj-default/runs/submit")

        # project_dir creates/opens project via POST /v1/projects.
        with tempfile.TemporaryDirectory() as tmp:
            dir_client = self._client(project=None, project_dir=Path(tmp) / "my-proj")
            rw = dir_client.rewrite("sunset", tool="qwen-image-2/image")
            self.assertEqual(rw.prompt, "Expanded: sunset")
            created_posts = [p for m, p, _h, _b in self.state.requests if m == "POST" and p == "/v1/projects"]
            self.assertEqual(len(created_posts), 1)

        # When no project exists and none is provided, rewrite() & run() fail loudly with project_required.
        self.state.projects.clear()
        no_proj_client = self._client(project=None)
        with self.assertRaises(cozy.CozyError) as rw_ctx:
            no_proj_client.rewrite("no project")
        self.assertEqual(rw_ctx.exception.code, "project_required")
        with self.assertRaises(cozy.CozyError) as run_ctx:
            no_proj_client.run("qwen-image-2/image", prompt="no project")
        self.assertEqual(run_ctx.exception.code, "project_required")
        # Never calls nonexistent /v1/prompts/rewrite!
        self.assertFalse(any(p == "/v1/prompts/rewrite" for _m, p, _h, _b in self.state.requests))

        # Non-project warm run cleanly uses POST /v1/runs without a project.
        warm_res = no_proj_client.run("qwen-image-2/image", warm="ready")
        self.assertEqual(warm_res.status, "completed")
        self.assertTrue(any(m == "POST" and p == "/v1/runs" for m, p, _h, _b in self.state.requests))

    def test_submitted_preparing_retry_loop(self) -> None:
        client = self._client()
        idem_key = "idem-prepare-loop-1"
        self.state.prepare_remaining_by_key[idem_key] = 2

        seen_targets: list[str] = []
        res = client.run(
            "qwen-image-2/image",
            prompt="after install",
            idempotency_key=idem_key,
            on_event=lambda ev: seen_targets.append(ev.run.target) if ev.run and ev.type == "run.completed" else None,
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.target, "qwen-image-2/image")
        self.assertEqual(seen_targets, ["cozy/install", "cozy/install", "qwen-image-2/image"])
        self.assertEqual(len(res.notes), 3)

        # Every submission used the exact same Idempotency-Key.
        submits = [
            hdrs.get("idempotency-key")
            for m, p, hdrs, _b in self.state.requests
            if m == "POST" and p.endswith("/runs/submit")
        ]
        self.assertEqual(submits, [idem_key, idem_key, idem_key])

        # Bounded prepare loop refuses infinite preparing: true cleanly.
        loop_key = "idem-prepare-infinite"
        self.state.prepare_remaining_by_key[loop_key] = 10
        with self.assertRaises(cozy.CozyError) as ctx:
            client.run("qwen-image-2/image", prompt="stuck", idempotency_key=loop_key)
        self.assertEqual(ctx.exception.code, "prepare_loop_exceeded")

    def test_run_sse_streaming_and_download(self) -> None:
        client = self._client()
        seen_events: list[str] = []
        res = client.run(
            "_/qwen-image-2/image",
            prompt="golden hour portrait",
            on_event=lambda ev: seen_events.append(ev.type),
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.target, "qwen-image-2/image")
        self.assertIn("run.progress", seen_events)
        self.assertIn("output_item.landed", seen_events)
        self.assertIn("run.completed", seen_events)
        self.assertFalse(res.artifact.stays)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.png"
            data = res.download(dest=dest)
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertEqual(dest.read_bytes(), data)

    def test_stays_artifact_chaining_and_release(self) -> None:
        client = self._client()
        draft = client.run("qwen-image-2/image", prompt="hero shot", stays=True)
        self.assertTrue(draft.artifact.stays)
        self.assertTrue(draft.artifact.ref.startswith("artifact:sha256:"))
        self.assertEqual(draft.artifact.run_ref, f"run:{draft.id}/image")
        self.assertEqual(draft.artifact.lease_id, f"lease-{draft.id}")
        self.assertEqual(draft.artifact.lease_expires_at_ms, 1700003600000)

        refined = client.run(
            "face-identity/refine_faces",
            image=draft.artifact,
            stays=True,
        )
        self.assertTrue(refined.artifact.stays)

        post_runs = [
            json.loads(body.decode("utf-8"))
            for method, path, _hdrs, body in self.state.requests
            if method == "POST" and path.endswith("/runs/submit")
        ]
        self.assertEqual(len(post_runs), 2)
        self.assertIs(post_runs[0]["stays"], True)
        self.assertEqual(post_runs[1]["input"]["image"], draft.artifact.ref)

        # Bare sha256:<hex> is also accepted by ArtifactRef.parse().
        bare_ref = cozy.ArtifactRef.parse("sha256:" + "ab" * 32)
        self.assertEqual(bare_ref.to_wire(), "sha256:" + "ab" * 32)

        rel1 = client.release(draft.artifact)
        self.assertEqual(len(rel1.released), 1)
        self.assertEqual(rel1.released[0].lease_id, f"lease-{draft.id}")
        self.assertEqual(rel1.released[0].machine, "gpu-box-1")

        run_ref = cozy.ArtifactRef.from_run(refined.id, "image")
        rel2 = client.release(run_ref)
        self.assertEqual(len(rel2.released), 1)
        self.assertEqual(len(self.state.released), 2)
        self.assertEqual(self.state.released[0]["reference"], f"lease-{draft.id}")
        self.assertEqual(self.state.released[1]["reference"], f"run:{refined.id}/image")

    def test_automatic_path_upload_and_project_scope(self) -> None:
        client = self._client(project="proj-demo")
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "face.png"
            raw = b"\x89PNG\r\n\x1a\nface-bytes"
            img_path.write_bytes(raw)
            expected_digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"

            res = client.run("face-identity/refine_faces", reference_face=img_path)
            self.assertEqual(res.status, "completed")
            self.assertIn(expected_digest, self.state.uploaded_files)

            submit_reqs = [
                (path, json.loads(body.decode("utf-8")))
                for method, path, _hdrs, body in self.state.requests
                if method == "POST" and path.endswith("/runs/submit")
            ]
            self.assertEqual(len(submit_reqs), 1)
            self.assertEqual(submit_reqs[0][0], "/v1/projects/proj-demo/runs/submit")
            self.assertEqual(submit_reqs[0][1]["input"]["reference_face"], expected_digest)

    def test_structured_json_schema_parsing(self) -> None:
        client = self._client()
        schema: JsonObject = {
            "type": "object",
            "required": ["passed", "score"],
            "properties": {
                "passed": {"type": "boolean"},
                "score": {"type": "number"},
            },
        }
        verdict = client.run("qwen4/ask", prompt="judge", schema=schema)
        assert isinstance(verdict.json, dict)
        self.assertTrue(verdict.json["passed"])
        self.assertEqual(verdict.json["score"], 9.2)

        fenced = client.run("qwen4/ask", prompt="judge", fenced_json=True, schema=schema)
        assert isinstance(fenced.json, dict)
        self.assertEqual(fenced.json["score"], 9.5)

        with self.assertRaises(cozy.CozyError) as ctx:
            client.run("qwen4/ask", prompt="judge", bad_json=True, schema=schema)
        self.assertEqual(ctx.exception.code, "invalid_json_output")

    def test_sse_reconnect_and_non_transient_errors(self) -> None:
        client = self._client()
        self.state.drop_first_stream_for.add("run_0001")
        seen: list[int] = []
        res = client.run(
            "qwen-image-2/image",
            prompt="reconnect test",
            on_event=lambda ev: seen.append(ev.sequence_number) if ev.sequence_number else None,
        )
        self.assertEqual(res.status, "completed")
        self.assertEqual(seen, [1, 2, 3, 4, 5])

        event_gets = [
            (path, hdrs)
            for method, path, hdrs, _body in self.state.requests
            if method == "GET" and path.endswith("/run_0001/events") or "/run_0001/events?" in path
        ]
        self.assertEqual(len(event_gets), 2)
        self.assertEqual(event_gets[1][1].get("last-event-id"), "2")

        # Non-transient callback exception propagates immediately without retrying the SSE stream.
        calls = 0

        def boom(_ev: cozy.RunEvent) -> None:
            nonlocal calls
            calls += 1
            raise ValueError("callback exploded")

        with self.assertRaisesRegex(ValueError, "callback exploded"):
            client.run("qwen-image-2/image", prompt="boom", on_event=boom)
        self.assertEqual(calls, 1)

        # Malformed SSE JSON raises CozyError(code="invalid_sse_event") immediately without retry.
        self.state.malformed_sse_for.add("run_0003")
        with self.assertRaises(cozy.CozyError) as sse_ctx:
            client.run("qwen-image-2/image", prompt="malformed")
        self.assertEqual(sse_ctx.exception.code, "invalid_sse_event")
        malformed_gets = [p for m, p, _h, _b in self.state.requests if m == "GET" and "/run_0003/events" in p]
        self.assertEqual(len(malformed_gets), 1)

    def test_hub_endpoints_and_rewrite_route_prefetch(self) -> None:
        client = self._client()

        # SSE rewrite hits /v1/projects/{id}/rewrite
        deltas: list[str] = []
        rw = client.rewrite(
            "cyberpunk cat",
            tool="qwen-image-2/image",
            mode="expand",
            on_delta=lambda d: deltas.append(str(d.get("delta", ""))),
        )
        self.assertEqual(rw.prompt, "Expanded: cyberpunk cat")
        self.assertEqual("".join(deltas), "Expanded: cyberpunk cat")

        # Malformed SSE JSON in rewrite raises CozyError(code="invalid_sse_event").
        self.state.rewrite_mode = "bad_sse"
        with self.assertRaises(cozy.CozyError) as bad_rw_ctx:
            client.rewrite("broken sse", tool="qwen-image-2/image")
        self.assertEqual(bad_rw_ctx.exception.code, "invalid_sse_event")

        # JSON rewrite
        self.state.rewrite_mode = "json"
        rw_json = client.rewrite("neon fox", tool="qwen-image-2/image")
        self.assertEqual(rw_json.prompt, "Expanded: neon fox")
        self.assertEqual(rw_json.negative_prompt, "blurry, deformed")

        # Route (Calcifer endpoint)
        routed = client.route("cinematic portrait", capability="t2i", style="realistic")
        self.assertEqual(routed.tool, "qwen-image-2/image")
        self.assertEqual(routed.checkpoint, "cozy/qwen-image-2-pro")
        self.assertEqual(len(routed.loras), 1)

        # Guide, Discover, Routing hit TensorHub (hub_url) WITHOUT sending Calcifer's bearer token!
        guides = client.guide("qwen-image-2")
        self.assertEqual(guides.schema, "cozy.lineage.guides/1")
        assert guides.guide is not None
        self.assertEqual(guides.guide.prompting.dialect, "natural")

        found = client.discover("cinematic", kind="lora", limit=5)
        self.assertEqual(found.total, 1)
        self.assertEqual(found.models[0].model, "cozy/cinematic-lighting-lora")

        ranked = client.routing(capability="t2i", style="realistic", max_vram_gb=24, limit=5)
        self.assertEqual(ranked.total, 1)
        self.assertEqual(ranked.scores[0].tool, "qwen-image-2/image")

        self.assertEqual(len(self.hub_state.requests), 3)
        for _method, _path, hdrs in self.hub_state.requests:
            self.assertNotIn("authorization", hdrs)

        # Prefetch (PR #4597 PrefetchRequest -> Prefetched)
        pf = client.prefetch(
            ["_/qwen-image-2/image", "face-identity/refine_faces"],
            on="gpu-box-1",
            lane="fp8",
        )
        self.assertEqual(pf.machine, "gpu-box-1")
        self.assertEqual(pf.queued, ("qwen-image-2/image", "face-identity/refine_faces"))
        assert self.state.upcoming is not None
        self.assertEqual(self.state.upcoming["models"], ["qwen-image-2/image", "face-identity/refine_faces"])
        self.assertEqual(self.state.upcoming["on"], "gpu-box-1")
        self.assertEqual(self.state.upcoming["lane"], "fp8")

    def test_get_run_cancel_and_errors(self) -> None:
        bad_client = cozy.CozyClient(base_url=self.base_url, token="wrong-token", hub_url=self.hub_url)
        with self.assertRaises(cozy.CozyAuthError) as auth_ctx:
            bad_client.status()
        self.assertEqual(auth_ctx.exception.status, 401)
        self.assertEqual(auth_ctx.exception.code, "unauthenticated")

        client = self._client()
        with self.assertRaises(cozy.CozyUnavailableError) as unavail_ctx:
            client.run("unavailable/service")
        self.assertEqual(unavail_ctx.exception.code, "calcifer_stopping")
        self.assertEqual(unavail_ctx.exception.retry_after_s, 5)

        with self.assertRaises(cozy.CozyRunFailedError) as fail_ctx:
            client.run("broken/fail")
        self.assertEqual(fail_ctx.exception.code, "cuda_oom")
        self.assertEqual(fail_ctx.exception.traceback, "Traceback: line 42")

        with self.assertRaises(cozy.CozyRunCanceledError):
            client.run("broken/cancel")

        pending = client.run("qwen-image-2/image", prompt="async", wait=False)
        self.assertEqual(pending.status, "queued")
        fetched = client.get_run(pending.id)
        self.assertEqual(fetched.id, pending.id)
        canceled = client.cancel_run(pending.id)
        self.assertEqual(canceled.status, "canceled")

    def test_module_level_convenience_helpers(self) -> None:
        cozy.configure(
            base_url=self.base_url,
            token=self.state.expected_token,
            hub_url=self.hub_url,
            project="proj-default",
        )
        res = cozy.run("qwen-image-2/image", prompt="module helper", stays=True)
        self.assertEqual(res.status, "completed")
        self.assertEqual(cozy.guide("qwen-image-2").version, 1)
        self.assertEqual(cozy.discover("cinematic").total, 1)
        self.assertEqual(cozy.routing(capability="t2i").total, 1)
        self.assertEqual(cozy.route("portrait").tool, "qwen-image-2/image")
        self.assertTrue(cozy.rewrite("cat").prompt.startswith("Expanded:"))
        self.assertEqual(len(cozy.release(res.artifact).released), 1)
        self.assertEqual(cozy.prefetch(["qwen4/ask"]).queued, ("qwen4/ask",))

    def test_holder_401_reconnect_and_streaming_download_cl1362(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            holder_path = Path(tmp) / "calcifer.lock.holder"
            def write_holder(token: str) -> None:
                holder_path.write_text(
                    json.dumps({
                        "address": self.base_url.removeprefix("http://"),
                        "token": token,
                        "pid": os.getpid(),
                        "version": "0.29.0",
                        "started_at_ms": 1700000000000,
                    }) + "\n",
                    encoding="utf-8",
                )

            old_url = os.environ.pop("COZY_API_URL", None)
            old_tok = os.environ.pop("COZY_API_TOKEN", None)
            try:
                write_holder("py-tok-1")
                self.state.expected_token = "py-tok-1"
                client = cozy.CozyClient(holder_path=holder_path, hub_url=self.hub_url, project="proj-default")
                self.assertEqual(client.status()["version"], "0.29.0")

                # Simulate Calcifer restart with rotated bearer token:
                self.state.expected_token = "py-tok-2"
                write_holder("py-tok-2")
                self.assertEqual(client.status()["version"], "0.29.0")

                # Streaming output download to file:
                payload = b"\xcd" * 8192
                self.state.outputs[("run_py_dl", "image", 0)] = payload
                dest = Path(tmp) / "out.bin"
                written = client.download_output_to_file("run_py_dl", "image", dest, chunk_bytes=2048)
                self.assertEqual(written, len(payload))
                self.assertEqual(dest.read_bytes(), payload)
            finally:
                if old_url is not None:
                    os.environ["COZY_API_URL"] = old_url
                if old_tok is not None:
                    os.environ["COZY_API_TOKEN"] = old_tok


if __name__ == "__main__":
    unittest.main()
