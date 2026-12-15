"""End-to-end unit tests for the pure-Python Cozy SDK against a loopback mock Calcifer."""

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
        self.runs: dict[str, JsonObject] = {}
        self.run_events: dict[str, list[tuple[int | None, JsonObject]]] = {}
        self.outputs: dict[tuple[str, str, int], bytes] = {}
        self.released: list[str] = []
        self.upcoming: JsonObject | None = None
        self.drop_first_stream_for: set[str] = set()
        self.rewrite_mode: str = "sse"
        self.run_counter = 0
        self.lock = threading.Lock()

    def next_run_id(self) -> str:
        with self.lock:
            self.run_counter += 1
            return f"run_{self.run_counter:04d}"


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

            if path == "/v1/guides":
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
                        "recommended": {"cfg": 4.0, "steps": 28, "megapixels": 1.0, "aspect_ratios": ["16:9", "1:1"]},
                    }
                ]
                if lineage and lineage != "qwen-image-2":
                    guides = []
                self._send_json(200, {"schema": "cozy.lineage.guides/1", "version": 1, "guides": guides})
                return

            if path == "/v1/discover":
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

                drop_early = False
                with state.lock:
                    if run_id in state.drop_first_stream_for:
                        state.drop_first_stream_for.remove(run_id)
                        drop_early = True

                sent_count = 0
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
                raw_jobs = state.upcoming.get("jobs")
                count = len(raw_jobs) if isinstance(raw_jobs, list) else 0
                self._send_json(200, {"accepted": True, "count": count})
                return

            self._send_error_envelope(404, "not_found", "unknown_route", f"No PUT {path}")

        def do_DELETE(self) -> None:
            body = self._read_body()
            self._record("DELETE", body)
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path.startswith("/v1/artifacts/") or path.endswith("/artifacts"):
                state.released.append(urllib.parse.unquote(path))
                self._send_json(200, {"released": True, "path": urllib.parse.unquote(path)})
                return
            self._send_error_envelope(404, "not_found", "unknown_route", f"No DELETE {path}")

        def do_POST(self) -> None:
            body = self._read_body()
            self._record("POST", body)
            if not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            data: JsonObject = json.loads(body.decode("utf-8")) if body else {}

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

            if path == "/v1/prompts/rewrite" or path.endswith("/rewrite"):
                prompt = str(data.get("prompt", ""))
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

            if path == "/v1/runs" or path.endswith("/runs/submit"):
                if not self.headers.get("Idempotency-Key"):
                    self._send_error_envelope(
                        400,
                        "usage",
                        "idempotency_key_required",
                        "This request needs an Idempotency-Key header.",
                    )
                    return
                target = str(data.get("target", ""))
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

                run_id = state.next_run_id()
                stays_raw = data.get("stays", False)
                stays_flag = bool(stays_raw)
                raw_inp = data.get("input")
                inp: JsonObject = raw_inp if isinstance(raw_inp, dict) else {}
                created_run: JsonObject = {
                    "id": run_id,
                    "number": 1,
                    "kind": "call",
                    "target": target,
                    "hub": "https://hub.cozy.dev",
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
                        "id": f"1/image",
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
                    if not stays_flag:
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
    state: MockCalciferState
    base_url: str

    def setUp(self) -> None:
        self.state = MockCalciferState()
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
        cozy.reset_default_client()

    def tearDown(self) -> None:
        cozy.reset_default_client()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def _client(self, *, project: str | None = None) -> cozy.CozyClient:
        return cozy.CozyClient(base_url=self.base_url, token=self.state.expected_token, project=project)

    def test_target_normalization(self) -> None:
        self.assertEqual(cozy.normalize_target("qwen-image-2/image"), "qwen-image-2/image")
        self.assertEqual(cozy.normalize_target("_/Qwen-Image-2/image"), "qwen-image-2/image")
        self.assertEqual(cozy.normalize_target("Acme/Upscaler/upscale@1.2.0"), "acme/upscaler/upscale@1.2.0")
        self.assertEqual(cozy.normalize_target("qwen4/ask@latest"), "qwen4/ask")
        self.assertEqual(cozy.normalize_target("./my_workflow.py"), "./my_workflow.py")
        with self.assertRaises(cozy.CozyError) as ctx:
            cozy.normalize_target("a/b/c/d")
        self.assertEqual(ctx.exception.code, "target_malformed")

    def test_lock_holder_and_env_discovery(self) -> None:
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
            old_url = os.environ.pop("COZY_API_URL", None)
            old_tok = os.environ.pop("COZY_API_TOKEN", None)
            try:
                client = cozy.CozyClient(holder_path=holder_path)
                status = client.status()
                self.assertEqual(status["version"], "0.29.0")

                # Env overrides take precedence over holder file.
                os.environ["COZY_API_URL"] = self.base_url
                os.environ["COZY_API_TOKEN"] = self.state.expected_token
                env_client = cozy.CozyClient()
                self.assertEqual(env_client.status()["os"], "linux")

                # Missing holder without env raises CozyUnavailableError.
                os.environ.pop("COZY_API_URL", None)
                os.environ.pop("COZY_API_TOKEN", None)
                with self.assertRaises(cozy.CozyUnavailableError):
                    cozy.CozyClient(holder_path=Path(tmp) / "missing.holder")
            finally:
                if old_url is not None:
                    os.environ["COZY_API_URL"] = old_url
                if old_tok is not None:
                    os.environ["COZY_API_TOKEN"] = old_tok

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
        self.assertEqual(len(res.notes), 1)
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

        # Pass ArtifactRef directly to downstream run with zero round-trip upload.
        refined = client.run(
            "face-identity/refine_faces",
            image=draft.artifact,
            stays=True,
        )
        self.assertTrue(refined.artifact.stays)

        # Verify the second POST /v1/runs sent the ArtifactRef wire string verbatim.
        post_runs = [
            json.loads(body.decode("utf-8"))
            for method, path, _hdrs, body in self.state.requests
            if method == "POST" and path == "/v1/runs"
        ]
        self.assertEqual(len(post_runs), 2)
        self.assertTrue(post_runs[0]["stays"])
        self.assertEqual(post_runs[1]["input"]["image"], draft.artifact.ref)

        # Release both artifact:sha256:... and run:<id>/<output> forms.
        rel1 = client.release(draft.artifact)
        self.assertTrue(rel1.released)
        run_ref = cozy.ArtifactRef.from_run(refined.id, "image")
        rel2 = client.release(run_ref)
        self.assertTrue(rel2.released)
        self.assertEqual(len(self.state.released), 2)
        self.assertTrue(self.state.released[0].startswith("/v1/artifacts/sha256:"))
        self.assertEqual(self.state.released[1], f"/v1/runs/{refined.id}/artifacts")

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
        self.assertIsInstance(verdict.json, dict)
        assert isinstance(verdict.json, dict)
        self.assertTrue(verdict.json["passed"])
        self.assertEqual(verdict.json["score"], 9.2)

        # Fenced ```json ... ``` payload is also parsed cleanly.
        fenced = client.run("qwen4/ask", prompt="judge", fenced_json=True, schema=schema)
        assert isinstance(fenced.json, dict)
        self.assertEqual(fenced.json["score"], 9.5)

        # Malformed JSON with schema raises CozyError(code="invalid_json_output").
        with self.assertRaises(cozy.CozyError) as ctx:
            client.run("qwen4/ask", prompt="judge", bad_json=True, schema=schema)
        self.assertEqual(ctx.exception.code, "invalid_json_output")

    def test_sse_reconnect_with_last_event_id(self) -> None:
        client = self._client()
        # Predict next run_id and tell mock server to drop the first SSE stream mid-way.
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
            if method == "GET" and path.startswith("/v1/runs/run_0001/events")
        ]
        self.assertEqual(len(event_gets), 2)
        self.assertEqual(event_gets[1][1].get("last-event-id"), "2")

    def test_rewrite_route_guide_discover_prefetch(self) -> None:
        client = self._client()

        # SSE rewrite
        deltas: list[str] = []
        rw = client.rewrite(
            "cyberpunk cat",
            tool="qwen-image-2/image",
            mode="expand",
            on_delta=lambda d: deltas.append(str(d.get("delta", ""))),
        )
        self.assertEqual(rw.prompt, "Expanded: cyberpunk cat")
        self.assertEqual("".join(deltas), "Expanded: cyberpunk cat")

        # JSON rewrite
        self.state.rewrite_mode = "json"
        rw_json = client.rewrite("neon fox", tool="qwen-image-2/image")
        self.assertEqual(rw_json.prompt, "Expanded: neon fox")
        self.assertEqual(rw_json.negative_prompt, "blurry, deformed")

        # Route
        routed = client.route("cinematic portrait", capability="t2i", style="realistic")
        self.assertEqual(routed.tool, "qwen-image-2/image")
        self.assertEqual(routed.checkpoint, "cozy/qwen-image-2-pro")
        self.assertEqual(len(routed.loras), 1)
        self.assertEqual(routed.loras[0].strength, 0.7)

        # Guide
        guides = client.guide("qwen-image-2")
        self.assertEqual(guides.schema, "cozy.lineage.guides/1")
        self.assertIsNotNone(guides.guide)
        assert guides.guide is not None
        self.assertEqual(guides.guide.prompting.dialect, "natural")

        # Discover
        found = client.discover("cinematic", kind="lora", limit=5)
        self.assertEqual(found.total, 1)
        self.assertEqual(found.models[0].model, "cozy/cinematic-lighting-lora")

        # Prefetch
        pf = client.prefetch(["_/qwen-image-2/image", {"key": "step-2", "target": "face-identity/refine_faces"}])
        self.assertTrue(pf["accepted"])
        assert self.state.upcoming is not None
        jobs = self.state.upcoming["jobs"]
        assert isinstance(jobs, list)
        self.assertEqual(jobs[0], {"key": "prefetch-0", "target": "qwen-image-2/image"})

    def test_get_run_cancel_and_errors(self) -> None:
        # Auth error on wrong token
        bad_client = cozy.CozyClient(base_url=self.base_url, token="wrong-token")
        with self.assertRaises(cozy.CozyAuthError) as auth_ctx:
            bad_client.status()
        self.assertEqual(auth_ctx.exception.status, 401)
        self.assertEqual(auth_ctx.exception.code, "unauthenticated")

        client = self._client()
        # Unavailable error (503 + retry_after_s)
        with self.assertRaises(cozy.CozyUnavailableError) as unavail_ctx:
            client.run("unavailable/service")
        self.assertEqual(unavail_ctx.exception.code, "calcifer_stopping")
        self.assertEqual(unavail_ctx.exception.retry_after_s, 5)

        # Run failed error
        with self.assertRaises(cozy.CozyRunFailedError) as fail_ctx:
            client.run("broken/fail")
        self.assertEqual(fail_ctx.exception.code, "cuda_oom")
        self.assertEqual(fail_ctx.exception.traceback, "Traceback: line 42")

        # Run canceled error (subclass of CozyRunFailedError)
        with self.assertRaises(cozy.CozyRunCanceledError):
            client.run("broken/cancel")

        # Async submit + get_run + cancel_run
        pending = client.run("qwen-image-2/image", prompt="async", wait=False)
        self.assertEqual(pending.status, "queued")
        fetched = client.get_run(pending.id)
        self.assertEqual(fetched.id, pending.id)
        canceled = client.cancel_run(pending.id)
        self.assertEqual(canceled.status, "canceled")

    def test_module_level_convenience_helpers(self) -> None:
        cozy.configure(base_url=self.base_url, token=self.state.expected_token)
        res = cozy.run("qwen-image-2/image", prompt="module helper", stays=True)
        self.assertEqual(res.status, "completed")
        self.assertEqual(cozy.guide("qwen-image-2").version, 1)
        self.assertEqual(cozy.discover("cinematic").total, 1)
        self.assertEqual(cozy.route("portrait").tool, "qwen-image-2/image")
        self.assertTrue(cozy.rewrite("cat").prompt.startswith("Expanded:"))
        self.assertTrue(cozy.release(res.artifact).released)
        self.assertTrue(cozy.prefetch(["qwen4/ask"])["accepted"])


if __name__ == "__main__":
    unittest.main()
