"""Unit and local HTTP integration tests for the pure-Python Cozy SDK (`cr-405`)."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import time
import unittest
from typing import ClassVar

import cozy
from cozy.types import extract_structured_json


class AnswerTests(unittest.TestCase):
    def test_decoded_llm_json_string_stays_a_string(self) -> None:
        self.assertEqual(extract_structured_json({"texts": ['"42"'], "json": "42"}), "42")


ASKED = '```json\n{"passed": true, "score": 9.3, "feedback": "sharp"}\n```'


class ScopedArtifactTests(unittest.TestCase):
    def test_sync_with_releases_on_normal_exit_and_exception(self) -> None:
        released: list[str] = []

        def release_fn(ref: cozy.ArtifactRef) -> None:
            released.append(ref.lease_id or ref.ref)

        with cozy.ScopedArtifact(
            cozy.ArtifactRef.from_sha256("aaaa", lease_id="lease-normal"),
            release_fn=release_fn,
        ) as art:
            self.assertEqual(art.id, "artifact:sha256:aaaa")
            self.assertFalse(art.is_persisted)
        self.assertEqual(released, ["lease-normal"])

        with self.assertRaisesRegex(RuntimeError, "boom"):
            with cozy.ScopedArtifact(
                cozy.ArtifactRef.from_sha256("bbbb", lease_id="lease-exc"),
                release_fn=release_fn,
            ):
                raise RuntimeError("boom")
        self.assertEqual(released, ["lease-normal", "lease-exc"])

    def test_persist_and_take_handle_suppress_early_release(self) -> None:
        released: list[str] = []

        def release_fn(ref: cozy.ArtifactRef) -> None:
            released.append(ref.lease_id or ref.ref)

        with cozy.ScopedArtifact(
            cozy.ArtifactRef.from_sha256("cccc", lease_id="lease-persisted"),
            release_fn=release_fn,
        ) as art:
            art.persist()
            self.assertTrue(art.is_persisted)
        self.assertEqual(released, [])

        with cozy.ScopedArtifact(
            cozy.ArtifactRef.from_sha256("dddd", lease_id="lease-taken"),
            release_fn=release_fn,
        ) as art2:
            handle = art2.take_handle()
        self.assertEqual(handle.ref, "artifact:sha256:dddd")
        self.assertEqual(released, [])

    def test_async_with_releases_on_exit(self) -> None:
        released: list[str] = []

        def release_fn(ref: cozy.ArtifactRef) -> None:
            released.append(ref.lease_id or ref.ref)

        async def run_async() -> None:
            async with cozy.ScopedArtifact(
                cozy.ArtifactRef.from_sha256("eeee", lease_id="lease-async"),
                release_fn=release_fn,
            ) as art:
                self.assertEqual(art.id, "artifact:sha256:eeee")

        asyncio.run(run_async())
        self.assertEqual(released, ["lease-async"])


class _MockState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.run_seq = 0
        self.released_refs: list[str] = []
        self.submitted_bodies: list[dict[str, object]] = []


class _MockCalciferHandler(http.server.BaseHTTPRequestHandler):
    state: ClassVar[_MockState]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        _ = (format, args)

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        parsed: object = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        body = self._read_json()
        st = self.state

        if self.path == "/v1/projects/proj-py/runs/submit":
            with st.lock:
                st.in_flight += 1
                st.max_in_flight = max(st.max_in_flight, st.in_flight)
                st.submitted_bodies.append(body)
                st.run_seq += 1
                my_run = st.run_seq
            target = str(body.get("target", ""))
            raw_input = body.get("input")
            inp = raw_input if isinstance(raw_input, dict) else {}
            if target == "flux.3-klein/image":
                time.sleep(0.03)
            with st.lock:
                st.in_flight -= 1

            if target == "qwen3.5/ask":
                self._send_json(
                    200,
                    {
                        "run": {
                            "id": f"run-{my_run}",
                            "status": "in_progress",
                            "target": target,
                        }
                    },
                )
                return

            seed = inp.get("seed", my_run)
            self._send_json(
                200,
                {
                    "run": {
                        "id": f"run-{my_run}",
                        "status": "completed",
                        "target": target,
                        "machine": "local",
                        "result": {"seed": seed},
                        "output": [
                            {
                                "id": f"out-{my_run}",
                                "name": "image",
                                "index": 0,
                                "rev": 1,
                                "length": 8,
                                "media_type": "image/png",
                                "status": "ready",
                                "artifact": f"artifact:sha256:seed{seed}",
                                "lease_id": f"lease-seed-{seed}",
                            }
                        ],
                    }
                },
            )
            return

        if self.path == "/v1/artifacts/release":
            ref = str(body.get("reference", ""))
            with st.lock:
                st.released_refs.append(ref)
            self._send_json(200, {"released": []})
            return

        if self.path == "/v1/workflows":
            self._send_json(
                201,
                {
                    "id": "wf-py-1",
                    "name": str(body.get("name", "demo.wasm")),
                    "status": "running",
                    "wasm_sha256": str(body.get("wasm_sha256", "a" * 64)),
                    "started_at_ms": 1000,
                    "machine": "local",
                    "outputs": [{"name": "final", "artifact_ref": "attempt:r1/image/0"}],
                },
            )
            return

        self._send_json(404, {"error": {"code": "not_found", "message": "not found"}})

    def do_GET(self) -> None:
        if self.path.startswith("/v1/projects/proj-py/runs/") and self.path.split("?")[0].endswith("/events"):
            run = {"id": self.path.split("/")[5], "status": "completed", "target": "qwen3.5/ask", "result": {"texts": [ASKED]}}
            # The run starts over partway, and what the second attempt said comes again, as to a client that reconnects.
            events: list[dict[str, object]] = [
                {"type": "output_text.delta", "attempt": attempt, "output_index": 0, "item_id": "texts/1", "delta": delta, "byte_offset": 0}
                for attempt, delta in ((1, "It isn't"), (2, ASKED[:12]), (2, ASKED))
            ]
            events.append({"type": "run.completed", "sequence_number": 1, "run": run})
            payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/v1/workflows":
            self._send_json(
                200,
                {
                    "workflows": [
                        {
                            "id": "wf-py-1",
                            "status": "succeeded",
                            "wasm_sha256": "a" * 64,
                            "started_at_ms": 1000,
                        }
                    ]
                },
            )
            return

        if self.path == "/v1/workflows/wf-py-1":
            accept = self.headers.get("Accept", "")
            if "text/event-stream" in accept:
                ev1 = json.dumps({"seq": 1, "at_ms": 1001, "event": "progress", "stage": "gen"})
                ev2 = json.dumps(
                    {
                        "seq": 2,
                        "at_ms": 1002,
                        "event": "done",
                        "state": {
                            "id": "wf-py-1",
                            "status": "succeeded",
                            "wasm_sha256": "a" * 64,
                            "started_at_ms": 1000,
                        },
                    }
                )
                payload = f"id: 1\ndata: {ev1}\n\nid: 2\ndata: {ev2}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self._send_json(
                200,
                {
                    "id": "wf-py-1",
                    "status": "succeeded",
                    "wasm_sha256": "a" * 64,
                    "started_at_ms": 1000,
                },
            )
            return

        if self.path == "/v1/workflows/wf-py-1/outputs/final":
            data = b"PY_WORKFLOW_BYTES"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"error": {"code": "not_found", "message": "not found"}})

    def do_DELETE(self) -> None:
        if self.path == "/v1/workflows/wf-py-1":
            self._send_json(
                200,
                {
                    "id": "wf-py-1",
                    "status": "canceled",
                    "wasm_sha256": "a" * 64,
                    "started_at_ms": 1000,
                },
            )
            return
        self._send_json(404, {"error": {"code": "not_found", "message": "not found"}})


class CozyClientIntegrationTests(unittest.TestCase):
    def test_join_all_memo_ask_json_models_raii_and_workflows(self) -> None:
        state = _MockState()

        class BoundHandler(_MockCalciferHandler):
            pass

        BoundHandler.state = state
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BoundHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            client = cozy.CozyClient(base_url=f"http://127.0.0.1:{port}", project="proj-py")

            # 1. memo computes once and caches
            calls = 0

            def compute_prompt() -> str:
                nonlocal calls
                calls += 1
                return "expanded prompt"

            self.assertEqual(client.memo("rewrite:1", compute_prompt), "expanded prompt")
            self.assertEqual(client.memo("rewrite:1", compute_prompt), "expanded prompt")
            self.assertEqual(calls, 1)

            # 2. join_all executes typed flux.3-klein/image calls concurrently in order
            runs = client.join_all(
                [
                    lambda: client.models.flux_3_klein.image({"prompt": "p", "seed": 201}),
                    lambda: client.models.flux_3_klein.image({"prompt": "p", "seed": 202}),
                    lambda: client.models.flux_3_klein.image({"prompt": "p", "seed": 203}),
                ]
            )
            self.assertEqual(len(runs), 3)
            self.assertGreaterEqual(state.max_in_flight, 2)
            self.assertEqual(runs[0].result, {"seed": 201})
            self.assertEqual(runs[1].result, {"seed": 202})
            self.assertEqual(runs[2].result, {"seed": 203})

            # 3. Zero `stays` ever sent on the wire
            for body in state.submitted_bodies:
                self.assertNotIn("stays", body)

            # 4. ask_json parses fenced JSON and accepts ScopedArtifact directly
            verdict = client.ask_json("Grade this image", images=[runs[0].artifact])
            self.assertEqual(verdict, {"passed": True, "score": 9.3, "feedback": "sharp"})
            self.assertEqual(client.run("qwen3.5/ask", {"prompt": "Grade it"}).streamed_text, ASKED)

            # 5. Typed upscale_models + RAII context manager release behavior
            self.assertEqual(
                cozy.models.UPSCALE_MODELS_UPSCALE_IMAGE,
                "upscale-models/upscale_image",
            )
            with client.models.upscale_models.upscale_image(
                {"image": runs[0].artifact, "resolution": "2160p"}
            ).artifact as upscaled:
                upscaled.persist()

            with runs[1]:
                pass
            with runs[2]:
                pass
            self.assertEqual(state.released_refs, ["lease-seed-202", "lease-seed-203"])

            # 6. /v1/workflows rejects raw scripts and handles launch/list/watch/output/cancel
            with self.assertRaisesRegex(cozy.CozyError, "WebAssembly magic header"):
                client.workflows.launch(b"#!/usr/bin/env python3\nprint('no')\n")

            wasm_bytes = b"\x00asm\x01\x00\x00\x00"
            launched = client.workflows.launch(wasm_bytes, name="demo.wasm")
            self.assertEqual(launched.id, "wf-py-1")
            listed = client.workflows.list()
            self.assertEqual(len(listed), 1)
            seen: list[str] = []
            watched = client.workflows.watch("wf-py-1", on_event=lambda ev: seen.append(ev.event))
            self.assertEqual(watched.status, "succeeded")
            self.assertEqual(seen, ["progress", "done"])
            out_bytes = client.workflows.download_output("wf-py-1", "final")
            self.assertEqual(out_bytes, b"PY_WORKFLOW_BYTES")
            canceled = client.workflows.cancel("wf-py-1")
            self.assertEqual(canceled.status, "canceled")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
