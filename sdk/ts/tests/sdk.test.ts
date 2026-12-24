import assert from "node:assert/strict";
import test from "node:test";
import { extractStructuredJson } from "../src/types.ts";

test("decoded LLM JSON strings stay strings", () => {
  assert.equal(extractStructuredJson({ texts: ['"42"'], json: "42" }), "42");
});

import {
  ASYNC_DISPOSE,
  ArtifactRef,
  CozyClient,
  MODEL_TARGETS,
  ScopedArtifact,
} from "../src/index.ts";

const ASKED = "```json\n{\"passed\": true, \"score\": 9.2, \"feedback\": \"clean\"}\n```";

test("ScopedArtifact disposes early on normal exit and throw, suppressed by persist/takeHandle", async () => {
  const released: string[] = [];
  const releaseFn = async (ref: ArtifactRef) => {
    released.push(ref.leaseId ?? ref.ref);
  };

  {
    await using art = new ScopedArtifact(
      ArtifactRef.fromSha256("aaaa", { leaseId: "lease-normal" }),
      { releaseFn },
    );
    assert.equal(art.id, "artifact:sha256:aaaa");
    assert.equal(art.isPersisted, false);
  }
  assert.deepEqual(released, ["lease-normal"]);

  await assert.rejects(async () => {
    await using _art = new ScopedArtifact(
      ArtifactRef.fromSha256("bbbb", { leaseId: "lease-throw" }),
      { releaseFn },
    );
    throw new Error("boom");
  }, /boom/);
  assert.deepEqual(released, ["lease-normal", "lease-throw"]);

  {
    await using persisted = new ScopedArtifact(
      ArtifactRef.fromSha256("cccc", { leaseId: "lease-persisted" }),
      { releaseFn },
    );
    persisted.persist();
    assert.equal(persisted.isPersisted, true);
  }
  assert.deepEqual(released, ["lease-normal", "lease-throw"]);

  let taken: ArtifactRef;
  {
    await using art = new ScopedArtifact(
      ArtifactRef.fromSha256("dddd", { leaseId: "lease-taken" }),
      { releaseFn },
    );
    taken = art.takeHandle();
  }
  assert.equal(taken.ref, "artifact:sha256:dddd");
  assert.deepEqual(released, ["lease-normal", "lease-throw"]);
});

test("CozyClient joinAll, memo, askJson, typed models, RAII release, and unified /v1/runs runWasm", async () => {
  const releasedRefs: string[] = [];
  const submittedBodies: Array<Record<string, unknown>> = [];
  let inFlight = 0;
  let maxInFlight = 0;
  let runSeq = 0;

  const mockFetch: typeof globalThis.fetch = async (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.toString());
    const method = init?.method ?? "GET";
    const bodyText = typeof init?.body === "string" ? init.body : "";
    const parsed = bodyText ? (JSON.parse(bodyText) as Record<string, unknown>) : {};

    if (method === "POST" && url.pathname === "/v1/projects/proj-1/runs/submit") {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      submittedBodies.push(parsed);
      runSeq += 1;
      const myRun = runSeq;
      const target = String(parsed.target ?? "");
      const runInput = (parsed.input ?? {}) as Record<string, unknown>;
      if (target === "flux.3-klein/image") {
        await new Promise((r) => setTimeout(r, 25));
      }
      inFlight -= 1;

      if (target === "qwen3.5/ask") {
        return new Response(
          JSON.stringify({
            run: {
              id: `run-${myRun}`,
              status: "in_progress",
              target,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      const seed = Number(runInput.seed ?? myRun);
      return new Response(
        JSON.stringify({
          run: {
            id: `run-${myRun}`,
            status: "completed",
            target,
            machine: "local",
            result: { seed },
            output: [
              {
                id: `out-${myRun}`,
                name: "image",
                index: 0,
                rev: 1,
                length: 12,
                media_type: "image/png",
                status: "ready",
                artifact: `artifact:sha256:seed${seed}`,
                lease_id: `lease-seed-${seed}`,
              },
            ],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    if (method === "GET" && /^\/v1\/projects\/proj-1\/runs\/[^/]+\/events$/.test(url.pathname)) {
      const said = (attempt: number, delta: string) => ({
        type: "output_text.delta",
        attempt,
        output_index: 0,
        item_id: "texts/1",
        delta,
        byte_offset: 0,
      });
      const run = { id: url.pathname.split("/")[5], status: "completed", target: "qwen3.5/ask", result: { texts: [ASKED] } };
      // The run starts over partway, and what the second attempt said comes again, as to a client that reconnects.
      const events = [
        said(1, "It isn't"),
        said(2, ASKED.slice(0, 12)),
        said(2, ASKED),
        { type: "run.completed", sequence_number: 1, run },
      ];
      return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    }

    if (method === "POST" && url.pathname === "/v1/artifacts/release") {
      releasedRefs.push(String(parsed.reference ?? ""));
      return new Response(JSON.stringify({ released: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (
      method === "POST" &&
      url.pathname === "/v1/project-files/held" &&
      url.searchParams.get("project") === "proj-1"
    ) {
      return new Response(JSON.stringify({ held: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    const decodedPath = decodeURIComponent(url.pathname);
    if (
      method === "PUT" &&
      decodedPath.startsWith("/v1/project-files/sha256:") &&
      url.searchParams.get("project") === "proj-1"
    ) {
      const digest = decodedPath.split("/").pop() ?? "";
      const rawBytes = init?.body instanceof Uint8Array ? init.body.byteLength : 0;
      const contentType = new Headers(init?.headers).get("content-type") ?? "application/octet-stream";
      return new Response(
        JSON.stringify({ digest, length: rawBytes, media_type: contentType }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    return new Response("not found", { status: 404 });
  };

  const client = new CozyClient({
    baseUrl: "http://127.0.0.1:9999",
    project: "proj-1",
    fetch: mockFetch,
  });

  // 1. memo computes once and caches
  let computeCount = 0;
  const p1 = await client.memo("rewrite:1", async () => {
    computeCount += 1;
    return "expanded prompt";
  });
  const p2 = await client.memo("rewrite:1", async () => {
    computeCount += 1;
    return "never runs";
  });
  assert.equal(p1, "expanded prompt");
  assert.equal(p2, "expanded prompt");
  assert.equal(computeCount, 1);

  // 2. joinAll runs typed flux.3-klein/image calls concurrently and preserves order
  const runs = await client.joinAll([
    () => client.models.flux_3_klein.image({ prompt: p1, seed: 101 }),
    () => client.models.flux_3_klein.image({ prompt: p1, seed: 102 }),
    () => client.models.flux_3_klein.image({ prompt: p1, seed: 103 }),
  ]);
  assert.equal(runs.length, 3);
  assert.ok(maxInFlight >= 2, `expected concurrent joinAll, saw maxInFlight=${maxInFlight}`);
  assert.equal((runs[0].result as { seed: number }).seed, 101);
  assert.equal((runs[1].result as { seed: number }).seed, 102);
  assert.equal((runs[2].result as { seed: number }).seed, 103);

  // 3. Zero `stays` ever sent on the wire
  for (const body of submittedBodies) {
    assert.equal("stays" in body, false);
  }

  // 4. askJson decodes fenced JSON cleanly and accepts ScopedArtifact directly
  const verdict = await client.askJson<{ passed: boolean; score: number; feedback: string }>({
    prompt: "Grade candidate",
    images: [runs[0].artifact],
  });
  assert.deepEqual(verdict, { passed: true, score: 9.2, feedback: "clean" });
  const asked = await client.run("qwen3.5/ask", { input: { prompt: "Grade it" } });
  assert.equal(asked.streamedText, ASKED);

  // 5. Typed upscale_models consumes ScopedArtifact and disposes cleanly
  assert.equal(MODEL_TARGETS.upscale_models.upscale_image, "upscale-models/upscale_image");
  {
    await using upscaled = (
      await client.models.upscale_models.upscale_image({
        image: runs[0].artifact,
        resolution: "2160p",
      })
    ).artifact;
    upscaled.persist();
  }
  await runs[1][ASYNC_DISPOSE]();
  await runs[2][ASYNC_DISPOSE]();
  assert.deepEqual(releasedRefs, ["lease-seed-102", "lease-seed-103"]);

  // 6. Unified /v1/runs runWasm rejects raw non-WASM and uploads .wasm + tree manifest to /v1/runs
  await assert.rejects(
    () => client.runWasm({ wasm: new TextEncoder().encode("#!/usr/bin/env python3\n") }),
    /WebAssembly magic header/,
  );
  const wasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const wasmRun = await client.runWasm({
    wasm,
    name: "demo.wasm",
    input: { prompt: "hello" },
  });
  assert.equal(wasmRun.run.status, "completed");
  const lastSubmitted = submittedBodies[submittedBodies.length - 1];
  assert.equal(lastSubmitted.target, "run");
  assert.equal((lastSubmitted.code as { at?: string } | undefined)?.at, "demo.wasm");
});

test("runWasm auto-discovers project before uploading blobs and preserves mixed-case entrypoints", async () => {
  const uploadedPaths: string[] = [];
  const submittedBodies: Array<Record<string, unknown>> = [];

  const mockFetch: typeof globalThis.fetch = async (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.toString());
    const method = init?.method ?? "GET";
    const bodyText = typeof init?.body === "string" ? init.body : "";
    const parsed = bodyText ? (JSON.parse(bodyText) as Record<string, unknown>) : {};

    if (method === "GET" && url.pathname === "/v1/projects") {
      return new Response(JSON.stringify({ projects: [{ id: "proj-private-auto" }] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (method === "POST" && url.pathname === "/v1/project-files/held") {
      assert.equal(url.searchParams.get("project"), "proj-private-auto");
      return new Response(JSON.stringify({ held: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    const decodedPath = decodeURIComponent(url.pathname);
    if (method === "PUT") {
      uploadedPaths.push(`${decodedPath}${url.search}`);
      assert.ok(
        decodedPath.startsWith("/v1/project-files/sha256:"),
        `expected project-scoped upload, got ${decodedPath}`,
      );
      assert.equal(url.searchParams.get("project"), "proj-private-auto");
      const digest = decodedPath.split("/").pop() ?? "";
      return new Response(JSON.stringify({ digest, length: 8, media_type: "application/wasm" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (method === "POST" && url.pathname === "/v1/projects/proj-private-auto/runs/submit") {
      submittedBodies.push(parsed);
      return new Response(
        JSON.stringify({
          run: {
            id: "run-auto-1",
            status: "completed",
            target: String(parsed.target ?? ""),
            result: { ok: true },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(`unexpected ${method} ${url.pathname}`, { status: 404 });
  };

  // Note: NO explicit `project` configured; must auto-discover BEFORE uploading `.wasm` blobs.
  const client = new CozyClient({
    baseUrl: "http://127.0.0.1:9999",
    fetch: mockFetch,
  });
  const wasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const res = await client.runWasm({
    wasm,
    name: "hero.wasm",
    entrypoint: "heroShot",
    input: { concept: "studio watch" },
  });
  assert.equal(res.run.status, "completed");
  assert.equal(uploadedPaths.length, 2, "must upload both .wasm and tree manifest to project store");
  assert.equal(submittedBodies.length, 1);
  assert.equal(
    submittedBodies[0].target,
    "heroShot",
    "mixed-case .wasm entrypoint must not be lowercased",
  );
});
