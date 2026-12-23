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

test("CozyClient joinAll, memo, askJson, typed models, RAII release, and /v1/workflows", async () => {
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

    if (method === "POST" && url.pathname === "/v1/workflows") {
      return new Response(
        JSON.stringify({
          id: "wf-ts-1",
          name: parsed.name ?? "demo.wasm",
          status: "running",
          wasm_sha256: parsed.wasm_sha256 ?? "a".repeat(64),
          started_at_ms: 1000,
          machine: "local",
          outputs: [{ name: "final", artifact_ref: "attempt:r1/image/0" }],
        }),
        { status: 201, headers: { "Content-Type": "application/json" } },
      );
    }

    if (method === "GET" && url.pathname === "/v1/workflows") {
      return new Response(
        JSON.stringify({
          workflows: [
            {
              id: "wf-ts-1",
              status: "succeeded",
              wasm_sha256: "a".repeat(64),
              started_at_ms: 1000,
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    if (method === "GET" && url.pathname === "/v1/workflows/wf-ts-1") {
      const accept = new Headers(init?.headers).get("accept") ?? "";
      if (accept.includes("text/event-stream")) {
        const sse =
          `id: 1\ndata: ${JSON.stringify({ seq: 1, at_ms: 1001, event: "progress", stage: "gen", fraction: 0.5 })}\n\n` +
          `id: 2\ndata: ${JSON.stringify({ seq: 2, at_ms: 1002, event: "done", state: { id: "wf-ts-1", status: "succeeded", wasm_sha256: "a".repeat(64), started_at_ms: 1000 } })}\n\n`;
        return new Response(sse, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      return new Response(
        JSON.stringify({
          id: "wf-ts-1",
          status: "succeeded",
          wasm_sha256: "a".repeat(64),
          started_at_ms: 1000,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    if (method === "GET" && url.pathname === "/v1/workflows/wf-ts-1/outputs/final") {
      return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
    }

    if (method === "DELETE" && url.pathname === "/v1/workflows/wf-ts-1") {
      return new Response(
        JSON.stringify({
          id: "wf-ts-1",
          status: "canceled",
          wasm_sha256: "a".repeat(64),
          started_at_ms: 1000,
        }),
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

  // 6. /v1/workflows client rejects raw non-WASM and handles launch/list/watch/output/cancel
  await assert.rejects(
    () => client.workflows.launch({ wasm: new TextEncoder().encode("#!/usr/bin/env python3\n") }),
    /WebAssembly magic header/,
  );
  const wasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const launched = await client.workflows.launch({ wasm, name: "demo.wasm" });
  assert.equal(launched.id, "wf-ts-1");
  const listed = await client.workflows.list();
  assert.equal(listed.length, 1);
  const events: string[] = [];
  const watched = await client.workflows.watch("wf-ts-1", {
    onEvent: (ev) => events.push(ev.event),
  });
  assert.equal(watched.status, "succeeded");
  assert.deepEqual(events, ["progress", "done"]);
  const outBytes = await client.workflows.downloadOutput("wf-ts-1", "final");
  assert.deepEqual(Array.from(outBytes), [1, 2, 3, 4]);
  const canceled = await client.workflows.cancel("wf-ts-1");
  assert.equal(canceled.status, "canceled");
});
