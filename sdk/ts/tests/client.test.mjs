import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";

import {
  ArtifactRef,
  CozyAuthError,
  CozyClient,
  CozyError,
  CozyRunCanceledError,
  CozyRunFailedError,
  CozyUnavailableError,
  configure,
  discover,
  fromFile,
  guide,
  normalizeBaseUrl,
  normalizeTarget,
  prefetch,
  release,
  resetDefaultClient,
  rewrite,
  route,
  routing,
  run,
} from "../src/index.ts";

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

function sendJson(res, status, payload) {
  const raw = Buffer.from(JSON.stringify(payload), "utf8");
  res.writeHead(status, {
    "Content-Type": "application/json",
    "Content-Length": String(raw.length),
  });
  res.end(raw);
}

function sendError(res, status, kind, code, message, extra = {}) {
  sendJson(res, status, { error: { kind, code, message, ...extra } });
}

async function startMockHub() {
  const state = { requests: [] };
  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    state.requests.push({
      method: req.method,
      path: url.pathname + url.search,
      headers: req.headers,
    });

    if (req.method === "GET" && url.pathname === "/v1/guides") {
      const lineage = url.searchParams.get("lineage") ?? "";
      const allGuides = [
        {
          lineage: "qwen-image-2",
          family: "qwen-image-2",
          summary: "Natural-language photographic generation and typography.",
          capabilities: ["t2i", "edit", "typography"],
          styles: ["realistic", "cinematic"],
          prompting: {
            dialect: "natural",
            rules: "Describe subject, framing, lighting, and lens clearly.",
            supports_negative_prompt: false,
            avoid: ["quality tag spam"],
          },
          recommended: {
            cfg: 4.0,
            steps: 28,
            megapixels: 1.0,
            aspect_ratios: ["16:9", "1:1"],
          },
        },
      ];
      const guides = lineage && lineage !== "qwen-image-2" ? [] : allGuides;
      sendJson(res, 200, { schema: "cozy.lineage.guides/1", version: 1, guides });
      return;
    }

    if (req.method === "GET" && url.pathname === "/v1/discover") {
      const q = url.searchParams.get("q") ?? "";
      const limit = Number.parseInt(url.searchParams.get("limit") ?? "20", 10);
      sendJson(res, 200, {
        models: [
          {
            org: "cozy",
            name: "cinematic-lighting-lora",
            model: "cozy/cinematic-lighting-lora",
            kind: "lora",
            family: "qwen-image-2",
            lineage: "qwen-image-2",
            summary: "Dramatic golden-hour rim lighting.",
            capabilities: ["t2i"],
            styles: ["cinematic"],
            triggers: ["golden rim light"],
            strength: 0.75,
            score: 0.94,
          },
        ],
        total: 1,
        limit,
        query: q,
      });
      return;
    }

    if (req.method === "GET" && url.pathname === "/v1/routing") {
      sendJson(res, 200, {
        scores: [
          {
            capability: url.searchParams.get("capability") ?? "t2i",
            style: url.searchParams.get("style") ?? "realistic",
            model_ref: "cozy/qwen-image-2-pro",
            tool: "qwen-image-2/image",
            lineage: "qwen-image-2",
            score: 0.97,
            min_vram_gb: 16,
          },
        ],
        total: 1,
        limit: Number.parseInt(url.searchParams.get("limit") ?? "10", 10),
      });
      return;
    }

    sendError(res, 404, "not_found", "unknown_route", `No ${req.method} ${url.pathname}`);
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  return {
    server,
    state,
    baseUrl: `http://127.0.0.1:${address.port}`,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

async function startMockCalcifer(expectedToken = "ts-test-bearer-token") {
  const state = {
    expectedToken,
    requests: [],
    uploadedFiles: new Map(),
    projects: [
      {
        id: "proj-default",
        name: "Default Project",
        path: "/tmp/cozy-default",
        code: "DEF",
        key: "DEF",
        busy: false,
        used_at_ms: 1700000000000,
      },
    ],
    runs: new Map(),
    runEvents: new Map(),
    outputs: new Map(),
    released: [],
    upcoming: null,
    dropFirstStreamFor: new Set(),
    malformedSseFor: new Set(),
    prepareRemainingByKey: new Map(),
    rewriteMode: "sse",
    runCounter: 0,
  };

  const server = http.createServer(async (req, res) => {
    const body = await readBody(req);
    const url = new URL(req.url ?? "/", "http://127.0.0.1");
    state.requests.push({
      method: req.method,
      path: url.pathname + url.search,
      headers: req.headers,
      body,
    });

    if (req.headers.authorization !== `Bearer ${state.expectedToken}`) {
      sendError(
        res,
        401,
        "credential",
        "unauthenticated",
        "Missing or invalid Calcifer bearer token.",
        { remedy: "Check calcifer.lock.holder or COZY_API_TOKEN." },
      );
      return;
    }

    const pathname = url.pathname;

    if (req.method === "GET" && pathname === "/v1/status") {
      sendJson(res, 200, { version: "0.29.0", os: "linux", local_usable: true });
      return;
    }

    if (req.method === "GET" && pathname === "/v1/projects") {
      const limit = Number.parseInt(url.searchParams.get("limit") ?? "50", 10) || 50;
      const slice = state.projects.slice(0, limit);
      sendJson(res, 200, {
        projects: slice,
        older: Math.max(0, state.projects.length - slice.length),
      });
      return;
    }

    if (req.method === "GET" && pathname.endsWith("/events")) {
      const parts = pathname.replace(/^\/|\/$/g, "").split("/");
      const runId = parts[parts.length - 2];
      const events = state.runEvents.get(runId);
      if (!events) {
        sendError(res, 404, "not_found", "run_not_found", `No run ${runId}.`);
        return;
      }
      let startingAfter = Number.parseInt(url.searchParams.get("starting_after") ?? "0", 10) || 0;
      const lastId = Number.parseInt(String(req.headers["last-event-id"] ?? "0"), 10) || 0;
      startingAfter = Math.max(startingAfter, lastId);

      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        Connection: "close",
      });
      res.write(": keepalive\n\n");

      if (state.malformedSseFor.has(runId)) {
        res.write("data: {not-json\n\n");
        res.end();
        return;
      }

      const dropEarly = state.dropFirstStreamFor.has(runId);
      if (dropEarly) {
        state.dropFirstStreamFor.delete(runId);
      }

      let sent = 0;
      for (const [seq, payload] of events) {
        if (seq !== null && seq <= startingAfter) {
          continue;
        }
        const lines = [];
        if (seq !== null) {
          lines.push(`id: ${seq}`);
        }
        lines.push(`data: ${JSON.stringify(payload)}`);
        res.write(`${lines.join("\n")}\n\n`);
        sent += 1;
        if (dropEarly && sent >= 2) {
          break;
        }
      }
      res.end();
      return;
    }

    if (
      req.method === "POST" &&
      (pathname === "/v1/files/held" || pathname === "/v1/project-files/held")
    ) {
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      const digests = Array.isArray(data.digests) ? data.digests : [];
      const held = digests.map((digest) => {
        const stored = state.uploadedFiles.get(digest);
        return { digest, ranges: stored ? [[0, stored.length]] : [] };
      });
      sendJson(res, 200, { held });
      return;
    }

    if (req.method === "GET" && pathname.includes("/outputs/")) {
      const parts = pathname.replace(/^\/|\/$/g, "").split("/");
      const outName = decodeURIComponent(parts[parts.length - 1]);
      const runId = parts[parts.length - 3];
      const idx = Number.parseInt(url.searchParams.get("index") ?? "0", 10) || 0;
      const blob = state.outputs.get(`${runId}:${outName}:${idx}`);
      if (!blob) {
        sendError(res, 404, "not_found", "output_not_found", "Missing output.");
        return;
      }
      const rangeHeader = req.headers.range;
      if (typeof rangeHeader === "string") {
        const match = /^bytes=(\d+)-(\d+)$/i.exec(rangeHeader.trim());
        if (match) {
          const start = Number.parseInt(match[1], 10);
          const end = Math.min(blob.length - 1, Number.parseInt(match[2], 10));
          const slice = blob.subarray(start, end + 1);
          res.writeHead(206, {
            "Content-Type": "image/png",
            "Content-Length": String(slice.length),
            "Content-Range": `bytes ${start}-${end}/${blob.length}`,
          });
          res.end(slice);
          return;
        }
      }
      res.writeHead(200, {
        "Content-Type": "image/png",
        "Content-Length": String(blob.length),
      });
      res.end(blob);
      return;
    }

    if (req.method === "GET" && pathname.includes("/runs/")) {
      const runId = pathname.replace(/^\/|\/$/g, "").split("/").pop();
      const record = state.runs.get(runId);
      if (!record) {
        sendError(res, 404, "not_found", "run_not_found", `No run ${runId}.`);
        return;
      }
      sendJson(res, 200, record);
      return;
    }

    if (
      req.method === "PUT" &&
      (pathname.startsWith("/v1/files/") || pathname.startsWith("/v1/project-files/"))
    ) {
      const digest = decodeURIComponent(pathname.split("/").pop() ?? "");
      const computed = `sha256:${sha256Hex(body)}`;
      if (digest !== computed) {
        sendError(res, 400, "validation", "file_digest_mismatch", "Digest mismatch.");
        return;
      }
      state.uploadedFiles.set(digest, body);
      sendJson(res, 201, {
        digest,
        length: body.length,
        media_type: req.headers["content-type"] ?? "application/octet-stream",
      });
      return;
    }

    if (req.method === "PUT" && pathname === "/v1/upcoming") {
      state.upcoming = JSON.parse(body.toString("utf8"));
      const queued = Array.isArray(state.upcoming?.models) ? state.upcoming.models : [];
      sendJson(res, 200, {
        machine: state.upcoming?.on ?? "gpu-box-1",
        queued,
      });
      return;
    }

    if (req.method === "POST" && pathname === "/v1/artifacts/release") {
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      state.released.push(data);
      const ref = String(data.reference ?? "");
      const machine = String(data.machine ?? "gpu-box-1");
      const leaseId = ref.startsWith("lease-") ? ref : `lease-${state.released.length}`;
      const lease = {
        lease_id: leaseId,
        machine,
        ...(ref.startsWith("artifact:") ? { artifact: ref } : {}),
      };
      sendJson(res, 200, { released: [lease] });
      return;
    }

    if (req.method === "POST" && pathname === "/v1/projects") {
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      const projPath = String(data.path ?? "");
      if (state.projects.some((p) => p.path === projPath)) {
        sendError(res, 409, "conflict", "project_exists", `${projPath} is already a project.`);
        return;
      }
      const entry = {
        id: `proj-${state.projects.length + 1}`,
        name: path.basename(projPath),
        path: projPath,
        code: "NEW",
        key: "NEW",
        busy: false,
        used_at_ms: 1700000001000,
      };
      state.projects.unshift(entry);
      sendJson(res, 201, entry);
      return;
    }

    if (req.method === "POST" && pathname === "/v1/prompts/route") {
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      sendJson(res, 200, {
        model: "qwen-image-2/image",
        tool: "qwen-image-2/image",
        model_key: "qwen-image-2/image",
        checkpoint: "cozy/qwen-image-2-pro",
        loras: [
          { model: "cozy/cinematic-lighting-lora", strength: 0.7, triggers: ["rim light"] },
        ],
        params: { aspect_ratio: "16:9", steps: 28 },
        positive_prompt: `Cinematic 35mm shot: ${data.prompt ?? ""}`,
        negative_prompt: null,
        rationale: "Top photorealistic T2I benchmark score.",
        router_model: "qwen4-35b",
        warnings: [],
      });
      return;
    }

    // Live Calcifer ONLY serves project-scoped rewrite at POST /v1/projects/{id}/rewrite.
    if (req.method === "POST" && pathname.startsWith("/v1/projects/") && pathname.endsWith("/rewrite")) {
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      const prompt = String(data.prompt ?? "");
      if (state.rewriteMode === "bad_sse") {
        res.writeHead(200, { "Content-Type": "text/event-stream", Connection: "close" });
        res.write("event: delta\ndata: {broken-json\n\n");
        res.end();
        return;
      }
      if (state.rewriteMode === "json") {
        sendJson(res, 200, {
          prompt: `Expanded: ${prompt}`,
          negative_prompt: "blurry, deformed",
          profile: "qwen-image-2",
          profile_label: "Qwen Image 2",
          model_key: "qwen-image-2/image",
          supports_negative: true,
          warnings: [],
        });
        return;
      }

      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        Connection: "close",
      });
      const frames = [
        ["delta", { delta: "Expanded: " }],
        ["delta", { delta: prompt }],
        [
          "done",
          {
            text: `Expanded: ${prompt}`,
            prompt: `Expanded: ${prompt}`,
            negative_prompt: null,
            profile: "qwen-image-2",
            profile_label: "Qwen Image 2",
            model_key: "qwen-image-2/image",
            supports_negative: false,
            warnings: [],
          },
        ],
      ];
      for (const [evName, payload] of frames) {
        res.write(`event: ${evName}\ndata: ${JSON.stringify(payload)}\n\n`);
      }
      res.end();
      return;
    }

    if (req.method === "POST" && pathname.endsWith("/cancel")) {
      const parts = pathname.replace(/^\/|\/$/g, "").split("/");
      const runId = parts[parts.length - 2];
      const existing = state.runs.get(runId);
      if (!existing) {
        sendError(res, 404, "not_found", "run_not_found", `No run ${runId}.`);
        return;
      }
      const updated = { ...existing, status: "canceled", cancel_requested: true };
      state.runs.set(runId, updated);
      sendJson(res, 202, updated);
      return;
    }

    if (
      req.method === "POST" &&
      (pathname === "/v1/runs" || (pathname.startsWith("/v1/projects/") && pathname.endsWith("/runs/submit")))
    ) {
      const idemKey = String(req.headers["idempotency-key"] ?? "");
      if (!idemKey) {
        sendError(
          res,
          400,
          "usage",
          "idempotency_key_required",
          "This request needs an Idempotency-Key header.",
        );
        return;
      }
      const data = body.length > 0 ? JSON.parse(body.toString("utf8")) : {};
      const target = String(data.target ?? "");
      if (pathname === "/v1/runs" && data.warm === undefined && !target.startsWith("cozy/")) {
        sendError(
          res,
          400,
          "usage",
          "not_in_a_project",
          "Runs belong to a project. Submit via /v1/projects/{id}/runs/submit.",
        );
        return;
      }
      if (target === "unavailable/service") {
        sendError(res, 503, "unavailable", "calcifer_stopping", "Cozy is stopping.", {
          remedy: "Try again once it's back.",
          retry_after_s: 5,
        });
        return;
      }

      const remainingPrepares = state.prepareRemainingByKey.get(idemKey) ?? 0;
      if (remainingPrepares > 0) {
        state.prepareRemainingByKey.set(idemKey, remainingPrepares - 1);
        state.runCounter += 1;
        const prepId = `run_${String(state.runCounter).padStart(4, "0")}`;
        const prepRun = {
          id: prepId,
          number: 0,
          kind: "here",
          target: "cozy/install",
          hub: "https://tensorhub.com",
          machine: "gpu-box-1",
          status: "queued",
          output: [],
          created_at_ms: 1700000000000,
        };
        const prepDone = { ...prepRun, status: "completed" };
        state.runs.set(prepId, prepDone);
        state.runEvents.set(prepId, [
          [1, { type: "run.created", sequence_number: 1, run: prepRun }],
          [2, { type: "run.completed", sequence_number: 2, run: prepDone }],
        ]);
        sendJson(res, 202, {
          run: prepRun,
          replay: false,
          notes: [{ level: "info", message: "installing package before running" }],
          preparing: true,
        });
        return;
      }

      state.runCounter += 1;
      const runId = `run_${String(state.runCounter).padStart(4, "0")}`;
      const staysFlag = Boolean(data.stays);
      const inp = data.input && typeof data.input === "object" ? data.input : {};

      const createdRun = {
        id: runId,
        number: state.runCounter,
        kind: data.warm ? "warm" : "call",
        target,
        hub: "https://tensorhub.com",
        machine: "gpu-box-1",
        status: "queued",
        output: [],
        created_at_ms: 1700000000000,
      };
      state.runs.set(runId, createdRun);

      if (target === "broken/fail") {
        const failedRun = {
          ...createdRun,
          status: "failed",
          reason: {
            code: "cuda_oom",
            message: "CUDA out of memory while allocating tensor.",
            remedy: "Lower resolution or run on a larger GPU.",
            traceback: "Traceback: line 42",
          },
        };
        state.runs.set(runId, failedRun);
        state.runEvents.set(runId, [
          [1, { type: "run.created", sequence_number: 1, run: createdRun }],
          [2, { type: "run.failed", sequence_number: 2, run: failedRun }],
        ]);
      } else if (target === "broken/cancel") {
        const canceledRun = {
          ...createdRun,
          status: "canceled",
          cancel_requested: true,
        };
        state.runs.set(runId, canceledRun);
        state.runEvents.set(runId, [
          [1, { type: "run.created", sequence_number: 1, run: createdRun }],
          [2, { type: "run.canceled", sequence_number: 2, run: canceledRun }],
        ]);
      } else if (target === "qwen4/ask") {
        let textOut;
        if (inp.bad_json === true) {
          textOut = "not valid json at all";
        } else if (inp.fenced_json === true) {
          textOut = '```json\n{"passed": true, "score": 9.5, "feedback": "sharp focus"}\n```';
        } else {
          textOut = JSON.stringify({ passed: true, score: 9.2, feedback: "great framing" });
        }
        const completedRun = {
          ...createdRun,
          status: "completed",
          result: { text: textOut },
        };
        state.runs.set(runId, completedRun);
        state.runEvents.set(runId, [
          [1, { type: "run.created", sequence_number: 1, run: createdRun }],
          [null, { type: "output_text.delta", output_index: 0, item_id: "text", delta: textOut.slice(0, 10) }],
          [null, { type: "output_text.delta", output_index: 0, item_id: "text", delta: textOut.slice(10) }],
          [2, { type: "run.completed", sequence_number: 2, run: completedRun }],
        ]);
      } else {
        const fakePng = Buffer.from(`\x89PNG\r\n\x1a\nfake-image-bytes-${runId}`, "latin1");
        const digest = `sha256:${sha256Hex(fakePng)}`;
        state.outputs.set(`${runId}:image:0`, fakePng);
        const item = {
          id: "1/image",
          name: "image",
          index: 0,
          rev: 1,
          length: fakePng.length,
          media_type: "image/png",
          status: "completed",
          sha256: digest,
          stays: staysFlag,
          width: 1024,
          height: 576,
          ...(staysFlag
            ? {
                artifact: `artifact:${digest}`,
                run_ref: `run:${runId}/image`,
                lease_id: `lease-${runId}`,
                lease_expires_at_ms: 1700003600000,
              }
            : { url: `/v1/runs/${runId}/outputs/image` }),
        };
        const inProgress = { ...createdRun, status: "in_progress" };
        const completedRun = {
          ...createdRun,
          status: "completed",
          output: [item],
          result: { image: digest },
        };
        state.runs.set(runId, completedRun);
        const events = [
          [1, { type: "run.created", sequence_number: 1, run: createdRun }],
          [2, { type: "run.in_progress", sequence_number: 2, run: inProgress }],
          [null, { type: "run.progress", progress: { stage: "denoise", completed: 14, total: 28, fraction: 0.5 } }],
          [3, { type: "output_item.done", sequence_number: 3, output_index: 0, item }],
          [4, { type: "run.completed", sequence_number: 4, run: completedRun }],
        ];
        if (!staysFlag) {
          events.push([5, { type: "output_item.landed", sequence_number: 5, output_index: 0, item }]);
        }
        state.runEvents.set(runId, events);
      }

      sendJson(res, 202, {
        run: createdRun,
        replay: false,
        notes: [{ level: "info", message: "placed on gpu-box-1" }],
        preparing: false,
      });
      return;
    }

    sendError(res, 404, "not_found", "unknown_route", `No ${req.method} ${pathname}`);
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const baseUrl = `http://127.0.0.1:${address.port}`;
  return {
    server,
    state,
    baseUrl,
    port: address.port,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

describe("@cozy-creator/sdk", () => {
  let mock;
  let hubMock;

  beforeEach(async () => {
    resetDefaultClient();
    mock = await startMockCalcifer();
    hubMock = await startMockHub();
  });

  afterEach(async () => {
    resetDefaultClient();
    await mock.close();
    await hubMock.close();
  });

  function makeClient(extra = {}) {
    return new CozyClient({
      baseUrl: mock.baseUrl,
      token: mock.state.expectedToken,
      hubUrl: hubMock.baseUrl,
      project: "proj-default",
      ...extra,
    });
  }

  it("normalizes canonical targets and enforces http(s) URL schemes", () => {
    assert.equal(normalizeTarget("qwen-image-2/image"), "qwen-image-2/image");
    assert.equal(normalizeTarget("_/Qwen-Image-2/image"), "qwen-image-2/image");
    assert.equal(normalizeTarget("Acme/Upscaler/upscale@1.2.0"), "acme/upscaler/upscale@1.2.0");
    assert.equal(normalizeTarget("qwen4/ask@latest"), "qwen4/ask");
    assert.equal(normalizeTarget("./workflow.ts"), "./workflow.ts");
    assert.throws(
      () => normalizeTarget("a/b/c/d"),
      (err) => err instanceof CozyError && err.code === "target_malformed",
    );

    for (const badUrl of ["file:///etc/passwd", "javascript:alert(1)", "ftp://example.com"]) {
      assert.throws(
        () => normalizeBaseUrl(badUrl, false),
        (err) => err instanceof CozyError && err.code === "invalid_url",
      );
      assert.throws(
        () => normalizeBaseUrl(badUrl, true),
        (err) => err instanceof CozyError && err.code === "invalid_url",
      );
      assert.throws(
        () => new CozyClient({ baseUrl: badUrl, token: "x" }),
        (err) => err instanceof CozyError && err.code === "invalid_url",
      );
      assert.throws(
        () => new CozyClient({ baseUrl: mock.baseUrl, token: "x", hubUrl: badUrl }),
        (err) => err instanceof CozyError && err.code === "invalid_url",
      );
    }
  });

  it("auto-discovers calcifer.lock.holder and respects COZY_API_URL/COZY_API_TOKEN env overrides", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-sdk-"));
    const holderPath = path.join(tmpDir, "calcifer.lock.holder");
    await fs.writeFile(
      holderPath,
      `${JSON.stringify({
        address: `127.0.0.1:${mock.port}`,
        token: mock.state.expectedToken,
        pid: 4242,
        version: "0.29.0",
        started_at_ms: 1700000000000,
      })}\n`,
      "utf8",
    );

    const prevUrl = process.env.COZY_API_URL;
    const prevTok = process.env.COZY_API_TOKEN;
    delete process.env.COZY_API_URL;
    delete process.env.COZY_API_TOKEN;

    try {
      const holderClient = new CozyClient({ holderPath, hubUrl: hubMock.baseUrl });
      const status = await holderClient.status();
      assert.equal(status.version, "0.29.0");

      process.env.COZY_API_URL = mock.baseUrl;
      process.env.COZY_API_TOKEN = mock.state.expectedToken;
      const envClient = new CozyClient({ hubUrl: hubMock.baseUrl });
      const envStatus = await envClient.status();
      assert.equal(envStatus.os, "linux");

      delete process.env.COZY_API_URL;
      delete process.env.COZY_API_TOKEN;
      const missingClient = new CozyClient({ holderPath: path.join(tmpDir, "missing.holder") });
      await assert.rejects(() => missingClient.status(), CozyUnavailableError);
    } finally {
      if (prevUrl !== undefined) process.env.COZY_API_URL = prevUrl;
      else delete process.env.COZY_API_URL;
      if (prevTok !== undefined) process.env.COZY_API_TOKEN = prevTok;
      else delete process.env.COZY_API_TOKEN;
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it("probes XDG_RUNTIME_DIR/cozy, <home>/run, and legacy <home>/calcifer for calcifer.lock.holder", async () => {
    const { defaultHolderPath } = await import("../src/runtime.ts");
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-holder-"));
    const prevCozyHome = process.env.COZY_HOME;
    const prevXdg = process.env.XDG_RUNTIME_DIR;
    try {
      const cozyHome = path.join(tmpDir, "sandbox");
      const xdgDir = path.join(tmpDir, "xdg");
      process.env.COZY_HOME = cozyHome;
      process.env.XDG_RUNTIME_DIR = xdgDir;

      const legacy = path.join(cozyHome, "calcifer", "calcifer.lock.holder");
      await fs.mkdir(path.dirname(legacy), { recursive: true });
      await fs.writeFile(legacy, "{}", "utf8");
      assert.equal(await defaultHolderPath(), legacy);

      const primary = path.join(cozyHome, "run", "calcifer.lock.holder");
      await fs.mkdir(path.dirname(primary), { recursive: true });
      await fs.writeFile(primary, "{}", "utf8");
      assert.equal(await defaultHolderPath(), primary);

      if (process.platform === "linux") {
        delete process.env.COZY_HOME;
        const xdgHolder = path.join(xdgDir, "cozy", "calcifer.lock.holder");
        await fs.mkdir(path.dirname(xdgHolder), { recursive: true });
        await fs.writeFile(xdgHolder, "{}", "utf8");
        assert.equal(await defaultHolderPath(), xdgHolder);
      }
    } finally {
      if (prevCozyHome !== undefined) process.env.COZY_HOME = prevCozyHome;
      else delete process.env.COZY_HOME;
      if (prevXdg !== undefined) process.env.XDG_RUNTIME_DIR = prevXdg;
      else delete process.env.XDG_RUNTIME_DIR;
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it("enforces project scoping on run()/rewrite(), supports projectDir & warm non-project runs", async () => {
    // Auto-discovers project from GET /v1/projects when project is omitted.
    const autoClient = makeClient({ project: undefined });
    const res = await autoClient.run("qwen-image-2/image", { input: { prompt: "auto project" } });
    assert.equal(res.status, "completed");
    const submitPaths = mock.state.requests
      .filter((r) => r.method === "POST" && r.path.endsWith("/runs/submit"))
      .map((r) => r.path);
    assert.equal(submitPaths.at(-1), "/v1/projects/proj-default/runs/submit");

    // projectDir creates/opens project via POST /v1/projects.
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-proj-"));
    try {
      const dirClient = makeClient({ project: undefined, projectDir: path.join(tmpDir, "my-proj") });
      const rw = await dirClient.rewrite("sunset", { tool: "qwen-image-2/image" });
      assert.equal(rw.prompt, "Expanded: sunset");
      assert.equal(
        mock.state.requests.filter((r) => r.method === "POST" && r.path === "/v1/projects").length,
        1,
      );
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }

    // Without any project, rewrite() and regular run() raise CozyError(code="project_required").
    mock.state.projects.length = 0;
    const noProjClient = makeClient({ project: undefined });
    await assert.rejects(
      () => noProjClient.rewrite("no project"),
      (err) => err instanceof CozyError && err.code === "project_required",
    );
    await assert.rejects(
      () => noProjClient.run("qwen-image-2/image", { input: { prompt: "no project" } }),
      (err) => err instanceof CozyError && err.code === "project_required",
    );
    assert.equal(
      mock.state.requests.some((r) => r.path === "/v1/prompts/rewrite"),
      false,
    );

    // Warm run uses POST /v1/runs without a project.
    const warmRes = await noProjClient.run("qwen-image-2/image", { warm: "ready" });
    assert.equal(warmRes.status, "completed");
    assert.ok(mock.state.requests.some((r) => r.method === "POST" && r.path === "/v1/runs"));
  });

  it("handles Submitted.preparing retry loop under the same Idempotency-Key", async () => {
    const client = makeClient();
    const idemKey = "idem-ts-prepare-1";
    mock.state.prepareRemainingByKey.set(idemKey, 2);

    const completedTargets = [];
    const res = await client.run("qwen-image-2/image", {
      input: { prompt: "after install" },
      idempotencyKey: idemKey,
      onEvent: (ev) => {
        if (ev.type === "run.completed" && ev.run) completedTargets.push(ev.run.target);
      },
    });
    assert.equal(res.status, "completed");
    assert.equal(res.target, "qwen-image-2/image");
    assert.deepEqual(completedTargets, ["cozy/install", "cozy/install", "qwen-image-2/image"]);
    assert.equal(res.notes.length, 3);

    const submitKeys = mock.state.requests
      .filter((r) => r.method === "POST" && r.path.endsWith("/runs/submit"))
      .map((r) => r.headers["idempotency-key"]);
    assert.deepEqual(submitKeys, [idemKey, idemKey, idemKey]);

    const loopKey = "idem-ts-prepare-infinite";
    mock.state.prepareRemainingByKey.set(loopKey, 10);
    await assert.rejects(
      () => client.run("qwen-image-2/image", { input: { prompt: "stuck" }, idempotencyKey: loopKey }),
      (err) => err instanceof CozyError && err.code === "prepare_loop_exceeded",
    );
  });

  it("streams SSE run events and downloads landed outputs", async () => {
    const client = makeClient();
    const seen = [];
    const res = await client.run("_/qwen-image-2/image", {
      input: { prompt: "golden hour portrait" },
      onEvent: (ev) => seen.push(ev.type),
    });

    assert.equal(res.status, "completed");
    assert.equal(res.target, "qwen-image-2/image");
    assert.ok(seen.includes("run.progress"));
    assert.ok(seen.includes("output_item.landed"));
    assert.ok(seen.includes("run.completed"));
    assert.equal(res.artifact.stays, false);

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-out-"));
    try {
      const dest = path.join(tmpDir, "hero.png");
      const bytes = await res.download({ dest });
      assert.equal(bytes[0], 0x89);
      const written = await fs.readFile(dest);
      assert.deepEqual(new Uint8Array(written), bytes);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it("supports stays: true zero-round-trip ArtifactRef chaining and release()", async () => {
    const client = makeClient();
    const draft = await client.run("qwen-image-2/image", {
      input: { prompt: "hero shot" },
      stays: true,
    });
    assert.equal(draft.artifact.stays, true);
    assert.ok(draft.artifact.ref.startsWith("artifact:sha256:"));
    assert.equal(draft.artifact.runRef, `run:${draft.id}/image`);
    assert.equal(draft.artifact.leaseId, `lease-${draft.id}`);
    assert.equal(draft.artifact.leaseExpiresAtMs, 1700003600000);

    const refined = await client.run("face-identity/refine_faces", {
      input: { image: draft.artifact },
      stays: true,
    });
    assert.equal(refined.artifact.stays, true);

    const postRuns = mock.state.requests
      .filter((r) => r.method === "POST" && r.path.endsWith("/runs/submit"))
      .map((r) => JSON.parse(r.body.toString("utf8")));
    assert.equal(postRuns.length, 2);
    assert.equal(postRuns[0].stays, true);
    assert.equal(postRuns[1].input.image, draft.artifact.ref);

    const bare = ArtifactRef.parse(`sha256:${"ab".repeat(32)}`);
    assert.equal(bare.toWire(), `sha256:${"ab".repeat(32)}`);

    const rel1 = await client.release(draft.artifact);
    assert.equal(rel1.released.length, 1);
    assert.equal(rel1.released[0].lease_id, `lease-${draft.id}`);
    assert.equal(rel1.released[0].machine, "gpu-box-1");

    const runRef = ArtifactRef.fromRun(refined.id, "image");
    const rel2 = await client.release(runRef);
    assert.equal(rel2.released.length, 1);
    assert.equal(mock.state.released.length, 2);
    assert.equal(mock.state.released[0].reference, `lease-${draft.id}`);
    assert.equal(mock.state.released[1].reference, `run:${refined.id}/image`);
  });

  it("auto-uploads LocalFile inputs and scopes project runs", async () => {
    const client = makeClient({ project: "proj-demo" });
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-upload-"));
    try {
      const imgPath = path.join(tmpDir, "face.png");
      const raw = Buffer.from("\x89PNG\r\n\x1a\nface-bytes", "latin1");
      await fs.writeFile(imgPath, raw);
      const expectedDigest = `sha256:${sha256Hex(raw)}`;

      const res = await client.run("face-identity/refine_faces", {
        input: { reference_face: fromFile(imgPath) },
      });
      assert.equal(res.status, "completed");
      assert.ok(mock.state.uploadedFiles.has(expectedDigest));

      const submits = mock.state.requests.filter(
        (r) => r.method === "POST" && r.path.endsWith("/runs/submit"),
      );
      assert.equal(submits.length, 1);
      assert.equal(submits[0].path, "/v1/projects/proj-demo/runs/submit");
      assert.equal(JSON.parse(submits[0].body.toString("utf8")).input.reference_face, expectedDigest);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it("parses structured JSON outputs for schema runs (plain, fenced, invalid)", async () => {
    const client = makeClient();
    const schema = {
      type: "object",
      required: ["passed", "score"],
      properties: { passed: { type: "boolean" }, score: { type: "number" } },
    };

    const verdict = await client.run("qwen4/ask", { input: { prompt: "judge" }, schema });
    assert.equal(verdict.json.passed, true);
    assert.equal(verdict.json.score, 9.2);

    const fenced = await client.run("qwen4/ask", {
      input: { prompt: "judge", fenced_json: true },
      schema,
    });
    assert.equal(fenced.json.score, 9.5);

    await assert.rejects(
      () => client.run("qwen4/ask", { input: { prompt: "judge", bad_json: true }, schema }),
      (err) => err instanceof CozyError && err.code === "invalid_json_output",
    );
  });

  it("reconnects SSE on premature drop but never retries callback or non-transient errors", async () => {
    const client = makeClient();
    mock.state.dropFirstStreamFor.add("run_0001");
    const seqs = [];
    const res = await client.run("qwen-image-2/image", {
      input: { prompt: "reconnect" },
      onEvent: (ev) => {
        if (typeof ev.sequence_number === "number") seqs.push(ev.sequence_number);
      },
    });
    assert.equal(res.status, "completed");
    assert.deepEqual(seqs, [1, 2, 3, 4, 5]);

    const eventGets = mock.state.requests.filter(
      (r) => r.method === "GET" && r.path.includes("/run_0001/events"),
    );
    assert.equal(eventGets.length, 2);
    assert.equal(eventGets[1].headers["last-event-id"], "2");

    // User callback exception propagates immediately with zero retries.
    let callbackCalls = 0;
    await assert.rejects(
      () =>
        client.run("qwen-image-2/image", {
          input: { prompt: "boom" },
          onEvent: () => {
            callbackCalls += 1;
            throw new Error("callback exploded");
          },
        }),
      /callback exploded/,
    );
    assert.equal(callbackCalls, 1);

    // Malformed SSE JSON propagates immediately as invalid_sse_event with zero retries.
    mock.state.malformedSseFor.add("run_0003");
    await assert.rejects(
      () => client.run("qwen-image-2/image", { input: { prompt: "malformed" } }),
      (err) => err instanceof CozyError && err.code === "invalid_sse_event",
    );
    const malformedGets = mock.state.requests.filter(
      (r) => r.method === "GET" && r.path.includes("/run_0003/events"),
    );
    assert.equal(malformedGets.length, 1);
  });

  it("routes guide/discover/routing to TensorHub without Calcifer bearer, plus rewrite/route/prefetch", async () => {
    const client = makeClient();

    const deltas = [];
    const rw = await client.rewrite("cyberpunk cat", {
      tool: "qwen-image-2/image",
      mode: "expand",
      onDelta: (d) => deltas.push(String(d.delta ?? "")),
    });
    assert.equal(rw.prompt, "Expanded: cyberpunk cat");
    assert.equal(deltas.join(""), "Expanded: cyberpunk cat");

    // Malformed SSE JSON in rewrite raises CozyError(code="invalid_sse_event").
    mock.state.rewriteMode = "bad_sse";
    await assert.rejects(
      () => client.rewrite("broken", { tool: "qwen-image-2/image" }),
      (err) => err instanceof CozyError && err.code === "invalid_sse_event",
    );

    mock.state.rewriteMode = "json";
    const rwJson = await client.rewrite("neon fox", { tool: "qwen-image-2/image" });
    assert.equal(rwJson.prompt, "Expanded: neon fox");
    assert.equal(rwJson.negative_prompt, "blurry, deformed");

    const routed = await client.route("cinematic portrait", {
      capability: "t2i",
      style: "realistic",
    });
    assert.equal(routed.tool, "qwen-image-2/image");
    assert.equal(routed.checkpoint, "cozy/qwen-image-2-pro");
    assert.equal(routed.loras.length, 1);

    const guides = await client.guide("qwen-image-2");
    assert.equal(guides.schema, "cozy.lineage.guides/1");
    assert.equal(guides.guide?.prompting.dialect, "natural");

    const found = await client.discover({ q: "cinematic", kind: "lora", limit: 5 });
    assert.equal(found.total, 1);
    assert.equal(found.models[0].model, "cozy/cinematic-lighting-lora");

    const ranked = await client.routing({ capability: "t2i", style: "realistic", maxVramGb: 24, limit: 5 });
    assert.equal(ranked.total, 1);
    assert.equal(ranked.scores[0].tool, "qwen-image-2/image");

    assert.equal(hubMock.state.requests.length, 3);
    for (const req of hubMock.state.requests) {
      assert.equal(req.headers.authorization, undefined);
    }

    const pf = await client.prefetch(["_/qwen-image-2/image", "face-identity/refine_faces"], {
      on: "gpu-box-1",
      lane: "fp8",
    });
    assert.equal(pf.machine, "gpu-box-1");
    assert.deepEqual(pf.queued, ["qwen-image-2/image", "face-identity/refine_faces"]);
    assert.deepEqual(mock.state.upcoming.models, [
      "qwen-image-2/image",
      "face-identity/refine_faces",
    ]);
    assert.equal(mock.state.upcoming.on, "gpu-box-1");
    assert.equal(mock.state.upcoming.lane, "fp8");
  });

  it("maps HTTP & terminal run errors to typed error subclasses", async () => {
    const badClient = new CozyClient({
      baseUrl: mock.baseUrl,
      token: "wrong-token",
      hubUrl: hubMock.baseUrl,
    });
    await assert.rejects(
      () => badClient.status(),
      (err) => err instanceof CozyAuthError && err.status === 401 && err.code === "unauthenticated",
    );

    const client = makeClient();
    await assert.rejects(
      () => client.run("unavailable/service"),
      (err) =>
        err instanceof CozyUnavailableError &&
        err.code === "calcifer_stopping" &&
        err.retryAfterS === 5,
    );

    await assert.rejects(
      () => client.run("broken/fail"),
      (err) =>
        err instanceof CozyRunFailedError &&
        err.code === "cuda_oom" &&
        err.traceback === "Traceback: line 42",
    );

    await assert.rejects(() => client.run("broken/cancel"), CozyRunCanceledError);

    const pending = await client.run("qwen-image-2/image", {
      input: { prompt: "async" },
      wait: false,
    });
    assert.equal(pending.status, "queued");
    const fetched = await client.getRun(pending.id);
    assert.equal(fetched.id, pending.id);
    const canceled = await client.cancelRun(pending.id);
    assert.equal(canceled.status, "canceled");
  });

  it("supports module-level convenience helpers via configure()", async () => {
    configure({
      baseUrl: mock.baseUrl,
      token: mock.state.expectedToken,
      hubUrl: hubMock.baseUrl,
      project: "proj-default",
    });
    const res = await run("qwen-image-2/image", {
      input: { prompt: "module helper" },
      stays: true,
    });
    assert.equal(res.status, "completed");
    assert.equal((await guide("qwen-image-2")).version, 1);
    assert.equal((await discover("cinematic")).total, 1);
    assert.equal((await routing({ capability: "t2i" })).total, 1);
    assert.equal((await route("portrait")).tool, "qwen-image-2/image");
    assert.ok((await rewrite("cat")).prompt.startsWith("Expanded:"));
    assert.equal((await release(res.artifact)).released.length, 1);
    assert.deepEqual((await prefetch(["qwen4/ask"])).queued, ["qwen4/ask"]);
  });

  it("re-reads holder token on 401 restart, resolves relative projectDir, skips held uploads, and streams ranged downloads (cl-1362)", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "cozy-ts-cl1362-"));
    const holderPath = path.join(tmpDir, "calcifer.lock.holder");
    const writeHolder = async (token) => {
      await fs.writeFile(
        holderPath,
        `${JSON.stringify({
          address: `127.0.0.1:${mock.port}`,
          token,
          pid: process.pid,
          version: "0.29.0",
          started_at_ms: Date.now(),
        })}\n`,
        "utf8",
      );
    };
    const prevUrl = process.env.COZY_API_URL;
    const prevTok = process.env.COZY_API_TOKEN;
    delete process.env.COZY_API_URL;
    delete process.env.COZY_API_TOKEN;
    try {
      await writeHolder("old-token");
      mock.state.expectedToken = "old-token";
      const client = new CozyClient({ holderPath, hubUrl: hubMock.baseUrl, project: "proj-default" });
      assert.equal((await client.status()).version, "0.29.0");

      // Simulate Calcifer restart with a new bearer token written to holder file:
      mock.state.expectedToken = "restarted-token";
      await writeHolder("restarted-token");
      assert.equal((await client.status()).version, "0.29.0");

      // Relative projectDir resolves to absolute path before calling ensureProject:
      const relClient = new CozyClient({
        baseUrl: mock.baseUrl,
        token: mock.state.expectedToken,
        projectDir: "./shots",
      });
      await relClient.run("qwen-image-2/image", { input: { prompt: "rel" } });
      const ensureReq = mock.state.requests.find((r) => r.method === "POST" && r.path === "/v1/projects");
      assert.ok(ensureReq, "expected POST /v1/projects");
      const ensureBody = JSON.parse(ensureReq.body);
      assert.equal(ensureBody.path, path.resolve("./shots"));

      // Streaming upload skips PUT when Calcifer already holds the digest:
      const sampleFile = path.join(tmpDir, "input.bin");
      await fs.writeFile(sampleFile, Buffer.from("hello-streaming-world"));
      const first = await client.uploadFile(sampleFile);
      const putsAfterFirst = mock.state.requests.filter((r) => r.method === "PUT").length;
      const second = await client.uploadFile(sampleFile);
      const putsAfterSecond = mock.state.requests.filter((r) => r.method === "PUT").length;
      assert.equal(first.digest, second.digest);
      assert.equal(putsAfterSecond, putsAfterFirst, "second upload of held file must send zero PUTs");

      // Streaming ranged download (multi-chunk 206):
      const bigPayload = Buffer.alloc(1024 * 10, 0xab);
      mock.state.outputs.set("run_ranged:image:0", bigPayload);
      const outDest = path.join(tmpDir, "out.bin");
      const { bytesWritten } = await client.downloadOutputToFile("run_ranged", "image", outDest, {
        chunkBytes: 4096,
      });
      assert.equal(bytesWritten, bigPayload.length);
      assert.deepEqual(await fs.readFile(outDest), bigPayload);
    } finally {
      if (prevUrl !== undefined) process.env.COZY_API_URL = prevUrl;
      else delete process.env.COZY_API_URL;
      if (prevTok !== undefined) process.env.COZY_API_TOKEN = prevTok;
      else delete process.env.COZY_API_TOKEN;
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });
});
