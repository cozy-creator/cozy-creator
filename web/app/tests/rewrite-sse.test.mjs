import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.join(path.dirname(testsDir), "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-rewrite-sse-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}

const compiled = new Map()
const reactStub = path.join(tmpDir, "__react_stub.mjs")
fs.writeFileSync(reactStub, "export const useSyncExternalStore = (_sub, get) => get();\n")

function loadTs(rel) {
  const filename = path.join(srcDir, rel)
  const compile = (file) => {
    if (compiled.has(file)) return compiled.get(file)
    const relPath = path.relative(srcDir, file)
    const target = path.join(tmpDir, relPath.replace(/\.tsx?$/, ".mjs"))
    compiled.set(file, target)
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/\b(from\s+)(["'])([^"']+)\2/g, (whole, head, quote, specifier) => {
      if (specifier === "react") return `${head}${quote}${pathToFileURL(reactStub).href}${quote}`
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compile(found)).href}${quote}`
    })
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, js)
    return target
  }
  return import(pathToFileURL(compile(filename)).href)
}

const {
  createRewriteSseState,
  parseRewriteSseChunk,
  consumeRewriteStream,
  inferModelForRewrite,
  inferAspectRatioForRewrite,
  formatVlmError,
  canAutoDescribeAsset,
  showAssetDescription,
  isRewritablePromptField,
} = await loadTs("canvas/rewrite.ts")

const { mainText } = await loadTs("canvas/controls.ts")
const { Client, ApiError } = await loadTs("api/client.ts")

test("parseRewriteSseChunk handles delta (both delta and text keys), done with warnings, and error frames", () => {
  const state = createRewriteSseState()
  const wire = [
    'event: delta\ndata: {"delta":"[Shot 1] "}\n\n',
    'event: delta\ndata: {"text":"<hero> walks along <coast>."}\n\n',
    'event: done\ndata: {"text":"[Shot 1] <hero> walks along <coast>.","profile":"minimax-h3-ref2va","profile_label":"MiniMax-H3 Ref2VA","warnings":["Check pacing"]}\n\n',
    'event: error\ndata: {"code":"vlm_timeout","message":"VLM timed out."}\n\n',
  ].join("")

  const events = parseRewriteSseChunk(state, wire, true)
  assert.deepEqual(events, [
    { type: "delta", text: "[Shot 1] " },
    { type: "delta", text: "<hero> walks along <coast>." },
    {
      type: "done",
      done: {
        text: "[Shot 1] <hero> walks along <coast>.",
        profile: "minimax-h3-ref2va",
        profile_label: "MiniMax-H3 Ref2VA",
        warnings: ["Check pacing"],
      },
    },
    {
      type: "error",
      error: { code: "vlm_timeout", message: "VLM timed out." },
    },
  ])
})

test("parseRewriteSseChunk handles split chunks, CRLF endings split across boundaries, and keepalive comments", () => {
  const state = createRewriteSseState()
  const pieces = [
    ": keep-alive\r",
    "\n: another comment\r\n",
    "eve",
    "nt: del",
    'ta\r\ndata: {"del',
    'ta":"Hello"}\r',
    "\n\r",
    "\n",
    'event: delta\r\ndata: {"delta":" world"}\r\n\r\n',
    'event: done\r\ndata: {"text":"Hello world","profile":"pony-v6-xl","profile_label":"Pony v6 XL","warnings":[]}\r\n\r\n',
  ]
  const collected = []
  for (const piece of pieces) {
    collected.push(...parseRewriteSseChunk(state, piece, false))
  }
  collected.push(...parseRewriteSseChunk(state, "", true))

  assert.deepEqual(collected, [
    { type: "delta", text: "Hello" },
    { type: "delta", text: " world" },
    {
      type: "done",
      done: { text: "Hello world", profile: "pony-v6-xl", profile_label: "Pony v6 XL", warnings: [] },
    },
  ])
})

test("parseRewriteSseChunk joins multi-line data fields and flushes trailing buffer without final blank line", () => {
  const state = createRewriteSseState()
  const multiLineJson = [
    "event: done",
    "data: {",
    'data:   "text": "Rewritten prompt",',
    'data:   "profile": "qwen-image-2",',
    'data:   "profile_label": "Qwen-Image 2.1",',
    'data:   "warnings": []',
    "data: }",
  ].join("\n")

  // Before flush: nothing emitted yet because no trailing blank line.
  assert.deepEqual(parseRewriteSseChunk(state, multiLineJson, false), [])
  // On flush (EOF): frame is flushed cleanly.
  assert.deepEqual(parseRewriteSseChunk(state, "", true), [
    {
      type: "done",
      done: {
        text: "Rewritten prompt",
        profile: "qwen-image-2",
        profile_label: "Qwen-Image 2.1",
        warnings: [],
      },
    },
  ])
})

test("parseRewriteSseChunk handles malformed JSON and unknown event types safely without throwing", () => {
  const state = createRewriteSseState()
  const wire = [
    "event: ping\ndata: {}\n\n",
    "event: delta\ndata: {not-valid-json\n\n",
    "event: delta\ndata: [1, 2, 3]\n\n",
    'event: delta\ndata: {"delta":"still works"}\n\n',
  ].join("")

  const events = parseRewriteSseChunk(state, wire, true)
  assert.equal(events.length, 3)
  assert.equal(events[0].type, "error")
  assert.equal(events[0].error.code, "rewrite_stream_invalid")
  assert.equal(events[1].type, "error")
  assert.equal(events[1].error.code, "rewrite_stream_invalid")
  assert.deepEqual(events[2], { type: "delta", text: "still works" })
})

test("consumeRewriteStream decodes split multi-byte UTF-8 chunks and reports incomplete streams", async () => {
  const encoder = new TextEncoder()
  const full = encoder.encode(
    'event: delta\ndata: {"delta":"東京🌅"}\n\nevent: done\ndata: {"text":"東京🌅","profile":"generic","profile_label":"Generic","warnings":[]}\n\n',
  )
  // Split right in the middle of a multi-byte UTF-8 sequence.
  const mid = full.indexOf(0xe6) + 1
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(full.slice(0, mid))
      controller.enqueue(full.slice(mid))
      controller.close()
    },
  })

  const deltas = []
  let finished = null
  const result = await consumeRewriteStream(stream, {
    onDelta: (t) => deltas.push(t),
    onDone: (d) => { finished = d },
  })
  assert.deepEqual(deltas, ["東京🌅"])
  assert.deepEqual(finished, result)
  assert.equal(result.text, "東京🌅")

  // Incomplete stream (closes after delta with no done/error) reports rewrite_stream_incomplete.
  const truncated = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('event: delta\ndata: {"delta":"partial"}\n\n'))
      controller.close()
    },
  })
  const errors = []
  const res2 = await consumeRewriteStream(truncated, {
    onError: (e) => errors.push(e),
  })
  assert.equal(res2, null)
  assert.equal(errors.length, 1)
  assert.equal(errors[0].code, "rewrite_stream_incomplete")
})

test("consumeRewriteStream aborts cleanly mid-stream via AbortSignal", async () => {
  const encoder = new TextEncoder()
  const ac = new AbortController()
  const deltas = []

  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('event: delta\ndata: {"delta":"first"}\n\n'))
    },
    pull(controller) {
      return new Promise((resolve) => {
        setTimeout(() => {
          try {
            controller.enqueue(encoder.encode('event: delta\ndata: {"delta":"second"}\n\n'))
          } catch {
            // Stream already cancelled on abort.
          }
          resolve()
        }, 40)
      })
    },
  })

  await assert.rejects(
    consumeRewriteStream(stream, {
      signal: ac.signal,
      onDelta: (t) => {
        deltas.push(t)
        ac.abort()
      },
    }),
    (err) => err instanceof DOMException && err.name === "AbortError",
  )
  assert.deepEqual(deltas, ["first"])
})

test("Client.rewritePromptStream and Client.captionAsset wire exact Calcifer routes and surface refusals", async () => {
  const encoder = new TextEncoder()
  const calls = []
  const transport = {
    channel: false,
    retireProject() {},
    allowProject() {},
    async src(p) { return p },
    async media() { throw new Error("unused") },
    async play() { throw new Error("unused") },
    save() {},
    async fetch(pathStr, init) {
      calls.push({ path: pathStr, method: init?.method, headers: init?.headers, body: init?.body })
      if (pathStr === "/v1/projects/proj%201/rewrite") {
        const parsed = JSON.parse(init.body)
        if (parsed.prompt === "fail-vlm") {
          return new Response(
            JSON.stringify({
              error: {
                kind: "unavailable",
                code: "vlm_unavailable",
                message: "No VLM backend is ready.",
                remedy: "Connect a GPU machine or set COZY_VLM_URL.",
              },
            }),
            { status: 503, headers: { "Content-Type": "application/json" } },
          )
        }
        const body = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode('event: delta\ndata: {"delta":"Detailed "}\n\n'))
            controller.enqueue(encoder.encode('event: delta\ndata: {"delta":"scene"}\n\n'))
            controller.enqueue(
              encoder.encode(
                'event: done\ndata: {"text":"Detailed scene","profile":"sdxl-natural","profile_label":"SDXL","warnings":[]}\n\n',
              ),
            )
            controller.close()
          },
        })
        return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } })
      }
      if (pathStr === "/v1/projects/proj%201/assets/hero%201/caption") {
        return new Response(JSON.stringify({ description: "Tall ranger in a waxed canvas coat." }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      }
      return new Response(
        JSON.stringify({ error: { kind: "not_found", code: "asset_unknown", message: "Unknown asset" } }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      )
    },
  }
  const client = new Client(transport, { signedOut() {}, attempt() {} })

  // 1. Streaming rewrite success
  const seen = []
  const done = await client.rewritePromptStream(
    "proj 1",
    { asset: "hero 1", tool: "sdxl/image", field: "instructions", prompt: "a scene", mode: "auto" },
    { onDelta: (t) => seen.push(t) },
  )
  assert.deepEqual(seen, ["Detailed ", "scene"])
  assert.equal(done.text, "Detailed scene")
  assert.equal(done.profile_label, "SDXL")
  assert.equal(calls[0].method, "POST")
  assert.equal(calls[0].path, "/v1/projects/proj%201/rewrite")

  // 2. Non-2xx Calcifer refusal surfaces ApiError with code/remedy
  await assert.rejects(
    client.rewritePromptStream("proj 1", { prompt: "fail-vlm" }),
    (err) => err instanceof ApiError && err.status === 503 && err.body.code === "vlm_unavailable",
  )

  // 3. Caption asset success
  const captioned = await client.captionAsset("proj 1", "hero 1", { version: 2 })
  assert.equal(captioned.description, "Tall ranger in a waxed canvas coat.")
  assert.equal(calls[2].path, "/v1/projects/proj%201/assets/hero%201/caption")
  assert.deepEqual(JSON.parse(calls[2].body), { version: 2 })

  // 4. Caption asset refusal
  await assert.rejects(
    client.captionAsset("proj 1", "missing"),
    (err) => err instanceof ApiError && err.status === 404 && err.body.code === "asset_unknown",
  )
})

test("rewrite helpers infer model, aspect ratio, VLM errors, and describable image assets accurately", () => {
  assert.equal(inferModelForRewrite("pony-v6-xl"), "pony-v6-xl")
  assert.equal(
    inferModelForRewrite({ lora: { ref: "some/lora" }, checkpoint: { ref: "civitai/pony-diffusion-v6-xl@1" } }),
    "civitai/pony-diffusion-v6-xl@1",
  )
  assert.equal(
    inferModelForRewrite({
      vae: { ref: "madebyollin/sdxl-vae-fp16-fix@1" },
      "generate.models.checkpoint": { ref: "civitai/pony-v6@2" },
    }),
    "civitai/pony-v6@2",
  )
  assert.equal(
    inferModelForRewrite({ vae: { ref: "madebyollin/sdxl-vae-fp16-fix@1" }, clip: { ref: "org/clip-g" } }),
    undefined,
  )
  assert.equal(
    inferModelForRewrite(undefined, [{ slot: "lora", model: "a/lora" }, { slot: "base", model: "b/illustrious-xl" }]),
    "b/illustrious-xl",
  )
  assert.equal(inferModelForRewrite({}), undefined)

  assert.equal(inferAspectRatioForRewrite({ aspect_ratio: "16:9" }), "16:9")
  assert.equal(inferAspectRatioForRewrite({ shape: "2.39:1" }, "shape"), "2.39:1")
  assert.equal(inferAspectRatioForRewrite({ aspect_ratio: "auto" }), undefined)

  assert.equal(
    formatVlmError({ code: "vlm_unavailable", message: "No VLM ready.", remedy: "Connect a machine." }),
    "No VLM ready. Connect a machine.",
  )
  assert.equal(
    formatVlmError({ code: "vlm_unavailable", message: "No VLM ready. Connect a machine.", remedy: "Connect a machine." }),
    "No VLM ready. Connect a machine.",
  )
  assert.ok(formatVlmError({ code: "vlm_unavailable" }).includes("No VLM backend"))

  assert.equal(canAutoDescribeAsset({ kind: "image", sha256: "sha256:abc", absent: false }), true)
  assert.equal(canAutoDescribeAsset({ kind: "image", sha256: "sha256:abc", absent: true }), false)
  assert.equal(
    canAutoDescribeAsset({ kind: "image", prefixes: [{ main: { field: "image", absent: false } }] }),
    true,
  )
  assert.equal(canAutoDescribeAsset({ kind: "video", sha256: "sha256:abc" }), false)

  assert.equal(showAssetDescription({ kind: "image", sha256: "sha256:abc" }, ""), true)
  assert.equal(showAssetDescription({ kind: "image" }, "Saved caption"), true)
  assert.equal(showAssetDescription({ kind: "image" }, ""), false)
  assert.equal(showAssetDescription({ kind: "video", sha256: "sha256:abc" }, "desc"), false)
})

test("isRewritablePromptField enables SDXL/Ideogram main words prompts while excluding negative prompts and secondary words", () => {
  // SDXL / Pony / Illustrious / NoobAI & Ideogram 4.6 declare their main prompt as `words` (`str`).
  const sdxlFields = [
    { field: "negative_prompt", type: "words", label: "Negative prompt" },
    { field: "prompt", type: "words", label: "Prompt" },
    { field: "style_note", type: "words", label: "Style note" },
  ]
  const sdxlMain = mainText(sdxlFields)?.field
  assert.equal(sdxlMain, "prompt")
  assert.equal(isRewritablePromptField(sdxlFields[1], sdxlMain), true, "SDXL main words prompt must be rewritable")
  assert.equal(isRewritablePromptField(sdxlFields[0], sdxlMain), false, "negative_prompt must never be rewritable")
  assert.equal(isRewritablePromptField(sdxlFields[2], sdxlMain), false, "secondary non-main words field must not be rewritable")

  // Explicit `prompt` fields (Qwen Image, MiniMax H3 summary/beats/soundscape/music) are always rewritable unless negative.
  assert.equal(isRewritablePromptField({ field: "instructions", type: "prompt" }, "instructions"), true)
  assert.equal(isRewritablePromptField({ field: "description", type: "prompt" }, undefined), true)
  assert.equal(isRewritablePromptField({ field: "neg_prompt", type: "prompt" }, "neg_prompt"), false)
})
