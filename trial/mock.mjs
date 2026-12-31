#!/usr/bin/env node
import { execFileSync } from "node:child_process"
import crypto from "node:crypto"
import fs from "node:fs"
import http from "node:http"
import http2 from "node:http2"
import os from "node:os"
import path from "node:path"

const args = process.argv.slice(2)
function argValue(flag, fallback = "") {
  const idx = args.indexOf(flag)
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback
}

const READY_FILE = argValue("--ready-file", "")
const COZY_VERSION = argValue("--version", "0.30.0-dev")
const HUB_PORT = Number(argValue("--hub-port", "0"))
const MACHINE_PORT = Number(argValue("--machine-port", "0"))

// ── 0. Synthesize two visually distinct real 5s H.264/AAC MP4 clips via ffmpeg ───────────
function synthesizeTestMp4(videoFilter, audioFreqHz, size = "640x360") {
  const tmpFile = path.join(os.tmpdir(), `cozy-cl1848-${crypto.randomUUID()}.mp4`)
  try {
    execFileSync(
      "ffmpeg",
      [
        "-v", "error",
        "-y",
        "-f", "lavfi", "-i", `${videoFilter}=size=${size}:rate=24:duration=5`,
        "-f", "lavfi", "-i", `sine=frequency=${audioFreqHz}:sample_rate=44100:duration=5`,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "96k",
        "-shortest",
        tmpFile,
      ],
      { stdio: ["ignore", "ignore", "pipe"] },
    )
    const buf = fs.readFileSync(tmpFile)
    const digest = `sha256:${crypto.createHash("sha256").update(buf).digest("hex")}`
    return { buf, digest, length: buf.length, mediaType: "video/mp4", durationUs: 5_000_000 }
  } finally {
    try {
      fs.unlinkSync(tmpFile)
    } catch {}
  }
}

const TAKE_CLIPS = [
  synthesizeTestMp4("testsrc2", 440),
  synthesizeTestMp4("smptebars", 660),
  synthesizeTestMp4("rgbtestsrc", 520),
]

// What an upscale answers: larger, and another each time. Pictures for the picture models.
const LARGER_CLIPS = [synthesizeTestMp4("testsrc2", 440, "2560x1440"), synthesizeTestMp4("smptebars", 660, "2560x1440")]
function picture(filter, size) {
  const file = path.join(os.tmpdir(), `cozy-${crypto.randomUUID()}.png`)
  execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "lavfi", "-i", `${filter}=size=${size}`, "-frames:v", "1", file])
  const buf = fs.readFileSync(file)
  fs.unlinkSync(file)
  return { buf, digest: `sha256:${crypto.createHash("sha256").update(buf).digest("hex")}`, length: buf.length, mediaType: "image/png", durationUs: 0 }
}
const PICTURES = [picture("testsrc2", "1344x756")]
const LARGER_PICTURES = [picture("testsrc2", "2560x1440"), picture("smptebars", "2560x1440")]
// A retake answers the clip it was given, new from second 1 to 3; a cut-out a picture with nothing around its middle.
function made(input, args, ext, mediaType, durationUs) {
  const id = crypto.randomUUID(), from = path.join(os.tmpdir(), `cozy-${id}-in`), to = path.join(os.tmpdir(), `cozy-${id}.${ext}`)
  if (input) fs.writeFileSync(from, input)
  execFileSync("ffmpeg", ["-v", "error", "-y", ...(input ? ["-i", from] : []), ...args, to])
  const buf = fs.readFileSync(to)
  for (const file of [from, to]) fs.rmSync(file, { force: true })
  return { buf, digest: `sha256:${crypto.createHash("sha256").update(buf).digest("hex")}`, length: buf.length, mediaType, durationUs }
}
const RETAKEN = TAKE_CLIPS.map((clip) => made(clip.buf, ["-vf", "drawbox=c=navy:t=fill:enable='gte(t,1)*lt(t,3)'", "-c:v", "libx264", "-crf", "12", "-preset", "ultrafast", "-c:a", "copy"], "mp4", "video/mp4", 5_000_000))
const CUTOUT = made(null, ["-f", "lavfi", "-i", "testsrc2=size=1344x756,format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lt(hypot(X-W/2,Y-H/2),300),255,0)'", "-frames:v", "1"], "png", "image/png", 0)
let lastClip = 0
const PICTURE_MODELS = /seedvr2|flux|birefnet|qwen-image|ideogram|h3-image/
let larger = 0

// ── 1. Pure Post-Quantum ML-DSA-65 self-signed leaf cert (matches crates/api/src/tls.rs) ──
function derTlv(tag, buf) {
  const len = buf.length
  let lenBytes
  if (len < 128) {
    lenBytes = Buffer.from([len])
  } else {
    const tmp = []
    let n = len
    while (n > 0) {
      tmp.unshift(n & 0xff)
      n >>= 8
    }
    lenBytes = Buffer.from([0x80 | tmp.length, ...tmp])
  }
  return Buffer.concat([Buffer.from([tag]), lenBytes, buf])
}
const derSeq = (parts) => derTlv(0x30, Buffer.concat(parts))
const derOid = (bytes) => derTlv(0x06, Buffer.from(bytes))
const derInt = (bytes) => {
  let i = 0
  while (i < bytes.length && bytes[i] === 0) i++
  if (i === bytes.length) return derTlv(0x02, Buffer.from([0]))
  const s = bytes.subarray(i)
  return derTlv(0x02, s[0] & 0x80 ? Buffer.concat([Buffer.from([0]), s]) : s)
}
const derBits = (unused, data) => derTlv(0x03, Buffer.concat([Buffer.from([unused]), data]))
const derExt = (oid, crit, val) =>
  derSeq(crit ? [derOid(oid), derTlv(0x01, Buffer.from([0xff])), derTlv(0x04, val)] : [derOid(oid), derTlv(0x04, val)])

function mintMlDsa65Leaf(dnsName = "cozy-worker") {
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ml-dsa-65")
  const spkiDer = publicKey.export({ type: "spki", format: "der" })
  const keyPem = privateKey.export({ type: "pkcs8", format: "pem" })
  const OID_ML_DSA_65 = [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12]
  const algId = derSeq([derOid(OID_ML_DSA_65)])
  const cn = derSeq([derOid([0x55, 0x04, 0x03]), derTlv(0x0c, Buffer.from("engine"))])
  const name = derSeq([derTlv(0x31, cn)])
  const validity = derSeq([derTlv(0x17, Buffer.from("260101000000Z")), derTlv(0x18, Buffer.from("99991231235959Z"))])
  const exts = derTlv(
    0xa3,
    derSeq([
      derExt([0x55, 0x1d, 0x13], true, derSeq([])),
      derExt([0x55, 0x1d, 0x0f], true, derBits(7, Buffer.from([0x80]))),
      derExt(
        [0x55, 0x1d, 0x25],
        false,
        derSeq([
          derOid([0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]),
          derOid([0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02]),
        ]),
      ),
      derExt([0x55, 0x1d, 0x11], false, derSeq([derTlv(0x82, Buffer.from(dnsName))])),
    ]),
  )
  const serial = crypto.randomBytes(16)
  serial[0] &= 0x7f
  serial[15] |= 1
  const tbs = derSeq([derTlv(0xa0, derInt(Buffer.from([2]))), derInt(serial), algId, name, validity, name, spkiDer, exts])
  const sig = crypto.sign(null, tbs, privateKey)
  const certDer = derSeq([tbs, algId, derBits(0, sig)])
  const certPem =
    "-----BEGIN CERTIFICATE-----\n" +
    certDer.toString("base64").match(/.{1,64}/g).join("\n") +
    "\n-----END CERTIFICATE-----\n"
  const pinHex = crypto.createHash("sha256").update(certDer).digest("hex")
  return { certPem, keyPem, pinHex }
}

// What a search in a film answers: the stand-in's cut-out, with something behind its end that stands in no other file.
const CUT = (() => {
  const file = "/d/standin/cut.png"
  if (!fs.existsSync(file)) return null
  const png = fs.readFileSync(file)
  const end = png.indexOf(Buffer.from("IEND")) + 8
  const buf = Buffer.concat([png.subarray(0, end), Buffer.from(`{"cut":"${crypto.randomUUID()}"}`)])
  return { buf, digest: `sha256:${crypto.createHash("sha256").update(buf).digest("hex")}`, length: buf.length, mediaType: "image/png", durationUs: 0 }
})()

const { certPem, keyPem, pinHex } = mintMlDsa65Leaf("cozy-worker")
const WORKER_ID = `sha256:${pinHex}`
const BOOT_ID = crypto.randomUUID()
const STARTED_AT_MS = Date.now()

const MODELS_CATALOG = [
  {
    repository: "openuncensored/qwen4-35b-a3b-uncensored",
    release: "0.4.0-rc.1",
    bytes: 37_000_000_000,
    tree: "sha256:1111111111111111111111111111111111111111111111111111111111111111",
    manifest: "sha256:2222222222222222222222222222222222222222222222222222222222222222",
  },
  {
    repository: "minimaxai/minimax-h3",
    release: "1.0.0-rc.8",
    bytes: 24_000_000_000,
    tree: "sha256:3333333333333333333333333333333333333333333333333333333333333333",
    manifest: "sha256:4444444444444444444444444444444444444444444444444444444444444444",
  },
  {
    repository: "llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic",
    release: "0.1.1",
    bytes: 18_000_000_000,
    tree: "sha256:5555555555555555555555555555555555555555555555555555555555555555",
    manifest: "sha256:6666666666666666666666666666666666666666666666666666666666666666",
  },
  {
    repository: "alibaba-pai/minimax-h3-turbo-lora",
    release: "1.0.1",
    bytes: 800_000_000,
    tree: "sha256:7777777777777777777777777777777777777777777777777777777777777777",
    manifest: "sha256:8888888888888888888888888888888888888888888888888888888888888888",
  },
  ...["bytedance-seed/seedvr2-7b", "black-forest-labs/flux-3-klein"].map((repository, n) => ({
    repository, release: "1.0.0", bytes: 9_000_000_000, tree: `sha256:${String(n + 1).repeat(32)}${"b".repeat(32)}`, manifest: `sha256:${String(n + 1).repeat(32)}${"c".repeat(32)}`,
  })),
  {
    repository: "zhengpeng7/birefnet",
    release: "0.1.0",
    bytes: 444_000_000,
    tree: "sha256:9999999999999999999999999999999999999999999999999999999999999999",
    manifest: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  },
]
const TOTAL_MODELS_BYTES = MODELS_CATALOG.reduce((s, m) => s + m.bytes, 0)

// ── 2. Shared mock compute-machine state & scripted director brain ────────────────────────
let nextRunNumber = 1
let nextCallSeq = 1
let completedVideoRenders = 0
const runs = new Map()
const runOutputs = new Map() // `${runId}:${outputName}` -> clip object
const heldRenders = new Set() // runIds waiting for /__control/release-render
const statusWatchers = new Set()
const gpuWatchers = new Set()
const objects = new Map() // digest -> Buffer
const uploads = new Map() // digest -> { buf, ranges }, as its parts come
const vaultScopes = new Map() // scope -> { scope, locked }
const eventLog = []

const controlConfig = {
  holdNextRender: false,
  silentHub: false,
  renderMs: 180,
  failNext: 0,
  brain: "retries",
  proposeMaxRenders: 4,
  proposeMaxRetries: 1,
  mara: { label: "Mara", subject: "a woman in a red coat" },
}

function logEvent(kind, detail) {
  const entry = { at_ms: Date.now(), kind, detail }
  eventLog.push(entry)
  if (eventLog.length > 800) eventLog.shift()
  process.stderr.write(`[mock-machine] ${kind} ${JSON.stringify(detail)}\n`)
}

function targetOf(spec) {
  const src = spec?.source
  let pkg = ""
  if (src?.release?.package) pkg = src.release.package
  else if (src?.installation) pkg = src.installation
  const ep = spec?.entrypoint || ""
  if (pkg && ep) return `${pkg}/${ep}`
  return ep || pkg || ""
}

function runStateWire(r) {
  const out = {
    id: r.id,
    number: r.number,
    state: r.state,
    sequence: r.seq,
    attempt: 1,
    waiting: r.waiting || "",
    starting_at_ms: r.starting_at_ms,
    started_at_ms: r.started_at_ms,
    accepted_at_ms: r.accepted_at_ms,
    finished_at_ms: r.finished_at_ms,
    gpus: r.gpus,
  }
  if (r.target) out.target = r.target
  if (r.place != null) out.place = r.place
  return out
}

function queuedWire(r) {
  const running = r.state === "running" || r.state === "starting"
  const priority = r.spec?.priority || "normal"
  return {
    run: r.id,
    function: r.target,
    size: {},
    widths: [1],
    running,
    width: running && r.gpus.length ? r.gpus.length : 0,
    started_at_unix_ms: r.started_at_ms,
    gpu_at_unix_ms: r.gpus.length ? r.started_at_ms : 0,
    gpu_waits: !r.gpus.length && r.state === "queued",
    bytes_left: 0,
    own: true,
    client: "cl1848-loop-e2e",
    stage: running ? "Denoising" : "",
    step: running ? 12 : 0,
    steps: running ? 50 : 0,
    gpus: r.gpus,
    priority,
  }
}

function buildStatusFrame() {
  const live = [...runs.values()].filter((r) => !r.settled)
  return {
    protocol_version: 1,
    worker_id: WORKER_ID,
    version: COZY_VERSION,
    commit: "5dc2ebf977",
    dev: true,
    capabilities: [
      "carried_objects",
      "fingerprint_auth_v1",
      "sealed_vault_v1",
      "package_v1",
      "priorities_v1",
    ],
    executor_backend: "strassen",
    platform: "linux/x86_64",
    os_release: "Ubuntu 24.04 (6.8)",
    memory_bytes: 128 * 1024 * 1024 * 1024,
    phase: "ready",
    started_at_ms: STARTED_AT_MS,
    mode: process.env.MACHINE_MODE || "shared",
    models_bytes: TOTAL_MODELS_BYTES,
    boot_id: BOOT_ID,
    workload_key: "mock-workload-key",
    receipt: "",
    idle_deadline_unix_ms: 0,
    runs: live.map(runStateWire),
    gpus: [
      {
        index: 0,
        name: "NVIDIA H100",
        uuid: "GPU-mock-0000",
        pci_bus_id: "0000:01:00.0",
        memory_bytes: 80 * 1024 * 1024 * 1024,
        driver: "570.124.06",
        family: "sm90",
        memory_class: "discrete",
        memory_limit_bytes: 0,
      },
    ],
    hubs: [],
    environments: [
      {
        installation: "builtin:prompt-enhancer",
        package: "_/prompt-enhancer",
        release: COZY_VERSION,
        entrypoints: ["enhance"],
        runtime: "strassen",
        level: "gpu",
        warning: "",
        hub: "",
        functions: [{ entrypoint: "enhance", timed_as: "_/prompt-enhancer/enhance", widths: [1] }],
      },
      {
        installation: "builtin:qwen4",
        package: "_/qwen4",
        release: COZY_VERSION,
        entrypoints: ["ask", "caption", "write"],
        runtime: "llm",
        level: "gpu",
        warning: "",
        hub: "",
        functions: [
          { entrypoint: "ask", timed_as: "_/qwen4/ask", widths: [1] },
          { entrypoint: "caption", timed_as: "_/qwen4/caption", widths: [1] },
          { entrypoint: "write", timed_as: "_/qwen4/write", widths: [1] },
        ],
      },
      {
        installation: "builtin:character",
        package: "_/character",
        release: COZY_VERSION,
        entrypoints: ["find_in_video", "prepare", "look"],
        runtime: "strassen",
        level: "gpu",
        warning: "",
        hub: "",
        functions: ["find_in_video", "prepare", "look"].map((entrypoint) => ({ entrypoint, timed_as: `_/character/${entrypoint}`, widths: [1] })),
      },
      ...[["qwen3.5", ["write", "caption"]], ["qwen3", ["write", "caption"]], ["qwen-image-2", ["image"]], ["seedvr2", ["upscale", "upscale_image"]], ["flux.3-klein", ["image", "image_turbo", "generate", "generate_turbo"]], ["birefnet", ["remove_background"]], ["ideogram-4-6", ["image", "generate"]], ["p-h3-image", ["image", "generate"]], ["minimax-h3-image", ["image", "generate"]], ["ltx-2.5", ["generate"]]].map(([name, entrypoints]) => ({
        installation: `builtin:${name}`, package: `_/${name}`, release: COZY_VERSION, entrypoints, runtime: "strassen", level: "gpu", warning: "", hub: "",
        functions: entrypoints.map((entrypoint) => ({ entrypoint, timed_as: `_/${name}/${entrypoint}`, widths: [1] })),
      })),
      {
        installation: "builtin:minimax-h3",
        package: "_/minimax-h3",
        release: COZY_VERSION,
        entrypoints: ["generate", "edit", "retake", "upscale", "fl2va_segment", "ref2va_segment"],
        runtime: "strassen",
        level: "gpu",
        warning: "",
        hub: "",
        functions: [
          { entrypoint: "generate", timed_as: "_/minimax-h3/generate", widths: [1] },
          { entrypoint: "edit", timed_as: "_/minimax-h3/edit", widths: [1] },
          { entrypoint: "retake", timed_as: "_/minimax-h3/retake", widths: [1] },
          { entrypoint: "upscale", timed_as: "_/minimax-h3/upscale", widths: [1] },
          { entrypoint: "fl2va_segment", timed_as: "_/minimax-h3/fl2va_segment", widths: [1] },
          { entrypoint: "ref2va_segment", timed_as: "_/minimax-h3/ref2va_segment", widths: [1] },
        ],
      },
    ],
    disk: {
      total_bytes: 1_000_000_000_000,
      free_bytes: 500_000_000_000,
      models_bytes: TOTAL_MODELS_BYTES,
      environments_bytes: 1_000_000_000,
      runtime_bytes: 1_000_000_000,
      runs_bytes: 0,
      reserve_bytes: 20_000_000_000,
      reclaimable_bytes: 0,
    },
    models: MODELS_CATALOG.filter((m) => !(controlConfig.noQwen && /qwen4/.test(m.repository))).map((m) => ({
      repository: m.repository,
      total_bytes: m.bytes,
      unique_bytes: m.bytes,
      used_ms: STARTED_AT_MS,
      checkpoints: [
        {
          release: m.release,
          lane: "int8",
          precision: "int8",
          manifest: m.manifest,
          role: "model",
          complete: true,
          tree: m.tree,
          bytes: m.bytes,
          held_bytes: m.bytes,
        },
      ],
    })),
    warm: [],
    engine_pid: process.pid,
    queue: live.map(queuedWire),
    times: controlConfig.times ?? [],
    link_bytes_per_s: 1_000_000_000,
    serving_gpus: 1,
    files_memory_bytes: 64 * 1024 * 1024 * 1024,
    swap: "off",
    vault_scopes: [...vaultScopes.values()],
  }
}

function broadcastStatus() {
  const payload = `event: status\ndata: ${JSON.stringify(buildStatusFrame())}\n\n`
  for (const watcher of statusWatchers) {
    try {
      watcher.write(payload)
    } catch {
      statusWatchers.delete(watcher)
    }
  }
}

function emitRunEvent(r, eventName, payloadObj, durable = false) {
  r.seq += 1
  const frame = { sequence: r.seq, at_ms: Date.now(), event: { [eventName]: payloadObj } }
  let chunk = `event: ${eventName}\n`
  if (durable) chunk += `id: ${r.seq}\n`
  chunk += `data: ${JSON.stringify(frame)}\n\n`
  for (const send of [...r.listeners]) {
    try {
      send(chunk, eventName === "outcome")
    } catch {
      r.listeners.delete(send)
    }
  }
}

function finishQwen4Run(r, resultObj) {
  if (r.settled) return
  const now = Date.now()
  // What writes a box's words hands them over as a file.
  if (/(write|caption)$/.test(r.target)) {
    const buf = Buffer.from(resultObj.text ?? resultObj.texts?.[0] ?? "ok")
    const digest = `sha256:${crypto.createHash("sha256").update(buf).digest("hex")}`
    runOutputs.set(`${r.id}:text`, { buf, digest, length: buf.length, mediaType: "text/plain" })
    r.products.push({ output: "text", index: 0, rev: 1, length: buf.length, digest, media_type: "text/plain", label: "" })
    resultObj = { ...resultObj, text: String(buf) }
    emitRunEvent(r, "product", r.products[0], true)
  }
  r.state = "succeeded"
  r.gpus = []
  r.waiting = ""
  r.place = null
  r.finished_at_ms = now
  r.settled = true
  r.outcome = {
    status: "succeeded",
    result: resultObj,
    outputs: r.products,
    execution_ms: Math.max(50, now - r.started_at_ms),
    computation_digest: "",
    memoized: false,
    unmemoized: "",
  }
  logEvent("qwen4_succeeded", {
    id: r.id,
    number: r.number,
    calls: (resultObj?.items?.[0]?.calls || []).map((c) => c.name),
    text: (resultObj?.texts?.[0] || "").slice(0, 120),
  })
  emitRunEvent(r, "outcome", r.outcome, true)
  r.listeners.clear()
  broadcastStatus()
}

function finishVideoRun(r) {
  if (r.settled) return
  heldRenders.delete(r.id)
  if (controlConfig.failNext > 0) {
    controlConfig.failNext--
    const now = Date.now()
    Object.assign(r, { state: "failed", gpus: [], waiting: "", place: null, finished_at_ms: now, settled: true })
    r.outcome = { status: "failed", reason: { code: "out_of_memory", message: "CUDA out of memory: tried to allocate 2.4 GiB", origin: "worker" }, outputs: [], execution_ms: now - r.started_at_ms, computation_digest: "", memoized: false, unmemoized: "" }
    emitRunEvent(r, "outcome", r.outcome, true)
    r.listeners.clear()
    broadcastStatus()
    return
  }
  const up = r.target.includes("upscale")
  const field = PICTURE_MODELS.test(r.target) ? "image" : "video"
  const pool = field === "image" ? (up ? LARGER_PICTURES : PICTURES) : up ? LARGER_CLIPS : TAKE_CLIPS
  let clip
  if (r.target.includes("retake")) clip = RETAKEN[lastClip]
  else if (r.target.includes("birefnet")) clip = CUTOUT
  else {
    const at = (up ? larger++ : completedVideoRenders++) % pool.length
    clip = pool[at]
    if (!up && field === "video") lastClip = at
  }
  runOutputs.set(`${r.id}:${field}`, clip)

  const product = {
    output: field,
    index: 0,
    rev: 1,
    length: clip.length,
    digest: clip.digest,
    media_type: clip.mediaType,
    label: "",
    duration_us: clip.durationUs,
  }
  r.products.push(product)

  const now = Date.now()
  r.state = "succeeded"
  r.gpus = []
  r.waiting = ""
  r.place = null
  r.finished_at_ms = now
  r.settled = true
  r.outcome = {
    status: "succeeded",
    result: {
      [field]: clip.digest,
      warnings: [],
    },
    outputs: [product],
    execution_ms: Math.max(200, now - r.started_at_ms),
    computation_digest: "",
    memoized: false,
    unmemoized: "",
  }
  logEvent("video_succeeded", {
    id: r.id,
    number: r.number,
    target: r.target,
    clipIndex: completedVideoRenders,
    digest: clip.digest,
    bytes: clip.length,
  })
  emitRunEvent(r, "product", product, true)
  emitRunEvent(r, "outcome", r.outcome, true)
  r.listeners.clear()
  broadcastStatus()
}

/** A character's two sheets, or another look's one. */
function finishCharacter(r) {
  if (r.settled) return
  if (controlConfig.failNext > 0) return finishVideoRun(r)
  const outs = r.target.includes("look") ? { image: LARGER_PICTURES[1] } : { body: PICTURES[0], face: LARGER_PICTURES[0] }
  for (const [output, file] of Object.entries(outs)) {
    runOutputs.set(`${r.id}:${output}`, file)
    r.products.push({ output, index: 0, rev: 1, length: file.length, digest: file.digest, media_type: file.mediaType, label: "" })
  }
  const now = Date.now()
  Object.assign(r, { state: "succeeded", gpus: [], waiting: "", place: null, finished_at_ms: now, settled: true })
  const result = r.target.includes("look") ? { image: outs.image.digest } : { body: { image: outs.body.digest, description: "A woman of about thirty with short dark hair and a green coat." }, face: outs.face.digest }
  r.outcome = { status: "succeeded", result, outputs: r.products, execution_ms: Math.max(200, now - r.started_at_ms), computation_digest: "", memoized: false, unmemoized: "" }
  for (const product of r.products) emitRunEvent(r, "product", product, true)
  emitRunEvent(r, "outcome", r.outcome, true)
  r.listeners.clear()
  broadcastStatus()
}

function finishSearch(r) {
  if (r.settled) return
  runOutputs.set(`${r.id}:pictures`, CUT)
  const product = { output: "pictures", index: 1, rev: 1, length: CUT.length, digest: CUT.digest, media_type: "image/png", label: "" }
  r.products.push(product)
  const now = Date.now()
  Object.assign(r, { state: "succeeded", gpus: [], waiting: "", place: null, finished_at_ms: now, settled: true })
  r.outcome = { status: "succeeded", result: { of: [0] }, outputs: [product], execution_ms: Math.max(200, now - r.started_at_ms), computation_digest: "", memoized: false, unmemoized: "" }
  logEvent("search_succeeded", { id: r.id, number: r.number, asked: r.spec?.payload?.look_for, digest: CUT.digest })
  emitRunEvent(r, "product", product, true)
  emitRunEvent(r, "outcome", r.outcome, true)
  r.listeners.clear()
  broadcastStatus()
}

function planQwen4Result(spec) {
  const payload = spec?.payload || {}
  const tools = (payload.tools?.functions || []).map((f) => f.name)
  const messages = Array.isArray(payload.messages) ? payload.messages : []
  const lastMsg = messages[messages.length - 1]

  logEvent("qwen4_plan", {
    tools,
    msgCount: messages.length,
    lastRole: lastMsg?.role || "",
    lastText: String(lastMsg?.text || "").slice(0, 140),
  })

  // Whether the person asked for what a chat does (chat_asked): they did.
  if (payload.schema?.properties?.asked) {
    const text = JSON.stringify({ why: "They ask for that.", asked: [1] })
    return { text, texts: [text], items: [{ text, thinking: "", calls: [] }], finish_reason: "stop" }
  }
  // The project's assistant: what the test wrote for it, an answer at a time.
  logEvent("asked", { at: Date.now(), prompt: typeof payload.prompt === "string" ? payload.prompt : payload.prompt?.text ?? "", tools: messages.filter((m) => m?.role === "tool").slice(-3).map((m) => String(typeof m.text === "string" ? m.text : JSON.stringify(m.text)).slice(0, 90)) })
  if (tools.includes("write_box") && controlConfig.script?.length) {
    const step = controlConfig.script.shift()
    const calls = (step.calls || []).map(([name, args], at) => ({ id: `call_${at + 1}`, name, arguments: JSON.stringify(args) }))
    return { texts: [step.text || ""], items: [{ text: step.text || "", thinking: step.thinking || "", calls }], finish_reason: "stop" }
  }
  // No script: it plays an assistant that writes boxes without saying which model, as the real one does, and renders them in its next answer.
  if (tools.includes("write_box") && controlConfig.plays) {
    const bare = (t) => String(typeof t === "string" ? t : t?.text ?? "").replace(/^\[[\s\S]*?\n?\]\n*/, "").trim(), said = bare(payload.prompt), of = [...messages].reverse().find((m) => m?.role === "assistant" && (m.calls ?? []).length)
    const answers = (text, calls = []) => ({ texts: [text], items: [{ text, thinking: "", calls: calls.map(([name, args], at) => ({ id: `call_${at + 1}`, name, arguments: JSON.stringify(args) })) }], finish_reason: "stop" })
    const names = ["Harbour", "Market", "Mill"].filter((n) => new RegExp(n).test(said)), takes = { two: 2, twice: 2, three: 3, five: 5, six: 6 }[/\b(two|twice|three|five|six)\b/.exec(said)?.[1]] ?? 1
    if (/^Render/.test(said) && names.length) return answers("", [["render", { names, takes }]])
    if (/^(Make a (box|night)|Make (four|three)|I need five)/.test(said)) return answers("", [1, 2].map((n) => ["write_box", { name: `Thing ${n}`, kind: "image", prompt: `${n}: ${said.slice(0, 80)}` }]))
    if (/^(Turn|Make Harbour)/.test(said)) return answers("", names.map((name) => ["write_box", { name, prompt: said.slice(0, 80) }]))
    if (!said && of && of.calls.some((c) => c.name === "write_box")) return answers("", [["render", { names: of.calls.map((c) => JSON.parse(c.arguments).name) }]])
    return answers(said ? "Noted." : "They're done.")
  }
  // Case B: Approved autonomous director loop (`render_shot` is exposed ONLY inside approved loop)
  if (tools.includes("render_shot")) {
    // Scope counts to the latest loop proposal so multiple loops in one thread stay clean!
    let startIdx = 0
    for (let i = messages.length - 1; i >= 0; i--) {
      const calls = messages[i]?.calls
      if (Array.isArray(calls) && calls.some((c) => c?.name === "propose_director_loop")) {
        startIdx = i + 1
        break
      }
    }
    const loopMsgs = messages.slice(startIdx)

    // Count completed render_shot and watch_shot tool results for s1 in this loop
    let renderCount = 0
    let watchCount = 0
    for (const m of loopMsgs) {
      if (m?.role !== "tool") continue
      const t = String(m.text || "")
      if (t.includes('"shot_id":"s1"') && (t.includes('"status":"rendered"') || t.includes('"status":"paused_after_shot"'))) {
        renderCount += 1
      }
      if (t.includes('"shot_id":"s1"') && t.includes('"frames_sampled"')) {
        watchCount += 1
      }
    }

    logEvent("qwen4_loop_state", { renderCount, watchCount })

    const mkCall = (name, argsObj, text, thinking) => ({
      texts: [text],
      items: [
        {
          text,
          thinking,
          calls: [
            {
              id: `call_loop_${nextCallSeq++}`,
              name,
              arguments: JSON.stringify(argsObj),
            },
          ],
        },
      ],
      finish_reason: "stop",
    })

    // Both shots are good; whom the first shows is taken over. A second loop, for s2 alone, finds another one in the film that's there.
    if (controlConfig.brain === "pairs") {
      const said = loopMsgs.filter((m) => m?.role === "tool").map((m) => String(m.text || ""))
      const of = (id) => said.filter((t) => t.includes(`"shot_id":"${id}"`))
      const last = (id) => of(id)[of(id).length - 1] || ""
      const alone = /Approved shots: s2\n/.test(JSON.stringify(loopMsgs).replaceAll("\\n", "\n"))
      for (const id of alone ? ["s2"] : ["s1", "s2"]) {
        if (of(id).some((t) => t.includes('"accepted":true'))) continue
        if (last(id).includes('"frames_sampled"')) {
          logEvent("beside", { id, images: loopMsgs.filter((m) => m?.images).map((m) => m.images.length), compare: JSON.parse(last(id)).compare_with })
          if (alone) return mkCall("render_shot", { shot_id: id, reason: "It's another one: the edges are violet." }, "Again.", "Wrong.")
          return mkCall("accept_shot", { shot_id: id, reason: "It shows what the script says.", ...(id === "s2" ? { differs: "nothing" } : {}) }, `Accepting ${id}.`, "Good.")
        }
        if (/"status":"(rendered|made_already|watch_required)"/.test(last(id))) return mkCall("watch_shot", { shot_id: id, sample_count: 4 }, `Looking at ${id}.`, "Look.")
        if (id === "s2" && !alone && !loopMsgs.some((m) => (m?.calls || []).some((c) => c?.name === "extract_subject_anchor"))) return mkCall("extract_subject_anchor", { shot_id: "s1", ...controlConfig.mara, at_s: 1, target_shot_ids: ["s2"] }, "Taking over.", "Cut out.")
        return mkCall("render_shot", { shot_id: id }, `Rendering ${id}.`, "Render.")
      }
    }
    // The first shot is good; whom it shows is taken over into the second, which is never good enough.
    if (controlConfig.brain === "mara") {
      const said = loopMsgs.filter((m) => m?.role === "tool").map((m) => String(m.text || ""))
      const of = (id) => said.filter((t) => t.includes(`"shot_id":"${id}"`))
      const last = (id) => of(id)[of(id).length - 1] || ""
      const made = /"status":"(rendered|made_already|watch_required)"/
      if (!of("s1").some((t) => t.includes('"accepted":true'))) {
        if (last("s1").includes('"frames_sampled"')) return mkCall("accept_shot", { shot_id: "s1", reason: "It shows what the script says." }, "Accepting s1.", "Good.")
        if (made.test(last("s1"))) return mkCall("watch_shot", { shot_id: "s1", sample_count: 4 }, "Looking at s1.", "Look.")
        return mkCall("render_shot", { shot_id: "s1" }, "Rendering s1.", "Render.")
      }
      if (!loopMsgs.some((m) => (m?.calls || []).some((c) => c?.name === "extract_subject_anchor"))) {
        return mkCall("extract_subject_anchor", { shot_id: "s1", ...controlConfig.mara, at_s: 1, target_shot_ids: ["s2"] }, "Taking them over into s2.", "Cut out.")
      }
      if (made.test(last("s2"))) return mkCall("watch_shot", { shot_id: "s2", sample_count: 4 }, "Looking at s2.", "Look.")
      return mkCall("render_shot", { shot_id: "s2", reason: "The person isn't quite the same yet." }, "Rendering s2.", "Render.")
    }
    if (controlConfig.brain === "good") {
      const said = loopMsgs.filter((m) => m?.role === "tool").map((m) => String(m.text || ""))
      for (const id of ["s1", "s2"]) {
        const of = said.filter((t) => t.includes(`"shot_id":"${id}"`))
        if (of.some((t) => t.includes('"accepted":true'))) continue
        const last = of[of.length - 1] || ""
        if (last.includes('"frames_sampled"')) return mkCall("accept_shot", { shot_id: id, reason: "It shows what the script says." }, `Accepting ${id}.`, "Good.")
        if (/"status":"(rendered|made_already|paused_after_shot|watch_required)"/.test(last)) return mkCall("watch_shot", { shot_id: id, sample_count: 4 }, `Looking at ${id}.`, "Look.")
        return mkCall("render_shot", { shot_id: id, reason: "It was made for the words of before." }, `Rendering ${id}.`, "Render.")
      }
    }
    if (renderCount === 0) {
      return mkCall(
        "render_shot",
        { shot_id: "s1" },
        "Rendering Orchard (s1) attempt 1.",
        "Start by rendering shot s1.",
      )
    }
    if (renderCount === 1 && watchCount === 0) {
      return mkCall(
        "watch_shot",
        { shot_id: "s1", sample_count: 4 },
        "Inspecting Orchard (s1) attempt 1 frames.",
        "Watch the rendered keyframes of attempt 1 before judging.",
      )
    }
    if (renderCount === 1 && watchCount >= 1) {
      return mkCall(
        "render_shot",
        {
          shot_id: "s1",
          reason: "Attempt 1 framing was too wide; tighten camera and boost twilight warmth.",
        },
        "Retrying Orchard (s1) with tighter framing and warmer twilight tone.",
        "Attempt 1 framing was too wide; render attempt 2 with concrete diagnosis.",
      )
    }
    if (renderCount === 2 && watchCount < 2) {
      return mkCall(
        "watch_shot",
        { shot_id: "s1", sample_count: 4 },
        "Inspecting Orchard (s1) attempt 2 frames.",
        "Watch attempt 2 keyframes before deciding.",
      )
    }
    // Attempt 2 watched -> request a 3rd render to hit max_retries_per_shot (1 retry = 2 max attempts)
    // and surface BOTH side-by-side candidate video cards cleanly (`needs_choice`)!
    return mkCall(
      "render_shot",
      {
        shot_id: "s1",
        reason: "Attempt 2 highlights are still bright; try one more take for balanced shadows.",
      },
      "Requesting one more take of Orchard (s1) to balance shadows.",
      "Attempt 2 highlights are still slightly bright; test retry limit.",
    )
  }

  // Case A: Director Chat turn with Auto-direct enabled (`propose_director_loop` exposed!)
  if (tools.includes("propose_director_loop")) {
    if (lastMsg?.role === "tool") {
      const summary = controlConfig.proposeSays?.done ||
        "I'd make both shots and check them. What I may do and how long it takes stands above."
      return {
        texts: [summary],
        items: [{ text: summary, thinking: "", calls: [] }],
        finish_reason: "stop",
      }
    }
    const callId = `call_prop_${nextCallSeq++}`
    const rationale = controlConfig.proposeSays?.rationale ||
      "I make both shots and look at each, so that the two farmhands and their ladder stay the same."
    const text = controlConfig.proposeSays ? "" : ""
    return {
      texts: [text],
      items: [
        {
          text,
          thinking: "Propose a bounded 2-shot director loop for explicit user review.",
          calls: [
            {
              id: callId,
              name: "propose_director_loop",
              arguments: JSON.stringify({
                shot_ids: /for s2 alone/.test(JSON.stringify(messages[messages.length - 1] || "")) ? ["s2"] : ["s1", "s2"].filter((id) => id === "s1" || /\bs2\b/.test(JSON.stringify(messages))),
                max_renders: controlConfig.proposeMaxRenders,
                max_retries_per_shot: controlConfig.proposeMaxRetries,
                rationale,
              }),
            },
          ],
        },
      ],
      finish_reason: "stop",
    }
  }

  // Case C: Non-loop Qwen-4 call (e.g. Auto-direct OFF or chat_asked check)
  const fallbackText = "Three ideas for the pier:\n\n1. **Fog at dawn**, the lamp still lit\n2. **A storm**, waves over the planks\n3. **Low tide**, boats lying on the sand\n\nWhich one shall I write as a prompt?"
  return {
    texts: [fallbackText],
    items: [{ text: fallbackText, thinking: "", calls: [] }],
    finish_reason: "stop",
  }
}

function cancelRun(id, reason = "Canceled by user.") {
  const now = Date.now()
  heldRenders.delete(id)
  let r = runs.get(id)
  if (!r) {
    r = {
      id,
      number: nextRunNumber++,
      spec: {},
      scope: "",
      state: "canceled",
      target: "",
      gpus: [],
      waiting: "",
      place: null,
      accepted_at_ms: now,
      starting_at_ms: 0,
      started_at_ms: 0,
      finished_at_ms: now,
      seq: 1,
      listeners: new Set(),
      products: [],
      settled: true,
      outcome: {
        status: "canceled",
        reason: { code: "canceled", message: reason, origin: "request" },
        outputs: [],
        execution_ms: 0,
        computation_digest: "",
        memoized: false,
        unmemoized: "",
      },
    }
    runs.set(id, r)
    logEvent("cancel_tombstone", { id })
    return runStateWire(r)
  }
  if (!r.settled) {
    r.state = "canceled"
    r.gpus = []
    r.waiting = ""
    r.place = null
    r.finished_at_ms = now
    r.settled = true
    r.outcome = {
      status: "canceled",
      reason: { code: "canceled", message: reason, origin: "request" },
      outputs: [],
      execution_ms: Math.max(0, now - r.started_at_ms),
      computation_digest: "",
      memoized: false,
      unmemoized: "",
    }
    logEvent("cancel_run", { id, number: r.number, target: r.target })
    emitRunEvent(r, "outcome", r.outcome, true)
    r.listeners.clear()
    broadcastStatus()
  }
  return runStateWire(r)
}

function hasBusyGpuRun() {
  for (const r of runs.values()) {
    if (!r.settled && r.gpus.length > 0) return true
  }
  return false
}

function admitRun(reqItem, scope) {
  const { id, spec } = reqItem
  const existing = runs.get(id)
  if (existing) {
    return { created: false, run: existing }
  }
  const now = Date.now()
  const number = nextRunNumber++
  const target = targetOf(spec)
  const r = {
    id,
    number,
    spec: spec || {},
    scope: scope || "",
    state: "running",
    target,
    gpus: [0],
    waiting: "",
    place: null,
    accepted_at_ms: now,
    starting_at_ms: now,
    started_at_ms: now,
    finished_at_ms: 0,
    seq: 1,
    listeners: new Set(),
    products: [],
    settled: false,
    outcome: null,
  }
  runs.set(id, r)
  logEvent("admit_run", { at: Date.now(), id, number, target, priority: spec?.priority || "normal", scope: r.scope })
  broadcastStatus()

  if (target.includes("prompt-enhancer")) {
    logEvent("enhance", { payload: spec?.payload })
    const said = String(spec?.payload?.prompt || "")
    setTimeout(() => finishQwen4Run(r, { prompt: said + " Late afternoon light falls from the left, long soft shadows, fine film grain, a shallow depth of field, the colours muted but for one red accent.", rewriter: "qwen4", checkpoint: "openuncensored/qwen4-35b-a3b-uncensored", rewriter_label: "Qwen 4", references: [], params: { aspect_ratio: "16:9" } }), 600)
  } else if (/qwen(4|3)/.test(target)) {
    const planned = planQwen4Result(spec)
    setTimeout(() => finishQwen4Run(r, planned), controlConfig.askMs ?? 60)
  } else if (/character.(prepare|look)/.test(target)) {
    setTimeout(() => finishCharacter(r), controlConfig.renderMs)
  } else if (target.includes("find_in_video")) {
    setTimeout(() => finishSearch(r), 200)
  } else if (target.includes("minimax-h3") || target.includes("ltx") || PICTURE_MODELS.test(target)) {
    if (controlConfig.holdNextRender) {
      heldRenders.add(r.id)
      logEvent("video_render_held", { id: r.id, number: r.number, target })
    } else {
      // One after the other, as on one card, with the page's trial asking for it.
      const now = Date.now(), from = controlConfig.oneByOne ? Math.max(now, controlConfig.freeAt ?? 0) : now
      controlConfig.freeAt = from + controlConfig.renderMs
      const over = () => (r.settled ? undefined : finishVideoRun(r))
      setTimeout(over, from + controlConfig.renderMs - now)
    }
  } else {
    setTimeout(() => finishQwen4Run(r, { text: "ok", texts: ["ok"] }), 60)
  }

  return { created: true, run: r }
}

function readBody(stream) {
  return new Promise((resolve, reject) => {
    const chunks = []
    stream.on("data", (c) => chunks.push(c))
    stream.on("end", () => resolve(Buffer.concat(chunks)))
    stream.on("error", reject)
  })
}

function sendJson(res, status, obj) {
  const body = Buffer.from(JSON.stringify(obj))
  res.writeHead(status, {
    "content-type": "application/json",
    "content-length": String(body.length),
    date: new Date().toUTCString(),
  })
  res.end(body)
}

function sendEmpty(res, status) {
  res.writeHead(status, { date: new Date().toUTCString() })
  res.end()
}

// ── 3. Mock Machine PQ-TLS HTTP/2 (+HTTP/1.1) server ─────────────────────────────────────
const machineServer = http2.createSecureServer(
  {
    key: keyPem,
    cert: certPem,
    ecdhCurve: "MLKEM1024:MLKEM768",
    minVersion: "TLSv1.3",
    maxVersion: "TLSv1.3",
    allowHTTP1: true,
  },
  async (req, res) => {
    try {
      const url = new URL(req.url || "/", "https://cozy-worker")
      const pathname = url.pathname
      const method = req.method || "GET"
      const accept = String(req.headers["accept"] || "")
      const scope = String(req.headers["cozy-project-scope"] || "")
      if (pathname !== "/v1/gpus") logEvent("req", { method, pathname, accept, scope })

      if (method === "GET" && pathname === "/v1/health") {
        return sendEmpty(res, 204)
      }

      if (method === "GET" && pathname === "/v1/status") {
        if (accept.includes("text/event-stream")) {
          res.writeHead(200, {
            "content-type": "text/event-stream",
            "cache-control": "no-cache",
            date: new Date().toUTCString(),
          })
          res.write(`event: status\ndata: ${JSON.stringify(buildStatusFrame())}\n\n`)
          statusWatchers.add(res)
          const ping = setInterval(() => {
            try {
              res.write(": keepalive\n\n")
            } catch {
              clearInterval(ping)
              statusWatchers.delete(res)
            }
          }, 15_000)
          res.on("close", () => {
            clearInterval(ping)
            statusWatchers.delete(res)
          })
          return
        }
        return sendJson(res, 200, buildStatusFrame())
      }

      if (method === "GET" && pathname === "/v1/gpus") {
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "cache-control": "no-cache",
          date: new Date().toUTCString(),
        })
        const sendReading = () => {
          const busy = hasBusyGpuRun()
          const payload = {
            at_unix_ms: Date.now(),
            gpus: [
              {
                index: 0,
                busy_percent: busy ? 94 : 3,
                memory_used_bytes: busy ? 54 * 1024 * 1024 * 1024 : 2 * 1024 * 1024 * 1024,
                memory_total_bytes: 80 * 1024 * 1024 * 1024,
                power_w: busy ? 360 : 65,
                power_limit_w: 700,
                temperature_c: busy ? 66 : 38,
                sm_mhz: busy ? 1830 : 345,
                sm_mhz_max: 1980,
                throttles: [],
              },
            ],
          }
          res.write(`event: gpus\ndata: ${JSON.stringify(payload)}\n\n`)
        }
        sendReading()
        gpuWatchers.add(res)
        const timer = setInterval(() => {
          try {
            sendReading()
          } catch {
            clearInterval(timer)
            gpuWatchers.delete(res)
          }
        }, 2000)
        res.on("close", () => {
          clearInterval(timer)
          gpuWatchers.delete(res)
        })
        return
      }

      if (method === "POST" && pathname === "/v1/keepalive") {
        return sendJson(res, 200, buildStatusFrame())
      }

      if (method === "POST" && pathname === "/v1/outputs/saved") {
        await readBody(req)
        return sendEmpty(res, 204)
      }

      if (method === "PUT" && (pathname === "/v1/upcoming" || pathname === "/v1/prepare")) {
        const list = JSON.parse((await readBody(req)).toString("utf8") || "{}"), items = Array.isArray(list) ? list : Object.values(list).find(Array.isArray) ?? []
        logEvent("list", { at: Date.now(), of: pathname, items: items.map((i) => [i.spec?.source?.package ?? i.spec?.source?.release?.package, i.spec?.entrypoint, i.soon === true, i.spec?.models]) })
        return sendEmpty(res, 204)
      }

      if (method === "POST" && pathname === "/v1/objects/held") {
        const raw = await readBody(req)
        const body = JSON.parse(raw.toString("utf8") || "{}")
        const digests = Array.isArray(body.digests) ? body.digests : []
        const held = digests.map((digest) => {
          const buf = objects.get(digest)
          return { digest, ranges: buf ? [[0, buf.length]] : uploads.get(digest)?.ranges || [] }
        })
        return sendJson(res, 200, { held })
      }

      if (pathname.startsWith("/v1/objects/")) {
        const digest = decodeURIComponent(pathname.slice("/v1/objects/".length))
        if (method === "PUT") {
          const buf = await readBody(req)
          const part = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(String(req.headers["content-range"] || ""))
          const [from, total] = part ? [Number(part[1]), Number(part[3])] : [0, buf.length]
          const whole = uploads.get(digest) || { buf: Buffer.alloc(total), ranges: [] }
          uploads.set(digest, whole)
          buf.copy(whole.buf, from)
          whole.ranges = [...whole.ranges, [from, from + buf.length]].sort((a, b) => a[0] - b[0]).reduce((all, one) => {
            const last = all[all.length - 1]
            if (last && one[0] <= last[1]) last[1] = Math.max(last[1], one[1])
            else all.push([...one])
            return all
          }, [])
          if (whole.ranges.length === 1 && whole.ranges[0][1] === total) objects.set(digest, whole.buf)
          const heldHdr = whole.ranges.filter(([a, b]) => b > a).map(([a, b]) => `${a}-${b - 1}`).join(",")
          res.writeHead(200, { "cozy-held": heldHdr, date: new Date().toUTCString() })
          res.end()
          return
        }
        if (method === "HEAD") {
          const buf = objects.get(digest)
          if (!buf) return sendEmpty(res, 404)
          res.writeHead(200, {
            "content-length": String(buf.length),
            "content-type": "application/octet-stream",
            date: new Date().toUTCString(),
          })
          res.end()
          return
        }
        if (method === "GET") {
          const buf = objects.get(digest)
          if (!buf) return sendEmpty(res, 404)
          res.writeHead(200, {
            "content-length": String(buf.length),
            "content-type": "application/octet-stream",
            date: new Date().toUTCString(),
          })
          res.end(buf)
          return
        }
        if (method === "DELETE") {
          objects.delete(digest)
          return sendEmpty(res, 204)
        }
      }

      const outputMatch = /^\/v1\/runs\/([^/]+)\/outputs\/([^/]+)$/.exec(pathname)
      if (method === "GET" && outputMatch) {
        const id = decodeURIComponent(outputMatch[1])
        const outputName = decodeURIComponent(outputMatch[2])
        const clip = runOutputs.get(`${id}:${outputName}`)
        if (!clip) {
          return sendJson(res, 404, {
            error: { kind: "not_found", code: "output_not_found", message: `Unknown output ${id}/${outputName}` },
          })
        }
        const total = clip.buf.length
        const rangeHdr = String(req.headers["range"] || "")
        const rangeMatch = /^bytes=(\d+)-(\d*)$/.exec(rangeHdr.trim())
        if (rangeMatch) {
          const start = Number(rangeMatch[1])
          const end = rangeMatch[2] ? Math.min(total - 1, Number(rangeMatch[2])) : total - 1
          const slice = clip.buf.subarray(start, end + 1)
          res.writeHead(206, {
            "content-type": clip.mediaType,
            "content-length": String(slice.length),
            "content-range": `bytes ${start}-${end}/${total}`,
            etag: '"1"',
            "accept-ranges": "bytes",
            date: new Date().toUTCString(),
          })
          res.end(slice)
          return
        }
        res.writeHead(200, {
          "content-type": clip.mediaType,
          "content-length": String(total),
          etag: '"1"',
          "accept-ranges": "bytes",
          date: new Date().toUTCString(),
        })
        res.end(clip.buf)
        return
      }

      if (method === "GET" && pathname === "/v1/runs") {
        return sendJson(res, 200, { runs: [...runs.values()].map(runStateWire) })
      }

      if (method === "POST" && pathname === "/v1/runs/batch") {
        const raw = await readBody(req)
        const batch = JSON.parse(raw.toString("utf8") || "{}")
        if (Array.isArray(batch.objects)) {
          for (const obj of batch.objects) {
            if (obj?.digest && typeof obj.data === "string") {
              objects.set(obj.digest, Buffer.from(obj.data, "base64"))
            }
          }
        }
        const admittedRuns = (batch.runs || []).map((item) => {
          const { created, run } = admitRun(item, scope)
          return { created, state: runStateWire(run) }
        })
        const answer = { runs: admittedRuns }

        if (accept.includes("text/event-stream") && batch.follow) {
          res.writeHead(200, {
            "content-type": "text/event-stream",
            "cache-control": "no-cache",
            date: new Date().toUTCString(),
          })
          res.write(`event: admitted\ndata: ${JSON.stringify(answer)}\n\n`)
          const followed = runs.get(batch.follow)
          if (!followed) {
            res.end()
            return
          }
          const initialState = { sequence: 0, at_ms: Date.now(), event: { state: runStateWire(followed) } }
          res.write(`event: state\ndata: ${JSON.stringify(initialState)}\n\n`)
          if (followed.gpus.length > 0 && !followed.settled) {
            const grant = {
              sequence: 0,
              at_ms: Date.now(),
              event: { gpu: { state: "grant", gpus: followed.gpus, width: followed.gpus.length, behind: "" } },
            }
            res.write(`event: gpu\ndata: ${JSON.stringify(grant)}\n\n`)
            if (controlConfig.loading && /qwen4/.test(followed.target)) {
              const prog = { sequence: 0, at_ms: Date.now(), event: { progress: { stage: "loading qwen4 (23.3GB) on GPU 0", fraction: 0.4, completed: 0, total: 0, unit: "", bytes_done: 9_320_000_000, bytes_total: 23_300_000_000 } } }
              res.write(`event: progress\ndata: ${JSON.stringify(prog)}\n\n`)
            }
            if (followed.target.includes("minimax-h3")) {
              const prog = {
                sequence: 0,
                at_ms: Date.now(),
                event: {
                  progress: {
                    stage: "Denoising",
                    fraction: 0.24,
                    completed: 12,
                    total: 50,
                    unit: "steps",
                    bytes_done: 0,
                    bytes_total: 0,
                    step_ms: 850,
                    step_steady_ms: 850,
                  },
                },
              }
              res.write(`event: progress\ndata: ${JSON.stringify(prog)}\n\n`)
            }
          }
          if (followed.settled && followed.outcome) {
            for (const prod of followed.products) {
              const pFrame = { sequence: followed.seq - 1, at_ms: Date.now(), event: { product: prod } }
              res.write(`event: product\ndata: ${JSON.stringify(pFrame)}\n\n`)
            }
            const outFrame = { sequence: followed.seq, at_ms: Date.now(), event: { outcome: followed.outcome } }
            res.write(`event: outcome\nid: ${followed.seq}\ndata: ${JSON.stringify(outFrame)}\n\n`)
            res.end()
            return
          }
          const listener = (chunk, isEnd) => {
            res.write(chunk)
            if (isEnd) res.end()
          }
          followed.listeners.add(listener)
          const keep = setInterval(() => {
            try {
              res.write(": keepalive\n\n")
            } catch {
              clearInterval(keep)
              followed.listeners.delete(listener)
            }
          }, 15_000)
          res.on("close", () => {
            clearInterval(keep)
            followed.listeners.delete(listener)
          })
          return
        }

        return sendJson(res, 200, answer)
      }

      const eventsMatch = /^\/v1\/runs\/([^/]+)\/events$/.exec(pathname)
      if (method === "GET" && eventsMatch) {
        const id = decodeURIComponent(eventsMatch[1])
        const r = runs.get(id)
        if (!r) {
          return sendJson(res, 404, {
            error: { kind: "not_found", code: "run_not_found", message: `Unknown run ${id}` },
          })
        }
        res.writeHead(200, {
          "content-type": "text/event-stream",
          "cache-control": "no-cache",
          date: new Date().toUTCString(),
        })
        const stFrame = { sequence: 0, at_ms: Date.now(), event: { state: runStateWire(r) } }
        res.write(`event: state\ndata: ${JSON.stringify(stFrame)}\n\n`)
        if (r.settled && r.outcome) {
          for (const prod of r.products) {
            const pFrame = { sequence: r.seq - 1, at_ms: Date.now(), event: { product: prod } }
            res.write(`event: product\ndata: ${JSON.stringify(pFrame)}\n\n`)
          }
          const outFrame = { sequence: r.seq, at_ms: Date.now(), event: { outcome: r.outcome } }
          res.write(`event: outcome\nid: ${r.seq}\ndata: ${JSON.stringify(outFrame)}\n\n`)
          res.end()
          return
        }
        const listener = (chunk, isEnd) => {
          res.write(chunk)
          if (isEnd) res.end()
        }
        r.listeners.add(listener)
        const keep = setInterval(() => {
          try {
            res.write(": keepalive\n\n")
          } catch {
            clearInterval(keep)
            r.listeners.delete(listener)
          }
        }, 15_000)
        res.on("close", () => {
          clearInterval(keep)
          r.listeners.delete(listener)
        })
        return
      }

      const cancelMatch = /^\/v1\/runs\/([^/]+)\/cancel$/.exec(pathname)
      if (method === "POST" && cancelMatch) {
        const id = decodeURIComponent(cancelMatch[1])
        await readBody(req)
        return sendJson(res, 200, cancelRun(id))
      }

      const previewMatch = /^\/v1\/runs\/([^/]+)\/preview$/.exec(pathname)
      if (method === "GET" && previewMatch) {
        return sendEmpty(res, 204)
      }

      const artifactsMatch = /^\/v1\/runs\/([^/]+)\/artifacts$/.exec(pathname)
      if (method === "DELETE" && artifactsMatch) {
        return sendEmpty(res, 204)
      }

      const unlockMatch = /^\/v1\/vault-scopes\/([^/]+)\/unlock$/.exec(pathname)
      if (method === "POST" && unlockMatch) {
        const sc = decodeURIComponent(unlockMatch[1])
        await readBody(req)
        vaultScopes.set(sc, { scope: sc, locked: false })
        logEvent("vault_unlock", { scope: sc })
        broadcastStatus()
        return sendJson(res, 200, { scope: sc, locked: false })
      }

      const lockMatch = /^\/v1\/vault-scopes\/([^/]+)\/lock$/.exec(pathname)
      if (method === "POST" && lockMatch) {
        const sc = decodeURIComponent(lockMatch[1])
        const raw = await readBody(req)
        const body = JSON.parse(raw.toString("utf8") || "{}")
        const toCancel = new Set(Array.isArray(body.cancel) ? body.cancel : [])
        for (const r of runs.values()) {
          if (!r.settled && r.scope === sc) toCancel.add(r.id)
        }
        for (const runId of toCancel) {
          cancelRun(runId, "Project vault locked.")
        }
        vaultScopes.set(sc, { scope: sc, locked: true })
        logEvent("vault_lock", { scope: sc, canceled: [...toCancel] })
        broadcastStatus()
        return sendJson(res, 200, { scope: sc, locked: true })
      }

      if (method === "POST" && (pathname === "/v1/project-gone" || pathname.startsWith("/v1/project-gone/"))) {
        await readBody(req)
        return sendEmpty(res, 204)
      }

      if (method === "GET" && pathname.startsWith("/v1/logs/")) {
        res.writeHead(200, { "content-type": "text/plain", date: new Date().toUTCString() })
        res.end("")
        return
      }

      logEvent("unhandled_machine_req", { method, pathname })
      sendJson(res, 404, { error: { kind: "not_found", code: "not_found", message: `${method} ${pathname}` } })
    } catch (err) {
      logEvent("machine_handler_error", { error: String(err) })
      try {
        sendJson(res, 500, { error: { kind: "internal", code: "mock_error", message: String(err) } })
      } catch {}
    }
  },
)

machineServer.on("tlsClientError", (err) => {
  logEvent("tls_client_error", { message: err?.message || String(err), code: err?.code })
})
machineServer.on("sessionError", (err) => {
  logEvent("h2_session_error", { message: err?.message || String(err), code: err?.code })
})
const reached = new Set()
machineServer.on("connection", (sock) => { if (controlConfig.dead) return sock.destroy(); reached.add(sock); sock.on("close", () => reached.delete(sock)); sock.on("error", () => {}) })
machineServer.on("secureConnection", (sock) => {
  logEvent("tls_connected", { alpn: sock.alpnProtocol, cipher: sock.getCipher?.() })
})

// ── 4. Mock TensorHub HTTP server (model cards + test control API) ───────────────────────
const hubServer = http.createServer(async (req, res) => {
  const url = new URL(req.url || "/", "http://127.0.0.1")
  const pathname = url.pathname

  if (req.method === "GET" && pathname === "/__control/state") {
    const liveRuns = [...runs.values()].map((r) => ({
      id: r.id,
      number: r.number,
      target: r.target,
      priority: r.spec?.priority || "normal",
      state: r.state,
      settled: r.settled,
      gpus: r.gpus,
      scope: r.scope,
    }))
    return sendJson(res, 200, {
      runs: liveRuns,
      heldRenders: [...heldRenders],
      completedVideoRenders,
      config: { ...controlConfig },
      events: eventLog.slice(-120),
    })
  }

  if (req.method === "POST" && pathname === "/__control/config") {
    const raw = await readBody(req)
    const body = JSON.parse(raw.toString("utf8") || "{}")
    if (typeof body.holdNextRender === "boolean") controlConfig.holdNextRender = body.holdNextRender
    if (typeof body.silentHub === "boolean") controlConfig.silentHub = body.silentHub
    if (typeof body.oneByOne === "boolean") Object.assign(controlConfig, { oneByOne: body.oneByOne, freeAt: 0 })
    if (typeof body.renderMs === "number") controlConfig.renderMs = body.renderMs
    if (body.proposeSays) controlConfig.proposeSays = body.proposeSays
    if ("loading" in body) controlConfig.loading = body.loading
    if ("noQwen" in body) { controlConfig.noQwen = body.noQwen; broadcastStatus() }
    if ("gone" in body) controlConfig.gone = body.gone
    if ("dead" in body) { controlConfig.dead = body.dead; if (body.dead) for (const sock of reached) sock.destroy() }
    if (body.times) controlConfig.times = body.times
    if ("other" in body) controlConfig.other = body.other
    if (body.mara) controlConfig.mara = body.mara
    if (typeof body.failNext === "number") controlConfig.failNext = body.failNext
    if (typeof body.plays === "boolean") controlConfig.plays = body.plays
    if (Array.isArray(body.script)) controlConfig.script = body.script
    if (typeof body.askMs === "number") controlConfig.askMs = body.askMs
    if (typeof body.brain === "string") controlConfig.brain = body.brain
    if (typeof body.proposeMaxRenders === "number") controlConfig.proposeMaxRenders = body.proposeMaxRenders
    if (typeof body.proposeMaxRetries === "number") controlConfig.proposeMaxRetries = body.proposeMaxRetries
    logEvent("control_config", controlConfig)
    return sendJson(res, 200, { ok: true, config: { ...controlConfig } })
  }

  if (req.method === "POST" && pathname === "/__control/release-render") {
    const raw = await readBody(req)
    const body = JSON.parse(raw.toString("utf8") || "{}")
    if (typeof body.holdNextRender === "boolean") controlConfig.holdNextRender = body.holdNextRender
    const released = []
    for (const runId of [...heldRenders]) {
      const r = runs.get(runId)
      if (r && !r.settled) {
        finishVideoRun(r)
        released.push(runId)
      } else {
        heldRenders.delete(runId)
      }
    }
    logEvent("control_release", { released, holdNextRender: controlConfig.holdNextRender })
    return sendJson(res, 200, { ok: true, released })
  }

  const modelMatch = /^\/v1\/models\/([^/]+)\/([^/]+)$/.exec(pathname)
  if (req.method === "GET" && modelMatch) {
    const org = decodeURIComponent(modelMatch[1])
    const name = decodeURIComponent(modelMatch[2])
    const repo = `${org}/${name}`
    const known = MODELS_CATALOG.find((m) => m.repository === repo)
    const card = {
      model: { org, name, kind: "base", role: "model" },
      releases: [
        {
          version: known ? known.release : "0.1.0",
          created_at: "2026-01-01T00:00:00Z",
          mirror: false,
          by_admin: false,
          lanes: {
            int8: {
              checkpoint: known
                ? known.tree
                : `sha256:${crypto.createHash("sha256").update(repo).digest("hex")}`,
              length: 1024,
              header: { sha256: "", length: 0 },
              bytes: known ? known.bytes : 4_000_000_000,
              kinds: ["base"],
            },
          },
          warnings: [],
        },
      ],
      checkpoints: [],
    }
    res.writeHead(200, { "content-type": "application/vnd.cozy.model+json;version=2" })
    res.end(JSON.stringify(card))
    return
  }

  // The account of this pretended Hub: its one rental, with a price.
  const rental = { rental_id: "r-mock-1", name: "mock-gpu", machine_name: "mock-gpu", state: "ready", requested_accelerator_model: "RTX 4090", accelerator_count: 1, provider: "mock",
    cert_pem: String(certPem), worker_id: WORKER_ID, worker_address: `127.0.0.1:${machineServer.address()?.port}`, hourly_rate_usd_micros: Number(process.env.HOURLY || 1_200_000), spend_usd_micros: 0, spend_basis: "estimate", created_at: "2026-12-29T00:00:00Z" }
  const other = controlConfig.other === true ? { ...rental, rental_id: "r-mock-2", name: "mock-two", machine_name: "mock-two" } : controlConfig.other
  if (req.method === "GET" && pathname === "/v1/rentals") return controlConfig.silentHub ? sendJson(res, 503, { error: { kind: "unavailable", code: "down", message: "down" } }) : sendJson(res, 200, { rentals: [...(controlConfig.gone ? [{ ...rental, state: "released", ended_at: "2026-12-29T01:00:00Z" }] : [rental]), ...(other ? [other] : [])] })
  if (req.method === "GET" && pathname === "/v1/rentals/r-mock-1") return sendJson(res, 200, controlConfig.gone ? { ...rental, state: "released" } : rental)
  // RELEASED: the rental is ended as asked.
  if ((req.method === "DELETE" || req.method === "POST") && pathname.startsWith("/v1/rentals/r-mock-1")) { controlConfig.gone = true; return sendJson(res, 200, { ...rental, state: "released", ended_at: new Date().toISOString() }) }
  if (req.method === "GET" && pathname === "/v1/rentals/r-mock-2" && other) return sendJson(res, 200, other)
  if (req.method === "GET" && pathname === "/v1/accounts/current") return sendJson(res, 200, { name: "mock", user_id: "u-mock", orgs: [] })
  const at = `http://${req.headers.host}`
  if (pathname === "/v1/execution-environment") return sendJson(res, 200, { environment: { TENSORHUB_ORIGIN: at, TENSORHUB_PUBLIC_ORIGIN: at } })
  if (pathname === "/.well-known/oauth-protected-resource") return sendJson(res, 200, { resource: at, authorization_servers: [], authorization_details_types_supported: [] })
  if (pathname.endsWith("/device-keys/login/begin")) return sendJson(res, 200, { challenge_id: "chl", challenge: Buffer.alloc(32, 7).toString("base64url") })
  if (pathname.endsWith("/device-keys/login/finish")) return sendJson(res, 200, { token_set: { token_type: "Bearer", access_token: "mock", expires_in: 3600 }, device_key: { id: "key-mock" } })
  if (req.method === "POST" && /token/.test(pathname)) return sendJson(res, 200, { access_token: "mock", token_type: "Bearer", expires_in: 3600 })
  logEvent("hub_req", { method: req.method, pathname })
  if (req.method === "GET" && pathname === "/v1/guides") {
    return sendJson(res, 200, { guides: [] })
  }

  if (req.method === "GET" && pathname === "/v1/rental-skus") {
    return sendJson(res, 200, { rental_skus: [] })
  }

  return sendJson(res, 404, { error: { kind: "not_found", code: "not_found", message: pathname } })
})

await Promise.all([
  new Promise((resolve) => hubServer.listen(HUB_PORT, "127.0.0.1", resolve)),
  new Promise((resolve) => machineServer.listen(MACHINE_PORT, "127.0.0.1", resolve)),
])

const hubPort = hubServer.address().port
const machinePort = machineServer.address().port
const ready = {
  hubPort,
  hubUrl: `http://127.0.0.1:${hubPort}`,
  machinePort,
  machineAddress: `127.0.0.1:${machinePort}`,
  pinHex,
  workerId: WORKER_ID,
  takeClips: TAKE_CLIPS.map((c) => ({ digest: c.digest, bytes: c.length })),
}

if (READY_FILE) {
  fs.writeFileSync(READY_FILE, JSON.stringify(ready, null, 2))
}
process.stdout.write(JSON.stringify(ready) + "\n")

function shutdown() {
  for (const w of statusWatchers) {
    try { w.end() } catch {}
  }
  for (const w of gpuWatchers) {
    try { w.end() } catch {}
  }
  hubServer.close()
  machineServer.close()
  process.exit(0)
}
process.on("SIGTERM", shutdown)
process.on("SIGINT", shutdown)
