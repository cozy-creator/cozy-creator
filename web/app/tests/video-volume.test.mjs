import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)

// Minimal browser globals needed by pure-TS modules in Node test runs.
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    addEventListener() {},
    removeEventListener() {},
    createElement() {
      return createMockVideo()
    },
  }
}
if (typeof globalThis.requestAnimationFrame !== "function") {
  globalThis.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 0)
}
if (typeof globalThis.cancelAnimationFrame !== "function") {
  globalThis.cancelAnimationFrame = (id) => clearTimeout(id)
}
if (typeof globalThis.HTMLMediaElement === "undefined") {
  globalThis.HTMLMediaElement = { HAVE_METADATA: 1, HAVE_CURRENT_DATA: 2 }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-video-volume-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const reactStubPath = path.join(tmpDir, "__react_stub__.mjs")
fs.writeFileSync(
  reactStubPath,
  "export function useSyncExternalStore(_sub, getSnapshot) { return getSnapshot() }\n",
)

function compileIsolated(caseName, filename, compiled) {
  if (compiled.has(filename)) return compiled.get(filename)
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, caseName, rel.replace(/\.ts$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let outputText = stripTypeScriptTypes(source, { mode: "transform" })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (specifier === "react") {
      return `from ${quote}${pathToFileURL(reactStubPath).href}${quote}`
    }
    if (!specifier.startsWith(".")) return whole
    const base = path.resolve(path.dirname(filename), specifier)
    const found = [base, `${base}.ts`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
    if (!found) return whole
    const resolved = compileIsolated(caseName, found, compiled)
    return `from ${quote}${pathToFileURL(resolved).href}${quote}`
  })
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

let caseCounter = 0
async function loadFresh(relPaths) {
  const caseName = `case-${++caseCounter}`
  const compiled = new Map()
  const out = {}
  for (const rel of relPaths) {
    const entry = compileIsolated(caseName, path.join(appDir, "src", rel), compiled)
    out[rel] = await import(pathToFileURL(entry).href)
  }
  return out
}

function makeMemoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial))
  return {
    data,
    getItem(key) {
      return data.has(key) ? data.get(key) : null
    },
    setItem(key, value) {
      data.set(key, String(value))
    },
    removeItem(key) {
      data.delete(key)
    },
    clear() {
      data.clear()
    },
  }
}

function setStorage(storage) {
  Object.defineProperty(globalThis, "localStorage", {
    value: storage,
    writable: true,
    configurable: true,
  })
}

function createMockVideo() {
  const listeners = new Map()
  return {
    volume: 1,
    muted: false,
    paused: true,
    currentTime: 0,
    duration: 10,
    seeking: false,
    readyState: 2,
    preload: "",
    playsInline: false,
    listeners,
    addEventListener(name, fn) {
      if (!listeners.has(name)) listeners.set(name, new Set())
      listeners.get(name).add(fn)
    },
    removeEventListener(name, fn) {
      listeners.get(name)?.delete(fn)
    },
    play() {
      this.paused = false
      return Promise.resolve()
    },
    pause() {
      this.paused = true
    },
    remove() {
      this.removed = true
    },
  }
}

test("defaults to volume 1 and muted false, and persists changes to localStorage", async () => {
  const storage = makeMemoryStorage()
  setStorage(storage)

  const { "canvas/timeline/audio.ts": audio } = await loadFresh(["canvas/timeline/audio.ts"])

  assert.equal(audio.playerVolume.get(), 1)
  assert.equal(audio.playerMuted.get(), false)

  audio.setPlayerVolume(0.45)
  assert.equal(audio.playerVolume.get(), 0.45)
  assert.equal(audio.playerMuted.get(), false)
  assert.equal(storage.getItem("cozy.video.volume"), "0.45")
  assert.equal(storage.getItem("cozy.video.muted"), "false")

  audio.togglePlayerMute()
  assert.equal(audio.playerMuted.get(), true)
  assert.equal(audio.playerVolume.get(), 0.45)
  assert.equal(storage.getItem("cozy.video.muted"), "true")

  // Fresh module load restores persisted volume and muted flag.
  const { "canvas/timeline/audio.ts": reloaded } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(reloaded.playerVolume.get(), 0.45)
  assert.equal(reloaded.playerMuted.get(), true)
})

test("handles absent, throwing, and malformed localStorage gracefully", async () => {
  // Absent localStorage (e.g. SSR).
  setStorage(undefined)
  const { "canvas/timeline/audio.ts": noStorage } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(noStorage.playerVolume.get(), 1)
  assert.equal(noStorage.playerMuted.get(), false)
  assert.doesNotThrow(() => noStorage.setPlayerVolume(0.3))
  assert.equal(noStorage.playerVolume.get(), 0.3)

  // Throwing localStorage (e.g. restricted private browsing).
  setStorage({
    getItem() {
      throw new Error("SecurityError")
    },
    setItem() {
      throw new Error("QuotaExceededError")
    },
  })
  const { "canvas/timeline/audio.ts": throwing } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(throwing.playerVolume.get(), 1)
  assert.equal(throwing.playerMuted.get(), false)
  assert.doesNotThrow(() => throwing.togglePlayerMute())
  assert.equal(throwing.playerMuted.get(), true)

  // Malformed stored values fall back cleanly.
  for (const bad of ["", "   ", "not-a-number", "NaN", "Infinity", "-Infinity"]) {
    setStorage(makeMemoryStorage({ "cozy.video.volume": bad, "cozy.video.muted": "not-bool" }))
    const { "canvas/timeline/audio.ts": mod } = await loadFresh(["canvas/timeline/audio.ts"])
    assert.equal(mod.playerVolume.get(), 1, `bad stored volume ${JSON.stringify(bad)} should default to 1`)
    assert.equal(mod.playerMuted.get(), false)
  }

  // Out-of-range finite stored values clamp to [0, 1].
  setStorage(makeMemoryStorage({ "cozy.video.volume": "2.5" }))
  const { "canvas/timeline/audio.ts": high } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(high.playerVolume.get(), 1)

  setStorage(makeMemoryStorage({ "cozy.video.volume": "-0.5" }))
  const { "canvas/timeline/audio.ts": low } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(low.playerVolume.get(), 0)
})

test("setPlayerVolume and togglePlayerMute handle zero, unmute restore, auto-unmute, and clamping", async () => {
  const storage = makeMemoryStorage()
  setStorage(storage)

  const { "canvas/timeline/audio.ts": audio } = await loadFresh(["canvas/timeline/audio.ts"])

  // Set non-zero volume, then drag to 0 -> mutes while remembering last non-zero.
  audio.setPlayerVolume(0.6)
  audio.setPlayerVolume(0)
  assert.equal(audio.playerVolume.get(), 0)
  assert.equal(audio.playerMuted.get(), true)

  // Unmuting restores the last non-zero volume (0.6).
  audio.togglePlayerMute()
  assert.equal(audio.playerMuted.get(), false)
  assert.equal(audio.playerVolume.get(), 0.6)
  assert.equal(storage.getItem("cozy.video.volume"), "0.6")
  assert.equal(storage.getItem("cozy.video.muted"), "false")

  // Muting then dragging volume > 0 automatically unmutes.
  audio.togglePlayerMute()
  assert.equal(audio.playerMuted.get(), true)
  audio.setPlayerVolume(0.25)
  assert.equal(audio.playerMuted.get(), false)
  assert.equal(audio.playerVolume.get(), 0.25)

  // Out-of-range values clamp to [0, 1]; NaN is ignored.
  audio.setPlayerVolume(5)
  assert.equal(audio.playerVolume.get(), 1)
  assert.equal(audio.playerMuted.get(), false)

  audio.setPlayerVolume(-0.3)
  assert.equal(audio.playerVolume.get(), 0)
  assert.equal(audio.playerMuted.get(), true)

  audio.setPlayerVolume(Number.NaN)
  assert.equal(audio.playerVolume.get(), 0)
  assert.equal(audio.playerMuted.get(), true)

  // Starting at stored 0 volume: togglePlayerMute restores default 1.
  setStorage(makeMemoryStorage({ "cozy.video.volume": "0", "cozy.video.muted": "true" }))
  const { "canvas/timeline/audio.ts": fromZero } = await loadFresh(["canvas/timeline/audio.ts"])
  assert.equal(fromZero.playerVolume.get(), 0)
  assert.equal(fromZero.playerMuted.get(), true)
  fromZero.togglePlayerMute()
  assert.equal(fromZero.playerMuted.get(), false)
  assert.equal(fromZero.playerVolume.get(), 1)
})

test("VideoPlayback.attach applies audio immediately, syncs reactively, and unsubscribes on detach", async () => {
  setStorage(makeMemoryStorage({ "cozy.video.volume": "0.35", "cozy.video.muted": "false" }))

  const loaded = await loadFresh(["canvas/timeline/audio.ts", "canvas/timeline/playback.ts"])
  const audio = loaded["canvas/timeline/audio.ts"]
  const { VideoPlayback } = loaded["canvas/timeline/playback.ts"]

  const playback = new VideoPlayback(24)
  const video1 = createMockVideo()

  // Initial attach applies stored volume/muted immediately.
  playback.attach(video1)
  assert.equal(video1.volume, 0.35)
  assert.equal(video1.muted, false)

  // Volume change updates attached video reactively.
  audio.setPlayerVolume(0.8)
  assert.equal(video1.volume, 0.8)
  assert.equal(video1.muted, false)

  // Mute toggle updates attached video reactively.
  audio.togglePlayerMute()
  assert.equal(video1.muted, true)
  assert.equal(video1.volume, 0.8)

  // Dragging to 0 mutes; unmuting restores 0.8.
  audio.setPlayerVolume(0)
  assert.equal(video1.volume, 0)
  assert.equal(video1.muted, true)

  audio.togglePlayerMute()
  assert.equal(video1.volume, 0.8)
  assert.equal(video1.muted, false)

  // Detach stops updating video1.
  playback.attach(null)
  audio.setPlayerVolume(0.1)
  audio.togglePlayerMute()
  assert.equal(video1.volume, 0.8)
  assert.equal(video1.muted, false)

  // Attaching a second video picks up the latest shared state.
  const video2 = createMockVideo()
  playback.attach(video2)
  assert.equal(video2.volume, 0.1)
  assert.equal(video2.muted, true)
  playback.attach(null)
})

test("Preview applies shared audio to its video element and cleans up on stop", async () => {
  setStorage(makeMemoryStorage({ "cozy.video.volume": "0.5", "cozy.video.muted": "true" }))

  const loaded = await loadFresh(["canvas/timeline/audio.ts", "canvas/timeline/Preview.ts"])
  const audio = loaded["canvas/timeline/audio.ts"]
  const { Preview } = loaded["canvas/timeline/Preview.ts"]

  const createdVideos = []
  const prevCreateElement = globalThis.document.createElement
  globalThis.document.createElement = (tag) => {
    if (tag === "video") {
      const video = createMockVideo()
      createdVideos.push(video)
      return video
    }
    return prevCreateElement(tag)
  }

  try {
    const client = {
      file: (_projectId, clipPath) => `/files/${clipPath}`,
      transport: {
        play: async () => ({ stop() {} }),
      },
    }
    const preview = new Preview(client, "proj-1")
    const holder = { append() {} }
    preview.attach(holder, null)
    preview.edit(
      {
        placed: [
          {
            index: 0,
            at: 0,
            in: 0,
            out: 24,
            frames: 24,
            x: 0,
            w: 100,
            clip: { clip: "shot", path: "shot.mp4", kind: "video" },
          },
        ],
        frames: 24,
        scale: 1,
        width: 100,
      },
      24,
    )

    preview.play()
    assert.equal(createdVideos.length, 1)
    const video = createdVideos[0]
    assert.equal(video.volume, 0.5)
    assert.equal(video.muted, true)

    audio.setPlayerVolume(0.75)
    assert.equal(video.volume, 0.75)
    assert.equal(video.muted, false)

    audio.togglePlayerMute()
    assert.equal(video.muted, true)

    preview.stop()
    audio.setPlayerVolume(0.2)
    // Stopped preview must no longer mutate the removed video element.
    assert.equal(video.volume, 0.75)
    assert.equal(video.muted, true)
  } finally {
    globalThis.document.createElement = prevCreateElement
  }
})
