import { expect, type Locator, type Page, type TestInfo } from "@playwright/test"
import { execFileSync } from "node:child_process"
import crypto from "node:crypto"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import type { ModelTarget } from "../../sdk/ts/src/models.gen"

export const SCRATCH_PREFIX = "_journey_"
export const COZY_BIN = process.env.COZY_BIN ?? "cozy"
export const GPU_MACHINE = process.env.COZY_JOURNEY_MACHINE ?? "local"
/** The tools the journeys use. One that leaves the catalog no longer typechecks here. */
const TOOLS = { image: "flux.3-klein/image", video: "minimax-h3/generate", videoEdit: "minimax-h3/edit", chat: "qwen3.5/write", ask: "qwen4/ask" } as const satisfies Record<string, ModelTarget>
export const IMAGE_TOOL = process.env.COZY_JOURNEY_IMAGE_TOOL ?? TOOLS.image
/** What a box holds of it. */
export const IMAGE_MODEL = IMAGE_TOOL.replace(/\/[^/]+$/, "")
export const VIDEO_TOOL = process.env.COZY_JOURNEY_VIDEO_TOOL ?? TOOLS.video
export const VIDEO_MODEL = VIDEO_TOOL.replace(/\/[^/]+$/, "")
export const CHAT_TOOL = process.env.COZY_JOURNEY_CHAT_TOOL ?? TOOLS.chat
export const VIDEO_EDIT_TOOL = TOOLS.videoEdit
export const ASK_TOOL = TOOLS.ask

export interface CanvasInspectionHandle {
  camera(): { x: number; y: number; zoom: number }
  names(): string[]
  selectedNames(): string[]
  cards(): Array<{
    name: string
    shownName: string
    selected: boolean
    state: string | null
    drawn: boolean
    bounds: { x: number; y: number; width: number; height: number }
    body: { x: number; y: number; width: number; height: number }
    title: { x: number; y: number; width: number; height: number }
    rendered: {
      chips: Array<{ text: string; missing: boolean }>
      media: { ready: boolean; failed: boolean; width: number; height: number }
    } | null
  }>
  pointFor(name: string, part: string): { x: number; y: number } | null
  interaction(): { active: boolean; dragging: boolean; focused: string | null }
  idleNow(): boolean
  idle(): Promise<void>
  resources(): {
    textures: number
    totalCards: number
    loadedCards: number
    graphics: { backend: string; state: string } | null
  }
}

/** Guard against touching non-scratch paths or running with COZY_HOME override. */
export function assertSafeEnvironment(): void {
  if (process.env.COZY_HOME) {
    throw new Error(
      "COZY_HOME is set; unset COZY_HOME so web/journeys always talks to the real ~/.cozy Calcifer (or ephemeral HOME in CI).",
    )
  }
}

export function assertScratchPath(dir: string): void {
  const base = path.basename(dir)
  if (!base.startsWith(SCRATCH_PREFIX)) {
    throw new Error(`Protected-path guard refused non-scratch directory: ${dir}`)
  }
  const abs = path.resolve(dir)
  const tmp = path.resolve(os.tmpdir())
  if (!abs.startsWith(tmp + path.sep)) {
    throw new Error(`Protected-path guard refused directory outside tmpdir (${tmp}): ${abs}`)
  }
}

export function allocateScratchDir(tag: string): { projectDir: string; supportDir: string } {
  assertSafeEnvironment()
  const root = path.join(os.tmpdir(), "cozy-journeys-ui")
  fs.mkdirSync(root, { recursive: true })
  const rand = crypto.randomBytes(4).toString("hex")
  const stamp = new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15)
  const id = `${SCRATCH_PREFIX}${tag}_${stamp}_${rand}`
  const projectDir = path.join(root, id)
  const supportDir = path.join(root, `${id}_support`)
  assertScratchPath(projectDir)
  fs.mkdirSync(supportDir, { recursive: true })
  return { projectDir, supportDir }
}

/** Run real `cozy` CLI command (never setting COZY_HOME). */
export function runCozy(args: string[], cwd: string, input?: string): string {
  assertSafeEnvironment()
  const env = { ...process.env }
  delete env.COZY_HOME
  try {
    return execFileSync(COZY_BIN, args, {
      cwd,
      env,
      input,
      encoding: "utf8",
      stdio: ["pipe", "pipe", "pipe"],
    })
  } catch (error) {
    // With --json it says why on stdout.
    const { stdout, stderr } = error as { stdout?: string; stderr?: string }
    throw new Error(`cozy ${args.join(" ")}: ${[stdout, stderr].filter(Boolean).join("\n").trim() || error}`, { cause: error })
  }
}

export interface ScratchProjectHandle {
  projectDir: string
  supportDir: string
  passphrase: string
  passphraseFile: string
  code: string
  url: string
  /** Where its files can be read while it's open. */
  view: string
  cleanup(): void
}

/** Create an encrypted scratch project via the real `cozy new` CLI with RAII cleanup. */
export function createScratchProject(tag: string): ScratchProjectHandle {
  const { projectDir, supportDir } = allocateScratchDir(tag)
  const passphrase = `cozy-ui-${crypto.randomBytes(8).toString("hex")}`
  const passphraseFile = path.join(supportDir, "pass.txt")
  fs.writeFileSync(passphraseFile, `${passphrase}\n`, { mode: 0o600 })
  const raw = runCozy(
    ["new", projectDir, "--passphrase-file", passphraseFile, "--no-open", "--json"],
    supportDir,
  )
  const created = JSON.parse(raw.trim().split("\n").pop() ?? "{}") as {
    code: string
    url?: string
    view?: string
  }
  if (!created.code) {
    throw new Error(`cozy new did not return a project code: ${raw}`)
  }
  return {
    projectDir,
    supportDir,
    passphrase,
    passphraseFile,
    code: created.code,
    url: `/p/${created.code}`,
    view: created.view ?? projectDir,
    cleanup() {
      cleanupScratchDir(projectDir, supportDir)
    },
  }
}

/** `node`, whose take is a file made here, encoded as `how` says. */
export function filed(scratch: ScratchProjectHandle, node: string, kind: "image" | "video", source: string, how: string[] = []) {
  const file = path.join(scratch.supportDir, `${node}.${kind === "image" ? "png" : "mp4"}`)
  execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "lavfi", "-i", source, ...(kind === "image" ? ["-frames:v", "1"] : ["-t", "5", "-pix_fmt", "yuv420p"]), ...how, file])
  return `${node}:\n  kind: ${kind}\n  takes:\n    - file: ${file}\n`
}

export function cleanupScratchDir(projectDir: string, supportDir: string): void {
  assertScratchPath(projectDir)
  try {
    if (fs.existsSync(projectDir)) {
      runCozy(["lock", projectDir], fs.existsSync(supportDir) ? supportDir : os.tmpdir())
    }
  } catch {
    // Best-effort lock before deleting scratch dir.
  }
  try {
    fs.rmSync(projectDir, { recursive: true, force: true })
  } catch {
    // ignore
  }
  try {
    fs.rmSync(supportDir, { recursive: true, force: true })
  } catch {
    // ignore
  }
}

const NO_ANSWER = "net::ERR_"

/** Captures console errors, CSP violations, uncaught pageerrors, and unexpected HTTP 5xx responses on `page`. */
export class PageHealthGuard {
  readonly consoleErrors: string[] = []
  readonly cspViolations: string[] = []
  readonly pageErrors: string[] = []
  readonly http5xx: string[] = []
  private expected = new Set<string>()
  private readonly answers: { method: string; path: RegExp; status: number }[] = []

  constructor(private readonly page: Page) {
    // Bridge DOM SecurityPolicyViolationEvents into console.error so CSP blocks (including
    // blob:/worker-src/script-src/media-src refusals) always fail assertClean() synchronously.
    void page.addInitScript(() => {
      window.addEventListener("securitypolicyviolation", (ev) => {
        console.error(
          `[CSP violation] directive=${ev.effectiveDirective || ev.violatedDirective} blockedURI=${ev.blockedURI || "(inline)"}`,
        )
      })
    })
    page.on("console", (msg) => {
      if (msg.type() === "error") {
        // What Chromium says of a refused request doesn't name it.
        const { url } = msg.location()
        if (this.answers.some((one) => msg.text().includes(`status of ${one.status}`) && one.path.test(URL.parse(url)?.pathname ?? ""))) return
        const text = msg.text().startsWith("Failed to load resource") ? `${msg.text()} ${url}` : msg.text()
        if (![...this.expected].some((expected) => text.includes(expected))) {
          this.consoleErrors.push(text)
          if (
            text.includes("[CSP violation]") ||
            /Content Security Policy/i.test(text)
          ) {
            this.cspViolations.push(text)
          }
        }
      }
    })
    page.on("pageerror", (err) => {
      this.pageErrors.push(String(err))
    })
    page.on("response", (res) => {
      if (this.answers.some((one) => res.status() === one.status && res.request().method() === one.method && one.path.test(new URL(res.url()).pathname))) return
      if (res.status() >= 500 && !(res.status() === 503 && this.expected.has(NO_ANSWER))) {
        this.http5xx.push(`${res.status()} ${res.request().method()} ${res.url()}`)
      }
    })
  }

  /** Temporarily permit Chromium's built-in console log for an expected 4xx response (e.g. 409 project_locked). */
  async expectHttpStatus<T>(status: number, fn: () => Promise<T>): Promise<T> {
    if (status >= 500) {
      throw new Error(`PageHealthGuard never permits HTTP 5xx (${status})`)
    }
    return this.expecting(`status of ${status}`, fn)
  }

  /** Temporarily permit requests that reach no Calcifer, or one on its way out (503), as it restarts. */
  expectNoAnswer<T>(fn: () => Promise<T>): Promise<T> {
    return this.expecting(NO_ANSWER, () => this.expecting("status of 503", fn))
  }

  /** Permit this answer to this request alone, whenever it comes and as often as the page asks again: the runner has no model to answer it. */
  expectAnswer(method: string, path: RegExp, status: number): void {
    this.answers.push({ method, path, status })
  }

  private async expecting<T>(text: string, fn: () => Promise<T>): Promise<T> {
    this.expected.add(text)
    try {
      return await fn()
    } finally {
      this.expected.delete(text)
    }
  }

  assertClean(context: string): void {
    const problems: string[] = []
    if (this.cspViolations.length) {
      problems.push(`CSP violation (${this.cspViolations.length}):\n  ${this.cspViolations.join("\n  ")}`)
    }
    if (this.consoleErrors.length) {
      problems.push(`console.error (${this.consoleErrors.length}):\n  ${this.consoleErrors.join("\n  ")}`)
    }
    if (this.pageErrors.length) {
      problems.push(`pageerror (${this.pageErrors.length}):\n  ${this.pageErrors.join("\n  ")}`)
    }
    if (this.http5xx.length) {
      problems.push(`HTTP 5xx (${this.http5xx.length}):\n  ${this.http5xx.join("\n  ")}`)
    }
    if (problems.length) {
      throw new Error(`PageHealthGuard failed (${context}):\n${problems.join("\n")}`)
    }
  }
}

/** Resolve a durable evidence directory configurable via COZY_JOURNEY_ARTIFACTS or Playwright's --output dir. */
export function resolveEvidenceDir(journeySlug: string, testInfo: TestInfo): string {
  const configuredRoot = process.env.COZY_JOURNEY_ARTIFACTS?.trim()
  const dir = configuredRoot
    ? path.join(configuredRoot, "evidence", journeySlug)
    : path.join(testInfo.outputDir, "evidence", journeySlug)
  fs.mkdirSync(dir, { recursive: true })
  return dir
}

/** Numbered screenshot helper saving `step_01_<slug>.png`, `step_02_<slug>.png`, ... */
export class StepScreenshots {
  private seq = 0
  private readonly dir: string

  constructor(journeySlug: string, testInfo: TestInfo) {
    const root = process.env.COZY_JOURNEY_ARTIFACTS ?? path.resolve("artifacts")
    this.dir = path.join(root, "screenshots", journeySlug)
    fs.mkdirSync(this.dir, { recursive: true })
    void testInfo
  }

  async snap(page: Page, slug: string): Promise<string> {
    this.seq += 1
    const num = String(this.seq).padStart(2, "0")
    const out = path.join(this.dir, `step_${num}_${slug}.png`)
    await page.screenshot({ path: out, fullPage: false })
    return out
  }
}

/** Wait until `.canvas-root` is mounted, PixiJS renderer is ready, and `canvasInspection.idle()` settles. */
export async function waitForCanvasReady(page: Page): Promise<void> {
  await expect(page.locator(".canvas-root")).toBeVisible({ timeout: 25_000 })
  await page.waitForFunction(() => {
    const root = document.querySelector(".canvas-root") as (HTMLDivElement & { canvasInspection?: CanvasInspectionHandle }) | null
    const insp = root?.canvasInspection
    if (!insp) return false
    const res = insp.resources()
    return res.graphics?.state === "ready"
  }, { timeout: 25_000 })
  await page.evaluate(async () => {
    const root = document.querySelector(".canvas-root") as (HTMLDivElement & { canvasInspection?: CanvasInspectionHandle }) | null
    await root?.canvasInspection?.idle()
  })
}

export async function readInspection<T>(
  page: Page,
  fn: (insp: CanvasInspectionHandle) => T,
): Promise<T> {
  return page.evaluate((fnSrc) => {
    const root = document.querySelector(".canvas-root") as (HTMLDivElement & { canvasInspection?: CanvasInspectionHandle }) | null
    const insp = root?.canvasInspection
    if (!insp) throw new Error("canvasInspection not attached to .canvas-root")
    const runner = new Function("insp", `return (${fnSrc})(insp)`) as (i: CanvasInspectionHandle) => T
    return runner(insp)
  }, fn.toString())
}

/** Measure luma stddev of an HTMLImageElement or HTMLVideoElement drawn onto an offscreen 2D canvas. */
export async function sampleElementPixelStddev(page: Page, selector: string): Promise<{ width: number; height: number; stddev: number }> {
  return page.evaluate((sel) => {
    const el = document.querySelector(sel) as HTMLImageElement | HTMLVideoElement | null
    if (!el) throw new Error(`media element not found: ${sel}`)
    const w = el instanceof HTMLVideoElement ? el.videoWidth : el.naturalWidth
    const h = el instanceof HTMLVideoElement ? el.videoHeight : el.naturalHeight
    if (!w || !h) return { width: w, height: h, stddev: 0 }
    const sw = Math.min(w, 160)
    const sh = Math.min(h, 160)
    const canvas = document.createElement("canvas")
    canvas.width = sw
    canvas.height = sh
    const ctx = canvas.getContext("2d")
    if (!ctx) throw new Error("2d context unavailable")
    ctx.drawImage(el, 0, 0, sw, sh)
    const data = ctx.getImageData(0, 0, sw, sh).data
    let sum = 0
    let sumSq = 0
    const count = sw * sh
    for (let i = 0; i < data.length; i += 4) {
      const y = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]
      sum += y
      sumSq += y * y
    }
    const mean = sum / count
    const variance = Math.max(0, sumSq / count - mean * mean)
    return { width: w, height: h, stddev: Math.sqrt(variance) }
  }, selector)
}

/** Where `on` is once it has stood still for three looks: what lands, or a window of another size, moves the page once more a moment later. */
export async function still(on: Locator) {
  let was = "", looks = 0
  await expect.poll(async () => {
    const now = JSON.stringify(await on.boundingBox())
    looks = now !== "null" && now === was ? looks + 1 : 1
    was = now
    return looks
  }, { intervals: [150] }).toBeGreaterThanOrEqual(3)
  return JSON.parse(was) as { x: number; y: number; width: number; height: number }
}

/** Lays what Calcifer can't make here over what `page` hears of a project: each answer, and each event, goes through what `maker`, run in the page before
 *  anything else, gives back. A row comes with an answer and with an event, and the newer one counts: laid over answers alone, it's gone with the next
 *  event. `maker` can use nothing from outside itself. */
export async function layOver(page: Page, maker: () => (said: unknown, json: string) => unknown) {
  const install = (mark: ReturnType<typeof maker>) => {
    const own = window.fetch
    const marked = async (json: string) => JSON.stringify(await mark(JSON.parse(json), json))
    const line = async (one: string) => (one.startsWith("data:") && one.slice(5).trim().startsWith("{") ? `data: ${await marked(one.slice(5))}` : one)
    const events = (body: ReadableStream<Uint8Array>) => {
      let rest = ""
      const lines = new TransformStream<string, string>({
        async transform(text, to) {
          const all = (rest + text).split("\n")
          rest = all.pop() ?? ""
          for (const one of all) to.enqueue(`${await line(one)}\n`)
        },
        flush(to) { if (rest) to.enqueue(rest) },
      })
      return body.pipeThrough(new TextDecoderStream() as TransformStream<Uint8Array, string>).pipeThrough(lines).pipeThrough(new TextEncoderStream())
    }
    window.fetch = async (...asked) => {
      const answer = await own(...asked)
      const type = answer.headers.get("Content-Type") ?? ""
      if (!answer.ok) return answer
      if (type.includes("text/event-stream") && answer.body) return new Response(events(answer.body), answer)
      if (!answer.url.includes("/v1/projects/") || !type.includes("application/json")) return answer
      const body = await answer.text()
      return new Response(body ? await marked(body) : null, answer)
    }
  }
  await page.addInitScript({ content: `(${install})((${maker})())` })
}
