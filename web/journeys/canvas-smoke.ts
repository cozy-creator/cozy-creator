import { expect, test } from "@playwright/test"
import { randomInt } from "node:crypto"
import {
  createScratchProject,
  PageHealthGuard,
  readInspection,
  runCozy,
  sampleElementPixelStddev,
  StepScreenshots,
  waitForCanvasReady,
} from "./harness"

type Run = {
  id: string
  status: string
  machine?: string
  target: string
  reason?: { message?: string }
  memo?: { memoized?: boolean }
  execution_ms?: number
  progress?: { stage: string; completed?: number; bytes_done?: number }
  stalled?: { since_ms: number }
}

function requireMachine(dir: string, machine: string) {
  const list = JSON.parse(runCozy(["machine", "ls", "--json"], dir))
  const selected = list.machines.find((m: { name: string }) => m.name === machine)
  expect(selected?.state, `Named remote machine ${machine} must be ready`).toBe("ready")
  const pinned = JSON.parse(runCozy(["machine", "use", machine, "--json"], dir))
  expect(pinned.machines).toEqual([machine])
}

async function waitForRender(dir: string, machine: string): Promise<Run> {
  let previous = ""
  for (;;) {
    const { runs }: { runs: Run[] } = JSON.parse(runCozy(["run", "ls", "--full", "--json"], dir))
    for (const run of runs) {
      if (run.machine && run.machine !== machine) throw new Error(`Unexpected placement on ${run.machine}`)
      if (run.status === "failed" || run.status === "canceled" || run.stalled) {
        throw new Error(`Run ${run.id} ${run.stalled ? "stalled" : run.status}: ${run.reason?.message ?? run.progress?.stage}`)
      }
    }
    const run = runs.find((r) => r.target.includes("ltx-2.5/generate"))
    if (run) {
      const status = [run.id, run.machine, run.status, run.progress?.stage, run.progress?.completed, run.progress?.bytes_done].join(" ")
      if (status !== previous) console.log(status)
      previous = status
      if (run.status === "completed") return run
    }
    await new Promise((resolve) => setTimeout(resolve, 2000))
  }
}

test("Canvas smoke renders a video in a new encrypted project and plays its first take", async ({ page }, testInfo) => {
  const machine = process.env.COZY_JOURNEY_MACHINE?.trim()
  if (!machine || !/^[A-Za-z0-9][\w.-]*$/.test(machine) || /^(any|local|new)$/i.test(machine)) {
    throw new Error("Set COZY_JOURNEY_MACHINE to one named remote GPU you control")
  }
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("canvas-smoke", testInfo)
  const scratch = createScratchProject("video_smoke")
  try {
    const dir = scratch.projectDir
    console.log(`Scratch ${dir} on ${machine}`)
    requireMachine(dir, machine)
    // Disable speculative rewriting. Only the explicitly pinned video render should run.
    runCozy(["apply", "-f", "-"], dir, `shot:
  kind: video
  ltx-2.5/generate:
    prompt: ""
    duration_s: 2
    resolution: 720p
    aspect_ratio: "16:9"
    audio: true
    seed: ${randomInt(1, 2147483647)}
`)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await expect.poll(() => readInspection(page, (i) => i.names())).toEqual(["shot"])
    const beforePan = await readInspection(page, (i) => i.camera().y)
    await page.mouse.move(720, 180)
    await page.mouse.wheel(0, -40)
    await expect.poll(() => readInspection(page, (i) => i.camera().y)).not.toBe(beforePan)
    await waitForCanvasReady(page)
    await shots.snap(page, "canvas")
    const point = await readInspection(page, (i) => i.pointFor("shot", "body"))
    if (!point) throw new Error("Video card is missing")
    await page.mouse.dblclick(point.x, point.y)
    const focus = page.locator('section.focus-viewport[data-focused-asset="shot"]')
    await focus.getByRole("button", { name: "Off (Raw)", exact: true }).click()
    await expect(focus.locator('[data-prep-status="off"]')).toBeVisible()
    const prompt = focus.locator('[contenteditable][data-field="prompt"]')
    const words = "Ocean waves break against red lighthouse rocks. The camera pans slowly with the spray as the surf roars."
    await prompt.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(words, { delay: 65 })
    await expect(prompt).toContainText(words)
    await shots.snap(page, "typed_prompt")
    health.assertClean("before render")
    await focus.getByRole("button", { name: "Render", exact: true }).click()
    await shots.snap(page, "render_submitted")
    const run = await waitForRender(dir, machine)
    expect(run.machine).toBe(machine)
    expect(run.memo?.memoized).not.toBe(true)
    expect(run.execution_ms).toBeGreaterThan(0)
    await testInfo.attach("render", { contentType: "application/json", body: JSON.stringify(run) })

    const play = focus.getByRole("button", { name: "Play", exact: true })
    await expect(play).toBeVisible()
    await shots.snap(page, "take")
    await play.click()
    const video = focus.locator("video.live.video")
    await expect(video).toBeVisible()
    const time = () => video.evaluate((v: HTMLVideoElement) => v.currentTime)
    const start = await time()
    await expect.poll(time).toBeGreaterThan(start + 0.1)
    const frame = await sampleElementPixelStddev(page, "section.focus-viewport video.live.video")
    expect(frame.width).toBeGreaterThanOrEqual(256)
    expect(frame.height).toBeGreaterThanOrEqual(256)
    expect(frame.stddev).toBeGreaterThan(3)
    console.log({ run: run.id, machine, execution_ms: run.execution_ms, frame, start, end: await time() })
    await shots.snap(page, "playback")
    health.assertClean("playback")
  } catch (err) {
    await shots.snap(page, "failure").catch(() => {})
    throw err
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
