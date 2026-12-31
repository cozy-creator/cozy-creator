import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots } from "../harness"

const shot = (name: string, seconds: number, takes = "") => `${name}:\n  kind: video\n  minimax-h3:\n    prompt: "The ferry makes fast at the pier."\n    duration_s: ${seconds}\n${takes}`
const node = (scratch: ScratchProjectHandle, name: string) => JSON.parse(runCozy(["get", name, "--json"], scratch.projectDir)).nodes[name]
const clipsOf = (scratch: ScratchProjectHandle) => node(scratch, "film")["cozy/edit"].timeline.tracks[0].clips as { clip: string; in?: number; out?: number; frames?: number }[]
/** A film that gets brighter by 40 a second, so that its big picture says which second it shows. */
const BRIGHTER = "nullsrc=size=640x360:rate=24,geq=lum='16+T*40':cb=128:cr=128"

/** How bright the big picture is, as the second of `BRIGHTER` that has it. */
const secondShown = (page: Page) =>
  page.evaluate(() => {
    const monitor = document.querySelector(".tl-monitor")!
    const video = monitor.querySelector<HTMLVideoElement>(".tl-video:not(.off) video"), still = monitor.querySelector<HTMLCanvasElement>("canvas:not(.off)")
    const from = video?.videoWidth ? video : still?.width ? still : null
    if (!from) return -1
    const small = document.createElement("canvas")
    small.width = small.height = 1
    const context = small.getContext("2d")!
    context.drawImage(from, 0, 0, 1, 1)
    // Full range from the 16 to 235 it's kept in.
    return ((context.getImageData(0, 0, 1, 1).data[0] * 219) / 255) / 40
  })

for (const [width, height] of [[1440, 900], [1280, 720]]) {
  test.describe(`at ${width} x ${height}`, () => {
    test.use({ viewport: { width, height } })

    test(`UI-14: a clip on a Timeline is pulled longer and shorter by a handle at each end, and the film shows where it's cut (${width})`, async ({ page }, info) => {
      const health = new PageHealthGuard(page)
      const shots = new StepScreenshots(`ui-14-${width}`, info)
      const scratch = createScratchProject(`ui14_${width}`)
      try {
        const film = filed(scratch, "count", "video", BRIGHTER)
        runCozy(["apply", "-f", "-"], scratch.projectDir, film + filed(scratch, "pier", "image", "testsrc2=size=640x360") + shot("Plan", 10) + shot("Ours", 5, film.slice(film.indexOf("  takes:")))
          + `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(["Plan", "count", "Ours", "pier"].map((name) => ({ clip: `<${name}>` })))}\n`)
        await page.goto(`${scratch.url}/nodes/film`)
        await expect(page.locator(".tl-clip")).toHaveCount(4, { timeout: 20_000 })
        const clip = (name: string) => page.locator(`.tl-clip[data-name="${name}"]`)
        const second = async () => (await clip("Plan").boundingBox())!.width / node(scratch, "Plan")["minimax-h3"].duration_s
        const bubble = page.locator(".tl-bubble")
        const stands = async (name: string) => {
          let was = "", now = ""
          await expect.poll(async () => { was = now; now = JSON.stringify(await clip(name).boundingBox()); return now !== "null" && now === was }, { intervals: [150] }).toBe(true)
          return JSON.parse(now) as { x: number; y: number; width: number; height: number }
        }
        /** Pulls an end of clip `name` by so many seconds of the line, in steps as a hand does, and looks at it before letting go. */
        const pull = async (name: string, side: "in" | "out", seconds: number, held?: () => Promise<void>) => {
          const [was, by] = [await stands(name), seconds * (await second())]
          await clip(name).hover()
          const at = (await clip(name).locator(`.tl-handle.${side}`).boundingBox())!
          expect(at.width, "wide enough to grab").toBeGreaterThanOrEqual(10)
          await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2)
          expect(await page.evaluate(([x, y]) => getComputedStyle(document.elementFromPoint(x, y)!).cursor, [at.x + at.width / 2, at.y + at.height / 2])).toBe("ew-resize")
          await page.mouse.down()
          await page.mouse.move(at.x + at.width / 2 + by, at.y + at.height / 2, { steps: 12 })
          await expect(bubble).toBeVisible()
          const now = (await clip(name).boundingBox())!
          const moved = side === "in" ? now.x - was.x : now.x + now.width - was.x - was.width
          await held?.()
          await page.mouse.up()
          await expect(bubble).toHaveCount(0)
          return Math.abs(moved - by)
        }
        const length = () => node(scratch, "Plan")["minimax-h3"].duration_s
        const undo = page.locator(".history").getByRole("button", { name: "Undo", exact: true })

        // A shot that isn't made yet: any length its model makes, and its box says it.
        expect(await pull("Plan", "out", 3, async () => { await expect(bubble).toHaveText("13 s"); await shots.snap(page, "a_shot_longer") }), "its edge is under the hand").toBeLessThan(4)
        await expect.poll(length).toBe(13)
        expect(await pull("Plan", "in", 5)).toBeLessThan(4)
        await expect.poll(length).toBe(8)
        await pull("Plan", "out", -6, async () => { await expect(bubble).toHaveText("5 s is the shortest its model makes") })
        await expect.poll(length).toBe(5)
        for (const back of [8, 13, 10]) {
          await undo.click()
          await expect.poll(length, { message: "one pull is one step of Undo" }).toBe(back)
        }

        // A finished clip: the big picture shows the frame it's cut at, before it's let go.
        expect(await pull("count", "out", -2, async () => {
          await expect.poll(() => secondShown(page), { message: "its last frame" }).toBeCloseTo(3, 0)
          await expect(bubble).toContainText("3 s long")
          await shots.snap(page, "a_clip_shorter")
        })).toBeLessThan(4)
        await expect.poll(() => clipsOf(scratch)[1].out).toBeGreaterThan(66)
        expect(clipsOf(scratch)[1].out).toBeLessThan(78)
        expect(await pull("count", "in", 1, async () => { await expect.poll(() => secondShown(page), { message: "its first frame" }).toBeCloseTo(1, 0) })).toBeLessThan(4)
        await expect.poll(() => clipsOf(scratch)[1].in).toBeGreaterThan(18)
        await undo.click()
        await expect.poll(() => clipsOf(scratch)[1].in ?? 0).toBe(0)

        // Undo goes back past what was done to the film, to the pull of a shot before it.
        await pull("Plan", "out", 2)
        await expect.poll(length).toBe(12)
        await pull("count", "out", -1)
        await expect.poll(() => clipsOf(scratch)[1].out).toBeLessThan(60)
        await undo.click()
        await expect.poll(() => clipsOf(scratch)[1].out).toBeGreaterThan(60)
        await undo.click()
        await expect.poll(length).toBe(10)

        // A picture stands for as long as it's pulled.
        await pull("pier", "out", 4)
        await expect.poll(() => clipsOf(scratch)[3].frames).toBeGreaterThan(150)

        // Past the end of its video it says why, and offers a longer take, which is written and not rendered.
        await pull("Ours", "out", 7, async () => { await expect(bubble).toHaveText("This clip is 5 s long") })
        await shots.snap(page, "a_longer_take")
        // That pull changed nothing: Undo takes back the one before it.
        expect(clipsOf(scratch)[2].out).toBeUndefined()
        await undo.click()
        await expect.poll(() => clipsOf(scratch)[3].frames ?? 72).toBe(72)
        await page.getByRole("button", { name: "Make a take of 12 s" }).click()
        await expect(page).toHaveURL(/\/nodes\/Ours$/)
        await expect.poll(() => node(scratch, "Ours")["minimax-h3"].duration_s).toBe(12)
        await expect(page.locator("[data-take-draft]")).toHaveCount(1)
        await shots.snap(page, "its_new_take")
        health.assertClean("at the end")
      } finally {
        await page.close()
        scratch.cleanup()
      }
    })
  })
}
