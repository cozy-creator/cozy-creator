import { execFileSync } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import { expect, type Locator, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "../harness"

const [ACROSS, DOWN] = [16, 9]
/** A picture as 16 × 9 greys, however large it is. */
const greys = (args: string[]) =>
  [...execFileSync("ffmpeg", ["-v", "error", ...args, "-vf", `scale=${ACROSS}:${DOWN}:flags=area,format=gray`, "-frames:v", "1", "-f", "rawvideo", "-"])]

/** Where `on` is once it has stood still for three looks: a clip that lands rescales the strip, and the film that begins to render moves the player. */
async function still(on: Locator) {
  let was = "", looks = 0
  await expect.poll(async () => {
    const now = JSON.stringify(await on.boundingBox())
    looks = now !== "null" && now === was ? looks + 1 : 1
    was = now
    return looks
  }, { intervals: [150] }).toBeGreaterThanOrEqual(3)
  return JSON.parse(was) as { x: number; y: number; width: number; height: number }
}

test("UI-11: a Timeline's shape is dragged as a picture's is, and its clips fill it or fit in it as in its film", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-11", info)
  const scratch = createScratchProject("ui11_shape")
  try {
    const sources = { wide: ["video", "640x360"], tall: ["video", "360x640"], square: ["image", "480x480"] } as const
    const boxes = Object.entries(sources).map(([name, [kind, size]]) => filed(scratch, name, kind, `testsrc2=size=${size}:rate=24`))
    const cut = (name: string, clips: string[]) => `${name}:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips.map((clip) => ({ clip: `<${clip}>` })))}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, boxes.join("") + cut("written", ["wide", "tall", "square"]) + cut("film", []) + cut("scope", ["wide"]).replace("fps: 24", 'fps: 24\n    aspect_ratio: "2.39:1"'))
    const said = () => JSON.parse(runCozy(["get", "film", "--json"], scratch.projectDir)).nodes.film["cozy/edit"] as { aspect_ratio?: string; framing?: string; timeline: { tracks: { clips: Record<string, unknown>[] }[] } }

    // One without a shape of its own, written by hand: the one nearest its first clip's.
    await page.goto(`${scratch.url}/nodes/written`)
    const shape = page.locator(".tl-shape > .ratio-rest")
    await expect(page.locator(".tl-clip")).toHaveCount(3, { timeout: 20_000 })
    await page.waitForTimeout(800)
    await shots.snap(page, "written_by_hand")
    await expect(shape).toHaveText("16:9")

    // An empty one is 16:9. Its first clip gives it its shape, and no other one.
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(shape).toHaveText("16:9", { timeout: 20_000 })
    // While Focus still comes in, the canvas below it takes what's let go.
    await expect(page.locator(".focus-viewport:not([data-entering]) .tl")).toBeVisible()
    const cdp = await page.context().newCDPSession(page)
    const drop = async (name: keyof typeof sources, on: Locator, count: number) => {
      const { x, y, width, height } = await still(on)
      const file = path.join(scratch.supportDir, `${name}.${sources[name][0] === "image" ? "png" : "mp4"}`)
      const mine = path.join(scratch.supportDir, `my_${path.basename(file)}`)
      fs.copyFileSync(file, mine)
      for (const type of ["dragEnter", "dragOver", "drop"] as const)
        await cdp.send("Input.dispatchDragEvent", { type, x: x + width * 0.9, y: y + height / 2, data: { items: [], files: [mine], dragOperationsMask: 1 } })
      await expect(page.locator(".tl-clip")).toHaveCount(count)
    }
    await drop("tall", page.locator(".tl-clips"), 1)
    await expect(shape).toHaveText("9:16")
    await drop("wide", page.locator(".tl-clip").last(), 2)
    await drop("square", page.locator(".tl-clip").last(), 3)
    await expect.poll(() => [said().aspect_ratio, said().timeline.tracks[0].clips.length], { timeout: 30_000 }).toEqual(["9:16", 3])
    await page.waitForTimeout(400)
    await shots.snap(page, "first_clip_gives_it")

    // The film's first cut brings the column of its takes, and the player shrinks for it, also under a hand that holds its corner.
    await expect.poll(() => (JSON.parse(runCozy(["get", "film", "--takes", "--full", "--json"], scratch.projectDir)).nodes.film.takes ?? []).length, { timeout: 40_000 }).toBeGreaterThan(0)

    // Dragged by its corner, it snaps.
    const player = page.locator(".tl-player")
    const dragTo = async (across: number, down: number, live?: string) => {
      const corner = await still(player.locator(".corner")), frame = (await player.boundingBox())!
      await page.mouse.move(corner.x + corner.width / 2, corner.y + corner.height / 2)
      await page.mouse.down()
      await page.mouse.move(frame.x + frame.width / 2 + across, frame.y + frame.height / 2 + down, { steps: 14 })
      if (live) {
        await expect(shape).toHaveText(live)
        await shots.snap(page, `dragging_${live.replace(":", "_")}`)
      }
      await page.mouse.up()
    }
    await dragTo(230, 225, "1:1")
    await expect.poll(() => said().aspect_ratio).toBe("1:1")
    await dragTo(320, 183)
    await expect(shape).toHaveText("16:9")
    await expect.poll(() => said().aspect_ratio).toBe("16:9")

    // What the player shows is what the film is, whichever way each clip lies in it.
    const newest = path.join(JSON.parse(runCozy(["vault", "status", "--json"], scratch.projectDir)).view, "film.mp4")
    const clips = page.locator(".tl-clip")
    const looks = async (n: number, film = newest) => {
      await clips.nth(n).click()
      const frame = Number(await page.locator(".tl-playhead").getAttribute("data-frame"))
      await expect(page.locator(".tl-monitor")).toHaveAttribute("data-clip", (await clips.nth(n).getAttribute("data-name"))!)
      const said = { off: 999, rim: -1, middle: -1, why: "" }
      await expect.poll(async () => {
        try {
          const seen = path.join(scratch.supportDir, "player.png")
          // The page takes no style from outside, so what lies on the film is hidden from within.
          const over = (visibility: string) => player.evaluate((el, visibility) => el.querySelectorAll<HTMLElement>(".tl-shape, .tl-joining").forEach((one) => { one.style.visibility = visibility }), visibility)
          await over("hidden")
          await player.screenshot({ path: seen })
          await over("")
          const own = greys(["-i", seen])
          const made = greys(["-ss", String(Math.max(0, (frame - 0.25) / 24)), "-i", film])
          said.off = own.reduce((sum, grey, at) => sum + Math.abs(grey - made[at]), 0) / own.length
          said.rim = made[Math.floor(DOWN / 2) * ACROSS]
          said.middle = made[Math.floor(DOWN / 2) * ACROSS + ACROSS / 2]
        } catch (error) {
          // The film isn't there yet, or is being put in its place.
          said.why = String(error)
        }
        return said.off
      }, { message: `clip ${n} in the player and in the film`, timeout: 40_000 }).toBeLessThan(9).catch((error) => { throw new Error(`${error.message}\n${said.why}`) })
      return said
    }
    const [tall, wide, square] = [0, 1, 2]
    for (const n of [tall, wide, square]) expect((await looks(n)).rim, `clip ${n} fills the frame`).toBeGreaterThan(20)
    await shots.snap(page, "fill")

    const ways = page.getByRole("radiogroup", { name: "Clips of another shape" })
    await ways.getByRole("radio", { name: "Fit" }).click()
    await expect.poll(() => said().framing).toBe("fit")
    for (const n of [square, wide, tall]) {
      const { rim, middle } = await looks(n)
      expect(rim < 12, `clip ${n} has black beside it: ${rim}`).toBe(n !== wide)
      expect(middle).toBeGreaterThan(20)
      await shots.snap(page, `fit_${["tall", "wide", "square"][n]}`)
    }

    // One clip its own way, and only then on the clip.
    await clips.nth(tall).click({ button: "right" })
    await page.waitForTimeout(300)
    await shots.snap(page, "a_clips_menu")
    await page.getByRole("menuitem", { name: "Fill the frame" }).click()
    await expect.poll(() => said().timeline.tracks[0].clips.map((clip) => clip.framing ?? null)).toEqual(["fill", null, null])
    expect((await looks(tall)).rim).toBeGreaterThan(20)
    expect((await looks(square)).rim).toBeLessThan(12)
    await clips.nth(tall).click()
    await page.keyboard.press("Shift+F10")
    await page.getByRole("menuitem", { name: "Fit in the frame" }).click()
    await expect.poll(() => said().timeline.tracks[0].clips.map((clip) => clip.framing ?? null)).toEqual([null, null, null])

    // A version looked at is in its own film's shape, and an edit carries on from it as it was cut.
    await page.locator('.takes .take[data-take="1"]').click()
    await expect(shape).toHaveText("9:16")
    await expect(ways.getByRole("radio", { name: "Fill" })).toHaveAttribute("aria-checked", "true")
    const { width: across, height: down } = (await player.boundingBox())!
    expect(across / down).toBeCloseTo(9 / 16, 1)
    const taken = JSON.parse(runCozy(["get", "film", "--takes", "--full", "--json"], scratch.projectDir)).nodes.film.takes as { number: number; file: string }[]
    await looks(0, path.resolve(path.dirname(newest), taken.find((take) => take.number === 1)!.file))
    await shots.snap(page, "version_1")
    const held = await clips.count()
    await page.keyboard.press("s")
    await expect(clips).toHaveCount(held + 1)
    await expect.poll(() => [said().aspect_ratio, said().framing ?? "fill", said().timeline.tracks[0].clips.length]).toEqual(["9:16", "fill", held + 1])
    await expect(shape).toHaveText("9:16")

    // What's chosen after that stands, also once a clip is trimmed.
    await dragTo(320, 183)
    await ways.getByRole("radio", { name: "Fit" }).click()
    const chosen = () => [said().aspect_ratio, said().framing]
    await expect.poll(chosen).toEqual(["16:9", "fit"])
    await expect(page.locator(".tl-joining")).toHaveCount(0, { timeout: 40_000 })
    const frames = Number(await clips.first().getAttribute("data-frames"))
    const end = await still(clips.first().locator(".tl-handle.out"))
    await page.mouse.move(end.x + end.width / 2, end.y + end.height / 2)
    await page.mouse.down()
    await page.mouse.move(end.x - 30, end.y + end.height / 2, { steps: 6 })
    await expect(shape).toHaveText("16:9")
    await page.mouse.up()
    await expect.poll(async () => Number(await clips.first().getAttribute("data-frames"))).toBeLessThan(frames)
    await expect.poll(() => said().timeline.tracks[0].clips[0].out ?? said().timeline.tracks[0].clips[0].frames).toBeLessThan(frames)
    expect(chosen()).toEqual(["16:9", "fit"])

    // One written by hand says what it is.
    await page.goto(`${scratch.url}/nodes/scope`)
    await expect(shape).toHaveText("2.39:1", { timeout: 20_000 })
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
