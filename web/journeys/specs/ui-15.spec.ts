import { execFileSync } from "node:child_process"
import path from "node:path"
import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots } from "../harness"

const clipsOf = (scratch: ScratchProjectHandle) =>
  (JSON.parse(runCozy(["get", "film", "--json"], scratch.projectDir)).nodes.film["cozy/edit"].timeline.tracks[0].clips as { clip: string; at?: number; out?: number }[])
const said = (scratch: ScratchProjectHandle) => clipsOf(scratch).map(({ clip, at }) => `${clip.replace(/[<>]/g, "")}${at === undefined ? "" : `@${Math.round(at / 24)}`}`).join(" ")

/** Whether the big picture is black: nothing drawn, over a ground that's nearly black. */
const black = (page: Page) =>
  page.evaluate(() => {
    const monitor = document.querySelector(".tl-monitor")!
    return !monitor.querySelector("img, canvas:not(.off), .tl-video:not(.off)")
  })

for (const [width, height] of [[1440, 900], [1280, 720]]) {
  test.describe(`at ${width} x ${height}`, () => {
    test.use({ viewport: { width, height } })

    test(`UI-15: clips of a film snap together, stand apart where they're put, black between them, and a gap is closed (${width})`, async ({ page }, info) => {
      const health = new PageHealthGuard(page)
      const shots = new StepScreenshots(`ui-15-${width}`, info)
      const scratch = createScratchProject(`ui15_${width}`)
      try {
        const clips = ["one", "two", "three"]
        runCozy(["apply", "-f", "-"], scratch.projectDir, clips.map((name, i) => filed(scratch, name, "video", `color=c=${["orange", "teal", "white"][i]}:size=640x360:rate=24`)).join("")
          + `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips.map((name) => ({ clip: `<${name}>` })))}\n`)
        await page.goto(`${scratch.url}/nodes/film`)
        await expect(page.locator(".tl-clip")).toHaveCount(3, { timeout: 20_000 })
        const clip = (name: string) => page.locator(`.tl-clip[data-name="${name}"]`)
        const gaps = page.locator(".tl-gap")
        const undo = page.locator(".history").getByRole("button", { name: "Undo", exact: true })
        const stands = async (name: string) => {
          let was = "", now = ""
          await expect.poll(async () => { was = now; now = JSON.stringify(await clip(name).boundingBox()); return now !== "null" && now === was }, { intervals: [150] }).toBe(true)
          return JSON.parse(now) as { x: number; y: number; width: number; height: number }
        }
        const second = (await stands("one")).width / 5
        const pullEnd = async (name: string, seconds: number) => {
          await stands(name)
          await clip(name).hover()
          const end = (await clip(name).locator(".tl-handle.out").boundingBox())!
          await page.mouse.move(end.x + end.width / 2, end.y + 40)
          await page.mouse.down()
          await page.mouse.move(end.x + end.width / 2 + seconds * second, end.y + 40, { steps: 10 })
          await page.mouse.up()
        }
        const drag = async (name: string, seconds: number, held?: () => Promise<void>) => {
          const at = await stands(name)
          await page.mouse.move(at.x + at.width / 2, at.y + at.height - 12)
          await page.mouse.down()
          await page.mouse.move(at.x + at.width / 2 + seconds * second, at.y + at.height - 12, { steps: 12 })
          const now = (await clip(name).boundingBox())!
          await held?.()
          await page.mouse.up()
          return now.x - at.x
        }

        // Dragged into the open it stays there, with room before it.
        expect(Math.abs((await drag("three", 3)) - 3 * second), "it's under the hand").toBeLessThan(6)
        await expect.poll(() => said(scratch)).toBe("one two three@13")
        await expect(gaps).toHaveCount(1)
        await shots.snap(page, "apart")

        // Near the one before it, it meets it.
        await drag("three", -2.9, () => expect(page.locator(".tl-snap")).toBeVisible())
        await expect.poll(() => said(scratch)).toBe("one two three")
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three@13")
        // With Shift held it stays where the hand leaves it.
        await page.keyboard.down("Shift")
        await drag("three", -2.9, () => expect(page.locator(".tl-snap")).toHaveCount(0))
        await page.keyboard.up("Shift")
        await expect.poll(() => said(scratch)).toBe("one two three@10")
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three@13")

        // Among the others it only changes places: no hole where it was. One sees where it comes to lie before it's let go.
        await drag("three", -2.9)
        await expect.poll(() => said(scratch)).toBe("one two three")
        await drag("one", 6, async () => { await expect(page.locator(".tl-lands")).toBeVisible(); await expect(page.locator(".tl-clip.on")).toHaveAttribute("data-name", "one"); await shots.snap(page, "lands") })
        await expect.poll(() => said(scratch)).toBe("two one three")
        await expect(gaps).toHaveCount(0)
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three")
        // Between the two others it closes up on both sides.
        await drag("three", -6)
        await expect.poll(() => said(scratch)).toBe("one three two")
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three")
        // A shorter clip takes what follows along, and so does one that's taken out.
        await pullEnd("one", -2)
        await expect.poll(() => Math.round((clipsOf(scratch)[0].out ?? 0) / 24)).toBe(3)
        await expect.poll(() => said(scratch)).toBe("one two three")
        await undo.click()
        await expect.poll(() => clipsOf(scratch)[0].out).toBeUndefined()
        await clip("two").click({ position: { x: 60, y: 50 } })
        await page.keyboard.press("Delete")
        await expect.poll(() => said(scratch)).toBe("one three")
        await expect(gaps).toHaveCount(0)
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three")
        // Clearly away, it stays there with its gap.
        await drag("one", 18)
        await expect.poll(() => said(scratch)).toBe("two@5 three one@18")
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three")
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one two three@13")

        // An end pulled near the clip across a gap meets it.
        await pullEnd("two", -2)
        await expect.poll(() => clipsOf(scratch)[1].out ?? 120).toBeLessThan(80)
        await expect.poll(() => said(scratch)).toBe("one two three@13")
        await drag("three", -3)
        await expect.poll(() => said(scratch)).toBe("one two three@10")
        await pullEnd("two", 1.9)
        await expect.poll(() => said(scratch)).toBe("one two three")
        for (const back of ["one two three@10", "one two three@13"]) {
          await undo.click()
          await expect.poll(() => said(scratch)).toBe(back)
        }
        await undo.click()
        await expect.poll(() => clipsOf(scratch)[1].out).toBeUndefined()

        // Taken out, what's behind it moves up with its gap.
        await clip("two").click({ position: { x: 60, y: 50 } })
        await page.keyboard.press("Delete")
        await expect.poll(() => said(scratch)).toBe("one three@8")
        // Picked, it's seen to be black; Delete closes it.
        await gaps.click()
        await expect(gaps).toHaveAttribute("aria-pressed", "true")
        await expect.poll(() => black(page), { message: "nothing plays in a gap" }).toBe(true)
        await shots.snap(page, "a_gap")

        // Played through, the black lasts as long as the gap, and the next clip comes after it.
        await page.locator(".tl-rail").click({ position: { x: 4.5 * second, y: 20 } })
        await expect.poll(() => black(page)).toBe(false)
        await page.locator(".tl-go").click()
        await expect.poll(() => black(page), { intervals: [100] }).toBe(true)
        await expect.poll(() => page.locator(".tl-monitor").getAttribute("data-clip"), { timeout: 15_000 }).toBe("three")
        expect(await black(page)).toBe(false)
        await page.locator(".tl-go").click()

        // The film has it too.
        const lasts = async () => {
          await page.locator(".tl-export-at > button").click()
          const coming = page.waitForEvent("download", { timeout: 60_000 })
          await page.locator(".tl-export .run").click()
          const file = path.join(scratch.supportDir, "saved.mp4")
          await (await coming).saveAs(file)
          await page.locator(".tl-export").getByRole("button", { name: "Close" }).click()
          return Number(execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", file], { encoding: "utf8" }).trim())
        }
        expect(await lasts(), "five seconds, three of black, five seconds").toBe(13 * 24)
        // By the keys alone.
        await gaps.focus()
        await page.keyboard.press("Enter")
        await expect(gaps).toHaveAttribute("aria-pressed", "true")
        await page.keyboard.press("Delete")
        await expect.poll(() => said(scratch)).toBe("one three")
        await expect(gaps).toHaveCount(0)
        expect(await lasts()).toBe(10 * 24)
        await undo.click()
        await expect.poll(() => said(scratch)).toBe("one three@8")

        // Across a gap, a shorter clip leaves the others where they are.
        await pullEnd("one", -2)
        await expect.poll(() => said(scratch)).toBe("one three@8")
        await expect.poll(() => Math.round((clipsOf(scratch)[0].out ?? 0) / 24)).toBe(3)
        health.assertClean("at the end")
      } finally {
        await page.close()
        scratch.cleanup()
      }
    })
  })
}
