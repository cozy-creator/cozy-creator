import { execFileSync } from "node:child_process"
import { expect, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "../harness"

interface Track { main?: boolean; clips: { clip: string; at?: number }[] }

for (const [width, height] of [[1440, 900], [1280, 720]]) {
  test.describe(`at ${width} x ${height}`, () => {
    test.use({ viewport: { width, height } })

    test(`UI-18: a clip pulled over the others gets a row of its own and covers them, while their sound goes on (${width})`, async ({ page }, info) => {
      const health = new PageHealthGuard(page)
      const shots = new StepScreenshots(`ui-18-${width}`, info)
      const scratch = createScratchProject(`ui18_${width}`)
      const film = () => JSON.parse(runCozy(["get", "film", "--json"], scratch.projectDir)).nodes.film
      const said = () => (film()["cozy/edit"].timeline.tracks as Track[]).map(({ main, clips }) => `${main ? "own: " : ""}${clips.map(({ clip, at }) => `${clip.replace(/[<>]/g, "")}${at === undefined ? "" : `@${Math.round(at / 24)}`}`).join(" ")}`).join(" | ")
      try {
        // With some grain: a flat color has next to no bit rate, and what's cut from it then loses it.
        const clips = ["one", "two", "three"]
        runCozy(["apply", "-f", "-"], scratch.projectDir, clips.map((name, i) => filed(scratch, name, "video", `color=c=${["orange", "teal", "white"][i]}:size=640x360:rate=24,noise=alls=12:allf=t`)).join("")
          + `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips.map((name) => ({ clip: `<${name}>` })))}\n`)
        await page.goto(`${scratch.url}/nodes/film`)
        await expect(page.locator(".tl-clip")).toHaveCount(3, { timeout: 20_000 })
        const clip = (name: string) => page.locator(`.tl-clip[data-name="${name}"]`)
        const rows = page.locator(".tl-clips")
        const undo = page.locator(".history").getByRole("button", { name: "Undo", exact: true })
        const stands = async (name: string) => {
          let was = "", now = ""
          await expect.poll(async () => { was = now; now = JSON.stringify(await clip(name).boundingBox()); return now !== "null" && now === was }, { intervals: [150] }).toBe(true)
          return JSON.parse(now) as { x: number; y: number; width: number; height: number }
        }
        const second = (await stands("one")).width / 5
        /** Drags a clip by so many seconds, to `y` on the screen. */
        const drag = async (name: string, seconds: number, y: number, held?: () => Promise<void>) => {
          const at = await stands(name)
          await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2)
          await page.mouse.down()
          await page.mouse.move(at.x + at.width / 2 + seconds * second, y, { steps: 14 })
          await held?.()
          await page.mouse.up()
        }
        const edge = async (side: "over" | "under") => {
          const [first, last] = [(await rows.first().boundingBox())!, (await rows.last().boundingBox())!]
          return side === "over" ? first.y - 14 : last.y + last.height + 9
        }
        /** What's seen at `seconds`: whose clip is on top. */
        const seen = async (seconds: number) => {
          const line = (await page.locator(".tl-rail").boundingBox())!
          await page.mouse.click(line.x + seconds * second, line.y + 20)
          await page.waitForTimeout(300)
          return page.evaluate(() => {
            const over = document.querySelector<HTMLElement>(".tl-monitor.covers:not(.off)")
            return (over ?? document.querySelector<HTMLElement>(".tl-monitor:not(.covers)"))?.dataset.clip
          })
        }

        // Pulled over the row, a line shows where its own will be. The others close up.
        await drag("two", -3, await edge("over"), async () => { await expect(page.locator(".tl-new-row")).toBeVisible(); expect(await clip("two").evaluate((held) => getComputedStyle(held).opacity), "it doesn't blink as it leaves its row").toBe("1"); await shots.snap(page, "over_the_row") })
        await expect.poll(said).toBe("one three | two@2")
        await expect(rows).toHaveCount(2)
        await expect(page.locator(".tl-new-row, .tl-floats")).toHaveCount(0)
        const [high, own] = [await stands("two"), await stands("one")]
        expect(high.y + high.height).toBeLessThanOrEqual(own.y)
        expect(high.height).toBeLessThan(own.height)
        for (const [at, whose] of [[1, "one"], [3, "two"], [6, "two"], [8, "three"]] as const) await expect.poll(() => seen(at), { message: `at ${at} s` }).toBe(whose)
        await seen(3)
        await shots.snap(page, "two_rows")

        // Played: what covers is seen and silent, and what it covers goes on with its sound.
        await seen(1)
        await page.locator(".tl-go").click()
        const players = () => page.evaluate(() => {
          const up = (of: string) => [...document.querySelectorAll<HTMLVideoElement>(`${of} .tl-video:not(.off) video`)].find((one) => one.style.visibility !== "hidden")
          const [own, over] = [up(".tl-monitor:not(.covers)"), up(".tl-monitor.covers:not(.off)")]
          return over && own ? { own: own.currentTime, over: over.currentTime, sounds: [own.muted, over.muted], runs: !own.paused && !over.paused } : null
        })
        await expect.poll(players, { intervals: [60] }).not.toBeNull()
        await page.waitForTimeout(700)
        const [then, wait] = [(await players())!, 600]
        await page.waitForTimeout(wait)
        const now = (await players())!
        expect([then.sounds, then.runs]).toEqual([[false, true], true])
        for (const [was, is] of [[then.own, now.own], [then.over, now.over]]) expect(is - was).toBeGreaterThan(wait / 1000 - 0.25)
        // `two` begins at 2 s: level to about two pictures.
        expect(Math.abs(now.own - 2 - now.over)).toBeLessThan(0.1)
        await expect.poll(() => page.locator(".tl-monitor.covers").getAttribute("class"), { timeout: 15_000 }).toContain("off")
        await page.locator(".tl-go").click()
        await shots.snap(page, "played_past_it")

        // The film is as it was seen.
        await page.locator(".tl-export-at > button").click()
        const coming = page.waitForEvent("download", { timeout: 60_000 })
        await page.locator(".tl-export .run").click()
        const file = info.outputPath("saved.mp4")
        await (await coming).saveAs(file)
        await page.locator(".tl-export").getByRole("button", { name: "Close" }).click()
        const color = (at: number) => [...execFileSync("ffmpeg", ["-v", "error", "-ss", String(at), "-i", file, "-frames:v", "1", "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])]
        const close = (rgb: number[], to: number[]) => rgb.every((value, i) => Math.abs(value - to[i]) < 40)
        for (const [at, rgb] of [[1, [255, 165, 0]], [3, [0, 128, 128]], [6, [0, 128, 128]], [8, [255, 255, 255]]] as const) expect(close(color(at), [...rgb]), `the film at ${at} s: ${color(at)}`).toBe(true)

        // An end is pulled there as anywhere, and each row snaps to the others.
        await clip("two").hover()
        const end = (await clip("two").locator(".tl-handle.out").boundingBox())!
        await page.mouse.move(end.x + end.width / 2, end.y + end.height / 2)
        await page.mouse.down()
        await page.mouse.move(end.x + end.width / 2 - 2 * second, end.y + end.height / 2, { steps: 10 })
        await page.mouse.up()
        await expect.poll(() => clip("two").evaluate((held) => Math.round(Number((held as HTMLElement).dataset.frames) / 24))).toBe(3)
        await undo.click()
        await expect.poll(said).toBe("one three | two@2")
        await drag("two", 2.95, high.y + high.height / 2)
        await expect.poll(said).toBe("one three | two@5")

        // Back among the others, its row is gone; Undo brings it again.
        await drag("two", 0.4, own.y + own.height / 2)
        await expect.poll(said).toMatch(/^one (two three|three two)$/)
        await expect(rows).toHaveCount(1)
        await undo.click()
        await expect.poll(said).toBe("one three | two@5")
        await expect(rows).toHaveCount(2)
        await undo.click()
        await undo.click()
        await expect.poll(said).toBe("one two three")

        // Under the row, that one still is the film's own.
        await drag("three", 0, await edge("under"))
        await expect.poll(said).toBe("three@10 | own: one two")
        await expect.poll(() => seen(12), { message: "seen where the film's own has ended" }).toBe("three")
        await shots.snap(page, "under_the_row")
        // Taken out, its row goes as well.
        await clip("three").click({ position: { x: 30, y: 20 } })
        await page.keyboard.press("Delete")
        await expect.poll(said).toBe("one two")
        await expect(rows).toHaveCount(1)

        // A picked clip in the upper row is that one again after a look at its box, and the "+" still is the film's own row's.
        await drag("two", -3, await edge("over"))
        await expect.poll(said).toBe("one | two@2")
        const picked = page.locator(".tl-clip.on")
        await expect(picked).toHaveAttribute("data-name", "two")
        const { x, y, width: long, height: tall } = await stands("two")
        await page.mouse.dblclick(x + long / 2, y + tall / 2)
        await expect(page.locator('section.focus-viewport[data-focused-asset="two"]')).toBeVisible()
        await page.getByRole("button", { name: "Back to film", exact: true }).click()
        await expect(rows).toHaveCount(2)
        await expect(picked).toHaveAttribute("data-name", "two")
        await page.locator(".tl-slot").click()
        await expect.poll(said).toMatch(/^one \S+ \| two@2$/)
        health.assertClean("at the end")
      } finally {
        await page.close()
        scratch.cleanup()
      }
    })
  })
}
