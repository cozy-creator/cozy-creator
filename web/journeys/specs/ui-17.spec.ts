import { expect, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy } from "../harness"

test("UI-17: a Timeline plays on over its seams, where the last picture never stands", async ({ page }) => {
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("ui17_seams")
  try {
    // A cut within one file, and one to another. Of the first file, the part behind the seam is far from a key frame.
    const clips = [{ clip: "<quay>", in: 0, out: 48 }, { clip: "<quay>", in: 72, out: 120 }, { clip: "<gulls>", in: 0, out: 48 }]
    const film = `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips)}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "quay", "video", "testsrc2=size=1280x720:rate=24") + filed(scratch, "gulls", "video", "mandelbrot=size=1280x720:rate=24") + film)
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(page.locator(".tl-clip")).toHaveCount(3, { timeout: 20_000 })
    const player = page.locator(".tl-transport")
    await player.getByRole("button", { name: "Play" }).click()
    await expect(page.locator(".tl-video:not(.off)")).toBeVisible()
    const seen = await page.evaluate(async () => {
      const clips: string[] = []
      let stood = 0
      while (document.querySelector<HTMLElement>(".tl-transport")?.dataset.playing !== undefined) {
        await new Promise(requestAnimationFrame)
        const frame = document.querySelector(".tl-playhead")?.getAttribute("data-frame") ?? ""
        const at = String(Math.floor(Number(frame) / 48))
        if (clips.at(-1) !== at) clips.push(at)
        if (document.querySelector(".tl-video.off") && document.querySelector<HTMLElement>(".tl-transport")?.dataset.playing !== undefined) stood++
      }
      return { clips, stood }
    })
    expect(seen).toEqual({ clips: ["0", "1", "2"], stood: 0 })
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-17: a Timeline paused on the picture it begins with lets go of the clip that was made ready", async ({ page }) => {
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("ui17_picture")
  try {
    const clips = [{ clip: "<title>", frames: 240 }, { clip: "<gulls>", in: 0, out: 48 }]
    const film = `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips)}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "title", "image", "testsrc2=size=640x360") + filed(scratch, "gulls", "video", "mandelbrot=size=640x360:rate=24") + film)
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(page.locator(".tl-clip")).toHaveCount(2, { timeout: 20_000 })
    const player = page.locator(".tl-transport"), opened = page.locator(".tl-video video")
    await player.getByRole("button", { name: "Play" }).click()
    await expect(opened).toHaveCount(1)
    await player.getByRole("button", { name: "Pause" }).click()
    await expect(opened).toHaveCount(0, { timeout: 4_000 })
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-17: the clip behind a gap is there as the gap ends", async ({ page }) => {
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("ui17_gap")
  try {
    const clips = [{ clip: "<quay>", in: 0, out: 24 }, { clip: "<gulls>", in: 72, out: 120, at: 72 }]
    const film = `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips)}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "quay", "video", "testsrc2=size=1280x720:rate=24") + filed(scratch, "gulls", "video", "mandelbrot=size=1280x720:rate=24") + film)
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(page.locator(".tl-clip")).toHaveCount(2, { timeout: 20_000 })
    await page.locator(".tl-transport").getByRole("button", { name: "Play" }).click()
    await expect(page.locator(".tl-video:not(.off)")).toBeVisible()
    const seen = await page.evaluate(async () => {
      const [monitor, player] = [document.querySelector(".tl-monitor"), document.querySelector<HTMLElement>(".tl-transport")]
      let gap = 0, behind = 0, waited = 0
      while (player?.dataset.playing !== undefined) {
        await new Promise(requestAnimationFrame)
        const frame = Number(document.querySelector(".tl-playhead")?.getAttribute("data-frame"))
        if (!monitor?.hasAttribute("data-clip")) gap++
        else if (frame >= 72) {
          behind++
          if (document.querySelector(".tl-video.off") && player?.dataset.playing !== undefined) waited++
        }
      }
      return { gap: gap > 0, behind: behind > 0, waited }
    })
    expect(seen).toEqual({ gap: true, behind: true, waited: 0 })
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
