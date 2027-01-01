import { expect, test } from "@playwright/test"
import { createHash } from "node:crypto"
import fs from "node:fs"
import path from "node:path"
import { createScratchProject, filed, PageHealthGuard, runCozy } from "../harness"

// Of the silent one the browser says that it can't. The other's sound it plays without the picture, and says nothing.
const SOUND = "testsrc2=size=640x360:rate=24[out0];sine[out1]"
for (const [what, source, order] of [["silent", "testsrc2=size=640x360:rate=24", ["quay", "gulls"]], ["with sound", SOUND, ["quay", "gulls"]], ["with sound behind a seam", SOUND, ["gulls", "quay"]]] as const) {
  test(`UI-20: a Timeline plays a video this browser can't by its light copy, ${what}, and one it can by itself`, async ({ page }) => {
    const health = new PageHealthGuard(page)
    const scratch = createScratchProject("ui20_light")
    try {
      const clips = order.map((name) => ({ clip: `<${name}>`, in: 0, out: 72 }))
      const film = `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips)}\n`
      runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "quay", "video", source, ["-c:v", "mpeg4"]) + filed(scratch, "gulls", "video", "mandelbrot=size=640x360:rate=24", ["-g", "24"]) + film)
      await page.goto(`${scratch.url}/nodes/film`)
      await expect(page.locator(".tl-clip")).toHaveCount(2, { timeout: 20_000 })
      const play = page.locator(".tl-transport").getByRole("button", { name: "Play" })
      // Pressed before the copy is there or after: it plays once it can, and on into the next clip.
      await play.click()
      const ends = () => page.waitForFunction(() => document.querySelector<HTMLElement>(".tl-transport")?.dataset.playing === undefined, null, { timeout: 60_000 })
      await ends()
      await expect(page.locator(".tl-monitor")).not.toContainText("can't play")
      await play.click()
      const shown = await page.evaluate(async (order) => {
        const seen = new Set<string>()
        while (document.querySelector<HTMLElement>(".tl-transport")?.dataset.playing !== undefined) {
          await new Promise(requestAnimationFrame)
          const up = [...document.querySelectorAll<HTMLVideoElement>(".tl-video:not(.off) video")].find((video) => video.style.visibility !== "hidden" && video.videoWidth)
          const frame = Number(document.querySelector(".tl-playhead")?.getAttribute("data-frame"))
          // Well inside each clip: at the seam one of the two may be a frame behind the other.
          if (up && frame % 72 > 16 && frame % 72 < 60) seen.add(`${order[frame < 72 ? 0 : 1]} by ${up.src.includes("light=true") ? "its copy" : "itself"}`)
        }
        return [...seen]
      }, order)
      expect(shown).toEqual(order.map((name) => `${name} by ${name === "quay" ? "its copy" : "itself"}`))
      health.assertClean("at the end")
    } finally {
      await page.close()
      scratch.cleanup()
    }
  })
}

test("UI-20: a Timeline says that a video can't be played only until its light copy is there", async ({ page }) => {
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("ui20_said")
  try {
    const film = `film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: [{"clip": "<quay>"}]\n`
    // Large and long, so its copy is still being made when Play is pressed, and takes longer than the player keeps a video that's paused.
    const picture = filed(scratch, "quay", "video", "testsrc2=size=3840x2160:rate=60[out0];sine[out1]", ["-c:v", "mpeg4", "-q:v", "5", "-t", "20"])
    runCozy(["apply", "-f", "-"], scratch.projectDir, picture + film)
    await page.goto(`${scratch.url}/nodes/film`)
    const player = page.locator(".tl-transport"), monitor = page.locator(".tl-monitor")
    await player.getByRole("button", { name: "Play" }).click({ timeout: 20_000 })
    await expect(monitor).toContainText("making a copy", { timeout: 20_000 })
    await player.getByRole("button", { name: "Pause" }).click()
    await expect(page.locator(".tl-video video")).toHaveCount(0, { timeout: 5_000 })
    await expect(monitor).toContainText("making a copy")
    // Nobody presses anything more.
    await expect(monitor).not.toContainText("can't play", { timeout: 120_000 })
    await expect(monitor.locator("canvas:not(.off)")).toBeVisible()
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-20: a frame saved from a 4K video on a Timeline is as large as the video", async ({ page }) => {
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("ui20_remembered")
  try {
    const harbor = filed(scratch, "harbor", "video", "testsrc2=size=3840x2160:rate=24", ["-g", "24", "-preset", "ultrafast"])
    const sha256 = `sha256:${createHash("sha256").update(fs.readFileSync(path.join(scratch.supportDir, "harbor.mp4"))).digest("hex")}`
    const plan = { version: 2, fps: { num: 24, den: 1 }, frames: 96, edit_sources: [{ id: "es1", at: 0, in: 0, out: 96, sha256 }], shots: [{ id: "s1", frames: 96, prompt: "Add rain." }], clips: [{ id: "c1", shot_id: "s1", track: "V1", at: 0, in: 0, out: 96 }] }
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${harbor}rain:\n  kind: video\n  video_timeline: ${JSON.stringify(plan)}\n`)
    await page.goto(`${scratch.url}/nodes/rain`)
    const player = page.locator(".tl-transport"), video = page.locator(".tl-video:not(.off) video")
    const play = player.getByRole("button", { name: "Play" }), pause = player.getByRole("button", { name: "Pause" })
    await expect(play).toBeVisible({ timeout: 20_000 })
    // Played over and over until the copy is what's played.
    const played = async () => {
      if (await play.isVisible()) await play.click()
      return (await video.first().getAttribute("src", { timeout: 1_000 }).catch(() => null)) ?? ""
    }
    await expect.poll(played, { timeout: 90_000 }).toContain("light=true")
    if (await pause.isVisible()) await pause.click()
    await page.getByTitle("Pin current frame as a reference or keyframe (P)").click()
    await page.getByRole("button", { name: "Save frame to canvas" }).click()
    const widest = () => Math.max(0, ...fs.readdirSync(path.join(scratch.view, "files")).filter((name) => name.endsWith(".png")).map((name) => fs.readFileSync(path.join(scratch.view, "files", name)).readUInt32BE(16)))
    await expect.poll(widest, { timeout: 30_000 }).toBe(3840)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
