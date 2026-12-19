import { expect, test } from "@playwright/test"
import {
  createScratchProject,
  GPU_MACHINE,
  PageHealthGuard,
  runCozy,
  sampleElementPixelStddev,
  StepScreenshots,
  VIDEO_TOOL,
} from "../harness"

test("@gpu UI-4: Video Playback & Timeline Editor (cozy/edit cut)", async ({ page }, testInfo) => {
  test.setTimeout(360_000)
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-4", testInfo)
  const proj = createScratchProject("ui4_video")

  try {
    runCozy(["machine", "use", GPU_MACHINE], proj.projectDir)
    const shotYaml = `shot:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: "Sunlit ocean waves crashing continuously against coastal lighthouse rocks, smooth tracking shot, surf audio"\n    duration_s: 3\n    resolution: 720p\n    aspect_ratio: "16:9"\n    audio: true\n    seed: 404\n`
    runCozy(["apply", "-f", "-"], proj.projectDir, shotYaml)
    runCozy(["render", "shot", "--on", GPU_MACHINE, "--json"], proj.projectDir)
    const cutYaml = `cut:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<shot.1>"\n              in: 0\n              out: 36\n`
    runCozy(["apply", "-f", "-"], proj.projectDir, cutYaml)

    // 1. Open generated video card in Focus and play `<video>`
    await page.goto(`${proj.url}/nodes/shot`)
    const focusView = page.locator("section.focus-viewport")
    await expect(focusView).toBeVisible({ timeout: 25_000 })

    const video = focusView.locator("video").first()
    await expect(video).toBeVisible({ timeout: 25_000 })
    const playBtn = focusView.locator('button.tl-go[aria-label="Play"]')
    await expect(playBtn).toBeVisible()
    await playBtn.click()

    await page.waitForTimeout(900)
    const playback = await page.evaluate(() => {
      const v = document.querySelector("section.focus-viewport video") as HTMLVideoElement | null
      if (!v) return null
      return {
        readyState: v.readyState,
        videoWidth: v.videoWidth,
        videoHeight: v.videoHeight,
        currentTime: v.currentTime,
      }
    })
    expect(playback).not.toBeNull()
    expect(playback!.readyState).toBeGreaterThanOrEqual(2)
    expect(playback!.videoWidth).toBeGreaterThan(0)
    expect(playback!.currentTime).toBeGreaterThan(0.05)

    const frameStats = await sampleElementPixelStddev(page, "section.focus-viewport video")
    expect(frameStats.stddev).toBeGreaterThan(3)
    await shots.snap(page, "video_playing")

    // 2. Open `cut` in VideoEditor, scrub `.tl-scrub`, trigger `cozy/edit` cut render, play rendered cut
    await page.goto(`${proj.url}/nodes/cut`)
    await expect(focusView).toBeVisible({ timeout: 25_000 })
    const scrub = focusView.locator("input.tl-scrub")
    await expect(scrub).toBeVisible({ timeout: 20_000 })
    const scrubBox = await scrub.boundingBox()
    if (!scrubBox) throw new Error("Missing .tl-scrub bounding box")
    await page.mouse.click(scrubBox.x + scrubBox.width * 0.5, scrubBox.y + scrubBox.height / 2)
    await shots.snap(page, "timeline_scrubbed")

    const renderBtn = focusView.locator('button.run[aria-label="Render"]')
    if (await renderBtn.isVisible().catch(() => false)) {
      await renderBtn.click()
      await expect(focusView.locator('.takes .take[data-take="1"]')).toBeVisible({
        timeout: 120_000,
      })
    } else {
      runCozy(["render", "cut", "--json"], proj.projectDir)
      await page.reload()
      await expect(focusView).toBeVisible({ timeout: 25_000 })
    }

    const cutPlay = focusView.locator('button.tl-go[aria-label="Play"]')
    if (await cutPlay.isVisible().catch(() => false)) {
      await cutPlay.click()
      await page.waitForTimeout(700)
    }
    const cutStats = await sampleElementPixelStddev(page, "section.focus-viewport video")
    expect(cutStats.width).toBeGreaterThan(0)
    expect(cutStats.stddev).toBeGreaterThan(3)
    await shots.snap(page, "rendered_cut_playing")

    health.assertClean("UI-4")
  } finally {
    proj.cleanup()
  }
})
