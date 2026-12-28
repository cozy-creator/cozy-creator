import { expect, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "./harness"

/** What Calcifer would list is played here, as a leftover needs a render: the project's own files stand in for it. Its list, and that it
 *  deletes none, are Calcifer's own test, `leftover_files_are_named_and_none_goes`. */
test("leftover files are looked at, all of them, and none can be deleted", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("leftovers", info)
  const scratch = createScratchProject("leftovers")
  try {
    const colors = ["red", "green", "blue", "gold", "teal", "pink", "navy"]
    const boxes = colors.map((color) => filed(scratch, color, "image", `color=${color}:s=640x360`))
    boxes.push(filed(scratch, "clip", "video", "testsrc=s=640x360:r=24"))
    runCozy(["apply", "-f", "-"], scratch.projectDir, boxes.join(""))

    await page.goto(scratch.url)
    const read = await page.evaluate(async (code) => (await fetch(`/v1/projects/${code}`)).json(), scratch.code)
    type Asset = { name: string; path: string; sha256: string }
    const files = ((read.project ?? read).assets as Asset[]).map((asset, n) => ({
      path: asset.path, sha256: asset.sha256, media_type: asset.name === "clip" ? "video/mp4" : "image/png",
      bytes: 1_000_000, made_at_ms: Date.UTC(2026, 11, 25, 12, n), run: `X-${n}`,
    })).reverse()
    expect(files).toHaveLength(8)
    await page.route(/\/v1\/projects\/[^/]+\/leftovers$/, (route) => route.fulfill({ json: { files, bytes: files.length * 1_000_000 } }))

    await page.getByRole("button", { name: "Menu", exact: true }).click()
    await page.getByRole("menuitem", { name: "Project settings" }).click()
    const section = page.locator("section.sect").filter({ has: page.getByRole("heading", { name: "Leftover files" }) })
    await expect(section).toContainText("8 files take up 8 MB. Cozy made them, and no box uses them any more. One may be a take that its box lost, so Cozy doesn’t delete them.")
    await shots.snap(page, "listed")

    await section.getByRole("button", { name: "Show files" }).click()
    const tiles = section.locator(".leftover")
    await expect(tiles).toHaveCount(6)
    await section.getByRole("button", { name: "Show 2 more" }).click()
    await expect(tiles).toHaveCount(8)
    await expect(tiles.locator("img")).toHaveCount(8)
    await shots.snap(page, "all")

    // One large at a time; a video plays.
    await tiles.last().getByRole("button").click()
    await expect(section.locator(".leftover.large img")).toBeVisible()
    await tiles.first().getByRole("button").first().click()
    await expect(section.locator(".leftover.large")).toHaveCount(1)
    await expect(section.locator(".leftover.large video")).toBeVisible()
    await expect.poll(() => section.locator(".leftover.large video").evaluate((video: HTMLVideoElement) => video.currentTime)).toBeGreaterThan(0)
    const [video, panel] = await Promise.all([section.locator(".leftover.large video").boundingBox(), section.boundingBox()])
    expect(video!.x + video!.width).toBeLessThanOrEqual(panel!.x + panel!.width + 1)
    await shots.snap(page, "large")

    await expect(section.getByRole("button", { name: /delete/i })).toHaveCount(0)
    health.assertClean("at the end")
  } finally {
    scratch.cleanup()
  }
})
