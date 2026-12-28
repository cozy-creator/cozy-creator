import { expect, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "./harness"

/** What Calcifer would list is played here, as a leftover needs a render: the project's own files stand in for it. Its list and what a
 *  deletion takes are Calcifer's own test, `leftover_files_are_named_and_go_when_asked`. */
test("leftover files are looked at, all of them, and go only on a yes", async ({ page }, info) => {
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
    let files = ((read.project ?? read).assets as Asset[]).map((asset, n) => ({
      path: asset.path, sha256: asset.sha256, media_type: asset.name === "clip" ? "video/mp4" : "image/png",
      bytes: 1_000_000, made_at_ms: Date.UTC(2026, 11, 25, 12, n), run: `X-${n}`,
    })).reverse()
    expect(files).toHaveLength(8)
    let asked: string[] = []
    const answer = (of: typeof files) => ({ files: of, bytes: of.length * 1_000_000 })
    await page.route(/\/v1\/projects\/[^/]+\/leftovers$/, (route) => route.fulfill({ json: answer(files) }))
    await page.route(/\/v1\/projects\/[^/]+\/leftovers\/delete$/, async (route) => {
      asked = route.request().postDataJSON().files
      const gone = files
      files = []
      await route.fulfill({ json: answer(gone) })
    })

    await page.getByRole("button", { name: "Menu", exact: true }).click()
    await page.getByRole("menuitem", { name: "Project settings" }).click()
    const section = page.locator("section.sect").filter({ has: page.getByRole("heading", { name: "Leftover files" }) })
    await expect(section).toContainText("8 files take up 8 MB. Cozy made them, and no box uses them any more.")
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

    await section.getByRole("button", { name: "Delete files" }).click()
    await expect(section).toContainText("Delete these 8 files (8 MB)? You can’t undo this.")
    await shots.snap(page, "asked")
    await section.getByRole("button", { name: "Not now" }).click()
    await expect(section.locator(".confirm")).toHaveCount(0)
    expect(asked).toEqual([])
    await section.getByRole("button", { name: "Delete files" }).click()
    await section.locator(".confirm").getByRole("button", { name: "Delete files" }).click()
    await expect(page.getByText("Deleted 8 files (8 MB).")).toBeVisible()
    expect(asked).toHaveLength(8)
    // Nothing left over, nothing said of it.
    await expect(section).toHaveCount(0)
    await shots.snap(page, "gone")
    health.assertClean("at the end")
  } finally {
    scratch.cleanup()
  }
})
