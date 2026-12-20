import { expect, test } from "@playwright/test"
import {
  createScratchProject,
  GPU_MACHINE,
  IMAGE_TOOL,
  PageHealthGuard,
  readInspection,
  runCozy,
  sampleElementPixelStddev,
  StepScreenshots,
  waitForCanvasReady,
} from "../harness"

test("@gpu UI-3: Live Run + Takes UX & cl-1390 Draft Invariant", async ({ page }, testInfo) => {
  test.setTimeout(300_000)
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-3", testInfo)
  const proj = createScratchProject("ui3_takes")

  try {
    runCozy(["machine", "use", GPU_MACHINE], proj.projectDir)
    const seedYaml = `hero:\n  kind: image\n  ${IMAGE_TOOL}:\n    instructions: "A weathered brass astrolabe on a wooden desk in soft window light"\n    aspect_ratio: "1:1"\n    megapixels: 1\n    turbo: true\n`
    runCozy(["apply", "-f", "-"], proj.projectDir, seedYaml)

    await page.goto(`${proj.url}/nodes/hero`)
    const focusView = page.locator("section.focus-viewport")
    await expect(focusView).toBeVisible({ timeout: 25_000 })
    await shots.snap(page, "focus_opened")

    // 1. Render Take 1 from Focus observing live SSE progress and non-blank <img>
    const renderBtn = focusView.locator('button.run[aria-label="Render"]')
    await expect(renderBtn).toBeVisible()
    await renderBtn.click()
    await expect(focusView.locator('.takes .take[data-take="1"]')).toBeVisible({
      timeout: 180_000,
    })
    await shots.snap(page, "take_1_landed")

    const take1Img = focusView.locator(".focus-viewer img, .media img").first()
    await expect(take1Img).toBeVisible({ timeout: 20_000 })
    const stats1 = await sampleElementPixelStddev(page, "section.focus-viewport .media img")
    expect(stats1.width).toBeGreaterThanOrEqual(256)
    expect(stats1.stddev).toBeGreaterThan(5)

    // 2. Open new draft slot, render Take 2
    const newTakeBtn = focusView.getByRole("button", { name: /New take/i }).first()
    if (await newTakeBtn.isVisible().catch(() => false)) {
      await newTakeBtn.click()
    }
    const promptBox = focusView
      .locator('.focus-body [contenteditable]:not([contenteditable="false"]), .focus-body textarea')
      .first()
    await expect(promptBox).toBeVisible()
    await promptBox.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type("A polished silver telescope on dark marble under moonlight")
    await renderBtn.click()
    await expect(focusView.locator('.takes .take[data-take="2"]')).toBeVisible({
      timeout: 180_000,
    })
    await shots.snap(page, "take_2_landed")

    // 3. cl-1390 Draft Invariant: open a fresh draft, type canary prompt, switch Take 1 <-> Take 2,
    //    return to draft and assert active draft was NEVER mutated!
    const draftCanary = "CL1390_DRAFT_INVARIANT_CANARY_UNMUTATED"
    if (await newTakeBtn.isVisible().catch(() => false)) {
      await newTakeBtn.click()
    }
    await expect(promptBox).toBeVisible()
    await promptBox.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(draftCanary)

    await focusView.locator('.takes .take[data-take="1"]').click()
    await shots.snap(page, "viewing_take_1")
    await focusView.locator('.takes .take[data-take="2"]').click()
    await shots.snap(page, "viewing_take_2")

    const draftTile = focusView.locator('.takes [data-take-draft="true"]').first()
    await expect(draftTile).toBeVisible()
    await draftTile.click()
    await expect(promptBox).toContainText(draftCanary)
    await shots.snap(page, "draft_preserved_cl1390")

    // 4. Select Take 1 and trigger explicit Edit (`editFrom`), asserting any stale Enhanced view is
    //    cleared so the active prompt editor immediately renders the `<edit:self.1>` chip
    await focusView.locator('.takes .take[data-take="1"]').click()
    const editBtn = focusView.getByRole("button", { name: /^Edit/i }).first()
    await expect(editBtn).toBeVisible()
    await editBtn.click()
    await expect(promptBox.locator('.chip[data-mention="edit:self.1"]')).toBeVisible()
    await shots.snap(page, "edit_from_take_1")

    // 5. Exit Focus cleanly back to canvas and verify thumbnail rendered on card
    await focusView.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focusView).toBeHidden({ timeout: 15_000 })
    await waitForCanvasReady(page)
    const cardMedia = await readInspection(
      page,
      (insp) => insp.cards().find((c) => c.name === "hero")?.rendered?.media ?? null,
    )
    expect(cardMedia?.ready).toBe(true)
    await shots.snap(page, "canvas_with_thumbnail")

    health.assertClean("UI-3")
  } finally {
    proj.cleanup()
  }
})
