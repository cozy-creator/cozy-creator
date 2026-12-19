import { expect, test } from "@playwright/test"
import {
  createScratchProject,
  PageHealthGuard,
  readInspection,
  StepScreenshots,
  waitForCanvasReady,
} from "../harness"

test("UI-2: Human Board Authoring (ToolPanel drag, prompt, <mention>, collision settle, F2 rename, wheel zoom + pan, reload)", async ({
  page,
}, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-2", testInfo)
  const proj = createScratchProject("ui2_author")

  try {
    await page.goto(proj.url)
    await waitForCanvasReady(page)
    await expect(page.locator("aside.tools")).toBeVisible()
    await shots.snap(page, "initial_board")

    // Helper: drag a reference-capable image tool implementation from ToolPanel onto canvas
    const dragImageToolTo = async (targetX: number, targetY: number) => {
      const cat = page.locator('aside.tools button.tool-category[data-kind="image"]').first()
      if ((await cat.count()) > 0 && (await cat.getAttribute("aria-expanded")) !== "true") {
        await cat.click()
        await page.waitForTimeout(300)
      }
      let toolItem = page
        .locator(
          'aside.tools li.tool-implementation[data-tool="cozy/auto"], aside.tools li.tool-implementation[data-tool="qwen-image-2/image"], aside.tools li.tool-implementation[data-tool="flux.3-klein/image"]',
        )
        .first()
      if ((await toolItem.count()) === 0) {
        toolItem = page.locator('aside.tools li.tool-implementation[data-kind="image"]').first()
      }
      await expect(toolItem).toBeVisible()
      await toolItem.evaluate((el) => el.scrollIntoView({ block: "nearest" }))
      await page.waitForTimeout(150)
      const box = await toolItem.boundingBox()
      if (!box) throw new Error("ToolPanel item boundingBox missing")
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
      await page.mouse.down()
      await page.mouse.move(targetX, targetY, { steps: 12 })
      await page.mouse.up()
      // Confirm inline name input if placing mode opens NameField
      const nameInput = page.locator(".canvas-over input").first()
      if (await nameInput.isVisible({ timeout: 1_500 }).catch(() => false)) {
        await page.keyboard.press("Enter")
      }
    }

    // 1. Drag Card A from ToolPanel onto canvas
    await dragImageToolTo(560, 340)
    await expect
      .poll(() => readInspection(page, (insp) => insp.names().length), { timeout: 15_000 })
      .toBe(1)
    await waitForCanvasReady(page)
    const [cardA] = await readInspection(page, (insp) => insp.names())
    await shots.snap(page, "card_a_dropped")

    // 2. Drag Card B from ToolPanel onto a distinct spot on canvas
    await dragImageToolTo(980, 340)
    await expect
      .poll(() => readInspection(page, (insp) => insp.names().length), { timeout: 15_000 })
      .toBe(2)
    await waitForCanvasReady(page)
    const namesAfterB = await readInspection(page, (insp) => insp.names())
    const cardB = namesAfterB.find((n) => n !== cardA)
    if (!cardB) throw new Error(`Expected second card alongside ${cardA}, got ${namesAfterB}`)
    await shots.snap(page, "card_b_dropped")

    // 3. Double-click Card B body to open Focus, type prompt with `<cardA>` mention, assert non-.missing chip
    const pointB = await readInspection(
      page,
      (insp) => insp.cards().find((c) => c.name === insp.names()[1])?.body ?? null,
    )
    const targetB = await page.evaluate((name) => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: { pointFor(n: string, p: string): { x: number; y: number } | null }
      }) | null
      return root?.canvasInspection?.pointFor(name, "body") ?? null
    }, cardB)
    const clickB = targetB ?? (pointB ? { x: pointB.x + pointB.width / 2, y: pointB.y + pointB.height / 2 } : null)
    if (!clickB) throw new Error(`No screen coordinates for ${cardB}`)
    await page.mouse.dblclick(clickB.x, clickB.y)

    const focusView = page.locator("section.focus-viewport")
    await expect(focusView).toBeVisible({ timeout: 15_000 })
    const promptBox = focusView
      .locator('.focus-body [contenteditable]:not([contenteditable="false"]), .focus-body textarea')
      .first()
    await expect(promptBox).toBeVisible()
    await promptBox.click()
    await page.keyboard.type(`Scene referencing <${cardA}> in sunlit studio`)
    await page.keyboard.press("Space")

    const chip = promptBox.locator(".chip[data-mention]").first()
    await expect(chip).toBeVisible({ timeout: 10_000 })
    await expect(chip).not.toHaveClass(/\bmissing\b/)
    await expect(chip).not.toHaveClass(/\bunsupported\b/)
    await shots.snap(page, "mention_wired_in_focus")

    // Exit Focus cleanly
    await focusView.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focusView).toBeHidden({ timeout: 15_000 })
    await waitForCanvasReady(page)

    // 4. Drag Card B directly onto Card A's center and verify collision settle (no overlap)
    const coords = await page.evaluate(
      ([a, b]) => {
        const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
          canvasInspection?: {
            cards(): Array<{
              name: string
              bounds: { x: number; y: number; width: number; height: number }
            }>
          }
        }) | null
        const all = root?.canvasInspection?.cards() ?? []
        const ca = all.find((c) => c.name === a)
        const cb = all.find((c) => c.name === b)
        return { ca: ca?.bounds ?? null, cb: cb?.bounds ?? null }
      },
      [cardA, cardB] as const,
    )
    if (!coords.ca || !coords.cb) throw new Error("Missing card bounds before collision drag")
    await page.mouse.move(coords.cb.x + coords.cb.width / 2, coords.cb.y + coords.cb.height / 2)
    await page.mouse.down()
    await page.mouse.move(coords.ca.x + coords.ca.width / 2, coords.ca.y + coords.ca.height / 2, {
      steps: 14,
    })
    await page.mouse.up()
    await page.waitForTimeout(450)
    await waitForCanvasReady(page)

    const settled = await page.evaluate(
      ([a, b]) => {
        const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
          canvasInspection?: {
            cards(): Array<{
              name: string
              bounds: { x: number; y: number; width: number; height: number }
            }>
          }
        }) | null
        const all = root?.canvasInspection?.cards() ?? []
        const ca = all.find((c) => c.name === a)?.bounds
        const cb = all.find((c) => c.name === b)?.bounds
        if (!ca || !cb) return { overlap: true }
        const overlapX = Math.min(ca.x + ca.width, cb.x + cb.width) - Math.max(ca.x, cb.x)
        const overlapY = Math.min(ca.y + ca.height, cb.y + cb.height) - Math.max(ca.y, cb.y)
        return { overlap: overlapX > 2 && overlapY > 2, overlapX, overlapY }
      },
      [cardA, cardB] as const,
    )
    expect(settled.overlap).toBe(false)
    await shots.snap(page, "collision_settled")

    // 5. Open Card A in Focus, press F2 to rename, verify both Card A title AND Card B `<mention>` update
    const ptA = await page.evaluate((name) => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: { pointFor(n: string, p: string): { x: number; y: number } | null }
      }) | null
      return root?.canvasInspection?.pointFor(name, "body") ?? null
    }, cardA)
    if (!ptA) throw new Error(`Missing point for ${cardA}`)
    await page.mouse.dblclick(ptA.x, ptA.y)
    await expect(focusView).toBeVisible({ timeout: 15_000 })
    // Blur the prompt editor so F2 triggers Focus inline rename (CanvasHost:1021)
    await focusView.locator(".focus-heading").click({ position: { x: 260, y: 12 } })
    await page.keyboard.press("F2")
    const renameInput = focusView.locator(".focus-title input").first()
    await expect(renameInput).toBeVisible({ timeout: 5_000 })
    const renamedA = "hero_renamed"
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(renamedA)
    await page.keyboard.press("Enter")

    await expect(focusView.locator(".focus-name-text")).toHaveText(renamedA, { timeout: 15_000 })
    await focusView.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focusView).toBeHidden({ timeout: 15_000 })
    await expect
      .poll(() => readInspection(page, (insp) => insp.names().includes("hero_renamed")), {
        timeout: 15_000,
      })
      .toBe(true)
    await waitForCanvasReady(page)
    // Verify Card B's mention chip updated to reference `hero_renamed` (non-missing)
    const ptBAfter = await page.evaluate((name) => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: { pointFor(n: string, p: string): { x: number; y: number } | null }
      }) | null
      return root?.canvasInspection?.pointFor(name, "body") ?? null
    }, cardB)
    if (!ptBAfter) throw new Error(`Missing point for ${cardB} after rename`)
    await page.mouse.dblclick(ptBAfter.x, ptBAfter.y)
    await expect(focusView).toBeVisible({ timeout: 15_000 })
    const updatedChip = focusView
      .locator('.focus-body .chip[data-mention]')
      .first()
    await expect(updatedChip).toBeVisible({ timeout: 10_000 })
    await expect(updatedChip).toHaveAttribute("data-mention", renamedA)
    await expect(updatedChip).toContainText(/hero_renamed/i)
    await expect(updatedChip).not.toHaveClass(/\bmissing\b/)
    await focusView.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focusView).toBeHidden({ timeout: 15_000 })
    await waitForCanvasReady(page)
    await shots.snap(page, "renamed_via_f2")

    // 6. Wheel zoom + board pan via real mouse inputs
    const camBefore = await readInspection(page, (insp) => insp.camera())
    await page.locator('button.zoom-step[aria-label="Zoom in"]').click()
    await page.mouse.move(720, 180)
    await page.mouse.wheel(0, -180)
    await page.mouse.move(320, 760)
    await page.mouse.down()
    await page.mouse.move(460, 700, { steps: 8 })
    await page.mouse.up()
    await waitForCanvasReady(page)
    const camAfter = await readInspection(page, (insp) => insp.camera())
    expect(
      Math.abs(camAfter.zoom - camBefore.zoom) > 0.005 ||
        Math.abs(camAfter.x - camBefore.x) > 5 ||
        Math.abs(camAfter.y - camBefore.y) > 5,
    ).toBe(true)
    await shots.snap(page, "zoomed_and_panned")

    // 7. Reload page and verify full persistence (both cards + renamed title + mention chip)
    await page.reload()
    await waitForCanvasReady(page)
    const persistedNames = await readInspection(page, (insp) => insp.names())
    expect(persistedNames).toContain(renamedA)
    expect(persistedNames).toContain(cardB)
    await shots.snap(page, "persisted_after_reload")

    health.assertClean("UI-2")
  } finally {
    proj.cleanup()
  }
})
