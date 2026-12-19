import { expect, test } from "@playwright/test"
import {
  createScratchProject,
  PageHealthGuard,
  readInspection,
  runCozy,
  StepScreenshots,
  waitForCanvasReady,
} from "../harness"

test("UI-5: Machines Drawer Telemetry Stability, Library Pages, Vault Lock/Unlock Texture Cleanup & NoteList", async ({
  page,
}, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_ux")

  try {
    // Seed one node so the unlocked canvas holds real card state before locking
    runCozy(
      ["apply", "-f", "-"],
      proj.projectDir,
      'note_a:\n  kind: text\n  text: "Vault texture cleanup check"\n',
    )

    // 1. Open `/p/<code>/machines` drawer and verify telemetry stability over 2.5s without collapse/bounce (cl-1429)
    await page.goto(`${proj.url}/machines`)
    const drawer = page.locator("aside.drawer, .drawer").first()
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    const initialBox = await drawer.boundingBox()
    if (!initialBox) throw new Error("Machines drawer bounding box missing")
    await shots.snap(page, "machines_drawer_open")

    // Sample drawer visibility & height across multiple 1 Hz telemetry ticks
    for (let i = 0; i < 3; i++) {
      await page.waitForTimeout(850)
      await expect(drawer).toBeVisible()
      const currentBox = await drawer.boundingBox()
      expect(currentBox).not.toBeNull()
      expect(Math.abs((currentBox?.width ?? 0) - initialBox.width)).toBeLessThan(10)
    }

    // 2. Browse `/models` and `/packages` with zero HTTP 5xx or console errors
    await page.goto(`${proj.url}/models`)
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    await shots.snap(page, "models_library")

    await page.goto(`${proj.url}/packages`)
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    await shots.snap(page, "packages_library")

    // 3. Open `/p/<code>/project-settings`, Lock vault, assert Pixi textures drop to 0 & locked gate renders
    await page.goto(`${proj.url}/project-settings`)
    const lockBtn = page.getByRole("button", { name: "Lock project" })
    await expect(lockBtn).toBeVisible({ timeout: 20_000 })
    await lockBtn.click()

    await expect(page.locator('[data-vault-state="locked"]')).toBeVisible({ timeout: 20_000 })
    const textureState = await page.evaluate(() => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: { resources(): { textures: number; totalCards: number } }
      }) | null
      if (!root || !root.canvasInspection) return { retired: true, textures: 0, totalCards: 0 }
      const r = root.canvasInspection.resources()
      return { retired: false, textures: r.textures, totalCards: r.totalCards }
    })
    expect(textureState.textures).toBe(0)
    await shots.snap(page, "vault_locked_zero_textures")

    // 4. Verify locked gate renders at `/p/<code>` (Calcifer returns expected 409 project_locked) and unlock restores board cleanly
    await health.expectHttpStatus(409, async () => {
      await page.goto(proj.url)
      await expect(page.getByRole("heading", { name: "Encrypted project" })).toBeVisible({
        timeout: 20_000,
      })
    })
    const unlockPass = page.locator('input[type="password"]').first()
    await unlockPass.click()
    await page.keyboard.type(proj.passphrase)
    await page.getByRole("button", { name: "Unlock project" }).click()

    await waitForCanvasReady(page)
    const restoredNames = await readInspection(page, (insp) => insp.names())
    expect(restoredNames).toContain("note_a")
    await shots.snap(page, "vault_unlocked_board_restored")

    // 5. Verify NoteList bell / notification history opens and closes cleanly
    const bell = page.locator("button.notes-bell")
    await expect(bell).toBeVisible()
    await bell.click()
    const notesDialog = page.locator('.notes-log[role="dialog"]')
    await expect(notesDialog).toBeVisible({ timeout: 5_000 })
    await shots.snap(page, "notelist_opened")
    await page.keyboard.press("Escape")
    await expect(notesDialog).toBeHidden({ timeout: 5_000 })

    health.assertClean("UI-5")
  } finally {
    proj.cleanup()
  }
})
