import { expect, test } from "@playwright/test"
import crypto from "node:crypto"
import {
  allocateScratchDir,
  cleanupScratchDir,
  PageHealthGuard,
  readInspection,
  StepScreenshots,
  waitForCanvasReady,
} from "../harness"

test("UI-1: Cold Start -> Encrypted Create -> Recovery Key Gate -> Clean PixiJS Board", async ({
  page,
}, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-1", testInfo)
  const { projectDir, supportDir } = allocateScratchDir("ui1_create")
  const passphrase = `cozy-ui1-${crypto.randomBytes(8).toString("hex")}`

  try {
    // 1. Cold start on `/`
    await page.goto("/")
    await expect(page.locator("header.top")).toBeVisible()
    await shots.snap(page, "cold_start")

    // 2. The canvas' own button opens New project, as the bar's `+` does
    const modal = page.locator('section.new-project[aria-label="New project"]')
    await page.getByRole("button", { name: /^Start (your first|a new) project$/ }).click()
    await expect(modal).toBeVisible()
    await page.keyboard.press("Escape")
    await expect(modal).toBeHidden()
    await page.locator('button.ptab.add[aria-label="New project"]').click()
    await expect(modal).toBeVisible()

    // 3. Fill scratch folder path (encrypted default checkbox stays unchecked!)
    const folderInput = modal.locator('input[aria-label="New project\'s folder"]')
    await folderInput.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(projectDir)

    const unencryptedBox = modal.getByLabel("Create without encryption")
    await expect(unencryptedBox).not.toBeChecked()

    const passInputs = modal.locator('input[type="password"]')
    await expect(passInputs).toHaveCount(2)
    await passInputs.nth(0).click()
    await page.keyboard.type(passphrase)
    await passInputs.nth(1).click()
    await page.keyboard.type(passphrase)
    await shots.snap(page, "create_form_filled")

    // 4. Submit form and verify Recovery Key gate
    await modal.getByRole("button", { name: "Create project" }).click()
    const recoverySection = page.locator('section[aria-label="Save recovery secret"]')
    await expect(recoverySection).toBeVisible({ timeout: 30_000 })
    const secretText = (await recoverySection.locator("pre.yaml").innerText()).trim()
    expect(secretText.startsWith("cozy1")).toBeTruthy()
    const doneBtn = recoverySection.getByRole("button", { name: "Done" })
    await expect(doneBtn).toBeDisabled()
    await shots.snap(page, "recovery_gate")

    // 5. Acknowledge recovery secret saved -> Done -> live PixiJS board
    await recoverySection.getByLabel("I saved this somewhere away from this computer").check()
    await expect(doneBtn).toBeEnabled()
    await doneBtn.click()

    await expect(page).toHaveURL(/\/p\/[A-Za-z0-9_-]+/)
    await waitForCanvasReady(page)

    const summary = await readInspection(page, (insp) => ({
      cards: insp.names().length,
      graphics: insp.resources().graphics,
      idle: insp.idleNow(),
    }))
    expect(summary.cards).toBe(0)
    expect(summary.graphics?.state).toBe("ready")
    await shots.snap(page, "clean_board_ready")

    health.assertClean("UI-1")
  } finally {
    cleanupScratchDir(projectDir, supportDir)
  }
})
