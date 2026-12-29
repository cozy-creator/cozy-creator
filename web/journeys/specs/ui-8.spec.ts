import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, readInspection, runCozy, StepScreenshots, waitForCanvasReady } from "../harness"

/** The canvas's own, not the one in a message. */
const undo = (page: Page) => page.locator(".history").getByRole("button", { name: "Undo", exact: true })
const list = (page: Page) => page.getByRole("dialog", { name: "Recently deleted" })

async function at(page: Page, name: "lamp" | "note") {
  const point = name === "lamp" ? await readInspection(page, (insp) => insp.pointFor("lamp", "body")) : await readInspection(page, (insp) => insp.pointFor("note", "body"))
  if (!point) throw new Error(`${name} isn't on the canvas`)
  return point
}

/** A click on the box, and Delete. */
async function remove(page: Page, name: "lamp" | "note") {
  const { x, y } = await at(page, name)
  await page.mouse.click(x, y)
  await page.keyboard.press("Delete")
}

test("UI-8: a deleted box is found under Recently deleted and brought back, whatever was done since, and can be deleted for good", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-8", testInfo)
  const proj = createScratchProject("ui8_deleted")
  const get = (name: string) => runCozy(["get", name], proj.projectDir)
  /** All of it but the revision, which any write moves. */
  const held = () => get("lamp").replace(/^\s*rev:.*\n/m, "")
  const there = (name: string) => {
    try {
      return get(name).includes(name)
    } catch {
      return false
    }
  }
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, `${filed(proj, "lamp", "image", "testsrc=size=512x384")}  description: "a brass lamp"\nnote:\n  kind: text\n  text: "Something else"\n`)
    await page.goto(proj.url)
    await waitForCanvasReady(page)

    // 1. Somebody deletes a box and goes on with another: Undo's next is that other edit.
    const before = held()
    await remove(page, "lamp")
    await expect.poll(() => there("lamp")).toBe(false)
    const from = await at(page, "note")
    await page.mouse.move(from.x, from.y)
    await page.mouse.down()
    await page.mouse.move(from.x + 180, from.y + 120, { steps: 12 })
    await page.mouse.up()
    await expect(undo(page)).toHaveAttribute("title", /note/)

    // 2. It's listed with its picture, and comes back as it was.
    await page.getByRole("button", { name: "Recently deleted" }).click()
    await expect(list(page).getByText("lamp", { exact: true })).toBeVisible()
    await expect(list(page).locator(".gone-picture img")).toBeVisible()
    await expect(list(page)).toContainText(/left/)
    await shots.snap(page, "listed")
    // On a phone's width too, all of it can be reached.
    await page.setViewportSize({ width: 390, height: 844 })
    for (const button of ["Delete all now", "Bring back lamp", "Delete lamp now"]) await expect(list(page).getByRole("button", { name: button })).toBeInViewport({ ratio: 1 })
    await shots.snap(page, "narrow")
    await page.setViewportSize({ width: 1440, height: 900 })
    await list(page).getByRole("button", { name: "Bring back lamp" }).click()
    await expect.poll(() => there("lamp")).toBe(true)
    expect(held()).toBe(before)
    await expect(list(page)).toContainText("Nothing.")
    await shots.snap(page, "back")

    // 3. That was an edit: Undo takes it back, and it's listed again.
    await page.keyboard.press("Escape")
    await undo(page).click()
    await expect.poll(() => there("lamp")).toBe(false)
    await page.getByRole("button", { name: "Recently deleted" }).click()
    await expect(list(page).getByText("lamp", { exact: true })).toBeVisible()

    // 4. "Delete now" asks first, and "Keep" leaves it.
    const now = list(page).getByRole("button", { name: "Delete lamp now" })
    const question = page.getByRole("alertdialog", { name: "Delete for good" })
    await now.click()
    await expect(question).toContainText("Delete lamp for good?")
    await shots.snap(page, "asked")
    await question.getByRole("button", { name: "Keep" }).click()
    await expect(question).toBeHidden()
    await expect(list(page).getByText("lamp", { exact: true })).toBeVisible()

    // 5. Told so, it's gone from the list, and nothing brings it back: Redo would have, as step 3 undid bringing it back.
    await now.click()
    await question.getByRole("button", { name: "Delete for good" }).click()
    await expect(list(page)).toContainText("Nothing.")
    await shots.snap(page, "gone")
    await page.keyboard.press("Escape")
    await expect(list(page)).toBeHidden()
    await expect(page.locator(".history").getByRole("button", { name: "Redo", exact: true })).toBeDisabled()
    await page.keyboard.press("Control+Shift+Z")
    await page.getByRole("button", { name: "Recently deleted" }).click()
    await expect(list(page)).toContainText("Nothing.")
    expect(there("lamp")).toBe(false)
    health.assertClean("ui-8")
  } finally {
    proj.cleanup()
  }
})
