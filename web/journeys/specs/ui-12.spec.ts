import { expect, type Locator, test } from "@playwright/test"
import fs from "node:fs"
import path from "node:path"
import { createScratchProject, IMAGE_MODEL, PageHealthGuard, readInspection, runCozy, StepScreenshots, waitForCanvasReady } from "../harness"

/** Whether what's drawn all over `answer` is the answer, with nothing on top of it. */
const onTop = (answer: Locator) =>
  answer.evaluate((el) => {
    const { left, top, width, height } = el.getBoundingClientRect()
    return [[0.5, 0.5], [0.04, 0.2], [0.96, 0.2], [0.04, 0.8], [0.96, 0.8]].every(([x, y]) => el.contains(document.elementFromPoint(left + width * x, top + height * y)))
  })

test("UI-12: why something can't be done is seen where it was tried: on the canvas, beside a drawer, in a dialog and in Focus", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-12", info)
  const scratch = createScratchProject("ui12_answers")
  const answer = page.locator(".said-here")
  const words = path.join(scratch.supportDir, "notes.txt")
  fs.writeFileSync(words, "A script.")
  const files = await page.context().newCDPSession(page)
  /** A text file let go there, which no box can be made of. */
  const drop = (x: number, y: number) =>
    health.expectHttpStatus(400, async () => {
      for (const type of ["dragEnter", "dragOver", "drop"] as const)
        await files.send("Input.dispatchDragEvent", { type, x, y, data: { items: [], files: [words], dragOperationsMask: 1 } })
      await expect(answer).toContainText("notes.txt")
    })
  const seen = async (where: string) => {
    await expect.poll(() => onTop(answer), { message: `${where}: the answer is on top` }).toBe(true)
    await shots.snap(page, where)
    await page.keyboard.press("Escape")
    await expect(answer).toHaveCount(0)
  }
  try {
    const box = (name: string) => `${name}:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "A poster"\n  rewriter: off\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("poster") + box("lamp"))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await drop(300, 760)
    await seen("canvas")

    const lamp = (await readInspection(page, (insp) => insp.pointFor("lamp", "body")))!
    await page.mouse.click(lamp.x, lamp.y)
    await page.keyboard.press("Delete")
    const list = page.getByRole("dialog", { name: "Recently deleted" })
    await page.getByRole("button", { name: "Recently deleted" }).click()
    await expect(list.getByText("lamp", { exact: true })).toBeVisible()
    const back = "**/v1/projects/*/deleted/*"
    await page.route(back, (route) => route.fulfill({ status: 409, json: { error: { kind: "conflict", code: "busy", message: "The project is busy." } } }))
    await health.expectHttpStatus(409, async () => {
      await list.getByRole("button", { name: "Bring back lamp" }).click()
      await expect(answer).toContainText("Couldn't bring back lamp")
    })
    await page.unroute(back)
    await seen("dialog")
    await expect(list).toBeVisible()

    await page.goto(`${scratch.url}/models`)
    const drawer = page.locator("aside.drawer")
    await expect(drawer).toBeVisible()
    await waitForCanvasReady(page)
    await expect.poll(async () => { const { x, width } = (await drawer.boundingBox())!; return x + width }).toBeGreaterThan(1400)
    await drop((await drawer.boundingBox())!.x - 24, 600)
    await seen("drawer")

    await page.goto(`${scratch.url}/nodes/poster`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="poster"]')
    await expect(focus).toBeVisible()
    await drop(720, 400)
    await seen("focus")
    await expect(focus).toBeVisible()
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
