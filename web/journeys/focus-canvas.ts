import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_TOOL, PageHealthGuard, readInspection, runCozy, type ScratchProjectHandle, StepScreenshots, waitForCanvasReady } from "./harness"
import { AS_WRITTEN } from "./video-verify"

const OTHER_IMAGE_TOOL = "qwen-image-2/image"
const WORDS = "A red lighthouse on black rock."
const box = (name: string, prompt = WORDS) => `${name}:\n  kind: image\n  ${IMAGE_TOOL}:\n    prompt: ${JSON.stringify(prompt)}\n${AS_WRITTEN}`

const said = (scratch: ScratchProjectHandle, name: string) => runCozy(["get", name], scratch.projectDir)
const at = (page: Page, name: string) => page.evaluate((name) => {
  const root = document.querySelector(".canvas-root") as (HTMLElement & { canvasInspection?: { cards(): Array<{ name: string; bounds: { x: number; y: number; width: number; height: number } }> } }) | null
  return root?.canvasInspection?.cards().find((card) => card.name === name)?.bounds ?? null
}, name)
const near = (a: { x: number; y: number } | null, b: { x: number; y: number }) => Boolean(a && Math.abs(a.x - b.x) < 4 && Math.abs(a.y - b.y) < 4)

/** `name` opened by a double click on its card. */
async function opened(page: Page, name: string) {
  const point = await page.evaluate((name) => {
    const root = document.querySelector(".canvas-root") as (HTMLElement & { canvasInspection?: { pointFor(n: string, p: string): { x: number; y: number } | null } }) | null
    return root?.canvasInspection?.pointFor(name, "body") ?? null
  }, name)
  if (!point) throw new Error(`${name} isn't on the screen`)
  await page.mouse.dblclick(point.x, point.y)
  const focus = page.locator(`section.focus-viewport[data-focused-asset="${name}"]`)
  await expect(focus).toBeVisible()
  // Out of the words, whose own Undo the keys would be.
  const leave = async () => {
    const empty = await focus.locator(".focus-heading").evaluate((heading) => {
      const { left, right, top, height } = heading.getBoundingClientRect()
      const y = top + height / 2
      const free = (x: number) => {
        const there = document.elementFromPoint(x, y)
        return Boolean(there && heading.contains(there) && !there.closest("button, input, [data-state]"))
      }
      for (let x = left + 20; x < right - 20; x += 10) if ([-15, -8, 0, 8, 15].every((by) => free(x + by))) return { x, y }
      return null
    })
    if (!empty) throw new Error("the title row has no empty place")
    await page.mouse.click(empty.x, empty.y)
    await expect.poll(() => page.evaluate(() => document.activeElement?.matches("input, textarea, [contenteditable]") ?? false)).toBe(false)
  }
  const back = async () => {
    await focus.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focus).toBeHidden()
    await waitForCanvasReady(page)
  }
  return { focus, prompt: focus.locator('[contenteditable][data-field="prompt"]'), model: focus.getByRole("button", { name: /^Model: / }), leave, back }
}

// Those of the bar: a note has an Undo as well.
const undo = (page: Page) => page.locator(".history").getByRole("button", { name: "Undo", exact: true })
const redo = (page: Page) => page.locator(".history").getByRole("button", { name: "Redo", exact: true })

test("Undo in Focus takes back the box's own edits, its model too, and on the canvas only what was done there", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("focus-canvas", info)
  const scratch = createScratchProject("focus_canvas")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore") + box("harbor", "A small harbor."))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await expect.poll(() => readInspection(page, (insp) => insp.names().length)).toBe(2)

    // Moved on the canvas first.
    const from = (await at(page, "shore"))!
    await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2)
    await page.mouse.down()
    await page.mouse.move(from.x + from.width / 2 + 40, from.y + from.height / 2 + 220, { steps: 14 })
    await page.mouse.up()
    await expect.poll(async () => near(await at(page, "shore"), from)).toBe(false)
    await waitForCanvasReady(page)
    const moved = (await at(page, "shore"))!
    await shots.snap(page, "moved")

    // Then its words and its model, in Focus.
    const shore = await opened(page, "shore")
    await expect(shore.prompt).toHaveText(WORDS)
    await shore.prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Waves break below.")
    await shore.leave()
    await expect.poll(() => said(scratch, "shore")).toContain("Waves break below.")
    const model = (await shore.model.getAttribute("aria-label"))!
    await shore.model.click()
    await shore.focus.locator(`[data-tool-option="${OTHER_IMAGE_TOOL}"]`).click()
    await expect(shore.model).not.toHaveAttribute("aria-label", model)
    await expect.poll(() => said(scratch, "shore")).toContain(`${OTHER_IMAGE_TOOL}:`)
    await expect(shore.prompt).toHaveText(`${WORDS} Waves break below.`)
    await shots.snap(page, "another_model")

    await shore.leave()
    await page.keyboard.press("ControlOrMeta+z")
    await expect(shore.model).toHaveAttribute("aria-label", model)
    await expect.poll(() => said(scratch, "shore")).toContain(`${IMAGE_TOOL}:`)
    await expect(shore.prompt).toHaveText(`${WORDS} Waves break below.`)
    await undo(page).click()
    await expect(shore.prompt).toHaveText(WORDS)
    await expect.poll(() => said(scratch, "shore")).not.toContain("Waves break below.")
    await shots.snap(page, "both_undone")
    // What was done on the canvas is out of its reach.
    await expect(undo(page)).toBeDisabled()
    await redo(page).click()
    await expect(shore.prompt).toHaveText(`${WORDS} Waves break below.`)
    await shore.leave()
    await page.keyboard.press("ControlOrMeta+Shift+z")
    await expect(shore.model).not.toHaveAttribute("aria-label", model)
    await shots.snap(page, "both_redone")
    await shore.back()
    expect(near(await at(page, "shore"), moved)).toBe(true)

    // On the canvas the move goes back, and nothing inside the box.
    await page.keyboard.press("ControlOrMeta+z")
    await expect.poll(async () => near(await at(page, "shore"), from)).toBe(true)
    await shots.snap(page, "move_undone")
    expect(said(scratch, "shore")).toContain("Waves break below.")
    expect(said(scratch, "shore")).toContain(`${OTHER_IMAGE_TOOL}:`)
    await page.keyboard.press("ControlOrMeta+Shift+z")
    await expect.poll(async () => near(await at(page, "shore"), moved)).toBe(true)

    // Another box has a history of its own, and a reload keeps them apart.
    await page.reload()
    await waitForCanvasReady(page)
    const harbor = await opened(page, "harbor")
    await expect(undo(page)).toBeDisabled()
    await harbor.back()
    const again = await opened(page, "shore")
    await undo(page).click()
    await expect(again.model).toHaveAttribute("aria-label", model)
    await shots.snap(page, "after_a_reload")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("each draft keeps its own words, after a reload too", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("drafts", info)
  const scratch = createScratchProject("drafts")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore"))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const { focus, prompt, leave } = await opened(page, "shore")
    const drafts = focus.locator("[data-take-draft]")
    await focus.getByRole("button", { name: "New Take" }).click()
    await expect(drafts).toHaveCount(2)
    await expect(focus.locator('[data-take-draft][data-draft-number="2"]')).toHaveAttribute("aria-pressed", "true")
    await prompt.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type("A green lighthouse in fog.")
    await leave()
    await shots.snap(page, "second_draft")
    const draft = (n: number) => focus.locator(`[data-take-draft][data-draft-number="${n}"]`)
    await draft(1).click()
    await expect(prompt).toHaveText(WORDS)
    await draft(2).click()
    await expect(prompt).toHaveText("A green lighthouse in fog.")
    await expect.poll(() => said(scratch, "shore")).toContain("A green lighthouse in fog.")
    // Newest first.
    expect(await drafts.evaluateAll((all) => all.map((one) => one.getAttribute("data-draft-number")))).toEqual(["2", "1"])
    await page.waitForTimeout(1500)
    await page.reload()
    await expect(drafts).toHaveCount(2)
    await expect(prompt).toHaveText("A green lighthouse in fog.")
    await draft(1).click()
    await expect(prompt).toHaveText(WORDS)
    await shots.snap(page, "after_a_reload")
    await focus.getByRole("button", { name: "Discard v2 Draft" }).click()
    await expect(drafts).toHaveCount(1)
    await expect(prompt).toHaveText(WORDS)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a take is looked at, approved and discarded, and Undo in Focus brings it back", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("takes", info)
  const scratch = createScratchProject("takes")
  try {
    const [red, teal] = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=640x360`).split("takes:\n")[1])
    runCozy(["apply", "-f", "-"], scratch.projectDir, `shore:\n  kind: image\n  takes:\n${red}${teal}`)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const { focus, leave } = await opened(page, "shore")
    const take = (n: number) => focus.locator(`.take[data-take="${n}"]`)
    await expect(focus.locator(".take[data-take]")).toHaveCount(2)
    for (const n of [1, 2]) {
      await take(n).click()
      await expect(take(n)).toHaveAttribute("aria-pressed", "true")
    }
    const approved = async () => (await Promise.all([1, 2].map((n) => take(n).getAttribute("aria-current")))).indexOf("true") + 1
    const was = await approved()
    const other = was === 2 ? 1 : 2
    await take(other).dblclick()
    await expect.poll(approved).toBe(other)
    await shots.snap(page, "approved")
    await leave()
    await page.keyboard.press("ControlOrMeta+z")
    await expect.poll(approved).toBe(was)
    await page.keyboard.press("ControlOrMeta+Shift+z")
    await expect.poll(approved).toBe(other)

    const gone = other === 2 ? 1 : 2
    await take(gone).hover()
    await focus.getByRole("button", { name: new RegExp(`^Discard \\w+ ${gone}$`) }).click()
    await expect(take(gone)).toHaveCount(0)
    await shots.snap(page, "discarded")
    await leave()
    await page.keyboard.press("ControlOrMeta+z")
    await expect(take(gone)).toBeVisible()
    await expect(take(gone).locator("img, canvas, video")).not.toHaveCount(0)
    await shots.snap(page, "back")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

const names = (page: Page) => readInspection(page, (insp) => insp.names().slice().sort())
const cards = (scratch: ScratchProjectHandle) => (JSON.parse(runCozy(["get", "--json"], scratch.projectDir)).nodes as Array<{ name: string; latest?: string }>)

/** `name` carried by `by`, with the mouse: where it was and where it is. */
async function carried(page: Page, name: string, by: { x: number; y: number }) {
  const from = (await at(page, name))!
  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2)
  await page.mouse.down()
  await page.mouse.move(from.x + from.width / 2 + by.x, from.y + from.height / 2 + by.y, { steps: 14 })
  await page.mouse.up()
  await expect.poll(async () => near(await at(page, name), from)).toBe(false)
  await waitForCanvasReady(page)
  return { from, to: (await at(page, name))! }
}

/** What came onto the canvas goes with Ctrl+Z, the older move with the next one, and both come back in their order. */
async function goesAndComesBack(page: Page, shots: StepScreenshots, scratch: ScratchProjectHandle, move: Awaited<ReturnType<typeof carried>>, came: string) {
  await expect.poll(() => cards(scratch).find((card) => card.name === came)?.latest ?? "").not.toBe("")
  const all = await names(page)
  await page.keyboard.press("ControlOrMeta+z")
  await expect.poll(() => names(page), "the first Ctrl+Z").toEqual(all.filter((name) => name !== came))
  await shots.snap(page, "undone")
  await page.keyboard.press("ControlOrMeta+z")
  await expect.poll(async () => near(await at(page, "shore"), move.from), { message: "the second Ctrl+Z" }).toBe(true)
  await shots.snap(page, "undone_twice")
  await expect.poll(() => cards(scratch).map((card) => card.name).sort()).toEqual(all.filter((name) => name !== came))
  await page.keyboard.press("ControlOrMeta+Shift+z")
  await expect.poll(async () => near(await at(page, "shore"), move.to), { message: "the first redo" }).toBe(true)
  await page.keyboard.press("ControlOrMeta+Shift+z")
  await expect.poll(() => names(page), "the second redo").toEqual(all)
  await expect.poll(() => cards(scratch).find((card) => card.name === came)?.latest ?? "").not.toBe("")
  await waitForCanvasReady(page)
  await shots.snap(page, "redone")
}

test("a picture dropped from the disk goes with Ctrl+Z, and what was done before it with the next", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("dropped-undo", info)
  const scratch = createScratchProject("dropped_undo")
  try {
    const picture = /file: (.*)\n/.exec(filed(scratch, "meadow", "image", "color=c=green:size=640x360"))![1]
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore"))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const move = await carried(page, "shore", { x: -120, y: 60 })
    const files = await page.context().newCDPSession(page)
    for (const type of ["dragEnter", "dragOver", "drop"] as const)
      await files.send("Input.dispatchDragEvent", { type, x: 1120, y: 250, data: { items: [], files: [picture], dragOperationsMask: 1 } })
    await expect.poll(async () => (await names(page)).length).toBe(2)
    await waitForCanvasReady(page)
    await shots.snap(page, "dropped")
    // Its name is open to be typed, the keys that field's, until Enter.
    const naming = page.getByRole("textbox", { name: "Name", exact: true })
    await expect(naming).toBeFocused()
    await page.keyboard.press("ControlOrMeta+z")
    expect((await names(page)).length).toBe(2)
    await page.keyboard.press("Enter")
    await expect(naming).toHaveCount(0)
    await goesAndComesBack(page, shots, scratch, move, (await names(page)).find((name) => name !== "shore")!)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a pasted copy of a box with takes goes with Ctrl+Z, and what was done before it with the next", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("pasted-undo", info)
  const scratch = createScratchProject("pasted_undo")
  try {
    const [red, teal] = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=640x360`).split("takes:\n")[1])
    runCozy(["apply", "-f", "-"], scratch.projectDir, `shore:\n  kind: image\n  takes:\n${red}${teal}`)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const move = await carried(page, "shore", { x: -120, y: 60 })
    const body = await page.evaluate(() => (document.querySelector(".canvas-root") as HTMLElement & { canvasInspection?: { pointFor(n: string, p: string): { x: number; y: number } | null } }).canvasInspection?.pointFor("shore", "body"))
    await page.mouse.click(body!.x, body!.y)
    await expect.poll(() => readInspection(page, (insp) => insp.selectedNames())).toEqual(["shore"])
    await page.keyboard.press("ControlOrMeta+c")
    await page.mouse.move(1120, 250, { steps: 5 })
    await page.keyboard.press("ControlOrMeta+v")
    await expect.poll(async () => (await names(page)).length).toBe(2)
    await waitForCanvasReady(page)
    await shots.snap(page, "pasted")
    await goesAndComesBack(page, shots, scratch, move, (await names(page)).find((name) => name !== "shore")!)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a model dropped on a closed box is that box's own edit: Ctrl+Z on the canvas leaves it, in Focus it goes back", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("model-dropped", info)
  const scratch = createScratchProject("model_dropped")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore"))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const move = await carried(page, "shore", { x: -120, y: 60 })
    const kind = page.locator('aside.tools button.tool-category[data-kind="image"]').first()
    if ((await kind.getAttribute("aria-expanded")) !== "true") await kind.click()
    const tool = page.locator(`aside.tools li.tool-implementation[data-tool="${OTHER_IMAGE_TOOL}"]`).first()
    await expect(tool).toBeVisible()
    await tool.scrollIntoViewIfNeeded()
    const dropped = async () => {
      const from = (await tool.boundingBox())!
      const to = (await at(page, "shore"))!
      await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2)
      await page.mouse.down()
      await page.mouse.move(to.x + to.width / 2, to.y + to.height / 2, { steps: 14 })
      await page.mouse.up()
      await expect.poll(() => said(scratch, "shore")).toContain(`${OTHER_IMAGE_TOOL}:`)
      expect(await names(page)).toEqual(["shore"])
    }
    await dropped()
    // The note says so, and its Undo is that edit's.
    const note = page.locator("[data-note]").filter({ hasText: "shore now uses" }).last()
    await expect(note).toBeVisible()
    await shots.snap(page, "the_note")
    await note.getByRole("button", { name: "Undo" }).click()
    await expect.poll(() => said(scratch, "shore"), "the note's Undo").toContain(`${IMAGE_TOOL}:`)
    expect(near(await at(page, "shore"), move.to)).toBe(true)
    await dropped()
    await shots.snap(page, "dropped")
    await page.keyboard.press("ControlOrMeta+z")
    await expect.poll(async () => near(await at(page, "shore"), move.from), { message: "Ctrl+Z on the canvas" }).toBe(true)
    expect(said(scratch, "shore")).toContain(`${OTHER_IMAGE_TOOL}:`)
    await shots.snap(page, "the_move_undone")
    await waitForCanvasReady(page)
    // Right after it's opened: nothing clicked, nothing typed.
    const shore = await opened(page, "shore")
    await page.waitForTimeout(500)
    await page.keyboard.press("ControlOrMeta+z")
    await expect.poll(() => said(scratch, "shore"), "Ctrl+Z right after opening").toContain(`${IMAGE_TOOL}:`)
    await expect(shore.prompt).toHaveText(WORDS)
    await shots.snap(page, "the_model_undone")
    await page.keyboard.press("ControlOrMeta+Shift+z")
    await expect.poll(() => said(scratch, "shore"), "the redo").toContain(`${OTHER_IMAGE_TOOL}:`)
    await shore.back()
    expect(near(await at(page, "shore"), move.from)).toBe(true)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
