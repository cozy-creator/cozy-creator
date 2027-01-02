import { execFileSync } from "node:child_process"
import path from "node:path"
import { expect, type Locator, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_MODEL, layOver, PageHealthGuard, readInspection, runCozy, type ScratchProjectHandle, StepScreenshots, still, VIDEO_MODEL, VIDEO_TOOL, waitForCanvasReady } from "./harness"
import { AS_WRITTEN } from "./video-verify"

const OTHER_IMAGE_MODEL = "qwen-image-2"
const WORDS = "A red lighthouse on black rock."
const box = (name: string, prompt = WORDS) => `${name}:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: ${JSON.stringify(prompt)}\n${AS_WRITTEN}`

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
    await focus.getByRole("button", { name: "Up to the canvas" }).click()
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
    await shore.focus.locator(`[data-tool-option="${OTHER_IMAGE_MODEL}"]`).click()
    await expect(shore.model).not.toHaveAttribute("aria-label", model)
    await expect.poll(() => said(scratch, "shore")).toContain(`${OTHER_IMAGE_MODEL}:`)
    await expect(shore.prompt).toHaveText(`${WORDS} Waves break below.`)
    await shots.snap(page, "another_model")

    await shore.leave()
    await page.keyboard.press("ControlOrMeta+z")
    await expect(shore.model).toHaveAttribute("aria-label", model)
    await expect.poll(() => said(scratch, "shore")).toContain(`${IMAGE_MODEL}:`)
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
    expect(said(scratch, "shore")).toContain(`${OTHER_IMAGE_MODEL}:`)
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

test("a box is never an empty page in Focus: its model picked, undone and back, it asks for one or shows its words", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("never-empty", info)
  const scratch = createScratchProject("never_empty")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, "shore:\n  kind: image\n")
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const { focus, prompt, model, leave } = await opened(page, "shore")
    await expect(model).toHaveAccessibleName("Model: Choose a model")
    await model.click()
    await focus.locator(`[data-tool-option="${OTHER_IMAGE_MODEL}"]`).click()
    await expect(prompt).toBeVisible()
    await expect(focus.locator("[data-take-draft]")).toHaveCount(1)
    await leave()
    await undo(page).click()
    await expect(model).toHaveAccessibleName("Model: Choose a model")
    await expect(focus.locator("[data-take-draft]")).toHaveCount(0)
    await shots.snap(page, "asks_for_a_model")
    await redo(page).click()
    await expect(prompt).toBeVisible()
    await expect(focus.getByRole("button", { name: "Render", exact: true })).toBeVisible()
    await shots.snap(page, "its_words")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("the bell stands in the header, and its list covers neither the list of boxes nor Render", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("bell", info)
  const scratch = createScratchProject("bell")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore"))
    const bell = page.locator("header.top .notes-bell")
    const list = page.getByRole("dialog", { name: "Notifications" })
    await page.setViewportSize({ width: 1280, height: 720 })
    for (const [at, besides] of [["", ".tools"], ["/nodes/shore", ".focus-heading-actions .run"]] as const) {
      await page.goto(`${scratch.url}${at}`)
      const [other, own, menu] = [page.locator(besides).first(), bell, page.getByRole("button", { name: "Menu", exact: true })]
      await expect(other).toBeVisible()
      const [bellAt, menuAt] = [(await own.boundingBox())!, (await menu.boundingBox())!]
      expect(bellAt.x + bellAt.width).toBeLessThanOrEqual(menuAt.x)
      expect([bellAt.y, bellAt.height]).toEqual([menuAt.y, menuAt.height])
      await bell.click()
      await expect(list).toBeVisible()
      const [listAt, otherAt] = [(await list.boundingBox())!, (await other.boundingBox())!]
      expect(listAt.y).toBeGreaterThan(bellAt.y + bellAt.height)
      expect(listAt.x + listAt.width).toBeLessThanOrEqual(otherAt.x)
      await shots.snap(page, at ? "focus" : "canvas")
      await page.keyboard.press("Escape")
      await expect(list).toHaveCount(0)
      await bell.click()
      await page.mouse.click(300, 690)
      await expect(list).toHaveCount(0)
    }
    // Beside a drawer, where downloads and rentals are started.
    for (const at of ["/models", "/machines"]) {
      await page.goto(`${scratch.url}${at}`)
      const drawer = page.locator("aside.drawer, .drawer").first()
      await expect(drawer).toBeVisible()
      await page.waitForTimeout(500)
      await bell.click()
      await expect(list).toBeVisible()
      const [listAt, drawerAt] = [(await list.boundingBox())!, (await drawer.boundingBox())!]
      expect(listAt.x).toBeGreaterThanOrEqual(0)
      expect(listAt.x + listAt.width).toBeLessThanOrEqual(drawerAt.x)
      await shots.snap(page, at.slice(1))
      await page.keyboard.press("Escape")
      await expect(list).toHaveCount(0)
    }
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

test("two windows on one box: each word stands in the draft its person saw, also if the other window deletes it", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("two-windows", info)
  const scratch = createScratchProject("two_windows")
  const other = await page.context().newPage()
  const otherHealth = new PageHealthGuard(other)
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, box("shore"))
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    const here = await opened(page, "shore")
    const draft = (focus: Locator, n: number) => focus.locator(`[data-take-draft][data-draft-number="${n}"]`)
    const write = async (on: Page, prompt: Locator, words: string) => {
      await prompt.click()
      await on.keyboard.press("ControlOrMeta+a")
      await on.keyboard.type(words)
    }
    await here.focus.getByRole("button", { name: "New Take" }).click()
    await write(page, here.prompt, "Two.")
    await expect.poll(() => said(scratch, "shore")).toContain("Two.")
    await other.goto(page.url())
    const there = { focus: other.locator('section.focus-viewport[data-focused-asset="shore"]'), prompt: other.locator('section.focus-viewport[data-focused-asset="shore"] .in-frame [contenteditable="plaintext-only"]').first() }
    await expect(there.prompt).toHaveText("Two.")

    // One types on while the other opens the first draft.
    await here.prompt.click()
    await page.keyboard.press("End")
    await Promise.all([page.keyboard.type(" A lighthouse in fog, typed all the while.", { delay: 15 }), draft(there.focus, 1).click()])
    await write(other, there.prompt, "One, written in the other window.")
    await expect(here.prompt).toHaveText("Two. A lighthouse in fog, typed all the while.")
    await expect.poll(() => said(scratch, "shore")).toContain("One, written in the other window.")
    await page.keyboard.type(" And more.")
    await page.waitForTimeout(1500)
    expect(said(scratch, "shore")).not.toContain("lighthouse")
    await expect(here.prompt).toHaveText("Two. A lighthouse in fog, typed all the while. And more.")
    await shots.snap(page, "here")
    await shots.snap(other, "there")
    // Each window sees the other's draft as it is by now.
    await draft(there.focus, 2).click()
    await expect(there.prompt).toHaveText("Two. A lighthouse in fog, typed all the while. And more.")
    await draft(there.focus, 1).click()
    await expect(there.prompt).toHaveText("One, written in the other window.")

    // Undo here takes back what was typed here.
    await here.focus.locator(".fc-head").click()
    await page.keyboard.press("ControlOrMeta+z")
    await expect(here.prompt).not.toHaveText(/And more/)
    await expect(there.prompt).toHaveText("One, written in the other window.")
    await page.keyboard.press("ControlOrMeta+Shift+z")
    await expect(here.prompt).toHaveText(/And more\.$/)

    // The draft that's typed in here is deleted there.
    await here.prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Not lost.")
    // What this window asks of it at that moment, how long it takes say, is asked of a draft that's gone.
    await health.expectHttpStatus(404, async () => {
      await there.focus.getByRole("button", { name: "Discard v2 Draft" }).click()
      await expect(here.focus.getByText(/was deleted in another window\. What you typed is in a new draft/).or(page.getByText(/was deleted in another window\. What you typed is in a new draft/)).first()).toBeVisible()
      await expect(here.prompt).toHaveText("Two. A lighthouse in fog, typed all the while. And more. Not lost.")
      await shots.snap(page, "deleted_there")
      await page.waitForTimeout(1500)
    })
    await page.reload()
    await expect(here.focus.locator("[data-take-draft]")).toHaveCount(2)
    await here.focus.locator("[data-take-draft]").first().click()
    await expect(here.prompt).toHaveText("Two. A lighthouse in fog, typed all the while. And more. Not lost.")
    // Words that came with a file are in no draft: New Take makes one of them, not a second beside it.
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "pier", "image", "color=c=teal:size=640x360").replace("  takes:", `  ${IMAGE_MODEL}:\n    prompt: "A pier."\n  takes:`))
    await page.goto(`${scratch.url}/nodes/pier`)
    const pier = page.locator('section.focus-viewport[data-focused-asset="pier"]')
    await pier.getByRole("button", { name: "New Take" }).click()
    await expect(pier.locator('.in-frame [contenteditable="plaintext-only"]').first()).toHaveText("A pier.")
    await page.waitForTimeout(1500)
    await page.reload()
    await expect(pier.locator("[data-take-draft]")).toHaveCount(1)
    health.assertClean("here")
    otherHealth.assertClean("there")
  } finally {
    await other.close()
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

test("a Timeline opens its shots' boxes and leads back, and a shot that isn't made yet has its length", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("timeline-shots", info)
  const scratch = createScratchProject("timeline_shots")
  try {
    const clip = filed(scratch, "Harbor", "video", "testsrc2=size=832x480:rate=24")
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clip}Pier:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: "A pier in the fog."\n    duration_s: 8\nfilm:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<Harbor>"\n            - clip: "<Pier>"\n`)
    const focus = (name: string) => page.locator(`section.focus-viewport[data-focused-asset="${name}"]`)
    const film = focus("film")
    const placed = (name: string) => film.locator(`.tl-clip[data-name="${name}"]`)
    const clips = () => film.locator(".tl-clip").evaluateAll((all) => all.map((one) => (one as HTMLElement).dataset.name))
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(placed("Pier")).toHaveAttribute("data-frames", "192")
    await placed("Pier").click()
    await expect(film.getByRole("region", { name: "Pier isn't made yet" })).toBeVisible()
    await shots.snap(page, "planned")

    // To the shot's box, and back to where the timeline was.
    await placed("Pier").dblclick()
    await expect(focus("Pier").locator('[contenteditable][data-field="prompt"]')).toHaveText("A pier in the fog.")
    await shots.snap(page, "shot")
    await focus("Pier").getByRole("button", { name: "Back to film" }).click()
    await expect(placed("Pier")).toHaveClass(/\bon\b/)

    // A new shot goes behind the selected one, and Enter opens it on its words.
    await placed("Harbor").click()
    await film.getByRole("button", { name: "New shot" }).click()
    await expect.poll(clips).toEqual(["Harbor", "Shot", "Pier"])
    await shots.snap(page, "added")
    await film.locator(".tl").press("Enter")
    await expect(focus("Shot").locator('[contenteditable][data-field="prompt"]')).toBeFocused()
    await expect(focus("Shot").getByRole("button", { name: "Back to film" })).toBeVisible()
    await expect(focus("Shot").getByRole("button", { name: "Put on a timeline" })).toHaveCount(0)
    await shots.snap(page, "shot-of-film")
    await expect.poll(() => runCozy(["get", "film"], scratch.projectDir)).toMatch(/<Harbor>[^]*<Shot>[^]*<Pier>/)

    // Opened by its address, a box leads to no timeline.
    await page.goto(`${scratch.url}/nodes/Pier`)
    await expect(focus("Pier").getByRole("button", { name: "Back to the canvas" })).toBeVisible()
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a clip's frames keep their shape, and a zoom asks for no others", async ({ page }) => {
  test.setTimeout(180_000)
  const health = new PageHealthGuard(page)
  const scratch = createScratchProject("timeline_zoomed")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Harbor", "video", "testsrc2=size=832x480:rate=24")}film:\n  kind: edit\n  cozy/edit:\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<Harbor>"\n`)
    await page.goto(`${scratch.url}/nodes/film`)
    const frames = page.locator(".tl-frames img")
    const drawn = () => frames.evaluateAll((all) => all.length > 0 && all.every((one) => (one as HTMLImageElement).naturalWidth > 0))
    // Calcifer makes them first, and on a busy computer that takes a while.
    await expect.poll(drawn, { timeout: 90_000 }).toBe(true)
    const shape = await page.locator(".tl-frames .tl-tile").first().evaluate((one) => one.getBoundingClientRect().width / one.getBoundingClientRect().height)
    expect(shape, "a frame keeps its shape").toBeCloseTo(832 / 480, 1)
    const zoom = async (way: "in" | "out") => {
      for (let i = 0; i < 6; i++) await page.getByRole("button", { name: `Zoom ${way} timeline` }).click()
    }
    let asked = 0
    page.on("request", (request) => void (/strip=/.test(request.url()) && asked++))
    await zoom("in")
    expect(await drawn(), "never empty while it's zoomed").toBe(true)
    await zoom("out")
    await zoom("out")
    expect(asked).toBe(0)
    await expect.poll(drawn).toBe(true)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a Timeline takes the project's assets by a drag and by a click, and its film is what it plays", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("timeline-assets", info)
  const scratch = createScratchProject("timeline_assets")
  try {
    const colors = { Brick: "0xb03020", Lagoon: "0x208080", Plum: "0x703060" }
    const made = Object.entries(colors).map(([name, color]) => filed(scratch, name, name === "Plum" ? "image" : "video", `color=c=${color}:size=640x360:rate=24`))
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${made.join("")}film:\n  kind: edit\n  cozy/edit:\n    timeline:\n      tracks: []\n`)
    const film = page.locator('section.focus-viewport[data-focused-asset="film"]')
    const assets = film.getByRole("region", { name: "Assets" })
    const one = (name: string) => assets.locator(`.tl-one[data-name="${name}"]`)
    const clips = () => film.locator(".tl-clip").evaluateAll((all) => all.map((clip) => (clip as HTMLElement).dataset.name))
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(assets.locator(".tl-one")).toHaveCount(3)
    await expect(film.locator(".tl-slot")).toHaveCount(3)
    await expect(film.locator(".tl-ruler")).toContainText("0:25")
    await shots.snap(page, "empty")

    // It zooms out from there, with nothing on it too.
    await film.getByRole("button", { name: "Zoom out timeline" }).click()
    await expect(film.locator(".tl-ruler")).toContainText("0:40")
    await shots.snap(page, "zoomed_out")
    await film.getByRole("button", { name: "Zoom in timeline" }).click()
    // A slot is a new shot at once.
    await film.locator(".tl-slot").first().click()
    await expect.poll(clips).toHaveLength(1)
    await shots.snap(page, "new_shot")
    await page.keyboard.press("Delete")
    await expect.poll(clips).toEqual([])

    const drag = async (name: string, x: number) => {
      const from = (await one(name).boundingBox())!
      const track = (await film.locator(".tl-clips").boundingBox())!
      await page.mouse.move(from.x + from.width / 2, from.y + 20)
      await page.mouse.down()
      await page.mouse.move(from.x + from.width / 2 + 12, from.y + 40, { steps: 3 })
      await page.mouse.move(x, track.y + 40, { steps: 12 })
      await expect(film.locator(".tl-caret")).toBeVisible()
      await shots.snap(page, `carrying_${name}`)
      await page.mouse.up()
    }
    await drag("Brick", (await film.locator(".tl-clips").boundingBox())!.x + 200)
    await expect.poll(clips).toEqual(["Brick"])

    // Delete takes the clip just added, whether a click or the keys added it, and never the Timeline.
    await one("Lagoon").click()
    await expect.poll(clips).toEqual(["Brick", "Lagoon"])
    await page.keyboard.press("Delete")
    await expect.poll(clips).toEqual(["Brick"])
    await page.keyboard.press("Delete")
    await one("Lagoon").focus()
    await page.keyboard.press("Enter")
    await expect.poll(clips).toEqual(["Brick", "Lagoon"])
    await page.keyboard.press("Delete")
    await expect.poll(clips).toEqual(["Brick"])
    await assets.getByRole("button", { name: "Not used" }).focus()
    await page.keyboard.press("Delete")
    await expect(film).toBeVisible()
    expect(runCozy(["get", "film"], scratch.projectDir)).toContain("<Brick>")
    await one("Lagoon").focus()
    await page.keyboard.press("Enter")
    await expect.poll(clips).toEqual(["Brick", "Lagoon"])
    await drag("Plum", (await film.locator('.tl-clip[data-name="Lagoon"]').boundingBox())!.x + 6)
    await expect.poll(clips).toEqual(["Brick", "Plum", "Lagoon"])
    await expect(film.locator(".tl-slot")).toHaveCount(1)
    await expect(one("Plum").locator(".tl-used")).toHaveText("1×")
    await expect.poll(() => runCozy(["get", "film"], scratch.projectDir)).toMatch(/<Brick>[^]*<Plum>[^]*<Lagoon>/)
    await shots.snap(page, "filled")

    // The search reads names, the switches leave out what isn't wanted.
    await assets.getByRole("searchbox", { name: "Search assets" }).fill("lag")
    await expect(assets.locator(".tl-one")).toHaveCount(1)
    await assets.getByRole("searchbox", { name: "Search assets" }).fill("")
    await assets.getByRole("button", { name: "Pictures" }).click()
    await expect(assets.locator(".tl-one")).toHaveCount(2)
    await assets.getByRole("button", { name: "Pictures" }).click()

    // The film it made is what the player shows, clip by clip.
    type Take = { file?: string }
    const takes = () => (JSON.parse(runCozy(["get", "film", "--json"], scratch.projectDir)) as { nodes: { film: { takes?: Take[] } } }).nodes.film.takes ?? []
    // An earlier cut may have been joined first.
    const lasts = (file?: string) => (file ? Math.round(Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", file]).toString())) : 0)
    await expect.poll(() => lasts(takes().at(0)?.file), { timeout: 60_000 }).toBe(13)
    const middles = await film.locator(".tl-clip").evaluateAll((all) => {
      let at = 0
      return all.map((clip) => {
        const frames = Number((clip as HTMLElement).dataset.frames)
        at += frames
        return at - Math.round(frames / 2)
      })
    })
    const inFilm = (frame: number) => [...execFileSync("ffmpeg", ["-v", "error", "-i", takes()[0].file!, "-vf", `select=eq(n\\,${frame}),crop=2:2`, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])].slice(0, 3)
    const order = ["Brick", "Plum", "Lagoon"]
    for (const [n, color] of Object.values(colors).entries()) {
      const name = Object.keys(colors)[n]
      const clip = (await film.locator(`.tl-clip[data-name="${name}"]`).boundingBox())!
      await page.mouse.click(clip.x + clip.width / 2, clip.y + 80)
      const want = [0, 2, 4].map((at) => Number.parseInt(color.slice(2 + at, 4 + at), 16))
      const off = (seen: number[]) => Math.max(...seen.map((value, i) => Math.abs(value - want[i])))
      expect(off(inFilm(middles[order.indexOf(name)])), `${name} in the film`).toBeLessThan(16)
      await expect
        .poll(async () => {
          const at = (await film.locator(".tl-monitor").boundingBox())!
          const shot = await page.screenshot({ clip: { x: at.x + at.width / 2, y: at.y + at.height / 2, width: 2, height: 2 } })
          return off([...execFileSync("ffmpeg", ["-v", "error", "-f", "image2pipe", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { input: shot })].slice(0, 3))
        }, { message: `${name} in the player` })
        .toBeLessThan(16)
    }
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a shot comes into the film and among the assets once it has its take, and a clip is picked by the keys", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("timeline-landed", info)
  const scratch = createScratchProject("timeline_landed")
  try {
    const clip = filed(scratch, "Harbor", "video", "testsrc2=size=640x360:rate=24")
    const planned = (name: string, seconds: number) => `${name}:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: "A pier in the fog."\n    duration_s: ${seconds}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clip}${planned("Pier", 8)}${planned("Quay", 6)}film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<Harbor>"\n            - clip: "<Pier>"\n            - clip: "<Quay>"\n`)
    /** The box `name` written again, as somebody else would. */
    const again = (name: string, box: string) => runCozy(["apply", "-f", "-"], scratch.projectDir, `${box}  rev: "${/rev: "?([\w-]+)"?/.exec(runCozy(["get", name], scratch.projectDir))?.[1]}"\n`)
    const focus = (name: string) => page.locator(`section.focus-viewport[data-focused-asset="${name}"]`)
    const film = focus("film")
    const placed = (name: string) => film.locator(`.tl-clip[data-name="${name}"]`)
    const asset = (name: string) => film.locator(`.tl-one[data-name="${name}"]`)
    type Take = { file?: string }
    const takes = () => (JSON.parse(runCozy(["get", "film", "--json"], scratch.projectDir)) as { nodes: { film: { takes?: Take[] } } }).nodes.film.takes ?? []
    /** The newest film's seconds. */
    const lasts = () => {
      const files = takes().flatMap(({ file }) => file ?? [])
      return Math.max(0, ...files.map((file) => Math.round(Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", file]).toString()))))
    }
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(placed("Pier")).toHaveAttribute("data-frames", "192")
    await expect.poll(lasts, { timeout: 60_000 }).toBe(5)

    // Another length asked for elsewhere is the place's length here.
    again("Pier", planned("Pier", 10))
    await expect(placed("Pier")).toHaveAttribute("data-frames", "240")

    // The keys pick a clip and open its box.
    await film.locator(".tl").focus()
    await page.keyboard.press("ArrowDown")
    await expect(placed("Harbor")).toHaveClass(/\bon\b/)
    await page.keyboard.press("ArrowDown")
    await expect(placed("Pier")).toHaveClass(/\bon\b/)
    await shots.snap(page, "picked")

    // Its take lands while the Timeline is open.
    if (!(await film.getByRole("region", { name: "Assets" }).isVisible())) await film.getByRole("button", { name: "Assets", exact: true }).click()
    await expect(asset("Harbor")).toBeVisible()
    await expect(asset("Pier")).toHaveCount(0)
    again("Pier", filed(scratch, "Pier", "video", "color=c=teal:size=640x360:rate=24"))
    await expect(placed("Pier")).not.toHaveClass(/planned/)
    await expect(asset("Pier")).toBeVisible()
    await expect.poll(lasts, { timeout: 60_000 }).toBe(10)
    await shots.snap(page, "landed")

    // And while its own box is open.
    await film.locator(".tl").focus()
    await page.keyboard.press("ArrowDown")
    await expect(placed("Quay")).toHaveClass(/\bon\b/)
    await page.keyboard.press("Enter")
    await expect(focus("Quay")).toBeVisible()
    again("Quay", filed(scratch, "Quay", "video", "color=c=maroon:size=640x360:rate=24"))
    await focus("Quay").getByRole("button", { name: "Back to film" }).click()
    await expect.poll(lasts, { timeout: 60_000 }).toBe(15)
    const made = takes().length

    // Opened again, it makes no other film of the same clips.
    await page.reload()
    await expect(placed("Quay")).not.toHaveClass(/planned/)
    await page.waitForTimeout(3000)
    expect(takes().length).toBe(made)

    // A shot whose box went with Undo on the canvas says so, and goes by the keys.
    await film.getByRole("button", { name: "New shot" }).click()
    await expect(placed("Shot")).toHaveClass(/planned/)
    await expect.poll(() => runCozy(["get", "film"], scratch.projectDir)).toContain("<Shot>")
    await film.getByRole("button", { name: "Up to the canvas" }).click()
    await expect(film).toHaveCount(0)
    await waitForCanvasReady(page)
    await page.keyboard.press("ControlOrMeta+z")
    await expect.poll(async () => (await names(page)).includes("Shot")).toBe(false)
    // The page shows it at once and sends it after what's still on its way. Left before that, the browser asks a person first; goto doesn't.
    await expect.poll(() => (JSON.parse(runCozy(["get", "--json"], scratch.projectDir)).nodes as { name: string }[]).some(({ name }) => name === "Shot")).toBe(false)
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(placed("Shot")).toHaveAttribute("data-missing", "no longer in the project")
    await placed("Shot").click()
    await expect(film.getByText("Shot isn't in the project any more")).toBeVisible()
    await shots.snap(page, "gone")
    await page.keyboard.press("Delete")
    await expect(placed("Shot")).toHaveCount(0)
    await expect(film).toBeVisible()
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a side that's folded leaves its room to the picture, and the timeline stays where it is", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("folded-sides", info)
  const scratch = createScratchProject("folded_sides")
  try {
    const clip = (name: string, color: string) => filed(scratch, name, "video", `color=c=${color}:size=640x360:rate=24`)
    const picture = filed(scratch, "Plum", "image", "color=c=0x703060:size=640x360:rate=24")
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clip("Brick", "0xb03020")}${clip("Lagoon", "0x208080")}${picture}film:\n  kind: edit\n  cozy/edit:\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<Brick>"\n            - clip: "<Lagoon>"\n              at: 168\n`)
    await page.setViewportSize({ width: 1440, height: 900 })
    const film = page.locator('section.focus-viewport[data-focused-asset="film"]')
    const rect = async (of: string) => (await page.locator(of).first().boundingBox())!
    const width = async (of = ".focus-frame") => Math.round((await rect(of)).width)
    // At rest: its new size, and no movement any more.
    const rests = async () => {
      let was = ""
      await expect.poll(async () => { const is = JSON.stringify(await rect(".focus-frame")); const same = is === was; was = is; return same }, { intervals: [150] }).toBe(true)
      return width()
    }
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(film.locator(".tl-clip")).toHaveCount(2)
    await expect(page.locator(".assistant[data-open]")).toBeVisible()
    const [both, line] = [await rests(), await rect(".tl")]
    await shots.snap(page, "both_open")

    // While it plays, the picture stays as it is; then it grows. In a narrow window too, where the chat has given way to the film.
    const foldedWhilePlaying = async () => {
      const was = await rests()
      await film.getByRole("button", { name: "Play" }).click()
      await film.getByRole("button", { name: "Hide assets" }).click()
      await expect(film.getByRole("region", { name: "Assets" })).toBeHidden()
      await page.waitForTimeout(500)
      expect(await width()).toBe(was)
      await film.getByRole("button", { name: "Pause" }).click()
      await expect.poll(rests).toBeGreaterThan(was + 60)
    }
    await page.setViewportSize({ width: 1000, height: 900 })
    await foldedWhilePlaying()
    await film.getByRole("button", { name: "Assets", exact: true }).click()
    await page.setViewportSize({ width: 1440, height: 900 })
    await expect.poll(rests).toBe(both)
    await foldedWhilePlaying()
    const folded = await width()
    await shots.snap(page, "assets_folded")
    await page.getByRole("button", { name: "Hide the assistant" }).click()
    await expect.poll(rests).toBeGreaterThanOrEqual(folded)
    expect(await rect(".tl")).toEqual(line)
    await shots.snap(page, "both_folded")
    await page.getByRole("button", { name: /^Show the assistant/ }).click()
    await film.getByRole("button", { name: "Assets", exact: true }).click()
    await expect.poll(rests).toBe(both)
    expect(await rect(".tl")).toEqual(line)

    // The border over the timeline is pulled: the film takes what the clips give, as somebody left it, until a double-click.
    await film.getByRole("button", { name: "Hide assets" }).click()
    const large = await rests()
    const border = page.getByRole("separator", { name: "Height of the clips" })
    const { x, y, width: across } = (await border.boundingBox())!
    await page.mouse.move(x + across / 2, y + 8)
    await page.mouse.down()
    await page.mouse.move(x + across / 2, y + 48, { steps: 8 })
    await page.mouse.up()
    const lower = { ...line, y: line.y + 40, height: line.height - 40 }
    await expect.poll(() => rect(".tl")).toEqual(lower)
    // A gap is as high as the clips beside it.
    const [one, gap] = [await rect(".tl-clip"), await rect(".tl-gap")]
    expect([gap.y, gap.height, one.height]).toEqual([one.y, one.height, 60])
    await shots.snap(page, "pulled_down")
    await page.reload()
    await expect.poll(() => rect(".tl")).toEqual(lower)
    await border.dblclick()
    await expect.poll(rests).toBe(large)
    expect(await rect(".tl")).toEqual(line)

    // A picture's takes fold the same way, for every box, and stay folded.
    await page.goto(`${scratch.url}/nodes/Plum`)
    await expect(page.locator(".focus-frame")).toBeVisible()
    const open = await rests()
    await page.getByRole("button", { name: "Collapse takes" }).click()
    await expect.poll(rests).toBeGreaterThan(open + 60)
    await shots.snap(page, "takes_folded")
    await page.reload()
    await expect(page.getByRole("button", { name: "Expand takes" })).toBeVisible()
    health.assertClean("at the end")
  } finally {
    scratch.cleanup()
  }
})

test("a Timeline in an empty project takes a file from the computer", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("timeline-first-file", info)
  const scratch = createScratchProject("timeline_first_file")
  try {
    const file = /file: (.*)\n/.exec(filed(scratch, "meadow", "video", "color=c=green:size=640x360:rate=24"))![1]
    runCozy(["apply", "-f", "-"], scratch.projectDir, `film:\n  kind: edit\n  cozy/edit:\n    timeline:\n      tracks: []\n`)
    await page.goto(`${scratch.url}/nodes/film`)
    const film = page.locator('section.focus-viewport[data-focused-asset="film"]')
    const chooser = page.waitForEvent("filechooser")
    await film.getByRole("region", { name: "Assets" }).getByRole("button", { name: "Files" }).click()
    await (await chooser).setFiles(file)
    // It lies among the assets then, and a click puts it on the line.
    await film.getByRole("region", { name: "Assets" }).locator(".tl-one").click()
    await expect(film.locator(".tl-clip")).toHaveCount(1)
    await shots.snap(page, "placed")
    // Past what the line shows, it goes along with the clips.
    for (let n = 2; n < 7; n++) {
      await film.locator(".tl-slot").click()
      await expect(film.locator(".tl-clip")).toHaveCount(n)
      await expect(film.locator(".tl-slot")).toBeInViewport({ ratio: 0.9 })
    }
    await shots.snap(page, "six_shots")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a thousand assets scroll beside a Timeline, and only those in view are drawn", async ({ page }, info) => {
  test.setTimeout(240_000)
  const shots = new StepScreenshots("timeline-many-assets", info)
  const scratch = createScratchProject("timeline_many")
  try {
    execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25", "-frames:v", "1000", path.join(scratch.supportDir, "p%04d.png")])
    const boxes = Array.from({ length: 1000 }, (_, n) => `Asset_${n + 1}:\n  kind: image\n  takes:\n    - file: ${path.join(scratch.supportDir, `p${String(n + 1).padStart(4, "0")}.png`)}\n`)
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${boxes.join("")}film:\n  kind: edit\n  cozy/edit:\n    timeline:\n      tracks: []\n`)
    await page.goto(`${scratch.url}/nodes/film`)
    const assets = page.locator('section.focus-viewport[data-focused-asset="film"]').getByRole("region", { name: "Assets" })
    const list = assets.locator(".tl-assets-list")
    await expect(assets.locator(".tl-one img").first()).toBeVisible({ timeout: 60_000 })
    expect(await assets.locator(".tl-one").count()).toBeLessThan(40)
    await shots.snap(page, "top")
    const frames = await list.evaluate(async (held) => {
      const gaps: number[] = []
      let last = performance.now()
      for (let n = 0; n < 120; n++) {
        held.scrollTop += 300
        await new Promise((next) => requestAnimationFrame(next))
        const now = performance.now()
        gaps.push(now - last)
        last = now
      }
      return gaps.sort((a, b) => a - b)
    })
    console.log(`1000 assets, 120 frames of scrolling: middle ${frames[60].toFixed(1)} ms, slowest ${frames.at(-1)!.toFixed(1)} ms`)
    expect(await assets.locator(".tl-one").count()).toBeLessThan(40)
    await assets.getByRole("searchbox", { name: "Search assets" }).fill("asset_777")
    await expect(assets.locator(".tl-one")).toHaveCount(1)
    await shots.snap(page, "found")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a picture's Focus: nothing lies over anything, a take has its signs, and a draft that waits is opened before it's rendered", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("picture-frame", info)
  const scratch = createScratchProject("picture_frame")
  try {
    const [red, teal] = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=1280x720`).split("takes:\n")[1])
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Dusk", "image", "color=c=orange:size=640x360")}shore:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "<edit:shore.1> It's evening now, in the light of <Dusk>."\n  takes:\n${red}${teal}`)
    await page.goto(`${scratch.url}/nodes/shore`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="shore"]')
    const words = focus.locator(".in-frame .mention-text")
    const render = focus.getByRole("button", { name: "Render", exact: true })
    const signs = focus.getByRole("toolbar", { name: "What to do with take 1" })
    const apart = async (size: { width: number; height: number }) => {
      await page.setViewportSize(size)
      let was = ""
      // What has a new place is seen going there, from when the next frame is drawn, which a busy computer may let wait: looked at until nothing moves any more.
      await expect.poll(async () => {
        const { over, stands } = await focus.evaluate(async (held) => {
          await new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn)))
          const rects = [".focus-heading", ".focus-references", ".focus-frame", ".focus-below", ".here-side", ".assistant[data-open]"].flatMap((name) => {
            const rect = (held.querySelector(name) ?? document.querySelector(name))?.getBoundingClientRect()
            return rect?.width && rect.height ? [{ name, rect }] : []
          })
          const wide = [...held.querySelectorAll(".fs-row")].filter((row) => row.lastElementChild!.getBoundingClientRect().right > row.getBoundingClientRect().right + 1).map((row) => `${row.textContent} leaves its row`)
          const out = rects.filter(({ rect }) => rect.right > innerWidth || rect.bottom > innerHeight).map(({ name }) => `${name} leaves the window`)
          const over = [...wide, ...out, ...rects.flatMap((a, i) => rects.slice(i + 1).filter((b) => Math.min(a.rect.right, b.rect.right) - Math.max(a.rect.left, b.rect.left) > 6 && Math.min(a.rect.bottom, b.rect.bottom) - Math.max(a.rect.top, b.rect.top) > 1).map((b) => `${a.name} over ${b.name}`))]
          return { over, stands: JSON.stringify(rects) }
        })
        const moves = stands !== was
        was = stands
        return moves ? ["it moves", ...over] : over
      }, { message: `${size.width} x ${size.height}`, intervals: [150] }).toEqual([])
    }
    await focus.locator('.take[data-take="1"]').click()
    await page.mouse.move(5, 400)
    await expect(signs).toHaveCSS("opacity", "0")
    await focus.locator(".focus-frame").hover()
    await expect(signs).toHaveCSS("opacity", "1")
    await shots.snap(page, "take")
    await page.mouse.move(5, 400)
    await signs.getByRole("button", { name: "Go on" }).focus()
    await expect(signs).toHaveCSS("opacity", "1")

    // Going on, what's edited is said once, though its words name the box itself.
    await page.keyboard.press("Enter")
    await expect(words).toBeVisible()
    expect(((await words.textContent()) ?? "").match(/Edit|Self|shore/g)).toEqual(["Edit"])
    await expect(focus.locator(".focus-below .full-call")).toBeVisible()
    // What the words mention is in the list, what's edited first and with its sign.
    await expect(focus.locator(".focus-ref-name")).toHaveText(["shore.1", "Dusk"])
    await expect(focus.locator(".focus-ref-row").first().locator(".focus-ref-sign")).toBeVisible()
    await expect(focus.locator(".focus-ref-row").last().locator(".focus-ref-sign")).toHaveCount(0)
    // A new project has the assistant's chat open, at the top of the references' column.
    for (const size of [{ width: 1440, height: 900 }, { width: 1280, height: 720 }]) {
      await apart(size)
      const [chat, refs, card] = (await Promise.all([page.locator(".assistant"), focus.locator(".focus-references"), focus.locator(".focus-card")].map((one) => one.boundingBox()))) as { x: number; y: number; width: number; height: number }[]
      expect([refs!.x, refs!.width]).toEqual([chat!.x, chat!.width])
      expect(refs!.y - (chat!.y + chat!.height)).toBeCloseTo(16, 1)
      expect(Math.abs(refs!.y + refs!.height - (card!.y + card!.height)), "the two fill the column").toBeLessThan(2)
      expect(chat!.height, "most of it is the chat's").toBeGreaterThan(card!.height * 0.55)
      await shots.snap(page, `draft_chat_${size.width}`)
    }
    await page.getByRole("button", { name: "Hide the assistant" }).click()
    const wide = async () => Math.round((await focus.locator(".focus-frame").boundingBox())!.width)
    const shutWide: number[] = []
    for (const size of [{ width: 1440, height: 900 }, { width: 1280, height: 720 }]) {
      await apart(size)
      shutWide.push(await wide())
      await shots.snap(page, `draft_${size.width}`)
    }
    // Opened, all that the model gets has the room below the words, which stay whole.
    const opener = focus.locator(".fc-toggle")
    const shut = (await focus.locator(".focus-below").boundingBox())!
    await opener.click()
    for (const size of [{ width: 1440, height: 900 }, { width: 1280, height: 720 }]) {
      await apart(size)
      const [sheet, written, pills] = (await Promise.all([focus.locator(".focus-frame"), words, focus.locator(".set-pills")].map((one) => one.boundingBox()))) as { y: number; height: number }[]
      expect(written!.y + written!.height, "the pills stand below the words").toBeLessThanOrEqual(pills!.y + 1)
      expect(pills!.y + pills!.height).toBeLessThan(sheet!.y + sheet!.height)
      expect(await wide(), "as wide as shut, in a window that was made narrower too").toBe(shutWide[size.width === 1440 ? 0 : 1])
      await shots.snap(page, `in_full_${size.width}`)
    }
    // In its room beside the assistant's chat as well, and as one comes to the draft from the canvas with it open.
    await page.getByRole("button", { name: "Show the assistant" }).click()
    await apart({ width: 1280, height: 720 })
    await page.getByRole("button", { name: "Hide the assistant" }).click()
    await page.getByRole("button", { name: "Up to the canvas" }).click()
    await waitForCanvasReady(page)
    await opened(page, "shore")
    // The box opens on its chosen take, a file that nobody knows the making of: there's no call to it. The draft waits beside it.
    await expect(opener).toHaveCount(0)
    await focus.locator("[data-take-draft]").first().click()
    await expect(opener).toHaveAttribute("aria-expanded", "true")
    await apart({ width: 1280, height: 720 })
    expect(await wide(), "come to with it open").toBe(shutWide[1])
    expect((await focus.locator(".focus-below").boundingBox())!.height).toBeGreaterThan(shut.height * 1.5)
    await focus.getByRole("button", { name: /^Model:/ }).click()
    await expect(focus.locator(".tool-switcher-menu")).toBeInViewport({ ratio: 1 })
    await focus.getByRole("button", { name: /Checkpoint and LoRAs/ }).click()
    await expect(focus.locator(".model-picker")).toBeInViewport({ ratio: 1 })
    await page.keyboard.press("Escape")
    await opener.click()
    await focus.getByRole("button", { name: "Set", exact: true }).click()
    await focus.getByLabel("Shape", { exact: true }).selectOption("9:16")
    await page.keyboard.press("Escape")
    await expect(focus.locator('[data-set="aspect_ratio"]')).toContainText("9:16")
    await apart({ width: 1280, height: 720 })
    await shots.snap(page, "tall")
    // The model with the most sizes, in the narrowest panel.
    await focus.getByRole("button", { name: /^Model:/ }).click()
    await focus.locator('[data-tool-option="ideogram-4-6"]').click()
    await expect(focus.getByRole("button", { name: "Model: Ideogram 4.6" })).toBeVisible()
    await apart({ width: 1280, height: 720 })
    await shots.snap(page, "most_sizes")

    // A take let go on the settings goes into the words, as on the picture.
    await page.setViewportSize({ width: 1440, height: 900 })
    const onto = await still(focus.locator(".fc-head"))
    const from = await still(focus.locator('.take[data-take="2"]'))
    await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2)
    await page.mouse.down()
    await page.mouse.move(from.x - 60, from.y + from.height / 2, { steps: 6 })
    await page.mouse.move(onto.x + 20, onto.y + 8, { steps: 10 })
    await page.mouse.up()
    await expect(focus.locator(".focus-ref-name")).toHaveText(["shore.1", "Dusk", "shore.2"])

    // On a take beside it, Render leads to the draft and renders nothing unseen.
    await focus.locator('.take[data-take="2"]').click()
    await expect(words).toHaveCount(0)
    await render.click()
    await expect(words).toBeVisible()
    await expect(focus.locator(".take.making")).toHaveCount(0)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("one more of an older take is asked for with its own words, a double click asks once, and each tile has its own menu", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("picture-again", info)
  const scratch = createScratchProject("picture_again")
  try {
    const [red, teal] = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=1280x720`).split("takes:\n")[1])
    runCozy(["apply", "-f", "-"], scratch.projectDir, `boat:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "A green boat."\n  takes:\n${red}${teal}`)
    // Nothing is rendered here, so what its takes were made with, and that a third one failed, is put on what Calcifer says.
    await layOver(page, () => {
      const says = (number: number) => ["A red boat.", "A green boat.", "A gold boat."][number - 1]
      const held = sessionStorage.getItem("hold") ? new Promise<void>((done) => Object.assign(window, { letGo: done })) : undefined
      const marked = (value: unknown): unknown => {
        if (Array.isArray(value)) return value.map(marked)
        if (!value || typeof value !== "object") return value
        const held = Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, marked(inner)])) as Record<string, unknown>
        if (Array.isArray(held.versions)) held.versions = [1, 2, 3].map((number) => ({ ...(held.versions as { number: number }[]).find((take) => take.number === number), number, fields: { seed: 7, prompt: says(number) } }))
        if (Array.isArray(held.takes)) held.takes = held.takes.map((take: { number: number }) => ("origin" in take ? { ...take, origin: "rendered", tool: "flux.3-klein/image", fields: { seed: 7, prompt: says(take.number) }, ...(take.number === 2 ? { request: { prompt: { text: "A green boat on flat water." }, aspect_ratio: "9:16", seed: 7 }, prompt_read: "summary: A green boat, as its model wrote it." } : {}) } : take))
        if (held.name === "boat" && Array.isArray(held.prefixes) && !held.prefixes.some((take: { number: number }) => take.number === 3))
          held.prefixes = [...held.prefixes, { number: 3, id: "project-0123456789abcdef0123456789abcdef", prefix: "", run: 7, failure: { kind: "capacity", code: "out_of_memory", message: "The GPU ran out of memory." } }]
        return held
      }
      return async (said, json) => {
        if (held && json.includes('"versions":[')) await held
        return marked(said)
      }
    })
    // An ask that's sent twice under one key is one render.
    const runs = new Set<string | null>()
    page.on("request", (request) => { if (request.method() === "POST" && request.url().endsWith("/runs")) runs.add(request.headers()["idempotency-key"] ?? request.postData()) })
    await page.goto(`${scratch.url}/nodes/boat`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="boat"]')
    // Beside the open chat the width would be the limit, where a draft of the model's own shape is as wide as its take and not as high.
    await page.getByRole("button", { name: "Hide the assistant" }).click()
    const tile = (number: number) => focus.locator(`.take[data-take="${number}"]`)
    const render = focus.getByRole("button", { name: "Render", exact: true })
    const stop = focus.getByRole("button", { name: "Stop", exact: true })
    const noDrafts = async () => {
      const off = focus.locator(".take-draft-close")
      for (let left = await off.count(); left; left--) {
        await off.first().click({ force: true })
        await expect(off).toHaveCount(left - 1)
      }
    }
    await noDrafts()

    // The menu is of the tile that's pressed, not of the take in view. A tile without a take has none.
    await tile(1).click()
    await tile(3).click({ button: "right" })
    const menu = page.getByRole("menu", { name: "boat.3's menu" })
    await expect(menu.getByRole("menuitem")).toHaveText(["Delete this take"])
    await page.keyboard.press("Escape")
    await focus.locator(".takes").click({ button: "right", position: { x: 4, y: 2 } })
    await expect(page.getByRole("menu")).toHaveCount(0)

    // One more of a take that failed is asked for with that take's words.
    await tile(3).click()
    await render.click()
    await expect(focus.locator(".making-words")).toHaveText("A gold boat.")
    await expect.poll(() => runs.size).toBe(1)
    await stop.click()
    await expect(stop).toHaveCount(0)
    await page.waitForTimeout(1500)
    await noDrafts()
    runs.clear()

    await tile(1).click()
    // A take has its own words and settings below it. Its draft is as high, so nothing moves as one becomes the other.
    await expect(tile(1)).toHaveAttribute("aria-pressed", "true")
    await page.setViewportSize({ width: 1280, height: 720 })
    // While a take's own are still being read, the one before it lends it nothing.
    await page.route(/nodes\?names=boat\.2/, async (route) => {
      await new Promise((done) => setTimeout(done, 1500))
      await route.continue()
    })
    await tile(2).click()
    const other = focus.getByRole("region", { name: "Take 2" })
    await expect(other).toBeVisible()
    await expect(other).toHaveText("Prompt")
    await expect(other.locator(".tw-prompt > p")).toHaveText("A green boat.")
    await tile(1).click()
    const own = focus.getByRole("region", { name: "Take 1" })
    await expect(own.locator(".tw-prompt > p")).toHaveText("A red boat.")
    await expect(own.locator('[data-param="seed"]')).toContainText("7")
    await shots.snap(page, "take_with_its_words")
    // All that its model got: the picture gets smaller as a whole for it, and has its size again.
    const frame = async () => {
      await page.waitForTimeout(400)
      return (await focus.locator(".focus-frame").boundingBox())!
    }
    const large = await frame()
    await own.locator(".fc-toggle").click()
    await expect(own.getByRole("group", { name: "The prompt in full" })).toHaveText("A red boat.")
    await expect(own.locator('[data-param="model"]')).toContainText("FLUX.3 Klein")
    await expect(own.locator(".fc-body button:not(.fc-refs button)")).toHaveCount(0)
    const small = await frame()
    expect(small.height).toBeLessThan(large.height)
    expect(small.width / small.height).toBeCloseTo(large.width / large.height, 1)
    const under = (await focus.locator(".focus-below").boundingBox())!
    expect(small.y + small.height).toBeLessThanOrEqual(under.y)
    expect(under.y + under.height).toBeLessThanOrEqual(720)
    await shots.snap(page, "take_in_full")
    // One that kept what its model was asked with shows that, to the word, and what nobody had set.
    await tile(2).click()
    await expect(other.getByRole("group", { name: "The prompt in full" })).toContainText("A green boat, as its model wrote it.")
    await expect(other.locator('[data-param="aspect_ratio"][data-by="expander"]')).toContainText("9:16")
    await expect(other.locator(".tw-prompt > p")).toHaveText("A green boat.")
    await shots.snap(page, "take_as_it_was_asked")
    await tile(1).click()
    await own.locator(".fc-toggle").click()
    expect(await frame()).toEqual(large)
    const size = async () => {
      await page.waitForTimeout(400)
      const { y, height } = (await focus.locator(".focus-frame").boundingBox())!
      return [Math.round(y), Math.round(height)]
    }
    const asTake = await size()
    await focus.getByRole("button", { name: "New Take" }).click()
    await expect(focus.getByRole("region", { name: "What it's made with" })).toBeVisible()
    expect(await size()).toEqual(asTake)
    // What the box said and no take has is a draft of its own beside it.
    await noDrafts()

    await tile(1).click()
    await render.dblclick()
    await expect(stop).toBeVisible()
    await expect(focus.locator(".making-words")).toHaveText("A red boat.")
    // What it's asked with stands below it, where its draft had its settings.
    const said = focus.getByRole("region", { name: "What it's asked with" })
    await expect(said.locator(".fc-toggle")).toContainText("for FLUX.3 Klein")
    await expect.poll(() => runs.size).toBe(1)
    await expect.poll(() => runCozy(["get", "boat"], scratch.projectDir)).toMatch(/A red boat\./)
    expect(runCozy(["get", "boat"], scratch.projectDir)).not.toMatch(/seed: 7/)
    await shots.snap(page, "asked")
    // Another model for the next take is nothing to the one on its way.
    await focus.getByRole("button", { name: "New Take" }).click()
    await focus.getByRole("button", { name: /^Model:/ }).click()
    await focus.locator('[data-tool-option]:not([aria-selected="true"]):not([data-auto-option])').first().click()
    await expect(focus.getByRole("button", { name: "Model: FLUX.3 Klein" })).toHaveCount(0)
    await focus.locator(".take.making").click()
    await expect(said.locator(".fc-toggle")).toContainText("for FLUX.3 Klein")
    await stop.dblclick()
    await expect(stop).toHaveCount(0)
    await page.waitForTimeout(1500)
    expect(runs.size, "the second click on Stop asks for nothing").toBe(1)

    // Who writes while an older take's words are still being asked for keeps what they write, and nothing is rendered.
    await noDrafts()
    await tile(1).click()
    await page.evaluate(() => sessionStorage.setItem("hold", "1"))
    await page.reload()
    await tile(2).click()
    await render.click()
    await focus.locator(".focus-frame").hover()
    await focus.getByRole("button", { name: "Go on" }).click()
    const words = focus.locator(".in-frame .mention-text")
    await words.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type("A paper boat.")
    await page.evaluate(() => (window as unknown as { letGo(): void }).letGo())
    await page.waitForTimeout(1200)
    await expect(words).toHaveText("A paper boat.")
    expect(runs.size).toBe(1)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})


test("what's typed over the words of a take that's gone on from stays as it's typed, however late those are saved, and over a change from elsewhere", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("typed-over", info)
  const scratch = createScratchProject("typed_over")
  let release = () => {}
  try {
    const [red, teal] = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=1280x720`).split("takes:\n")[1])
    const boat = (words: string) => `boat:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "${words}"\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${boat("A red boat.")}  takes:\n${red}${teal}`)
    // What the box itself says is saved only once the test says so.
    const saved = new Promise<void>((done) => (release = done))
    await page.route(/\/v1\/projects\/[^/]+\/assets\/boat$/, async (route) => {
      if (route.request().method() === "PATCH") await saved
      await route.continue()
    })
    await page.goto(`${scratch.url}/nodes/boat`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="boat"]')
    await focus.locator('.take[data-take="2"]').click()
    await focus.locator(".focus-frame").hover()
    await focus.getByRole("button", { name: "Go on" }).click()
    const words = focus.locator(".in-frame .mention-text")
    await expect(words).toHaveText(/v2 A red boat\.$/)
    await words.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.waitForTimeout(1500)
    await expect(words, "nothing goes back to what was there before").toHaveText(/v2 A red boat\.$/)
    await page.keyboard.type("A paper boat.")
    await expect(words).toHaveText("A paper boat.")
    release()
    await expect.poll(() => runCozy(["get", "boat"], scratch.projectDir)).toMatch(/prompt: "?A paper boat\."?\n/)
    await page.waitForTimeout(1000)
    await expect(words).toHaveText("A paper boat.")
    await shots.snap(page, "as_typed")

    // Changed from elsewhere under a selection, all of it is still selected.
    await page.keyboard.press("ControlOrMeta+a")
    const rev = /^ *rev: .*$/m.exec(runCozy(["get", "boat"], scratch.projectDir))![0]
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${boat("A paper boat at night.")}${rev}\n`)
    await expect(words).toHaveText("A paper boat at night.")
    await page.keyboard.type("A kite.")
    await expect(words).toHaveText("A kite.")
    await expect.poll(() => runCozy(["get", "boat"], scratch.projectDir)).toMatch(/prompt: "?A kite\."?\n/)
    await expect(words).toHaveText("A kite.")
    health.assertClean("at the end")
  } finally {
    release()
    await page.close()
    scratch.cleanup()
  }
})

test("a video's Focus: its line sets how long it gets, what it begins and ends with, which part is changed and from where it goes on", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("video-frame", info)
  const scratch = createScratchProject("video_frame")
  try {
    const film = filed(scratch, "film", "video", "testsrc2=size=640x360:rate=24").split("takes:\n")[1]
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Dusk", "image", "color=c=orange:size=640x360")}ferry:\n  kind: video\n  ${VIDEO_MODEL}:\n    prompt: The ferry comes in.\n${AS_WRITTEN}  takes:\n${film}`)
    await page.goto(`${scratch.url}/nodes/ferry`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="ferry"]')
    const words = focus.locator(".in-frame .mention-text")
    const line = focus.locator(".fl-line")
    const held = () => runCozy(["get", "ferry", "--json"], scratch.projectDir)
    const size = async () => { const { width, height } = (await focus.locator(".focus-frame").boundingBox())!; return [width, height].map(Math.round) }
    const pull = async (handle: ReturnType<Page["locator"]>, by: number) => {
      const { x, y, width, height } = (await handle.boundingBox())!
      await page.mouse.move(x + width / 2, y + height / 2)
      await page.mouse.down()
      await page.mouse.move(x + width / 2 + by, y + height / 2, { steps: 8 })
      await page.mouse.up()
    }
    const act = async (name: string) => {
      await focus.locator('.take[data-take="1"]').click()
      await focus.locator(".focus-frame").hover()
      await focus.getByRole("button", { name, exact: true }).click()
      await expect(words).toBeVisible()
    }
    await focus.locator('.take[data-take="1"]').click()
    await expect(focus.locator(".focus-below .tl-transport")).toBeVisible()
    await expect(focus.locator(".focus-below .tl-time")).toHaveText("0:00 / 0:05")
    const one = await size()
    await shots.snap(page, "take")

    // Its length: pulled, kept, and longer than its model makes in one go it has parts.
    await focus.getByRole("button", { name: "New Take" }).click()
    const end = focus.getByRole("slider", { name: "Length" })
    await expect(line).toHaveAttribute("data-seconds", "5")
    expect(await size(), "as large as the take").toEqual(one)
    await pull(end, 120)
    await expect(line).toHaveAttribute("data-seconds", "20")
    await expect(line.locator(".fl-part")).toHaveCount(2)
    await expect.poll(held).toMatch(/"duration_s": ?20\b/)
    await end.press("ArrowLeft")
    await expect.poll(held).toMatch(/"duration_s": ?19\b/)

    // The last frame, picked at the line's end, is said in the words, and taken off again.
    const last = line.locator('[data-place="last_frame"]')
    await last.getByRole("button", { name: /^Last frame/ }).click()
    await page.locator('[data-slot-option="Dusk"]').click()
    await expect.poll(held).toContain("<LastFrame:Dusk> The ferry comes in.")
    await expect(last.locator("img")).toBeVisible()
    await shots.snap(page, "draft")
    await last.hover()
    await last.getByRole("button", { name: "Take the last frame off" }).click()
    await expect.poll(held).not.toContain("LastFrame:Dusk")

    // Going on from it, the take stays up to where its end is pulled to.
    await act("Go on")
    await expect(line.locator(".fl-kept")).toContainText("v1, stays")
    await page.keyboard.type("It casts off again.")
    await expect(words).toHaveText("It casts off again.")
    await pull(focus.getByRole("slider", { name: "Where it goes on" }), -120)
    const from = () => Number(held().match(/"out_frame": ?(\d+)/)?.[1])
    await expect.poll(from).toBeLessThan(110)
    const at = from()
    expect(at).toBeGreaterThan(22)
    expect(held()).toMatch(/"take": ?"<ferry\.1>"/)
    await expect(focus.locator(`[data-goes-on="${at}"] video`)).toBeVisible()
    expect(await size()).toEqual(one)
    await shots.snap(page, "go_on")
    await page.reload()
    await focus.locator(".take-draft").first().click()
    await expect(focus.locator(`[data-goes-on="${at}"]`)).toBeVisible()

    // Changed, only a part of it is.
    await act("Change")
    await expect(focus.locator(".fs-part .clip-range")).toBeVisible()
    await pull(focus.locator(".fs-part .clip-handle").first(), 150)
    await expect(words.locator("[data-mention], .mention").first()).toContainText(/Edit/)
    await expect.poll(held).toMatch(/<edit:self\.1:\d+->/i)
    expect(held(), "it's changed, not gone on from").not.toContain("out_frame")
    expect(await size()).toEqual(one)
    await shots.snap(page, "change")

    // From its tile's menu too. Is the take gone, that's said where it stood, and taken off there.
    const menu = async (does: string) => {
      await focus.locator('.take[data-take="1"]').click({ button: "right" })
      await page.getByRole("menuitem", { name: does, exact: true }).click()
    }
    await menu("Go on from this take")
    await expect(line.locator(".fl-kept")).toContainText("v1, stays")
    await line.locator(".fl-kept").hover()
    await line.getByRole("button", { name: "Don't go on from v1" }).click()
    await expect(line.locator(".fl-kept")).toHaveCount(0)
    await expect(last).toBeVisible()
    await undo(page).click()
    await expect(line.locator(".fl-kept")).toBeVisible()
    await menu("Delete this take")
    await expect(line.locator(".fl-gone")).toContainText("v1 is gone")
    await shots.snap(page, "gone")
    await line.getByRole("button", { name: "Don't go on from v1" }).click()
    await expect(line.locator(".fl-gone")).toHaveCount(0)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
