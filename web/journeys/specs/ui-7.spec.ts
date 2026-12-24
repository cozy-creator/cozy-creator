import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, GPU_MACHINE, IMAGE_TOOL, PageHealthGuard, readInspection, runCozy, StepScreenshots, waitForCanvasReady } from "../harness"

const CHAT_TOOL = process.env.COZY_JOURNEY_CHAT_TOOL ?? "qwen3.5/write"
const CHAT_MODEL = process.env.COZY_JOURNEY_CHAT_MODEL
const CHAT = `${CHAT_TOOL}:
    prompt: ""${CHAT_MODEL ? `\n    model: ${CHAT_MODEL}` : ""}`
const DAY = "A wooden cabin beside a lake at noon, bright sunshine, blue sky"

const FAST = `aspect_ratio: "1:1"
    megapixels: 1
    prompt_drafting: false
    turbo: true`

const BOXES = `shot_1:
  kind: image
  ${IMAGE_TOOL}:
    prompt: "${DAY}"
    ${FAST}
shot_2:
  kind: image
  ${IMAGE_TOOL}:
    prompt: "${DAY}, seen from across the water"
    ${FAST}
chat:
  kind: text
  ${CHAT}
`

const chat = (page: Page) => page.locator("section.focus-viewport .chat")
const turns = (page: Page) => chat(page).locator(".chat-turn")
const composer = (page: Page) => chat(page).getByRole("textbox", { name: "Message" })
const did = (page: Page) => chat(page).locator(".chat-did li:not([data-working])")
const question = (page: Page) => chat(page).getByRole("group", { name: "It asks you" })
const send = (page: Page) => chat(page).getByRole("button", { name: "Send", exact: true })

async function ask(page: Page, words: string) {
  await composer(page).click()
  await page.keyboard.type(words)
  await page.keyboard.press("Enter")
  await expect(composer(page)).toHaveText("")
  await expect(chat(page).locator(".chat-asked").last()).toContainText(words)
}

/** Nothing is being written or done any more, and it has said something. */
async function done(page: Page) {
  await expect(chat(page).getByRole("button", { name: "Stop" })).toHaveCount(0, { timeout: 300_000 })
  await expect(send(page)).toBeVisible()
  await expect(turns(page).last().locator(".chat-answer .md")).toBeVisible()
}

test("@gpu UI-7: a chat box works on its project: it changes a box, asks before it renders, looks at the result, and is undone, refused and stopped, each conversation for itself", async ({ page }, testInfo) => {
  test.setTimeout(1_200_000)
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-7", testInfo)
  const proj = createScratchProject("ui7_works")
  const get = (name: string) => runCozy(["get", name], proj.projectDir)
  const takes = (name: string) => (get(name).match(/^\s*- number: /gm) ?? []).length
  try {
    runCozy(["machine", "use", GPU_MACHINE], proj.projectDir)
    runCozy(["apply", "-f", "-"], proj.projectDir, BOXES)
    await page.goto(proj.url)
    await waitForCanvasReady(page)
    const at = await readInspection(page, (insp) => insp.pointFor("chat", "body"))
    if (!at) throw new Error("the chat box isn't on the canvas")
    await page.mouse.dblclick(at.x, at.y)
    await expect(composer(page)).toBeFocused()

    // 1. It can do nothing here until its person says so.
    const lets = chat(page).getByRole("switch", { name: "Let it work on this project" })
    await chat(page).getByRole("button", { name: "Settings" }).click()
    await expect(lets).not.toBeChecked()
    await lets.click()
    await expect(lets).toBeChecked()
    await shots.snap(page, "let_it")
    await chat(page).getByRole("button", { name: "Settings" }).click()
    expect(get("chat")).toContain("write_box")

    // 2. It changes the box, says so, and asks before it renders.
    await ask(page, "Make shot_2 a dark, moonless night: change its prompt. Then render it.")
    await expect(question(page)).toBeVisible({ timeout: 300_000 })
    await expect(question(page)).toContainText("It wants to render shot_2 on")
    await expect(did(page).filter({ hasText: "Changed shot_2: prompt" })).not.toHaveCount(0)
    await expect(chat(page)).not.toContainText("write_box")
    await shots.snap(page, "asks")
    const night = get("shot_2")
    expect(night).toMatch(/night/i)
    expect(takes("shot_2")).toBe(0)

    // 3. A reload halfway loses nothing, and yes is said once.
    await page.reload()
    await expect(question(page)).toContainText("It wants to render shot_2 on", { timeout: 30_000 })
    await question(page).getByRole("button", { name: "Render" }).click()
    await expect(question(page)).toHaveCount(0)
    await expect(did(page).filter({ hasText: "Rendered shot_2" })).toHaveCount(1, { timeout: 600_000 })
    await done(page)
    expect(takes("shot_2")).toBe(1)
    await shots.snap(page, "rendered")

    // 4. It sees what it made: what's asked isn't in any prompt.
    await ask(page, "Look at the picture shot_2 has now. Is the cabin in its left half, its right half or the middle?")
    await done(page)
    await expect(did(page).filter({ hasText: "Looked at shot_2 take 1" })).not.toHaveCount(0)
    await expect(turns(page).last().locator(".chat-answer .md")).toContainText(/left|right|middle|cent/i)
    await shots.snap(page, "looked")

    // 5. Undo takes back its edit, and says whose it was.
    const undo = page.getByRole("button", { name: "Undo" })
    await expect(undo).toHaveAttribute("title", /by the chat chat/)
    await undo.click()
    await expect.poll(() => get("shot_2")).toContain("bright sunshine")
    await shots.snap(page, "undone")

    // 6. No means no.
    await ask(page, "Render shot_1.")
    await expect(question(page)).toContainText("render shot_1", { timeout: 300_000 })
    await question(page).getByRole("button", { name: "Don't" }).click()
    await expect(did(page).filter({ hasText: "You said no" })).toHaveCount(1)
    await done(page)
    await expect(question(page)).toHaveCount(0)
    expect(takes("shot_1")).toBe(0)
    await shots.snap(page, "refused")

    // 7. Two conversations each wait for their own answer.
    const fresh = chat(page).getByRole("button", { name: "New conversation" })
    for (const shot of ["shot_1", "shot_2"]) {
      await fresh.click()
      await expect(question(page)).toHaveCount(0)
      await ask(page, `Render ${shot}.`)
      await expect(question(page)).toContainText(`render ${shot}`, { timeout: 300_000 })
    }
    await shots.snap(page, "second_asks")
    await question(page).getByRole("button", { name: "Don't" }).click()
    await expect(did(page).filter({ hasText: "You said no" })).toHaveCount(1)
    await done(page)
    await chat(page).getByRole("button", { name: "Previous conversation" }).click()
    await expect(question(page)).toContainText("render shot_1")
    await expect(chat(page)).not.toContainText("You said no")
    await shots.snap(page, "first_still_asks")
    await question(page).getByRole("button", { name: "Render" }).click()
    await expect(did(page).filter({ hasText: "Rendered shot_1" })).toHaveCount(1, { timeout: 600_000 })
    await done(page)
    expect([takes("shot_1"), takes("shot_2")]).toEqual([1, 1])

    // 8. Stop ends the answer and everything after it, till it's let go on.
    const notes = () => (runCozy(["get"], proj.projectDir).match(/note_\d+/g) ?? []).length
    await ask(page, "Write ten boxes of words, note_1 to note_10, one call at a time, each a different four-line poem about the lake.")
    await expect(did(page).filter({ hasText: /^Made note_/ })).not.toHaveCount(0, { timeout: 300_000 })
    // As its next answer has a run and hasn't said a word.
    const next = chat(page).locator("article[data-went-on][data-writing]:not(:has(.chat-answer > .md))").filter({ hasNotText: "Waiting…" })
    await expect(next).toHaveCount(1, { timeout: 300_000 })
    await chat(page).getByRole("button", { name: "Stop" }).click()
    await expect(send(page)).toBeVisible({ timeout: 60_000 })
    const made = notes()
    await page.waitForTimeout(5000)
    expect(notes()).toBe(made)
    expect(made).toBeLessThan(10)
    const goOn = chat(page).getByRole("button", { name: "Go on" })
    await expect(goOn).toBeVisible()
    await expect(chat(page)).toContainText("You stopped it.")
    await shots.snap(page, "stopped")
    await goOn.click()
    await expect(chat(page).getByRole("button", { name: "Stop" })).toBeVisible()
    await expect(chat(page).getByRole("button", { name: "Stop" })).toHaveCount(0, { timeout: 300_000 })
    await shots.snap(page, "went_on")

    // 9. Turned off, it only talks. A file gives it some.
    await chat(page).getByRole("button", { name: "Settings" }).click()
    await lets.click()
    await expect(lets).not.toBeChecked()
    await chat(page).getByRole("button", { name: "Settings" }).click()
    const before = await did(page).count()
    await ask(page, "Rename nothing and change nothing: what is 2 + 3? Just the number.")
    await done(page)
    await expect(turns(page).last().locator(".chat-answer .md")).toContainText("5")
    expect(await did(page).count()).toBe(before)
    runCozy(["apply", "-f", "-"], proj.projectDir, `looker:\n  kind: text\n  ${CHAT}\n    tools:\n      functions: [list_boxes, look_at]\n`)
    await page.getByRole("button", { name: "Back to canvas" }).click()
    await waitForCanvasReady(page)
    await expect.poll(() => readInspection(page, (insp) => insp.pointFor("looker", "body"))).toBeTruthy()
    await page.keyboard.press("f")
    await waitForCanvasReady(page)
    const looker = await readInspection(page, (insp) => insp.pointFor("looker", "body"))
    await page.mouse.dblclick(looker!.x, looker!.y)
    await chat(page).getByRole("button", { name: "Settings" }).click()
    const some = "It has only these of Cozy's functions: list_boxes and look_at."
    await expect(chat(page).locator(".chat-lets")).toContainText(some)
    // Off and on again, those are what it has.
    await lets.click()
    await expect(lets).not.toBeChecked()
    await lets.click()
    await expect(chat(page).locator(".chat-lets")).toContainText(some)
    await shots.snap(page, "some_of_them")
    health.assertClean("UI-7")
  } finally {
    proj.cleanup()
  }
})
