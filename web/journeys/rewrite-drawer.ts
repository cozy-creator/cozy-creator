import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_TOOL, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots, VIDEO_EDIT_TOOL, VIDEO_TOOL } from "./harness"
import { buildVideoShotYaml } from "./video-verify"

const OUTDATED = "Something the last rewrite was written from has changed. A render asks for a new one."
const OTHER_IMAGE_TOOL = "qwen-image-2/image"
const WAITS = "This mentions a box that isn't made yet. Your prompt is rewritten once it is."

/** The box `shot` in Focus with its rewrite drawer open, and the rewriter's part played here: an answer is saved on the box as the
 *  server saves it, for the model and by the basis the box has now, so nothing runs on a machine. `Rewrite 3` answers the third request. */
async function open(page: Page, scratch: ScratchProjectHandle) {
  const asked: Array<Record<string, unknown>> = []
  const state: { hold: boolean; read?: object } = { hold: false }
  let box = ""
  const patch = async (fields: object) =>
    expect(await page.evaluate(async ([url, body]) => (await fetch(url, { method: "PATCH", headers: { "content-type": "application/json" }, body })).status, [box, JSON.stringify({ fields })])).toBe(200)
  await page.route(/\/v1\/projects\/[^/]+\/focus/, (route) => route.fulfill({ status: 204 }))
  await page.route(/\/v1\/projects\/[^/]+\/assets\/[^/]+\/enhance$/, async (route) => {
    const ask = route.request().postDataJSON()
    asked.push(ask)
    box = route.request().url().replace(/\/enhance$/, "")
    const n = asked.length
    if (state.hold) return
    const read = await page.evaluate(async (url) => (await fetch(url)).json(), box)
    const { basis, tool, fields } = read.asset ?? read
    expect(basis && tool).toBeTruthy()
    // One that stands is answered as it is, unless it's to be written anew.
    if (!ask.force && fields?.enhanced?.[tool]?.basis === basis) return route.fulfill({ json: { status: "cached", model_key: tool } })
    await patch({ enhanced: { ...fields?.enhanced, [tool]: { prompt: `Rewrite ${n}. A red lighthouse stands on black rock.`, active: true, basis, rewriter: "qwen4", rewriter_label: "Qwen 3.6", inferred_params: state.read ?? {} } } })
    await route.fulfill({ json: { status: "enhanced" } }).catch(() => {})
  })
  await page.goto(`${scratch.url}/nodes/shot`)
  const focus = page.locator('section.focus-viewport[data-focused-asset="shot"]')
  const drawer = focus.locator("[data-enhanced-drawer]")
  const prompt = focus.locator('[contenteditable][data-field="prompt"]')
  const words = drawer.locator(".enhanced-drawer-text")
  const refresh = drawer.getByRole("button", { name: "Refresh" })
  const skip = drawer.getByRole("checkbox", { name: "Send my prompt as I wrote it" })
  await drawer.locator(".enhanced-drawer-toggle").click()
  const model = async (tool: string) => {
    await focus.getByRole("button", { name: /^Model: / }).click()
    await focus.locator(`[data-tool-option="${tool}"]`).click()
  }
  return { asked, state, patch, model, url: () => box, drawer, prompt, words, refresh, skip, badge: drawer.locator(".enhanced-drawer-badge") }
}

const saved = (scratch: ScratchProjectHandle) => runCozy(["get", "shot"], scratch.projectDir)

test("a rewrite is only read, and one box can skip it", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-drawer", info)
  const scratch = createScratchProject("rewrite")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, buildVideoShotYaml("shot", VIDEO_TOOL, "", 12345).yaml)
    const { asked, state, patch, drawer, prompt, words, refresh, skip, badge } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A red lighthouse at noon.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await expect(badge).toHaveText("Qwen 3.6")

    // No box to type in, no Clear, and typing over it changes nothing.
    await expect(drawer.locator("textarea, input:not([type=checkbox]), [contenteditable]")).toHaveCount(0)
    await expect(drawer.getByRole("button", { name: "Clear" })).toHaveCount(0)
    const shown = await words.innerText()
    await words.click()
    await page.keyboard.type("zz")
    await expect(words).toHaveText(shown)
    expect(saved(scratch)).toContain(shown)
    await shots.snap(page, "rewrite")
    const first = asked.length
    await refresh.click()
    await expect(words).toHaveText(new RegExp(`^Rewrite ${first + 1}\\.`))
    expect(asked.at(-1)).toEqual({ speculative: false, force: true })

    // Skipped while a rewrite is on its way: off at once, and nothing more is asked for as the prompt is typed or the page is opened again.
    state.hold = true
    await refresh.click()
    await expect(badge).toHaveText("Enhancing…")
    await skip.click()
    await expect(badge).toHaveText("Off")
    await expect(words).toHaveCount(0)
    await expect(drawer).toContainText("Renders send your prompt as you wrote it.")
    await expect(refresh).toBeDisabled()
    await expect.poll(() => saved(scratch)).toContain('rewriter: "off"')
    state.hold = false
    const before = asked.length
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Waves break below.")
    await drawer.locator(".enhanced-drawer-title").click()
    await page.waitForTimeout(4000)
    await page.reload()
    await drawer.locator(".enhanced-drawer-toggle").click()
    await expect(skip).toBeChecked()
    await page.waitForTimeout(3000)
    expect(asked.length).toBe(before)
    await shots.snap(page, "skipped")

    // And back: its prompt gets a rewrite, until something else that was written from changes.
    await skip.click()
    await expect(words).toHaveText(/^Rewrite \d+\./, { timeout: 8000 })
    expect(saved(scratch)).not.toContain('rewriter: "off"')
    await patch({ aspect_ratio: "9:16" })
    await expect(words).toHaveCount(0)
    await expect(drawer).toContainText(OUTDATED)
    await expect(badge).toHaveCount(0)
    await shots.snap(page, "outdated")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a change of the guide video, its range, the edit mode, the length or the sound takes the old rewrite away", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-guide", info)
  const scratch = createScratchProject("rewrite_guide")
  try {
    const clips = filed(scratch, "Turn", "video", "testsrc=size=832x480:rate=24") + filed(scratch, "Walk", "video", "testsrc2=size=832x480:rate=24")
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clips}shot:\n  kind: video\n  ${VIDEO_EDIT_TOOL}:\n    prompt: ""\n    plate: <Turn>\n    edit: motion_transfer\n`)
    const { asked, patch, url, drawer, prompt, words, refresh } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A man turns on a dark street.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    for (const [what, fields] of [["range", { plate: "<Turn:24-96>" }], ["mode", { edit: "character_swap" }], ["clip", { plate: "<Walk:24-96>" }], ["length", { duration_s: 8 }]] as const) {
      const n = asked.length
      await patch(fields)
      await expect(words, what).toHaveCount(0)
      await expect(drawer, what).toContainText(OUTDATED)
      await shots.snap(page, what)
      await refresh.click()
      await expect(words, what).toHaveText(new RegExp(`^Rewrite ${n + 1}\\.`))
    }

    // The sound, by its switch, and one saved by a build that didn't say what it was written for, which stands.
    const sound = page.getByLabel("Generate audio", { exact: true })
    await sound.click()
    await expect(words).toHaveCount(0)
    await expect(drawer).toContainText(OUTDATED)
    await shots.snap(page, "sound")
    const { asset } = await page.evaluate(async (url) => (await fetch(url)).json(), url())
    await patch({ enhanced: { [VIDEO_EDIT_TOOL]: { prompt: "An earlier build's words.", active: true, basis: asset.basis.split("+")[0], rewriter: "qwen4" } } })
    await expect(words).toHaveText("An earlier build's words.")
    await sound.click()
    await expect(words).toHaveText("An earlier build's words.")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("each model has a rewrite of its own", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-models", info)
  const scratch = createScratchProject("rewrite_models")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `shot:\n  kind: image\n  ${IMAGE_TOOL}:\n    prompt: ""\n`)
    const { asked, state, model, drawer, prompt, words, refresh, badge } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A red lighthouse at noon.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    const first = await words.innerText()

    // Another model: its own rewrite is asked for with nothing pressed, and the first one's isn't shown for it.
    await model(OTHER_IMAGE_TOOL)
    await expect(words).not.toHaveText(first)
    await expect(words).toHaveText(/^Rewrite \d+\./)
    expect(asked.at(-1)).toEqual({ speculative: true, force: false })
    const second = await words.innerText()
    await shots.snap(page, "other-model")

    // Back: the first one's is there again as it was, and both are kept.
    await model(IMAGE_TOOL)
    await expect(words).toHaveText(first)
    await page.waitForTimeout(3000)
    await expect(words).toHaveText(first)
    const text = saved(scratch)
    expect(text).toContain(first)
    expect(text).toContain(second)

    // Changed while a rewrite is on its way: that one is let go, and Refresh works for the model chosen now.
    state.hold = true
    await refresh.click()
    await expect(badge).toHaveText("Enhancing…")
    state.hold = false
    await model(OTHER_IMAGE_TOOL)
    await expect(words).toHaveText(second)
    await expect(refresh).toBeEnabled()
    await page.waitForTimeout(3000)
    const before = asked.length
    await refresh.click()
    await expect(words).toHaveText(new RegExp(`^Rewrite ${before + 1}\\.`))
    await model(IMAGE_TOOL)
    await expect(words).toHaveText(first)
    await shots.snap(page, "back")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("size and shape are read from the words, and one click sets them aside", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-size", info)
  const scratch = createScratchProject("rewrite_size")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Harbour", "image", "testsrc2=size=1920x1080")}shot:\n  kind: image\n  ${OTHER_IMAGE_TOOL}:\n    prompt: ""\n`)
    const { state, patch, drawer, prompt, words } = await open(page, scratch)
    const read = drawer.getByRole("group", { name: "From your words" }).getByRole("button")
    const corner = page.locator('section.focus-viewport[data-focused-asset="shot"]').getByText(/^Auto/)
    state.read = { aspect_ratio: { value: "16:9", said: "wide" }, megapixels: { value: 7.91015625, said: "in 4K" } }
    await expect(corner.first()).toHaveText("Auto")
    await prompt.click()
    await page.keyboard.type("A red lighthouse, wide, in 4K.")
    await expect(read).toHaveText(["16:9", "8 MP"])
    await expect(corner.first()).toHaveText("Auto · 16:9")
    await expect(corner.first()).toHaveAttribute("title", /from your words$/)
    const first = await words.innerText()
    await shots.snap(page, "read")

    // The size is none of the rewrite's words, so it stays as it is, and the person's 4 goes out.
    await read.nth(1).click()
    await expect(read.nth(1)).toHaveAttribute("aria-pressed", "false")
    await expect.poll(() => saved(scratch)).toContain("megapixels: 4")
    await expect(words).toHaveText(first)
    await shots.snap(page, "set-aside")
    await read.nth(1).click()
    await expect(read.nth(1)).toHaveAttribute("aria-pressed", "true")
    await expect.poll(() => saved(scratch)).not.toContain("megapixels: 4")

    // Set by hand to what was read, the shape keeps its words. Another needs others.
    await patch({ aspect_ratio: "16:9" })
    await expect(words).toHaveText(first)
    await patch({ aspect_ratio: null })
    await expect(words).toHaveText(first)
    state.read = { aspect_ratio: { value: null } }
    await read.nth(0).click()
    await expect.poll(() => saved(scratch)).toContain('aspect_ratio: "1:1"')
    await expect(words).toHaveCount(0)
    await expect(read).toHaveCount(0)
    await patch({ aspect_ratio: null })

    // An edit that keeps its size says which.
    const megapixels = { value: 1.977539, said: "same size as the original", original: [1920, 1080] }
    state.read = { megapixels }
    await patch({ prompt: "Make it snow in <edit:Harbour>, same size as the original." })
    await drawer.getByRole("button", { name: "Refresh" }).click()
    await expect(read).toHaveText(["Same size as the original, 1920 × 1080"])
    await shots.snap(page, "original")
    // With a shape beside it, it can't be the original's size any more: only the megapixels are left.
    state.read = { aspect_ratio: { value: "4:3", said: "4:3" }, megapixels }
    await patch({ prompt: "Make <edit:Harbour> 4:3, same size as the original." })
    await drawer.getByRole("button", { name: "Refresh" }).click()
    await expect(read).toHaveText(["4:3", "2 MP"])
    await shots.snap(page, "shape-first")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a prompt that mentions a box that isn't made waits for it", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-waits", info)
  const scratch = createScratchProject("rewrite_waits")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `Performer:\n  kind: image\nshot:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: "<Performer> walks along a beach."\n`)
    const { asked, drawer, prompt, words, refresh } = await open(page, scratch)
    await expect(drawer).toContainText(WAITS)
    await expect(refresh).toBeDisabled()
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Gulls.")
    await prompt.blur()
    await page.waitForTimeout(4000)
    expect(asked.length).toBe(0)
    await expect(drawer).toContainText(WAITS)
    await shots.snap(page, "waits")

    // Made, it's asked for with nothing pressed.
    const rev = /rev: "?([\w-]+)"?/.exec(runCozy(["get", "Performer"], scratch.projectDir))?.[1]
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Performer", "image", "color=c=teal:size=512x512")}  rev: "${rev}"\n`)
    await expect(words).toHaveText(/^Rewrite 1\./, { timeout: 8000 })
    await shots.snap(page, "made")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
