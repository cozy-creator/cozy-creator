import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots, VIDEO_EDIT_TOOL, VIDEO_TOOL } from "./harness"
import { buildVideoShotYaml } from "./video-verify"

const OUTDATED = "Something the last rewrite was written from has changed. A render asks for a new one."
const WAITS = "This mentions a box that isn't made yet. Your prompt is rewritten once it is."

/** The box `shot` in Focus with its rewrite drawer open, and the rewriter's part played here: an answer is saved on the box as the
 *  server saves it, by the basis the box has now, so nothing runs on a machine. */
async function open(page: Page, scratch: ScratchProjectHandle, tool: string) {
  const asked: Array<Record<string, unknown>> = []
  const state: { hold: boolean; fails?: boolean; later?: boolean; asWritten?: boolean; chosen?: Record<string, { value: unknown; said?: string }> } = { hold: false }
  let box = ""
  const patch = async (fields: object) =>
    expect(await page.evaluate(async ([url, body]) => (await fetch(url, { method: "PATCH", headers: { "content-type": "application/json" }, body })).status, [box, JSON.stringify({ fields })])).toBe(200)
  await page.route(/\/v1\/projects\/[^/]+\/focus/, (route) => route.fulfill({ status: 204 }))
  await page.route(/\/v1\/projects\/[^/]+\/assets\/[^/]+\/enhance$/, async (route) => {
    asked.push(route.request().postDataJSON())
    box = route.request().url().replace(/\/enhance$/, "")
    const n = asked.length
    if (state.hold) return
    if (state.later) return route.fulfill({ json: { status: "later", note: "No running machine is free now." } })
    if (state.fails) return route.fulfill({ json: { status: "skipped", note: "No machine answers." } })
    const read = await page.evaluate(async (url) => (await fetch(url)).json(), box)
    const basis = read.asset?.basis ?? read.basis
    expect(basis).toBeTruthy()
    await patch({ enhanced: { [tool]: { prompt: `Rewrite ${n}. A red lighthouse stands on black rock.`, active: true, basis, rewriter: "qwen4", rewriter_label: "Qwen 3.6", chosen: state.chosen, as_written: state.asWritten } } })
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
  return { asked, state, patch, drawer, prompt, words, refresh, skip, badge: drawer.locator(".enhanced-drawer-badge") }
}

const saved = (scratch: ScratchProjectHandle) => runCozy(["get", "shot"], scratch.projectDir)

test("a rewrite is only read, and one box can skip it", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-drawer", info)
  const scratch = createScratchProject("rewrite")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, buildVideoShotYaml("shot", VIDEO_TOOL, "", 12345).yaml)
    const { asked, state, patch, drawer, prompt, words, refresh, skip, badge } = await open(page, scratch, VIDEO_TOOL)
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

test("a change of the guide video, its range or the edit mode takes the old rewrite away", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-guide", info)
  const scratch = createScratchProject("rewrite_guide")
  try {
    const clips = filed(scratch, "Turn", "video", "testsrc=size=832x480:rate=24") + filed(scratch, "Walk", "video", "testsrc2=size=832x480:rate=24")
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clips}shot:\n  kind: video\n  ${VIDEO_EDIT_TOOL}:\n    prompt: ""\n    plate: <Turn>\n    edit: motion_transfer\n`)
    const { asked, patch, drawer, prompt, words, refresh } = await open(page, scratch, VIDEO_EDIT_TOOL)
    await prompt.click()
    await page.keyboard.type("A man turns on a dark street.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    for (const [what, fields] of [["range", { plate: "<Turn:24-96>" }], ["mode", { edit: "character_swap" }], ["clip", { plate: "<Walk:24-96>" }]] as const) {
      const n = asked.length
      await patch(fields)
      await expect(words, what).toHaveCount(0)
      await expect(drawer, what).toContainText(OUTDATED)
      await shots.snap(page, what)
      await refresh.click()
      await expect(words, what).toHaveText(new RegExp(`^Rewrite ${n + 1}\\.`))
    }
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
    const { asked, drawer, prompt, words, refresh } = await open(page, scratch, VIDEO_TOOL)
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

test("what the prompt says about length and sound is shown before a render, and one click takes it or gives it back", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-settings", info)
  const scratch = createScratchProject("rewrite_settings")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `shot:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: ""\n`)
    const { state, drawer, prompt, words, badge } = await open(page, scratch, VIDEO_TOOL)
    const focus = page.locator('section.focus-viewport[data-focused-asset="shot"]')
    const line = drawer.getByRole("group", { name: "Settings of this render" })
    const time = page.getByRole("note", { name: "Render time" })
    const length = focus.locator(".slide", { hasText: "Duration" }).locator(".num")

    // Nothing is drawn as chosen that nobody chose, and what a render costs by is said: the usual length.
    await expect(length).toHaveText("Auto")
    await expect(time).toContainText("5 s video")
    state.hold = true
    await prompt.click()
    await page.keyboard.type("A silent 15 second shot of a lighthouse.")
    await expect(line).toContainText("Reading your words…")
    await expect(time).toHaveText("reading your words…")
    await shots.snap(page, "reading")

    state.hold = false
    state.chosen = { duration_s: { value: 15, said: "15 second" }, generate_audio: { value: false, said: "silent" }, hear_source_audio: { value: false, said: "silent" } }
    await page.keyboard.type(" Dusk.")
    await expect(line).toContainText("From your words")
    await expect(line.getByRole("button")).toHaveText(["15 s", "silent"])
    await expect(time).toContainText("15 s video")
    await expect(length).toHaveText("Auto")
    await shots.snap(page, "read")

    // Other words, and the older reading is gone at once.
    state.hold = true
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Rain.")
    await expect(line.getByRole("button")).toHaveCount(0)
    await expect(line).toContainText("Reading your words…")
    state.hold = false
    await page.keyboard.type(" Wind.")

    // Taken by hand, and given back.
    await line.getByRole("button", { name: /^Duration.*set by hand$/ }).click()
    await expect(line).toContainText("By hand")
    await expect.poll(() => saved(scratch)).toMatch(/duration_s: 15/)
    await shots.snap(page, "by-hand")
    await line.getByRole("button", { name: /^Duration.*back to Auto$/ }).click()
    await expect.poll(() => saved(scratch)).toMatch(/duration_s: null/)
    await expect(line).not.toContainText("By hand")

    // With no machine free to read ahead on, the render does, and no length is named before it.
    state.later = true
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Hail.")
    await expect(line).toContainText("Your words are read when you press Render.")
    await expect(time).toHaveText("reads your words first")
    await shots.snap(page, "later")

    state.later = false
    state.fails = true
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Fog.")
    await expect(line).toContainText("Your words couldn’t be read. Render tries again; if that fails too, the usual goes: 5 s")
    await shots.snap(page, "unread")

    // Read, but no rewrite could be used: the person's own words go, said so, with what was read from them.
    state.fails = false
    state.asWritten = true
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Snow.")
    await expect(line.getByRole("button")).toHaveText(["15 s", "silent"])
    await expect(badge).toHaveText("As written")
    await expect(drawer).toContainText("gave no usable rewrite, so your prompt goes as you wrote it.")
    await expect(words).toHaveCount(0)
    await shots.snap(page, "as-written")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
