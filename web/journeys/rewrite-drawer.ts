import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_MODEL, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots, VIDEO_EDIT_TOOL, VIDEO_MODEL, VIDEO_TOOL } from "./harness"
import { buildVideoShotYaml } from "./video-verify"

const OUTDATED = "Not sent: written anew at the render"
const OTHER_IMAGE_MODEL = "qwen-image-2"
const WAITS = "This mentions a box that isn't made yet. Your prompt is rewritten once it is."

/** The box `shot` in Focus with "In full" open below it, and the rewriter's part played here: an answer is saved on the box as the
 *  server saves it, for the model and by the basis the box has now, so nothing runs on a machine. `Rewrite 3` answers the third request. */
async function open(page: Page, scratch: ScratchProjectHandle) {
  const asked: Array<Record<string, unknown>> = []
  const state: { hold: boolean; chosen?: Record<string, unknown> } = { hold: false }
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
    const { basis, full, tool, fields } = read.asset ?? read
    expect(basis && tool).toBeTruthy()
    // One that stands is answered as it is, unless it's to be written anew.
    if (!ask.force && full?.holds) return route.fulfill({ json: { status: "cached", model_key: tool } })
    await patch({ enhanced: { ...fields?.enhanced, [tool]: { prompt: `Rewrite ${n}. A red lighthouse stands on black rock.`, active: true, basis, rewriter: "qwen4", rewriter_label: "Qwen 3.6", ...(state.chosen && { inferred_params: state.chosen }) } } })
    await route.fulfill({ json: { status: "enhanced" } }).catch(() => {})
  })
  await page.goto(`${scratch.url}/nodes/shot`)
  const focus = page.locator('section.focus-viewport[data-focused-asset="shot"]')
  const drawer = focus.locator("[data-full-call]")
  const prompt = focus.locator('[contenteditable][data-field="prompt"]')
  const words = drawer.getByRole("group", { name: "The prompt in full" })
  const refresh = drawer.getByRole("button", { name: "Write it anew" })
  const set = focus.getByRole("dialog", { name: "Set" })
  const skip = set.getByRole("checkbox", { name: "Send my prompt as I wrote it" })
  /** Among what can be set, whether its words are sent as they are; shut again. */
  const asWritten = async (does: (box: typeof skip) => Promise<void>) => {
    await focus.getByRole("button", { name: "Set", exact: true }).click()
    await does(skip)
    await page.keyboard.press("Escape")
    await expect(set).toHaveCount(0)
  }
  const param = (name: string) => drawer.locator(`[data-param="${name}"] dd`)
  await drawer.locator(".fc-toggle").click()
  const model = async (tool: string) => {
    await focus.getByRole("button", { name: /^Model: / }).click()
    await focus.locator(`[data-tool-option="${tool}"]`).click()
  }
  return { asked, answer: state, patch, model, focus, url: () => box, drawer, prompt, words, refresh, asWritten, param, state: drawer.getByRole("status"), title: drawer.locator(".fc-toggle > .muted") }
}

const saved = (scratch: ScratchProjectHandle) => runCozy(["get", "shot"], scratch.projectDir)

test("a rewrite is only read, and one box can skip it", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-drawer", info)
  const scratch = createScratchProject("rewrite")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, buildVideoShotYaml("shot", VIDEO_MODEL, "", 12345).yaml)
    const { asked, answer, patch, drawer, prompt, words, refresh, asWritten, param, state, title } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A red lighthouse at noon.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await expect(state).toHaveCount(0)
    await expect(title).toHaveText("for MiniMax H3, written by Qwen4")

    // No box to type in, no Clear, and typing over it changes nothing.
    await expect(drawer.locator("textarea, input, select, [contenteditable]")).toHaveCount(0)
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
    answer.hold = true
    await refresh.click()
    await expect(state).toHaveText("Qwen4 is writing it")
    await asWritten((skip) => skip.click())
    // Nobody reads a length or a sound out of it then: what it's made with stands there (cl-1844).
    await expect(title).toHaveText("for MiniMax H3, as you wrote it")
    await expect(words).toHaveText("A red lighthouse at noon.")
    await expect(param("duration_s")).toHaveText("5 s")
    await expect(param("generate_audio")).toHaveText("Made with the picture")
    await expect(refresh).toHaveCount(0)
    await expect.poll(() => saved(scratch)).toContain('rewriter: "off"')
    answer.hold = false
    const before = asked.length
    await prompt.click()
    await page.keyboard.press("End")
    await page.keyboard.type(" Waves break below.")
    await prompt.blur()
    await page.waitForTimeout(4000)
    await page.reload()
    await drawer.locator(".fc-toggle").click()
    await asWritten((skip) => expect(skip).toBeChecked())
    await page.waitForTimeout(3000)
    expect(asked.length).toBe(before)
    await shots.snap(page, "skipped")

    // And back: its prompt gets a rewrite, until something else that was written from changes.
    await asWritten((skip) => skip.click())
    await expect(words).toHaveText(/^Rewrite \d+\./, { timeout: 8000 })
    expect(saved(scratch)).not.toContain('rewriter: "off"')
    await patch({ aspect_ratio: "9:16" })
    await expect(state).toHaveText(OUTDATED)
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await shots.snap(page, "outdated")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("the full text says who wrote it, and when it's out of date", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("who-wrote-it", info)
  const scratch = createScratchProject("who_wrote_it")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, buildVideoShotYaml("shot", VIDEO_MODEL, "", 12345).yaml)
    const { asked, patch, url, drawer, prompt, words, refresh, state, title } = await open(page, scratch)
    /** Nothing in its head lies over anything else there. */
    const apart = async () => {
      const over = await drawer.locator(".fc-head").evaluate((head) => {
        const parts = [...head.querySelectorAll(".fc-toggle > b, .fc-toggle > .muted, .fc-state, :scope > button:not(.fc-toggle)")]
        const boxes = parts.map((part) => {
          const words = document.createRange()
          words.selectNodeContents(part)
          return { says: part.textContent || part.ariaLabel, at: words.getBoundingClientRect() }
        })
        return boxes.flatMap((a, i) => boxes.slice(i + 1).filter((b) => a.at.left < b.at.right && b.at.left < a.at.right && a.at.top < b.at.bottom && b.at.top < a.at.bottom).map((b) => `${a.says} / ${b.says}`))
      })
      expect(over).toEqual([])
    }
    await prompt.click()
    await page.keyboard.type("A red lighthouse at noon.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await expect(title).toHaveText("for MiniMax H3, written by Qwen4")
    await expect(state).toHaveCount(0)
    await shots.snap(page, "by_the_rewriter")

    // The assistant's own function, as a chat calls it: the short prompt and the same in full.
    const given = { name: "shot", fields: { prompt: "A wooden boat at dusk." }, expanded: "summary: A wooden boat drifts past the quay at dusk.\n\ndetailed_description: [Shot 1] The boat glides from left to right." }
    const before = asked.length
    const status = await page.evaluate(async ([to, body]) => (await fetch(to, { method: "POST", headers: { "content-type": "application/json" }, body })).status, [url().replace(/assets\/[^/]+$/, "functions/write_box"), JSON.stringify({ arguments: given })])
    expect(status).toBe(200)
    await expect(prompt).toHaveText(given.fields.prompt)
    await expect(page.locator("[data-take-draft].on")).toContainText("A wooden boat")
    await expect(words).toContainText("A wooden boat drifts past the quay at dusk.")
    await expect(title).toHaveText("for MiniMax H3, written by the assistant")
    // It holds, so it stays as the page asks ahead for a rewrite, and no line says that it's old.
    await expect.poll(() => asked.length).toBeGreaterThan(before)
    await expect(words).toContainText("A wooden boat drifts past the quay at dusk.")
    await expect(state).toHaveCount(0)
    await apart()
    await shots.snap(page, "by_the_assistant")

    await patch({ aspect_ratio: "9:16" })
    await expect(state).toHaveText(OUTDATED)
    await expect(title).toHaveText("for MiniMax H3")
    await apart()
    await shots.snap(page, "out_of_date")
    await refresh.click()
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await expect(title).toHaveText("for MiniMax H3, written by Qwen4")
    await expect(state).toHaveCount(0)
    await apart()
    await shots.snap(page, "in_a_narrow_panel")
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
    const { asked, patch, url, prompt, words, refresh, state } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A man turns on a dark street.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    for (const [what, fields] of [["range", { plate: "<Turn:24-96>" }], ["mode", { edit: "character_swap" }], ["clip", { plate: "<Walk:24-96>" }], ["length", { duration_s: 8 }]] as const) {
      const n = asked.length
      await patch(fields)
      await expect(state, what).toHaveText(OUTDATED)
      await shots.snap(page, what)
      await refresh.click()
      await expect(words, what).toHaveText(new RegExp(`^Rewrite ${n + 1}\\.`))
    }

    // The sound, which has no switch in the page (cl-1844), and a rewrite saved by a build that didn't say what it was written for, which stands.
    await expect(page.getByLabel("Generate audio", { exact: true })).toHaveCount(0)
    await patch({ generate_audio: true })
    await expect(state).toHaveText(OUTDATED)
    await shots.snap(page, "sound")
    const { asset } = await page.evaluate(async (url) => (await fetch(url)).json(), url())
    await patch({ enhanced: { [VIDEO_EDIT_TOOL]: { prompt: "An earlier build's words.", active: true, basis: asset.basis.split("+")[0], rewriter: "qwen4" } } })
    await expect(words).toHaveText("An earlier build's words.")
    await patch({ generate_audio: false })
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
    runCozy(["apply", "-f", "-"], scratch.projectDir, `shot:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: ""\n`)
    const { asked, answer, model, prompt, words, refresh, state } = await open(page, scratch)
    await prompt.click()
    await page.keyboard.type("A red lighthouse at noon.")
    await expect(words).toHaveText(/^Rewrite \d+\./)
    const first = await words.innerText()

    // Another model: its own rewrite is asked for with nothing pressed, and the first one's isn't shown for it.
    await model(OTHER_IMAGE_MODEL)
    await expect(words).not.toHaveText(first)
    await expect(words).toHaveText(/^Rewrite \d+\./)
    expect(asked.at(-1)).toEqual({ speculative: true, force: false })
    const second = await words.innerText()
    await shots.snap(page, "other-model")

    // Back: the first one's is there again as it was, and both are kept.
    await model(IMAGE_MODEL)
    await expect(words).toHaveText(first)
    await page.waitForTimeout(3000)
    await expect(words).toHaveText(first)
    const text = saved(scratch)
    expect(text).toContain(first)
    expect(text).toContain(second)

    // Changed while a rewrite is on its way: that one is let go, and Refresh works for the model chosen now.
    answer.hold = true
    await refresh.click()
    await expect(state).toHaveText("Qwen4 is writing it")
    answer.hold = false
    await model(OTHER_IMAGE_MODEL)
    await expect(words).toHaveText(second)
    await expect(refresh).toBeEnabled()
    await page.waitForTimeout(3000)
    const before = asked.length
    await refresh.click()
    await expect(words).toHaveText(new RegExp(`^Rewrite ${before + 1}\\.`))
    await model(IMAGE_MODEL)
    await expect(words).toHaveText(first)
    await shots.snap(page, "back")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("size and shape are read from the words, and what's set by hand counts", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rewrite-size", info)
  const scratch = createScratchProject("rewrite_size")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Harbour", "image", "testsrc2=size=1920x1080")}shot:\n  kind: image\n  ${OTHER_IMAGE_MODEL}:\n    prompt: ""\n`)
    const { asked, answer, patch, prompt, words, refresh, state, param } = await open(page, scratch)
    const [shape, size] = [param("aspect_ratio"), param("megapixels")]
    // Nobody has read the words yet, so nothing says what they'll make.
    answer.chosen = { aspect_ratio: "16:9", megapixels: 7.91015625 }
    await expect(shape).toHaveText("From your words")
    await expect(size).toHaveText("From your words")
    await prompt.click()
    await page.keyboard.type("A red lighthouse, wide, in 4K.")
    await expect(shape).toHaveText("16:9")
    await expect(size).toHaveText("7.91 MP")
    // Nothing was written into the box for it.
    expect(saved(scratch)).toMatch(/aspect_ratio: null\n +megapixels: null/)
    await shots.snap(page, "read")

    // Megapixels change no word of the rewrite. Given back to Auto, one that was written meanwhile is asked for again.
    const first = await words.innerText()
    await patch({ megapixels: 2 })
    await expect(size).toHaveText("2 MP")
    await expect(words).toHaveText(first)
    await expect(shape).toHaveText("16:9")
    answer.chosen = { aspect_ratio: "16:9" }
    await refresh.click()
    await expect(words).not.toHaveText(first)
    const before = asked.length
    await patch({ megapixels: null })
    await expect(state).toHaveText(OUTDATED)
    expect(asked.length).toBe(before)

    // An edit that keeps its size says so.
    answer.chosen = { megapixels: 1.977539, keep_size: true }
    await patch({ prompt: "Make it snow in <edit:Harbour>, same size as the original." })
    await refresh.click()
    await expect(size).toHaveText("As the original")
    await shots.snap(page, "original")
    await patch({ megapixels: 4 })
    await expect(size).toHaveText("4 MP")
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
    runCozy(["apply", "-f", "-"], scratch.projectDir, `Performer:\n  kind: image\nshot:\n  kind: video\n  ${VIDEO_MODEL}:\n    prompt: "<Performer> walks along a beach."\n`)
    const { asked, drawer, prompt, words, refresh } = await open(page, scratch)
    await expect(drawer).toContainText(WAITS)
    await expect(refresh).toHaveCount(0)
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

test("H3 has only Quality and Turbo to set, and what the rewriter chose is read", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("h3-minimal", info)
  const scratch = createScratchProject("h3_minimal")
  try {
    const words12 = "A barista greets a regular and hands over a latte. Twelve seconds, no sound."
    const clip = filed(scratch, "Turn", "video", "testsrc=size=832x480:rate=24")
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${clip}shot:\n  kind: video\n  ${VIDEO_MODEL}:\n    prompt: ""\n`)
    const { answer, patch, focus, prompt, words, asWritten, param, title } = await open(page, scratch)
    // What a person can set: its shape, and these two.
    const settings = async (of = focus) => {
      await of.getByRole("button", { name: "Set", exact: true }).click()
      await expect(of.getByRole("dialog", { name: "Set" }).locator(".edit-parameters .ctl-name")).toHaveText(["Turbo", "Quality"], { useInnerText: true })
    }
    await settings()
    await page.keyboard.press("Escape")
    await expect(focus.getByText("Continue a video from its end")).toHaveCount(0)
    await shots.snap(page, "empty")

    // What was chosen stands among the rows to be read, and nothing was written into the box for it.
    answer.chosen = { duration_s: 12, generate_audio: false, hear_source_audio: false }
    await prompt.click()
    await page.keyboard.type(words12)
    await expect(words).toHaveText(/^Rewrite \d+\./)
    await expect(param("duration_s")).toHaveText("12 s")
    await expect(param("generate_audio")).toHaveText("None")
    // Nothing is given that has a sound, and it goes on from nothing.
    for (const idle of ["hear_source_audio", "carried_frames"]) await expect(param(idle)).toHaveCount(0)
    expect(saved(scratch)).toMatch(/^ {4}duration_s: null\n[^]*^ {4}generate_audio: null$/m)
    // Only its model is set. A click on a value keeps it: it stands with the words then, and is let go there.
    const pills = focus.locator("[data-set]")
    await expect(pills).toHaveCount(0)
    await shots.snap(page, "chosen")
    await param("generate_audio").getByRole("button").click()
    await expect(pills).toHaveText(["SoundNone"])
    await expect.poll(() => saved(scratch)).toMatch(/^ {4}generate_audio: false$/m)
    await focus.getByRole("button", { name: "Sound: leave it open" }).click()
    await expect(pills).toHaveCount(0)

    // No Steps with Turbo off.
    await focus.getByRole("button", { name: "Set", exact: true }).click()
    await focus.getByRole("switch", { name: "Turbo" }).click()
    await expect(focus.getByRole("dialog", { name: "Set" }).locator(".edit-parameters .ctl-name")).toHaveText(["Turbo", "Quality"], { useInnerText: true })
    await shots.snap(page, "turbo-off")
    await page.keyboard.press("Escape")

    // Sent as it's written, nobody reads the twelve seconds: what it's made with stands there, by the box where it has a value of its own.
    await asWritten((skip) => skip.click())
    await expect(title).toHaveText("for MiniMax H3, as you wrote it")
    await expect(param("duration_s")).toHaveText("5 s")
    await expect(param("generate_audio")).toHaveText("Made with the picture")
    await shots.snap(page, "as-written")
    await patch({ duration_s: 12 })
    await expect(param("duration_s")).toHaveText("12 s")
    const line = focus.locator(".fl-line")
    await expect(line).toHaveAttribute("data-seconds", "12")
    await shots.snap(page, "own-value")
    await line.getByRole("button", { name: "Its usual length, 5 s" }).click()
    await expect(line).toHaveAttribute("data-seconds", "5")
    await expect(param("duration_s")).toHaveText("5 s")

    // Its edit of a video, too.
    runCozy(["apply", "-f", "-"], scratch.projectDir, `cut:\n  kind: video\n  ${VIDEO_EDIT_TOOL}:\n    prompt: "Snow falls."\n    plate: <Turn>\n`)
    await page.goto(`${scratch.url}/nodes/cut`)
    await settings(page.locator('section.focus-viewport[data-focused-asset="cut"]'))
    await shots.snap(page, "edit")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a new H3 box opens on its words, and on a timeline only if somebody asks for one", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("h3-new", info)
  const scratch = createScratchProject("h3_new")
  try {
    // A file may name the function: its box has a timeline all the same.
    runCozy(["apply", "-f", "-"], scratch.projectDir, `film:\n  kind: video\n  ${VIDEO_TOOL}: {}\n`)
    const film = page.locator('section.focus-viewport[data-focused-asset="film"]')
    const words = film.locator('[contenteditable][data-field="prompt"]')
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(words).toBeFocused()
    await expect(film.locator(".video-workspace")).toHaveCount(0)
    await shots.snap(page, "words")
    await film.getByRole("button", { name: "Put on a timeline" }).click()
    await expect(film.locator(".timeline-quick-prompt")).toBeVisible()
    await shots.snap(page, "timeline")
    await film.getByRole("button", { name: "Back to the prompt" }).click()
    await expect(words).toBeVisible()

    // An empty one isn't kept, but somebody who has written to Qwen4 finds the chat again.
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(words).toBeVisible()
    await expect(film.locator(".video-workspace")).toHaveCount(0)
    await film.getByRole("button", { name: "Put on a timeline" }).click()
    await film.locator("#tab-chat").click()
    const plan = "Three shots of a harbor at dawn."
    await film.locator(".director-composer [contenteditable]").click()
    await page.keyboard.type(plan)
    // No Qwen4 here to answer it, which is said before the page is opened anew, or after, or to nobody.
    health.expectAnswer("POST", /^\/v1\/projects\/[^/]+\/assets\/film\/director$/, 503)
    await page.keyboard.press("Enter")
    const log = film.getByRole("log", { name: "Director conversation" })
    await expect(log).toContainText(plan)
    await page.goto(`${scratch.url}/nodes/film`)
    await expect(film.locator("#tab-chat")).toHaveAttribute("aria-selected", "true")
    await expect(log).toContainText(plan)
    await shots.snap(page, "chat-again")

    // Back at its prompt it stays there, also once the words are cleared to be written anew.
    await film.getByRole("button", { name: "Back to the prompt" }).click()
    await words.click()
    await page.keyboard.type("Fog over a quay.")
    await expect(words).toHaveText("Fog over a quay.")
    await expect.poll(() => runCozy(["get", "film"], scratch.projectDir)).toContain("Fog over a quay.")
    await page.goto(`${scratch.url}/nodes/film`)
    await words.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.press("Delete")
    await expect.poll(() => runCozy(["get", "film"], scratch.projectDir)).not.toContain("Fog over a quay.")
    await expect(words).toBeFocused()
    await expect(film.locator(".video-workspace")).toHaveCount(0)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
