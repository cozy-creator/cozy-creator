import { expect, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, readInspection, runCozy, StepScreenshots, VIDEO_TOOL, waitForCanvasReady } from "./harness"
import { buildVideoShotYaml } from "./video-verify"

const WORDS = "Ocean waves break against red lighthouse rocks. The camera pans slowly with the spray as the surf roars."
// Over 200 zero-delay keystrokes deterministically crosses React's 50-update depth limit if any
// passive effect schedules a state update on each typed character (e.g. CopyPromptButton).
const VIDEO_WORDS = `${WORDS} ${WORDS}`

test("rapid keyboard edits survive focus and save without React errors", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rapid-typing", info)
  const scratch = createScratchProject("typing")
  try {
    // A plain text card uses MentionText and CanvasStore.setDraft with no model,
    // prompt enhancement, prefetch, or render.
    runCozy(["apply", "-f", "-"], scratch.projectDir, 'note:\n  kind: text\n  text: "Draft"\n')
    await page.goto(`${scratch.url}/nodes/note`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="note"]')
    const field = focus.locator('[contenteditable][data-field="text"]')
    await field.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(WORDS)
    await shots.snap(page, "rapid_edit")
    health.assertClean("immediately after rapid typing")
    await expect(field).toHaveText(WORDS)
    await focus.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focus).toBeHidden()
    await expect.poll(() => runCozy(["get", "note", "--json"], scratch.projectDir)).toContain(WORDS)
    health.assertClean("after saving")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("rapid keyboard edits on a video card with Off (Raw) survive focus and save without React errors", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("rapid-typing-video", info)
  const scratch = createScratchProject("typing_video")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, buildVideoShotYaml("shot", VIDEO_TOOL, "", 12345).yaml)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await expect.poll(() => readInspection(page, (i) => i.names())).toEqual(["shot"])
    const point = await readInspection(page, (i) => i.pointFor("shot", "body"))
    if (!point) throw new Error("Video card is missing")
    await page.mouse.dblclick(point.x, point.y)
    const focus = page.locator('section.focus-viewport[data-focused-asset="shot"]')
    await focus.getByRole("button", { name: "Off (Raw)", exact: true }).click()
    await expect(focus.locator('[data-prep-status="off"]')).toBeVisible()
    const prompt = focus.locator('[contenteditable][data-field="prompt"]')
    await prompt.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(VIDEO_WORDS)
    await shots.snap(page, "rapid_edit_video")
    health.assertClean("immediately after rapid typing on video card")
    await expect(prompt).toHaveText(VIDEO_WORDS)

    const copyBtn = focus.locator("button.prompt-copy-corner")
    await copyBtn.click()
    await expect(copyBtn).toHaveAttribute("data-copied", "true")
    await page.keyboard.type(" End.")
    await expect(copyBtn).not.toHaveAttribute("data-copied", "true")
    const finalWords = `${VIDEO_WORDS} End.`
    await expect(prompt).toHaveText(finalWords)
    health.assertClean("after copying and continuing to type")

    await focus.getByRole("button", { name: "Back to canvas" }).click()
    await expect(focus).toBeHidden()
    await expect.poll(() => runCozy(["get", "shot", "--json"], scratch.projectDir)).toContain(finalWords)
    health.assertClean("after saving video card")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("a part marked on a video's timeline takes the keys, and goes with Remove", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("typing-range", info)
  const scratch = createScratchProject("typing_range")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "clip", "video", "testsrc2=size=832x480:rate=24"))
    await page.goto(`${scratch.url}/nodes/clip`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="clip"]')
    const row = await focus.locator(".shots-row").boundingBox()
    if (!row) throw new Error("The video has no timeline")
    await page.mouse.move(row.x + 20, row.y + row.height / 2)
    await page.mouse.down()
    await page.mouse.move(row.x + row.width - 20, row.y + row.height / 2, { steps: 8 })
    await page.mouse.up()
    // An f was full screen's (cl-1747).
    await page.keyboard.type("falling snow")
    await shots.snap(page, "typed")
    await expect(focus.locator('[contenteditable][data-field="change"]')).toHaveText("falling snow")
    expect(await page.evaluate(() => document.fullscreenElement === null)).toBe(true)
    await focus.getByRole("button", { name: "Remove", exact: true }).click()
    await expect(focus.getByRole("button", { name: /^What's changed,/ })).toBeHidden()
    health.assertClean("after typing on a part")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
