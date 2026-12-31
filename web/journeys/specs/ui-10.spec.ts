import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_MODEL, PageHealthGuard, readInspection, runCozy, StepScreenshots, waitForCanvasReady } from "../harness"

const names = (page: Page) => readInspection(page, (insp) => insp.names())
const wrong = (page: Page) => page.locator(".focus-viewport .runs-line [role=alert]")

/** Focus on the poster, by a double click on it. */
async function opens(page: Page) {
  const at = (await readInspection(page, (insp) => insp.pointFor("poster", "body")))!
  await page.mouse.dblclick(at.x, at.y)
  await expect(page.locator('section.focus-viewport[data-focused-asset="poster"]')).toBeVisible()
}

async function leaves(page: Page) {
  await page.getByRole("button", { name: "Up to the canvas" }).click()
  await waitForCanvasReady(page)
}

/** The poster's words, typed in place of those it has. */
async function types(page: Page, words: string) {
  await page.locator('.focus-body [contenteditable]:not([contenteditable="false"])').first().click()
  await page.keyboard.press("ControlOrMeta+a")
  await page.keyboard.type(words, { delay: 10 })
  // The list of names that `<` opened is closed by the name's own end.
  await expect(page.locator(".name-menu")).toBeHidden()
}

test("UI-10: a name that doesn't work is said under its box and refused at Render, until it's put right", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-10", info)
  const scratch = createScratchProject("ui10_names")
  const focus = page.locator(".focus-viewport")
  const pressed = async () => {
    const answered = page.waitForResponse((response) => response.request().method() === "POST" && response.url().endsWith("/runs"))
    await focus.getByRole("button", { name: /^Render/ }).first().click()
    return (await answered).json()
  }
  /** The line under the box, and Render refused with the same words and nothing queued. */
  const refused = async (says: RegExp, shot: string) => {
    await expect(wrong(page)).toHaveText(says)
    await shots.snap(page, shot)
    const answer = await health.expectHttpStatus(400, pressed)
    expect(answer.error).toMatchObject({ code: "reference_broken", message: expect.stringMatching(new RegExp(`^poster: ${says.source.slice(1)}`)) })
    expect(JSON.parse(runCozy(["get", "poster", "--json"], scratch.projectDir)).nodes.poster.takes ?? []).toEqual([])
    await shots.snap(page, `${shot}_render`)
  }
  try {
    const poster = `poster:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "A poster"\n  rewriter: off\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "lamp", "image", "testsrc2=size=512x384") + filed(scratch, "harbour", "video", "testsrc2=size=640x360:rate=24") + poster)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await expect.poll(async () => (await names(page)).length).toBe(3)

    await opens(page)
    await expect(wrong(page)).toHaveCount(0)
    await types(page, "<Ghost> beside a door")
    await refused(/^There's no Ghost in this project\. Take it out of the prompt, or add a box with that name\.$/, "a_name_of_nothing")

    await types(page, "<harbour> as a painting")
    await expect(focus.locator("[contenteditable] .chip.unsupported")).toHaveCount(1)
    await refused(/^harbour is a video, and .+ takes only pictures\. Take it out of the prompt, or choose another model\.$/, "a_clip_for_a_picture_model")

    await types(page, Array.from({ length: 17 }, (_, n) => `<harbour:${n * 6}>`).join(" "))
    await refused(/^.+ takes at most \d+ pictures; this has 17\. Take \d+ out of the prompt\.$/, "too_many")

    // Deleted on the canvas, and brought back there.
    await types(page, "<lamp> beside a door")
    await expect(wrong(page)).toHaveCount(0)
    await leaves(page)
    const lamp = (await readInspection(page, (insp) => insp.pointFor("lamp", "body")))!
    await page.mouse.click(lamp.x, lamp.y)
    await page.keyboard.press("Delete")
    await expect.poll(async () => (await names(page)).length).toBe(2)
    await opens(page)
    await refused(/^lamp was deleted\. Take it out of the prompt, or bring it back with Undo\.$/, "a_deleted_box")
    await leaves(page)
    await page.locator(".history").getByRole("button", { name: "Undo", exact: true }).click()
    await expect.poll(async () => (await names(page)).length).toBe(3)
    await opens(page)
    await expect(wrong(page)).toHaveCount(0)
    expect((await pressed()).error).toBeUndefined()
    await shots.snap(page, "put_right")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
