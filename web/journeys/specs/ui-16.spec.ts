import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_MODEL, PageHealthGuard, readInspection, runCozy, StepScreenshots, still, VIDEO_TOOL, waitForCanvasReady } from "../harness"

const focus = (page: Page, name: string) => page.locator(`section.focus-viewport[data-focused-asset="${name}"]`)
const back = (page: Page, to: string) => page.getByRole("button", { name: `Back to ${to}`, exact: true })
const up = (page: Page) => page.getByRole("button", { name: "Up to the canvas" })

const cards = (page: Page) => readInspection(page, (insp) => ({ film: insp.pointFor("film", "body"), Dusk: insp.pointFor("Dusk", "body") }))

/** By a double click on its card, as a person opens it. */
async function opens(page: Page, name: "film" | "Dusk") {
  await waitForCanvasReady(page)
  const at = (await cards(page))[name]!
  await page.mouse.dblclick(at.x, at.y)
  await expect(focus(page, name)).toBeVisible()
}

test("UI-16: Back goes to the view a box was opened from, as it was left, step by step, and Up to the canvas", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-16", info)
  const scratch = createScratchProject("ui16_back")
  try {
    const takes = ["red", "teal"].map((color) => filed(scratch, color, "image", `color=c=${color}:size=640x360`).split("takes:\n")[1]).join("")
    const shot = (name: string) => `${name}:\n  kind: video\n  ${VIDEO_TOOL}:\n    prompt: "A pier in the light of <Dusk>."\n    duration_s: 6\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Harbor", "video", "testsrc2=size=640x360:rate=24")}${shot("Pier")}${shot("Quay")}Dusk:\n  kind: image\n  ${IMAGE_MODEL}:\n    prompt: "A harbor."\n  takes:\n${takes}film:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: "<Harbor>"\n            - clip: "<Pier>"\n            - clip: "<Quay>"\n`)
    runCozy(["place", "--grid", "--cols", "3"], scratch.projectDir)
    await page.goto(scratch.url)
    await waitForCanvasReady(page)
    await page.mouse.move(700, 700)
    await page.mouse.wheel(0, 90)
    await waitForCanvasReady(page)
    const canvas = await cards(page)

    // Canvas, Timeline, shot, and back twice: the Timeline's playhead, zoom and scroll, and the canvas's place.
    await opens(page, "film")
    await expect(back(page, "the canvas")).toBeVisible()
    const film = focus(page, "film")
    await film.getByRole("button", { name: "Zoom in timeline" }).click()
    await film.getByRole("button", { name: "Zoom in timeline" }).click()
    await film.locator('.tl-clip[data-name="Pier"]').click()
    await film.locator(".tl").press("ArrowRight")
    await film.locator(".tl").press("ArrowRight")
    await still(film.locator('.tl-clip[data-name="Pier"]'))
    const place = async () => ({
      wide: Math.round((await still(film.locator('.tl-clip[data-name="Pier"]'))).width),
      scrolled: await film.locator(".tl-scroll").evaluate((held) => Math.round(held.scrollLeft)),
      playhead: Math.round((await still(film.locator(".tl-playhead"))).x),
      picked: await film.locator(".tl-clip.on").evaluateAll((all) => all.map((one) => (one as HTMLElement).dataset.name)),
    })
    const was = await place()
    await shots.snap(page, "timeline_1440")
    await film.getByRole("button", { name: "Open", exact: true }).click()
    await expect(focus(page, "Pier")).toBeVisible()
    await expect(back(page, "film")).toBeVisible()
    await shots.snap(page, "shot_1440")
    await page.setViewportSize({ width: 1280, height: 720 })
    await shots.snap(page, "shot_1280")
    await page.setViewportSize({ width: 1440, height: 900 })
    await back(page, "film").click()
    await expect(film).toBeVisible()
    await expect.poll(place).toEqual(was)
    await back(page, "the canvas").click()
    await expect(film).toHaveCount(0)
    await waitForCanvasReady(page)
    expect(await cards(page)).toEqual(canvas)

    // The browser's own Back and Forward go the same ways, and a take that was picked is picked again.
    await opens(page, "Dusk")
    await focus(page, "Dusk").locator('.take[data-take="1"]').click()
    await focus(page, "Dusk").locator('.take[data-take="2"]').click()
    await expect(focus(page, "Dusk").locator('.take[data-take="2"]')).toHaveClass(/\bon\b/)
    await shots.snap(page, "picture_1440")
    await page.setViewportSize({ width: 1280, height: 720 })
    await shots.snap(page, "picture_1280")
    await page.setViewportSize({ width: 1440, height: 900 })
    await up(page).click()
    await expect(focus(page, "Dusk")).toHaveCount(0)
    await page.goBack()
    await expect(focus(page, "Dusk").locator('.take[data-take="2"]')).toHaveClass(/\bon\b/)
    // Alt and an arrow are the browser's: the page leaves them to it, and picks no other take.
    const taken = await page.evaluate(() => {
      const event = new KeyboardEvent("keydown", { key: "ArrowLeft", altKey: true, bubbles: true, cancelable: true })
      document.querySelector(".focus-viewport")!.dispatchEvent(event)
      return event.defaultPrevented
    })
    expect(taken).toBe(false)
    await expect(focus(page, "Dusk").locator('.take[data-take="2"]')).toHaveClass(/\bon\b/)

    // A draft that was being written is open again.
    await focus(page, "Dusk").getByRole("button", { name: "New Take" }).click()
    const words = focus(page, "Dusk").locator(".in-frame .mention-text")
    await words.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type("Fog over a quay.")
    await up(page).click()
    await expect(focus(page, "Dusk")).toHaveCount(0)
    await page.goBack()
    await expect(words).toHaveText("Fog over a quay.")
    await up(page).click()
    await waitForCanvasReady(page)

    // Not so if a take was made since: that's the newer thing to see.
    const rev = /rev: "?([\w-]+)"?/.exec(runCozy(["get", "Dusk"], scratch.projectDir))?.[1]
    runCozy(["apply", "-f", "-"], scratch.projectDir, `${filed(scratch, "Dusk", "image", "color=c=orange:size=640x360")}  rev: "${rev}"\n`)
    await expect.poll(() => (JSON.parse(runCozy(["get", "--json"], scratch.projectDir)).nodes as { name: string; latest: string }[]).find(({ name }) => name === "Dusk")?.latest).toMatch(/^3 /)
    await page.goBack()
    await expect(focus(page, "Dusk").locator('.take[data-take="3"]')).toBeVisible()
    await expect(words).toHaveCount(0)
    await up(page).click()

    // A box deleted meanwhile is passed over, by the button and by the browser's Back.
    await opens(page, "film")
    await film.locator('.tl-clip[data-name="Quay"]').dblclick()
    await expect(focus(page, "Quay")).toBeVisible()
    await focus(page, "Quay").locator(".focus-ref-row button").first().click()
    await expect(back(page, "Quay")).toBeVisible()
    runCozy(["delete", "Quay"], scratch.projectDir)
    await expect(back(page, "film")).toBeVisible()
    await page.goBack()
    await expect(film).toBeVisible()
    await expect(page).toHaveURL(/\/nodes\/film$/)
    await page.keyboard.press("Escape")
    await expect(film).toHaveCount(0)

    // Opened by its address, with nothing before it, Back leads to the canvas.
    const other = await page.context().newPage()
    await other.goto(`${scratch.url}/nodes/Dusk`)
    await back(other, "the canvas").click()
    await expect(focus(other, "Dusk")).toHaveCount(0)
    await waitForCanvasReady(other)
    // Gone back to, a box that's deleted by now leaves one on the canvas.
    runCozy(["delete", "Dusk"], scratch.projectDir)
    await other.goBack()
    await expect(other).toHaveURL(new RegExp(`${scratch.url}$`))
    await waitForCanvasReady(other)
    await other.close()
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
