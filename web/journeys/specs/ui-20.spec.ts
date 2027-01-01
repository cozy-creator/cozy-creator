import { expect, test } from "@playwright/test"
import { createScratchProject, PageHealthGuard, runCozy, StepScreenshots } from "../harness"

const at = (nth: number, place: string, where: string, more = {}) => ({ nth, place, where, ...more })

/** Pavo waits in a greenhouse, Inés brings a pot and lays it on the table; then she stands outside. */
const SCENE = {
  seconds: 15,
  places: { Greenhouse: { nth: 1, kind: "small_room", light: "morning" }, Field: { nth: 2, kind: "outdoors", light: "wind" } },
  people: { Pavo: { colour: "#3f6f8f", start: at(2, "Greenhouse", "behind", { of: "table", pose: "stands", facing: "us" }) }, "Inés": { colour: "#b5532f" } },
  things: { table: { kind: "table", start: at(1, "Greenhouse", "in the middle") }, pot: { kind: "pot", start: at(3, "Greenhouse", "held by", { of: "Inés" }) } },
  shots: {
    "She brings it": { nth: 1, place: "Greenhouse", seconds: 6, view: { shows: ["Pavo", "Inés"], size: "wide" }, does: [
      { do: "go", who: "Inés", to: { nth: 0, where: "in front of", of: "table", facing: "Pavo" }, story: "Inés comes in with the pot" },
      { do: "lay", who: "Inés", thing: "pot", to: { nth: 0, where: "on", of: "table" }, story: "She puts it on the table" },
    ] },
    "He looks": { nth: 2, place: "Greenhouse", seconds: 4, goes_on: true, view: { shows: ["Pavo"], size: "medium", from: "face" }, does: [{ do: "change", who: "Pavo", to: { nth: 0, facing: "pot" }, story: "Pavo looks at the pot" }] },
    Outside: { nth: 3, place: "Field", seconds: 5, view: { shows: ["Inés"], size: "wide" }, begins: { "Inés": at(4, "Field", "in the middle", { pose: "stands", facing: "us" }) } },
  },
}

test("UI-20: a Scene opened plays as a grey film over its cuts, with names, what happens, and the place from above", async ({ page }, info) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-20", info)
  const scratch = createScratchProject("ui20_scene")
  try {
    runCozy(["apply", "-f", "-"], scratch.projectDir, `greenhouse:\n  kind: scene\n  scene: ${JSON.stringify(SCENE)}\n`)
    await page.goto(`${scratch.url}/nodes/greenhouse`)
    const scene = page.locator(".scene-focus"), strip = scene.locator(".scene-shot"), video = scene.locator("video")
    await expect(strip).toHaveCount(3, { timeout: 20_000 })
    await expect(video).toBeVisible({ timeout: 60_000 })
    await expect(scene.locator(".scene-tag")).toHaveText(["Pavo"])
    await expect(scene.locator(".scene-plan")).toContainText("Greenhouse")
    await expect.poll(() => strip.locator("img").evaluateAll((all) => all.filter((one) => (one as HTMLImageElement).naturalWidth > 0).length), { timeout: 60_000 }).toBe(3)
    await shots.snap(page, "opened")

    await scene.getByRole("button", { name: "Play" }).click()
    const seen = await page.evaluate(async () => {
      const shots: string[] = [], stories: string[] = [], tags = new Set<string>()
      const add = (to: string[], one?: string | null) => { if (one && to.at(-1) !== one) to.push(one) }
      while (document.querySelector(".scene-play")?.getAttribute("aria-label") === "Pause") {
        await new Promise(requestAnimationFrame)
        add(shots, document.querySelector(".scene-shot[aria-current] .scene-shot-name")?.textContent)
        add(stories, document.querySelector(".scene-story")?.textContent)
        document.querySelectorAll(".scene-tag").forEach((tag) => tags.add(tag.textContent ?? ""))
      }
      return { shots, stories, tags: [...tags].sort() }
    })
    expect(seen).toEqual({ shots: ["She brings it", "He looks", "Outside"], stories: ["Inés comes in with the pot", "She puts it on the table", "Pavo looks at the pot"], tags: ["Inés", "Pavo"] })
    await expect(scene.locator("[aria-label=Playhead]")).toHaveText("0:15 / 0:15")
    await shots.snap(page, "ended")

    // Clicked in the middle of a shot, the film goes there, and the plan with it.
    await strip.nth(0).click()
    // The middle of a strip is a point of the screen, not of the clock.
    await expect(scene.locator("[aria-label=Playhead]")).toHaveText(/^0:0[23] \/ 0:15$/)
    await expect.poll(async () => (await scene.locator(".scene-tag").allTextContents()).sort()).toEqual(["Inés", "Pavo"])
    await shots.snap(page, "in-the-middle")

    // Each strip's still begins where the strip does.
    const off = await strip.evaluateAll((all) => all.map((one) => Math.abs(one.querySelector("img")!.getBoundingClientRect().top - one.getBoundingClientRect().top)))
    expect(Math.max(...off)).toBeLessThan(3)

    // Changed while it's open, as the assistant does it: the page follows.
    const rev = JSON.parse(runCozy(["get", "greenhouse", "--json"], scratch.projectDir)).nodes.greenhouse.rev as string
    runCozy(["apply", "-f", "-"], scratch.projectDir, `greenhouse:\n  kind: scene\n  rev: "${rev}"\n  scene: ${JSON.stringify({ ...SCENE, shots: { ...SCENE.shots, "He looks": null, Later: { ...SCENE.shots["He looks"], seconds: 7 } } }, (_, v) => v ?? undefined)}\n`)
    await expect(strip.nth(1)).toContainText("Later", { timeout: 20_000 })
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
