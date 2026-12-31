import { execFileSync } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import { expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, PageHealthGuard, runCozy, type ScratchProjectHandle, StepScreenshots } from "../harness"

const words = { Shot_1: "The ferry makes fast at the pier.", Shot_2: "The old man folds his net and looks up.", Shot_3: "They sit side by side on the harbour wall, behind them <boat> and <net>." }
const shot = (name: keyof typeof words) => `${name}:\n  kind: video\n  minimax-h3:\n    prompt: ${JSON.stringify(words[name])}\n    duration_s: 5\n`
const cut = (name: string, clips: string[]) => `${name}:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips.map((clip) => ({ clip: `<${clip}>` })))}\n`
const node = (scratch: ScratchProjectHandle, name: string) => JSON.parse(runCozy(["get", name, "--json"], scratch.projectDir)).nodes[name]
const clipsOf = (scratch: ScratchProjectHandle) => (node(scratch, "film")["cozy/edit"].timeline.tracks[0].clips as { clip: string }[]).map(({ clip }) => clip.replace(/[<>]/g, ""))
const size = (file: string) => execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames", "-of", "csv=p=0", file], { encoding: "utf8" }).trim()

async function opens(page: Page, scratch: ScratchProjectHandle, clips: string[]) {
  runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "boat", "video", "testsrc2=size=640x360:rate=24") + filed(scratch, "net", "video", "mandelbrot=size=640x360:rate=24") + shot("Shot_1") + shot("Shot_2") + shot("Shot_3") + cut("film", clips))
  await page.goto(`${scratch.url}/nodes/film`)
  await expect(page.locator(".tl-clip")).toHaveCount(clips.length, { timeout: 20_000 })
}

test("UI-13: a shot that isn't made yet shows the picture it begins on, and every other one its words", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-13-begins", info)
  const scratch = createScratchProject("ui13_begins")
  try {
    const begins = `Door:\n  kind: video\n  minimax-h3:\n    prompt: "<first-frame:pier> She turns to the door."\n    duration_s: 10\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "pier", "image", "testsrc2=size=640x360") + begins + shot("Shot_1") + cut("film", ["Door", "Shot_1"]))
    await page.goto(`${scratch.url}/nodes/film`)
    const picture = page.locator('.tl-clip[data-name="Door"] .tl-begins img')
    await expect.poll(() => picture.evaluate((img: HTMLImageElement) => img.naturalWidth), { timeout: 30_000 }).toBeGreaterThan(0)
    await expect(page.locator('.tl-clip[data-name="Door"]')).toContainText("She turns to the door.")
    await expect(page.locator('.tl-clip[data-name="Shot_1"] .tl-begins')).toHaveCount(0)
    await expect(page.locator('.tl-clip[data-name="Shot_1"]')).toContainText(words.Shot_1)
    await shots.snap(page, "begins")
    // Zoomed out till its clip is narrow, the picture stays within it.
    const wide = async (what: string) => (await page.locator(`.tl-clip[data-name="Door"]${what}`).boundingBox())!.width
    for (let n = 0; n < 8 && (await wide("")) >= 56; n++) await page.getByRole("button", { name: "Zoom out timeline" }).click()
    await expect.poll(() => wide("")).toBeLessThan(56)
    expect(await wide(" .tl-begins")).toBeLessThanOrEqual(await wide(""))
    await shots.snap(page, "begins_narrow")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

for (const [width, height] of [[1440, 900], [1280, 720]]) {
  test.describe(`at ${width} x ${height}`, () => {
    test.use({ viewport: { width, height } })

    test(`UI-13: a Timeline renders the shots it lacks, all or one, and their words are written on the film (${width})`, async ({ page }, info) => {
      const health = new PageHealthGuard(page)
      const shots = new StepScreenshots(`ui-13-shots-${width}`, info)
      const scratch = createScratchProject(`ui13_shots_${width}`)
      try {
        // What's rendered is caught here: no runner makes a shot. A machine is there, else the page asks for one first.
        const asked: string[] = []
        await page.route("**/v1/projects/*/runs", async (route) => {
          if (route.request().method() !== "POST") return route.fallback()
          const body = route.request().postDataJSON() as { names: string[]; on: string[] }
          if (body.on?.includes("local")) return route.fallback()
          asked.push(...body.names)
          return route.fulfill({ json: { id: "ask", path: "", added: 1, queued: [] } })
        })
        await opens(page, scratch, ["Shot_1", "boat", "Shot_2", "Shot_3"])
        const render = page.getByRole("button", { name: "Render all", exact: true })
        const at = await render.boundingBox()
        await expect(page.locator(".tl-film-actions .render-time")).toHaveText(/^3 shots/)
        await expect(page.locator(".tl-clip.planned").first()).toContainText(words.Shot_1)
        await shots.snap(page, "missing")

        // The clips a shot's words mention stand together under them, clear of the shape.
        await page.locator('.tl-clip[data-name="Shot_3"]').click()
        const strips = page.getByRole("region", { name: "Shot_3 isn't made yet" }).locator(".clip-range")
        await expect(strips).toHaveCount(2)
        const [above, below, shape] = await Promise.all([strips.first(), strips.last(), page.locator(".tl-shape")].map(async (one) => (await one.boundingBox())!))
        expect(below.y - above.y - above.height, "one right under the other").toBeLessThan(20)
        expect(below.y + below.height).toBeLessThan(shape.y)
        await shots.snap(page, "mentions")

        // One of them, from where the film would show it. Its words are written there and are its box's own.
        await page.locator('.tl-clip[data-name="Shot_2"]').click()
        const sheet = page.getByRole("region", { name: "Shot_2 isn't made yet" })
        await expect(sheet.locator("[contenteditable]")).toContainText(words.Shot_2)
        await sheet.locator("[contenteditable]").click()
        await page.keyboard.press("ControlOrMeta+End")
        await page.keyboard.type(" Gulls cry.")
        await expect.poll(() => JSON.stringify(node(scratch, "Shot_2"))).toContain("looks up. Gulls cry.")
        await expect(page.locator('.tl-clip[data-name="Shot_2"]')).toContainText("Gulls cry.")
        expect(clipsOf(scratch), "typing moves nothing on the timeline").toEqual(["Shot_1", "boat", "Shot_2", "Shot_3"])
        await shots.snap(page, "typed")
        await sheet.getByRole("button", { name: "Render this shot" }).dblclick()
        await expect.poll(() => asked).toEqual(["Shot_2"])
        await page.reload()
        await expect(page.locator(".tl-clip")).toHaveCount(4)
        asked.length = 0
        await render.dblclick()
        await expect.poll(() => [...asked].sort()).toEqual(["Shot_1", "Shot_2", "Shot_3"])
        expect(await render.boundingBox(), "Render stays where it is").toEqual(at)
        health.assertClean("at the end")
      } finally {
        await page.unrouteAll({ behavior: "ignoreErrors" })
        await page.close()
        scratch.cleanup()
      }
    })

    test(`UI-13: a film is exported in the size asked for, says what it lacks, and its earlier cuts can be the film again (${width})`, async ({ page }, info) => {
      const health = new PageHealthGuard(page)
      const shots = new StepScreenshots(`ui-13-film-${width}`, info)
      const scratch = createScratchProject(`ui13_film_${width}`)
      try {
        await opens(page, scratch, ["boat", "Shot_1", "net"])
        const panel = page.getByRole("group", { name: "Export" })
        const open = () => page.locator(".tl-export-at").getByRole("button", { name: "Export", exact: true }).first().click()
        const saved = async (label: RegExp, meanwhile = async () => {}) => {
          const coming = page.waitForEvent("download", { timeout: 60_000 })
          await panel.getByRole("button", { name: label }).click()
          await meanwhile()
          const file = path.join(scratch.supportDir, "saved.mp4")
          await (await coming).saveAs(file)
          return size(file)
        }
        await open()
        await expect(panel.getByRole("note")).toContainText("Shot_1 isn't made yet")
        await shots.snap(page, "lacks_a_shot")
        expect(await saved(/^Export without Shot_1$/)).toBe("640,360,240")
        // Exported while its size is still being saved, and the ask is on its way for longer than the page waits before it joins a changed cut itself.
        let pressed = () => {}
        const isPressed = new Promise<void>((done) => (pressed = done))
        await page.route("**/v1/projects/*/assets/film", async (route) => {
          if (route.request().method() === "PATCH") await isPressed
          return route.fallback()
        })
        let asks = 0
        await page.route("**/v1/projects/*/runs", async (route) => {
          if (route.request().method() === "POST" && ++asks === 1) await page.waitForTimeout(3_000)
          return route.fallback()
        })
        await panel.getByLabel("Resolution").selectOption({ label: "720p" })
        const shut = async () => {
          pressed()
          await panel.getByRole("button", { name: "Close" }).click()
          await expect(panel).toHaveCount(0)
        }
        expect(await saved(/^Export without Shot_1$/, shut), "it goes on with its panel shut").toBe("1280,720,240")
        expect(node(scratch, "film")["cozy/edit"].resolution).toBe("720p")
        // The page joins a changed timeline by itself as well: not the cut that an export has joined.
        await expect.poll(() => node(scratch, "film").takes[0].number).toBe(2)
        await page.waitForTimeout(2_000)
        const cuts = JSON.parse(runCozy(["get", "film", "--takes", "--json"], scratch.projectDir)).nodes.film.takes
        expect(cuts.map(({ width }: { width: number }) => width), "one cut for each size").toEqual([640, 1280])
        await page.unroute("**/v1/projects/*/assets/film")
        await page.unroute("**/v1/projects/*/runs")

        // Clip tools are a picked clip's. Taken out and brought back by Undo.
        await expect(page.getByRole("button", { name: "Delete clip" })).toHaveCount(0)
        await page.locator('.tl-clip[data-name="Shot_1"]').click()
        await page.getByRole("button", { name: "Delete clip" }).click()
        await expect.poll(() => clipsOf(scratch)).toEqual(["boat", "net"])
        await page.locator(".history").getByRole("button", { name: "Undo", exact: true }).click()
        await expect.poll(() => clipsOf(scratch)).toEqual(["boat", "Shot_1", "net"])
        await page.locator('.tl-clip[data-name="net"]').click()
        await page.keyboard.press("Delete")
        await expect.poll(() => clipsOf(scratch)).toEqual(["boat", "Shot_1"])

        // From a folder of this computer.
        const cdp = await page.context().newCDPSession(page)
        const mine = path.join(scratch.supportDir, "mine.mp4")
        fs.copyFileSync(path.join(scratch.supportDir, "net.mp4"), mine)
        await expect(page.locator(".tl-clip")).toHaveCount(2)
        // Behind the last clip, which still slides into its place.
        const { x, y } = await page.locator(".tl-scroll").evaluate((track) => { const at = track.getBoundingClientRect(); return { x: at.right - 60, y: at.bottom - 50 } })
        for (const type of ["dragEnter", "dragOver", "drop"] as const)
          await cdp.send("Input.dispatchDragEvent", { type, x, y, data: { items: [], files: [mine], dragOperationsMask: 1 } })
        await expect.poll(() => clipsOf(scratch), { timeout: 30_000 }).toEqual(["boat", "Shot_1", "mine"])
        await page.locator(".history").getByRole("button", { name: "Undo", exact: true }).click()
        await expect.poll(() => clipsOf(scratch)).toEqual(["boat", "Shot_1"])

        // Full screen has its play and leaves again.
        await page.getByRole("button", { name: "Full screen" }).click()
        await expect(page.locator(".focus-viewer[data-full] .tl-transport")).toBeVisible()
        await shots.snap(page, "full_screen")
        await page.keyboard.press("Escape")
        await expect(page.locator(".tl-bar .tl-transport")).toBeVisible()

        // An earlier cut is looked at, and is the film again.
        await page.getByRole("tab", { name: "Cuts" }).click()
        await page.locator('.tl-cuts .take[data-take="1"]').click()
        await expect(page.locator(".tl-clip")).toHaveCount(3)
        await expect(page.locator(".tl-older")).toContainText("Cut 1")
        expect(clipsOf(scratch), "looking changes nothing").toEqual(["boat", "Shot_1"])
        await shots.snap(page, "an_earlier_cut")
        await page.getByRole("button", { name: "Make it the film" }).click()
        await expect.poll(() => [clipsOf(scratch).join(), node(scratch, "film")["cozy/edit"].resolution ?? null]).toEqual(["boat,Shot_1,net", null])
        await expect(page.locator(".tl-older")).toHaveCount(0)
        await page.locator(".history").getByRole("button", { name: "Undo", exact: true }).click()
        await expect.poll(() => [clipsOf(scratch).join(), node(scratch, "film")["cozy/edit"].resolution ?? null], { message: "one Undo takes all of it back" }).toEqual(["boat,Shot_1", "720p"])

        // It's that very cut: a clip whose box shows another take by now keeps the one it was cut with.
        runCozy(["apply", "-f", "-"], scratch.projectDir, `boat:\n  kind: video\n  rev: "${node(scratch, "boat").rev}"\n  approved: 2\n  takes:\n    - number: 1\n    - file: ${path.join(scratch.supportDir, "net.mp4")}\n`)
        await expect.poll(() => node(scratch, "boat").approved).toBe(2)
        await page.locator('.tl-cuts .take[data-take="1"]').click()
        await page.getByRole("button", { name: "Make it the film" }).click()
        await expect.poll(() => clipsOf(scratch).join()).toBe("boat.1,Shot_1,net")
        await expect(page.locator(".tl-older")).toHaveCount(0)
        health.assertClean("at the end")
      } finally {
        await page.close()
        scratch.cleanup()
      }
    })
  })
}

test("UI-13: a shot's words written on the Timeline stand in its open draft, and in no other", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-13-drafts", info)
  const scratch = createScratchProject("ui13_drafts")
  try {
    const box = page.locator("section.focus-viewport")
    const prompt = box.locator('[contenteditable][data-field="prompt"]')
    const draft = (number: number) => box.locator(`[data-take-draft][data-draft-number="${number}"]`)
    const second = "The old man waves from the quay."
    await opens(page, scratch, ["Shot_1", "boat", "Shot_2"])
    await page.goto(`${scratch.url}/nodes/Shot_2`)
    await expect(prompt).toHaveText(words.Shot_2, { timeout: 20_000 })
    await box.getByRole("button", { name: "New Take" }).click()
    await prompt.click()
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type(second)
    await expect.poll(() => JSON.stringify(node(scratch, "Shot_2"))).toContain(second)
    await expect(draft(2)).toHaveAttribute("aria-pressed", "true")

    await page.goto(`${scratch.url}/nodes/film`)
    await page.locator('.tl-clip[data-name="Shot_2"]').click()
    const sheet = page.getByRole("region", { name: "Shot_2 isn't made yet" }).locator("[contenteditable]")
    await expect(sheet).toHaveText(second)
    await sheet.click()
    await page.keyboard.press("ControlOrMeta+End")
    await page.keyboard.type(" Gulls cry.")
    await expect.poll(() => JSON.stringify(node(scratch, "Shot_2"))).toContain(`${second} Gulls cry.`)
    await shots.snap(page, "typed")

    await page.locator(".tl-picked").getByRole("button", { name: "Open", exact: true }).click()
    await expect(prompt).toHaveText(`${second} Gulls cry.`)
    await expect(draft(2)).toHaveAttribute("aria-pressed", "true")
    await expect(draft(1)).toHaveAttribute("aria-pressed", "false")
    await page.locator(".history").getByRole("button", { name: "Undo", exact: true }).click()
    await expect(prompt).toHaveText(second)
    await draft(1).click()
    await expect(prompt).toHaveText(words.Shot_2)
    await page.reload()
    await expect(prompt).toHaveText(words.Shot_2)
    await draft(2).click()
    await expect(prompt).toHaveText(second)
    await shots.snap(page, "both")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})
