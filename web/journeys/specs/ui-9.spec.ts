import { type Browser, expect, type Page, test } from "@playwright/test"
import { createScratchProject, filed, IMAGE_MODEL, PageHealthGuard, readInspection, runCozy, type ScratchProjectHandle, StepScreenshots, waitForCanvasReady } from "../harness"

const names = (page: Page) => readInspection(page, (insp) => insp.names())
const point = async (page: Page, part: "body" | "more") => {
  const at = part === "more" ? await readInspection(page, (insp) => insp.pointFor("lamp", "more")) : await readInspection(page, (insp) => insp.pointFor("lamp", "body"))
  if (!at) throw new Error(`the lamp shows no ${part}`)
  return at
}
const menu = (page: Page) => page.getByRole("menu", { name: "lamp's menu" })
/** What the project says of a box, but its takes and its revision, which any take moves. */
const said = (scratch: ScratchProjectHandle, name: string) => {
  const { takes: _, rev: __, ...rest } = Object.values(JSON.parse(runCozy(["get", name, "--json"], scratch.projectDir)).nodes)[0] as Record<string, unknown>
  return JSON.stringify(rest)
}

async function opens(page: Page, scratch: ScratchProjectHandle) {
  const lamp = filed(scratch, "lamp", "image", "testsrc2=size=512x384").replace("  takes:", `  ${IMAGE_MODEL}:\n    prompt: "A brass lamp"\n  takes:`)
  runCozy(["apply", "-f", "-"], scratch.projectDir, lamp + filed(scratch, "harbour", "video", "testsrc2=size=640x360:rate=24"))
  await page.goto(scratch.url)
  await waitForCanvasReady(page)
  await expect.poll(async () => (await names(page)).length).toBe(2)
}

test("UI-9: the menu shows kinds of boxes, and a finished take has its own buttons that leave its box as it is", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-9", info)
  const scratch = createScratchProject("ui9_takes")
  try {
    await opens(page, scratch)
    const kinds = page.locator("aside.tools li[data-entry]")
    const labels = await kinds.allTextContents()
    expect(labels.filter((label) => label !== "Audio")).toEqual(["Image", "Video", "Character", "Chat", "Text", "Timeline"])
    await shots.snap(page, "kinds_only")

    // The mark is there only where someone looks, and opens the menu a right click opens.
    expect(await readInspection(page, (insp) => insp.pointFor("lamp", "more"))).toBeNull()
    const body = await point(page, "body")
    await page.mouse.move(body.x, body.y, { steps: 4 })
    await expect.poll(() => readInspection(page, (insp) => Boolean(insp.pointFor("lamp", "more")))).toBe(true)
    const more = await point(page, "more")
    await page.mouse.move(more.x, more.y, { steps: 4 })
    await shots.snap(page, "under_the_pointer")
    await page.mouse.click(more.x, more.y)
    await expect(menu(page).getByRole("menuitem").first()).toBeFocused()
    const items = await menu(page).getByRole("menuitem").allTextContents()
    expect(items.slice(0, 3)).toEqual(["Remove background", "Upscale", "Caption"])
    await shots.snap(page, "the_menu")
    await page.keyboard.press("Escape")
    await expect(menu(page)).toBeHidden()

    // By the keys alone: the box is selected, the menu opens, its first button asks for the rest.
    await page.locator(".canvas-root").focus()
    await page.keyboard.press("Shift+F10")
    await expect(menu(page)).toBeVisible()
    const before = said(scratch, "lamp")
    await page.keyboard.press("Enter")
    const panel = page.getByRole("dialog", { name: "Remove background: lamp v1" })
    await expect(panel).toBeVisible()
    await expect(panel.getByRole("combobox", { name: "Background" }).locator("option:checked")).toHaveText("Transparent")
    await expect(panel.getByRole("button", { name: /^Reset/ })).toHaveCount(0)
    await shots.snap(page, "remove_background")
    const asked = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"))
    await panel.getByRole("button", { name: "Render" }).click()
    const sent = (await asked).postDataJSON()
    expect(sent).toMatchObject({ names: ["lamp"], with: { fields: { image: "<self.1>", output_mode: "rgba" } } })
    expect(sent.with.tool).toMatch(/birefnet/)
    await expect(panel).toBeHidden()
    await page.waitForTimeout(1_000)
    expect(said(scratch, "lamp"), "the box as it was").toBe(before)
    await shots.snap(page, "asked")

    // Something else than the picture itself is a box beside it, rendered at once. As it renders, Delete takes it away.
    const lamp = await point(page, "body")
    await page.mouse.click(lamp.x, lamp.y, { button: "right" })
    const turned = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"))
    await menu(page).getByRole("menuitem", { name: "Orbit" }).click()
    await expect.poll(async () => (await names(page)).length).toBe(3)
    const made = (await names(page)).find((name) => !["lamp", "harbour"].includes(name))!
    expect(made).toMatch(/lamp.orbit/i)
    expect((await turned).postDataJSON().names).toEqual([made])
    await expect.poll(() => said(scratch, made)).toContain("lamp.1")
    await shots.snap(page, "orbit_beside")
    // The page goes to the new box, a moment later.
    await page.getByRole("button", { name: "Back to canvas" }).click()
    await waitForCanvasReady(page)
    await shots.snap(page, "orbit_on_the_canvas")
    const beside = await readInspection(page, (insp) => insp.pointFor("lamp_orbit", "body"))
    await page.mouse.click(beside!.x, beside!.y)
    await page.keyboard.press("Delete")
    await expect.poll(async () => (await names(page)).length).toBe(2)

    // A kind let go on a box is a box of its own.
    const from = (await page.locator('aside.tools li[data-entry="image"]').boundingBox())!
    const to = await point(page, "body")
    await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2)
    await page.mouse.down()
    await page.mouse.move(to.x, to.y, { steps: 12 })
    await page.mouse.up()
    await expect.poll(async () => (await names(page)).length).toBe(3)
    await page.keyboard.press("Escape")
    expect(said(scratch, "lamp")).toBe(before)
    await shots.snap(page, "a_kind_dropped_on_a_box")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: an upscale asks for its size alone and stands beside its take, not among the takes", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-9-upscale", info)
  const scratch = createScratchProject("ui9_upscale")
  try {
    await opens(page, scratch)
    const body = await point(page, "body")
    await page.mouse.dblclick(body.x, body.y)
    const focus = page.locator('section.focus-viewport[data-focused-asset="lamp"]')
    await expect(focus).toBeVisible()
    const sign = focus.locator(".here-side .upscale-sign")
    await expect(sign, "a take without one shows nothing of it").toHaveCount(0)
    await focus.getByRole("button", { name: "What can be done with this take" }).click()
    await page.getByRole("menuitem", { name: "Upscale" }).click()
    const panel = page.getByRole("dialog", { name: "Upscale: lamp v1" })
    await expect(panel).toBeVisible()
    // The box's own model goes as far as 2K: that's said, with nothing to choose.
    await expect(panel).toContainText("lamp v1 to 2K")
    await expect(panel.locator("input, select, [contenteditable]")).toHaveCount(0)
    await shots.snap(page, "size_alone")
    const asked = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"))
    await panel.getByRole("button", { name: "Render" }).click()
    const { with: made } = (await asked).postDataJSON()
    expect(made.of, "its take, by its id").toBeTruthy()
    await expect(sign).toHaveText("Upscaling")
    await expect(focus.locator(".take")).toHaveCount(1)
    await sign.click()
    const sizes = page.getByRole("menu", { name: "Sizes of lamp v1" })
    await expect(sizes.getByRole("menuitem", { name: "Original" })).toHaveAttribute("aria-current", "true")
    await page.waitForTimeout(400)
    await shots.snap(page, "on_its_way")
    await sizes.getByRole("menuitem", { name: "Cancel this upscale" }).click()
    await expect(sign).toHaveCount(0)
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: with no machine, an upscale and a removed background each go to a new rental at its price an hour", async ({ page }, info) => {
  const shots = new StepScreenshots("ui-9-new-rental", info)
  const scratch = createScratchProject("ui9_new_rental")
  try {
    // Signed in, no machine and one card for rent are the browser's alone: nothing asked here reaches Calcifer, so nothing is rented.
    const width = { accelerator_count: 1, price_usd_micros_per_hour: 790_000, container_disk_gb: 100, expected_price: { hours: 1, download_gb: 0, gpu_usd_micros: 790_000, disk_usd_micros: 0, download_usd_micros: 0, total_usd_micros: 790_000 } }
    const card = { name: "rtx-5090", accelerator_model: "RTX 5090", base_worker_profile: "cuda", compute_capability: "12.0", vram_gb: 32, widths: [width] }
    const line = "This computer has no GPU. On a rented RTX 5090 at $0.79/h, about 40 s a render."
    const asked: { route: string; body: Record<string, unknown> }[] = []
    await page.addInitScript(() => {
      const own = window.fetch
      window.fetch = async (...asked) => {
        const answer = await own(...asked)
        if (!answer.ok || new URL(answer.url).pathname !== "/v1/status") return answer
        return new Response(JSON.stringify({ ...(await answer.json()), signed_in: true, local_usable: false }), answer)
      }
    })
    await page.route(/\/v1\/machines(\?.*)?$/, (route) => (route.request().method() === "GET" ? route.fulfill({ json: { machines: [], hubs: [], unanswered: [], signed_out: [], rentals: { count: 0, usd_micros_per_hour: 0 } } }) : route.abort()))
    await page.route("**/v1/rental-skus*", (route) => route.fulfill({ json: { rental_skus: [card] } }))
    const caught = (name: string, answer: unknown) =>
      page.route(`**/v1/projects/*/${name}`, (route) => {
        if (route.request().method() !== "POST") return route.fallback()
        asked.push({ route: name, body: route.request().postDataJSON() })
        return route.fulfill({ json: answer })
      })
    await caught("render-quotes", { sku: "rtx-5090", quote: { usd_micros_per_hour: 790_000, disk_gb: 100, expected_hours: 1, expected_download_gb: 0, expected_total_usd_micros: 790_000, agreed: { usd_micros_per_hour: 790_000 } } })
    await caught("fit", { tools: [], estimates: [{ name: "lamp", machine: "local", card: "", run_ms: null, basis: "none", faster: { run_ms: 40_000, line } }] })
    await caught("runs", { id: "ask", path: "", added: 1, queued: [] })
    await opens(page, scratch)
    const before = said(scratch, "lamp")
    await page.goto(`${scratch.url}/nodes/lamp`)
    const focus = page.locator('section.focus-viewport[data-focused-asset="lamp"]')
    await expect(focus).toBeVisible()
    for (const action of ["Upscale", "Remove background"]) {
      await focus.getByRole("button", { name: "What can be done with this take" }).click()
      await page.getByRole("menuitem", { name: action }).click()
      await page.getByRole("dialog", { name: `${action}: lamp v1` }).getByRole("button", { name: "Render" }).click()
      const rental = page.getByRole("button", { name: "Render on a new rental" })
      await expect(page).toHaveURL(/\/machines$/)
      await page.goBack()
      await rental.click()
      const notice = page.getByRole("group", { name: "Render on a new rental" })
      await expect(notice).toContainText(line)
      asked.length = 0
      await notice.getByRole("combobox", { name: "New rental" }).selectOption("new:rtx-5090")
      const agree = notice.getByRole("button", { name: /^Render on a new .*5090 at \$0\.79\/h$/ })
      await expect(agree).toBeEnabled()
      await expect(agree, "its price is in sight without scrolling").toBeInViewport({ ratio: 1 })
      await shots.snap(page, action === "Upscale" ? "upscale" : "remove_background")
      await agree.click()
      await expect.poll(() => asked.map(({ route }) => route).filter((route) => route !== "fit")).toEqual(["render-quotes", "runs"])
      const [quote, run] = asked.filter(({ route }) => route !== "fit").map(({ body }) => body)
      expect(quote).toMatchObject({ names: ["lamp"], on: ["new:rtx-5090"], with: run.with })
      expect(run).toMatchObject({ names: ["lamp"], on: ["new:rtx-5090"], agreed: { usd_micros_per_hour: 790_000 } })
      expect(Boolean((run.with as { of?: string }).of), "an upscale names its take").toBe(action === "Upscale")
      await expect(notice).toBeHidden()
    }
    expect(said(scratch, "lamp"), "the box stays as it is").toBe(before)
  } finally {
    await page.unrouteAll({ behavior: "ignoreErrors" })
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: a take says why its upscale failed, in its list of sizes", async ({ page }, info) => {
  const shots = new StepScreenshots("ui-9-upscale-failed", info)
  const scratch = createScratchProject("ui9_upscale_failed")
  try {
    // No runner upscales anything, so what Calcifer would say of a failed one is put on what it answers.
    const failed = { id: "project-0123456789abcdef0123456789abcdef", run: 7, error: { kind: "capacity", code: "out_of_memory", message: "The GPU ran out of memory while it upscaled this picture to 4 megapixels." } }
    await page.addInitScript((failed) => {
      const marked = (value: unknown): unknown => {
        if (Array.isArray(value)) return value.map(marked)
        if (!value || typeof value !== "object") return value
        const held = Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, marked(inner)])) as Record<string, unknown>
        if (held.name === "lamp" && Array.isArray(held.prefixes)) held.prefixes = held.prefixes.map((take) => ({ ...(take as object), upscale_failed: failed }))
        return held
      }
      const own = window.fetch
      window.fetch = async (...asked) => {
        const answer = await own(...asked)
        if (!answer.ok || !answer.url.includes("/v1/projects/") || !answer.headers.get("Content-Type")?.includes("application/json")) return answer
        const body = await answer.text()
        return new Response(body.includes('"prefixes"') ? JSON.stringify(marked(JSON.parse(body))) : body || null, answer)
      }
    }, failed)
    await opens(page, scratch)
    await page.goto(`${scratch.url}/nodes/lamp`)
    const sign = page.locator(".here-side .upscale-sign")
    await expect(sign).toHaveText("Upscale failed")
    await expect(sign, "on its tile, there without a pointer on it").toBeInViewport({ ratio: 1 })
    await sign.click()
    const sizes = page.getByRole("menu", { name: "Sizes of lamp v1" })
    await expect(sizes).toContainText("ran out of memory")
    await expect(sizes.getByRole("menuitem", { name: "Retry" })).toBeVisible()
    const fits = await sizes.evaluate((menu) => [...menu.querySelectorAll("span, button")].every((el) => el.scrollWidth <= el.clientWidth + 1))
    expect(fits, "every line is whole").toBe(true)
    await page.waitForTimeout(400)
    await shots.snap(page, "failed")
    await expect(page.locator(".failed-take-panel"), "the take itself didn't fail").toHaveCount(0)
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: in Focus a part of a clip is picked on the clip and made anew", async ({ page }, info) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-9-focus", info)
  const scratch = createScratchProject("ui9_focus")
  try {
    await opens(page, scratch)
    const at = (await readInspection(page, (insp) => insp.pointFor("harbour", "body")))!
    await page.mouse.dblclick(at.x, at.y)
    const focus = page.locator('section.focus-viewport[data-focused-asset="harbour"]')
    await expect(focus).toBeVisible()
    const more = focus.getByRole("button", { name: "What can be done with this take" })
    await expect(more).toBeVisible()
    await shots.snap(page, "focus")
    await more.click()
    await page.getByRole("menuitem", { name: "Retake" }).click()
    const panel = page.getByRole("dialog", { name: "Retake: harbour v1" })
    await expect(panel).toBeVisible()
    await panel.getByRole("slider", { name: /in$/ }).focus()
    for (let i = 0; i < 24; i++) await page.keyboard.press("ArrowRight")
    const words = panel.locator("[contenteditable]").first()
    await words.click()
    // Nothing typed yet: Undo is the words' alone, and the box's own last change stays.
    const before = said(scratch, "harbour")
    await page.keyboard.press("ControlOrMeta+z")
    await page.keyboard.type("The lantern goes out")
    // A click outside, and Escape: what was typed and picked is there again as it's opened again.
    for (const leave of [() => focus.locator(".focus-heading .focus-title").click({ position: { x: 2, y: 2 } }), () => page.keyboard.press("Escape")]) {
      await leave()
      await expect(panel).toBeHidden()
      await expect(focus).toBeVisible()
      await more.click()
      await page.getByRole("menuitem", { name: "Retake" }).click()
      await expect(words).toHaveText("The lantern goes out")
    }
    await words.click()
    await page.keyboard.press("End")
    // It takes no word of the box's model.
    await page.keyboard.type(" <")
    await expect(page.locator(".name-menu [role=option]").first()).toBeVisible()
    expect((await page.locator(".name-menu [role=option]").allTextContents()).filter((name) => /^<?(motion|edit|style|swap):/i.test(name))).toEqual([])
    // Escape is the list's, and a click on a name is no click outside.
    await page.keyboard.press("Escape")
    await expect(page.locator(".name-menu")).toBeHidden()
    await expect(panel).toBeVisible()
    await page.keyboard.press("Backspace")
    await page.keyboard.type("<la")
    await page.locator(".name-menu [role=option]").filter({ hasText: /lamp/i }).first().click()
    await expect(panel).toBeVisible()
    await expect(words).toContainText(/lamp/i)
    expect(said(scratch, "harbour")).toBe(before)
    await shots.snap(page, "retake")
    const asked = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"))
    await page.keyboard.press("ControlOrMeta+Enter")
    const { with: made } = (await asked).postDataJSON()
    expect(made).toMatchObject({ tool: expect.stringMatching(/minimax-h3\/retake/), fields: { video: "<self.1>", start_s: 1, prompt: expect.stringMatching(/^The lantern goes out <lamp>\s*$/i) } })
    await page.waitForTimeout(1_000)
    expect(said(scratch, "harbour")).not.toContain("lantern")
    await shots.snap(page, "asked")
    health.assertClean("at the end")
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: the time beside Render names a length only where the prompt still chooses one", async ({ page }) => {
  const scratch = createScratchProject("ui9_time")
  try {
    const box = (name: string, words: string) => `${name}:\n  kind: video\n  minimax-h3:\n    prompt: ${JSON.stringify(words)}\n`
    runCozy(["apply", "-f", "-"], scratch.projectDir, filed(scratch, "harbour", "video", "testsrc2=size=640x360:rate=24") + box("quay", "A quay at noon.") + box("rain", "<Edit:harbour> in the rain"))
    // Nothing is timed on a runner: the time is given, the words beside it are the page's.
    await page.route("**/fit", async (route) => {
      const { names } = route.request().postDataJSON() as { names: string[] }
      await route.fulfill({ json: { tools: [], estimates: names.map((name) => ({ name, machine: "local", card: "", run_ms: 120_000, basis: "measured" })) } })
    })
    for (const [name, says] of [["quay", /^about 2 min for \d+ s$/], ["rain", /^about 2 min$/]] as const) {
      await page.goto(`${scratch.url}/nodes/${name}`)
      await expect(page.locator(".focus-viewport .render-time")).toHaveText(says)
    }
  } finally {
    await page.close()
    scratch.cleanup()
  }
})

test("UI-9: a finger gets the same menu by selecting the box", async ({ browser, baseURL }: { browser: Browser; baseURL?: string }, info) => {
  const context = await browser.newContext({ baseURL, hasTouch: true, viewport: { width: 1024, height: 768 } })
  const page = await context.newPage()
  const shots = new StepScreenshots("ui-9-touch", info)
  const scratch = createScratchProject("ui9_touch")
  try {
    await opens(page, scratch)
    const body = await point(page, "body")
    await page.touchscreen.tap(body.x, body.y)
    await expect.poll(() => readInspection(page, (insp) => Boolean(insp.pointFor("lamp", "more")))).toBe(true)
    await page.waitForTimeout(600)
    const more = await point(page, "more")
    await page.touchscreen.tap(more.x, more.y)
    await expect(menu(page)).toBeVisible()
    await page.waitForTimeout(400)
    await shots.snap(page, "touch")
    // And the panel, by finger alone.
    await menu(page).getByRole("menuitem", { name: "Remove background" }).tap()
    const panel = page.getByRole("dialog", { name: "Remove background: lamp v1" })
    await expect(panel).toBeVisible()
    await page.waitForTimeout(400)
    await shots.snap(page, "touch_panel")
    const asked = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"))
    await panel.getByRole("button", { name: "Render" }).tap()
    expect((await asked).postDataJSON()).toMatchObject({ names: ["lamp"], with: { fields: { image: "<self.1>" } } })
    await expect(panel).toBeHidden()
  } finally {
    await context.close()
    scratch.cleanup()
  }
})
