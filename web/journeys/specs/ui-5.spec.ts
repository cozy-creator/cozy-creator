import { expect, type Locator, test } from "@playwright/test"
import { execFile } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import zlib from "node:zlib"
import {
  createScratchProject,
  PageHealthGuard,
  readInspection,
  runCozy,
  StepScreenshots,
  waitForCanvasReady,
} from "../harness"

interface InspectionResources {
  textures: number
  totalCards: number
  loadedCards: number
  decodedBytes?: number
  graphics: { backend: string; state: string } | null
}

interface LiveInspection {
  resources(): InspectionResources
}

function crc32(buf: Buffer): number {
  let c = 0xffffffff
  for (let i = 0; i < buf.length; i += 1) {
    c ^= buf[i]
    for (let k = 0; k < 8; k += 1) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1))
    }
  }
  return (c ^ 0xffffffff) >>> 0
}

function pngChunk(type: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(type, "ascii")
  const len = Buffer.alloc(4)
  len.writeUInt32BE(data.length, 0)
  const crcBuf = Buffer.alloc(4)
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0)
  return Buffer.concat([len, typeBuf, data, crcBuf])
}

/** Generate a valid non-blank 32x32 RGB PNG so the PixiJS stage actually uploads >= 1 GPU/canvas texture. */
function makeTestPng(width = 32, height = 32): Buffer {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8 // bit depth
  ihdr[9] = 2 // color type: RGB
  ihdr[10] = 0
  ihdr[11] = 0
  ihdr[12] = 0
  const stride = 1 + width * 3
  const raw = Buffer.alloc(stride * height)
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * stride
    raw[rowStart] = 0 // filter: None
    for (let x = 0; x < width; x += 1) {
      const idx = rowStart + 1 + x * 3
      raw[idx] = (x * 8) & 0xff
      raw[idx + 1] = (y * 8) & 0xff
      raw[idx + 2] = ((x ^ y) * 7) & 0xff
    }
  }
  const idat = zlib.deflateSync(raw)
  return Buffer.concat([
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ])
}

test("UI-5: Machines Drawer Telemetry Stability, Library Pages, Vault Lock/Unlock Texture Cleanup & NoteList", async ({
  page,
}, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_ux")

  try {
    // Seed one text node AND one real binary PNG image node so the unlocked canvas holds real
    // loaded PixiJS texture(s) before locking (proving positive pre-lock texture count -> 0 disposal).
    const pngPath = path.join(proj.supportDir, "ui5_texture.png")
    fs.writeFileSync(pngPath, makeTestPng(32, 32))
    runCozy(
      ["apply", "-f", "-"],
      proj.projectDir,
      `note_a:\n  kind: text\n  text: "Vault texture cleanup check"\npic_a:\n  kind: image\n  takes:\n    - file: "${pngPath}"\n`,
    )

    // 1. Open `/p/<code>/machines` drawer and verify telemetry stability over 2.5s without collapse/bounce (cl-1429)
    await page.goto(`${proj.url}/machines`)
    const drawer = page.locator("aside.drawer, .drawer").first()
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    const initialBox = await drawer.boundingBox()
    if (!initialBox) throw new Error("Machines drawer bounding box missing")
    await shots.snap(page, "machines_drawer_open")

    // Sample drawer visibility & height across multiple 1 Hz telemetry ticks
    for (let i = 0; i < 3; i++) {
      await page.waitForTimeout(850)
      await expect(drawer).toBeVisible()
      const currentBox = await drawer.boundingBox()
      expect(currentBox).not.toBeNull()
      expect(Math.abs((currentBox?.width ?? 0) - initialBox.width)).toBeLessThan(10)
    }

    // 2. Browse `/models` and `/packages` with zero HTTP 5xx or console errors
    await page.goto(`${proj.url}/models`)
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    await shots.snap(page, "models_library")

    await page.goto(`${proj.url}/packages`)
    await expect(drawer).toBeVisible({ timeout: 20_000 })
    await shots.snap(page, "packages_library")

    // 3. Open `/p/<code>/project-settings`, confirm live canvasInspection has >= 1 loaded texture,
    //    lock vault, and assert PixiJS textures drop from > 0 to 0 (failing if canvasInspection is unavailable).
    await page.goto(`${proj.url}/project-settings`)
    await waitForCanvasReady(page)
    await page.waitForFunction(
      () => {
        const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
          canvasInspection?: LiveInspection
        }) | null
        const insp = root?.canvasInspection
        if (!insp) return false
        const r = insp.resources()
        return r.textures > 0 && r.totalCards >= 2
      },
      { timeout: 20_000 },
    )

    const beforeLock = await page.evaluate(() => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: LiveInspection
      }) | null
      if (!root || !root.canvasInspection) {
        throw new Error("UI-5: canvasInspection unavailable before vault lock")
      }
      ;(window as unknown as { __ui5CanvasInspection?: LiveInspection }).__ui5CanvasInspection =
        root.canvasInspection
      return root.canvasInspection.resources()
    })
    expect(beforeLock.textures).toBeGreaterThan(0)
    expect(beforeLock.totalCards).toBeGreaterThanOrEqual(2)

    const lockBtn = page.getByRole("button", { name: "Lock project" })
    await expect(lockBtn).toBeVisible({ timeout: 20_000 })
    await lockBtn.click()

    await expect(page.locator('[data-vault-state="locked"]')).toBeVisible({ timeout: 20_000 })
    const textureState = await page.evaluate(() => {
      const root = document.querySelector(".canvas-root") as (HTMLDivElement & {
        canvasInspection?: LiveInspection
      }) | null
      const captured = (
        window as unknown as { __ui5CanvasInspection?: LiveInspection }
      ).__ui5CanvasInspection
      if (root && !root.canvasInspection) {
        throw new Error(
          "UI-5: .canvas-root remained mounted after vault lock without canvasInspection",
        )
      }
      const insp = root?.canvasInspection ?? captured
      if (!insp) {
        throw new Error(
          "UI-5: canvasInspection unavailable after vault lock; cannot verify texture cleanup",
        )
      }
      const r = insp.resources()
      return {
        canvasUnmounted: root === null,
        textures: r.textures,
        totalCards: r.totalCards,
        decodedBytes: r.decodedBytes ?? 0,
      }
    })
    expect(textureState.textures).toBe(0)
    expect(textureState.totalCards).toBe(0)
    expect(textureState.decodedBytes).toBe(0)
    await shots.snap(page, "vault_locked_zero_textures")

    // 4. Verify locked gate renders at `/p/<code>` (Calcifer returns expected 409 project_locked) and unlock restores board cleanly
    await health.expectHttpStatus(409, async () => {
      await page.goto(proj.url)
      await expect(page.getByRole("heading", { name: "Encrypted project" })).toBeVisible({
        timeout: 20_000,
      })
    })
    const unlockPass = page.locator('input[type="password"]').first()
    await unlockPass.click()
    await page.keyboard.type(proj.passphrase)
    await page.getByRole("button", { name: "Unlock project" }).click()

    await waitForCanvasReady(page)
    const restoredNames = await readInspection(page, (insp) => insp.names())
    expect(restoredNames).toContain("note_a")
    expect(restoredNames).toContain("pic_a")
    await shots.snap(page, "vault_unlocked_board_restored")

    // 5. Verify NoteList bell / notification history opens and closes cleanly
    const bell = page.locator("button.notes-bell")
    await expect(bell).toBeVisible()
    await bell.click()
    const notesDialog = page.locator('.notes-log[role="dialog"]')
    await expect(notesDialog).toBeVisible({ timeout: 5_000 })
    await shots.snap(page, "notelist_opened")
    await page.keyboard.press("Escape")
    await expect(notesDialog).toBeHidden({ timeout: 5_000 })

    health.assertClean("UI-5")
  } finally {
    proj.cleanup()
  }
})

test("UI-5: Another writer's photo stays when a read of its box is answered late, and when a save was made before it", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_late")
  type Late = { hold: "read" | "save" | null; waiting: Array<() => void> }
  const late = <T,>(what: (late: Late) => T) => page.evaluate(`(${what})(window.lateReads)`) as Promise<T>
  /** The Character `hero` as the project has it, and `photos` in it by another writer, as `cozy get` and `cozy apply` do it. */
  const hero = () => JSON.parse(runCozy(["get", "hero", "--json"], proj.projectDir)).nodes.hero as { rev: string; character: { raws: string[] } }
  const looks = JSON.stringify([{ id: "default", name: "Default", prompt: "", takes: [] }])
  const write = (photos: string[], rev = "") =>
    runCozy(["apply", "-f", "-"], proj.projectDir, `hero:\n  kind: image\n${rev && `  rev: "${rev}"\n`}  character:\n    raws: ${JSON.stringify(photos)}\n    looks: ${looks}\n`)
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, ["n1", "n2", "n3", "hat", "cap"].map((name) => `${name}:\n  kind: image\n`).join(""))
    write(["<n1>", "<n2>", "<n3>"])
    // What `hold` names waits here for the test to hand it on: what Calcifer answered to a read of boxes, or a save on its way to it.
    await page.addInitScript(() => {
      const own = window.fetch, late: Late = { hold: null, waiting: [] }
      Object.assign(window, { lateReads: late })
      const wait = () => new Promise<void>((go) => late.waiting.push(go))
      window.fetch = async (...asked) => {
        if (late.hold === "save" && asked[1]?.method === "PATCH" && String(asked[0]).endsWith("/assets/hero")) await wait()
        const answer = await own(...asked)
        if (late.hold !== "read" || !answer.url.endsWith("/read")) return answer
        await answer.clone().text()
        await wait()
        return answer
      }
    })
    const handOn = () => late((reads) => {
      reads.hold = null
      for (const go of reads.waiting.splice(0)) go()
      return new Promise<void>((done) => setTimeout(() => requestAnimationFrame(() => requestAnimationFrame(() => done()))))
    })
    await page.goto(`${proj.url}/nodes/hero`)
    const photo = (name: string) => page.locator('[data-focused-asset="hero"]').getByRole("button", { name: `Remove ${name} from references` })
    await expect(photo("n3")).toBeVisible({ timeout: 20_000 })

    await late((reads) => { reads.hold = "read" })
    await photo("n1").click()
    await expect.poll(() => late((reads) => reads.waiting.length)).toBe(1)
    const { rev, character } = hero()
    expect(character.raws).toEqual(["<n2>", "<n3>"])
    write(["<n2>", "<n3>", "<hat>"], rev)
    await expect(photo("hat")).toBeVisible()
    await handOn()
    await shots.snap(page, "late_read_landed")
    await photo("n2").click()
    await expect.poll(() => hero().character.raws).not.toContain("<n2>")
    expect(hero().character.raws).toEqual(["<n3>", "<hat>"])
    await expect(photo("hat")).toBeVisible()

    await late((saves) => { saves.hold = "save" })
    await photo("n3").click()
    await expect.poll(() => late((saves) => saves.waiting.length)).toBe(1)
    write(["<n3>", "<hat>", "<cap>"], hero().rev)
    await handOn()
    await expect.poll(() => hero().character.raws).not.toContain("<n3>")
    expect(hero().character.raws).toEqual(["<hat>", "<cap>"])
    await expect(photo("cap")).toBeVisible()
    await expect(photo("n3")).toHaveCount(0)
    await shots.snap(page, "save_merged")

    health.assertClean("UI-5 late read")
  } finally {
    proj.cleanup()
  }
})

test("UI-5: Another writer's photo shows and stays, whichever comes late: the answer to the save before it, its event, or both", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_order")
  type Kind = "answer" | "event" | "read"
  type Late = { hold: Kind[]; waiting: Record<Kind, Array<() => void>>; told: number }
  const hero = () => JSON.parse(runCozy(["get", "hero", "--json"], proj.projectDir)).nodes.hero as { rev: string; character: { raws: string[] } }
  const looks = JSON.stringify([{ id: "default", name: "Default", prompt: "", takes: [] }])
  const write = (photos: string[], rev = "") =>
    runCozy(["apply", "-f", "-"], proj.projectDir, `hero:\n  kind: image\n${rev && `  rev: "${rev}"\n`}  character:\n    raws: ${JSON.stringify(photos)}\n    looks: ${looks}\n`)
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, ["n1", "n2", "hat"].map((name) => `${name}:\n  kind: image\n`).join(""))
    write(["<n1>", "<n2>"])
    // What `hold` names waits here for the test to hand it on: the answer to a save, a read of boxes, or all that the stream says from then on.
    await page.addInitScript(() => {
      const own = window.fetch, late: Late = { hold: [], waiting: { answer: [], event: [], read: [] }, told: 0 }
      Object.assign(window, { lateReads: late })
      const held = async (kind: Kind) => { if (late.hold.includes(kind)) await new Promise<void>((go) => late.waiting[kind].push(go)) }
      window.fetch = async (...asked) => {
        const answer = await own(...asked)
        if (answer.body && answer.headers.get("Content-Type")?.startsWith("text/event-stream")) {
          const read = new TextDecoder()
          const stream = new TransformStream<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>({ async transform(said, to) {
            await held("event")
            to.enqueue(said)
            if (read.decode(said, { stream: true }).includes("project.changed")) late.told++
          } })
          return new Response(answer.body.pipeThrough(stream), answer)
        }
        const kind = asked[1]?.method === "PATCH" && String(asked[0]).endsWith("/assets/hero") ? "answer" : answer.url.endsWith("/read") ? "read" : null
        if (kind) { await answer.clone().text(); await held(kind) }
        return answer
      }
    })
    const late = <T,>(what: (late: Late, given: Kind[]) => T, given: Kind[] = []) => page.evaluate(`(${what})(window.lateReads, ${JSON.stringify(given)})`) as Promise<T>
    const letGo = (kind: Kind) => late((held, [kind]) => { held.hold = held.hold.filter((one) => one !== kind); for (const go of held.waiting[kind].splice(0)) go() }, [kind])
    await page.goto(`${proj.url}/nodes/hero`)
    const photo = (name: string) => page.locator('[data-focused-asset="hero"]').getByRole("button", { name: `Remove ${name} from references` })
    await expect(photo("n1")).toBeVisible({ timeout: 20_000 })

    const cases: Array<{ holds: Kind[]; writes: "before" | "after" }> = [
      // The save's own event is there before its answer, and the other writer's comes after both.
      { holds: ["answer"], writes: "after" },
      { holds: ["answer"], writes: "before" },
      { holds: ["event"], writes: "before" },
      { holds: ["answer", "event"], writes: "before" },
    ]
    for (const { holds, writes } of cases) {
      const what = `${holds.join(" and ")} late, the other writer ${writes}`
      if (!hero().character.raws.includes("<n1>")) write(["<n1>", "<n2>"], hero().rev)
      await expect(photo("n1"), what).toBeVisible()
      await expect(photo("hat"), what).toHaveCount(0)
      const told = await late((held, given) => { held.hold = given; return held.told }, [...holds, "read"])
      await photo("n1").click()
      await expect.poll(() => hero().character.raws, what).toEqual(["<n2>"])
      if (!holds.includes("event")) await expect.poll(() => late((held) => held.told), what).toBeGreaterThan(told)
      if (writes === "before") write(["<n2>", "<hat>"], hero().rev)
      for (const kind of holds) await letGo(kind)
      if (writes === "after") write(["<n2>", "<hat>"], hero().rev)
      await expect(photo("hat"), what).toBeVisible()
      await expect(photo("n1"), what).toHaveCount(0)
      await letGo("read")
      await photo("n2").click()
      await expect.poll(() => hero().character.raws, what).toEqual(["<hat>"])
      await expect(photo("hat"), what).toBeVisible()
      await shots.snap(page, `${holds.join("_")}_late_${writes}`)
    }
    health.assertClean("UI-5 whatever comes late")
  } finally {
    proj.cleanup()
  }
})

test("UI-5: A clip dropped into an Edit stays as it's left, trimmed, taken out or moved while its file is still coming or just there", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_clips")
  /** What waits for the test to hand it on: the `file`s on their way to Calcifer, or its answer to a save of the Edit that names this clip. */
  type Late = { hold: string | null; waiting: Array<() => void> }
  const saved = (name: string) => JSON.parse(runCozy(["get", ...(name ? [name] : []), "--json"], proj.projectDir)).nodes
  const clips = () => (saved("cut").cut["cozy/edit"].timeline.tracks[0].clips as Array<{ clip: string }>).map(({ clip }) => clip.replace(/[<>]/g, ""))
  const write = (names: string[], rev = "") =>
    runCozy(["apply", "-f", "-"], proj.projectDir, `cut:\n  kind: edit\n${rev && `  rev: "${rev}"\n`}  cozy/edit:\n    fps: 30\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(names.map((name) => ({ clip: `<${name}>` })))}\n`)
  let width = 32
  const picture = (name: string) => {
    fs.mkdirSync(testInfo.outputDir, { recursive: true })
    const file = path.join(testInfo.outputDir, `${name}.png`)
    fs.writeFileSync(file, makeTestPng((width += 8)))
    return file
  }
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, ["one", "two", "theirs"].map((name) => `${name}:\n  kind: image\n  takes:\n    - file: ${picture(name)}\n`).join(""))
    write(["one", "two"])
    await page.addInitScript(() => {
      const drags: unknown[] = ((window as unknown as { drags: unknown[] }).drags = [])
      for (const type of ["dragenter", "dragover", "dragleave", "drop", "dragend"])
        window.addEventListener(type, (event) => {
          const { target, dataTransfer, clientX, clientY } = event as DragEvent, at = Math.round(performance.now())
          const said = { type, at, on: (target as HTMLElement)?.className?.toString().slice(0, 60), x: Math.round(clientX), y: Math.round(clientY), effect: "", taken: false, long: 0 }
          drags.push(said)
          setTimeout(() => Object.assign(said, { taken: event.defaultPrevented, effect: dataTransfer?.dropEffect, long: Math.round(performance.now() - at) }))
        }, true)
      const own = window.fetch, late: Late = { hold: null, waiting: [] }
      Object.assign(window, { lateSends: late })
      const wait = () => new Promise<void>((go) => late.waiting.push(go))
      window.fetch = async (...asked) => {
        const [to, { method, body } = {}] = asked
        if (late.hold === "file" && method === "PUT" && String(to).includes("/project-files/")) await wait()
        const names = late.hold && method === "PATCH" && String(to).endsWith("/assets/cut") && String(body).includes(`<${late.hold}>`)
        const answer = await own(...asked)
        if (names) await wait()
        return answer
      }
    })
    const hold = (what: string | null) => page.evaluate((what) => {
      const { lateSends: late } = window as unknown as { lateSends: Late }
      late.hold = what
      for (const go of late.waiting.splice(0)) go()
    }, what)
    const waiting = () => expect.poll(() => page.evaluate(() => (window as unknown as { lateSends: Late }).lateSends.waiting.length)).toBe(1)

    const clip = (name: string) => page.locator(`.tl-clip[data-name="${name}"]`)
    const shown = () => page.locator(".tl-clip").evaluateAll((all) => all.map((one) => `${(one as HTMLElement).dataset.name} ${(one as HTMLElement).dataset.frames}`))
    const open = async () => {
      await page.goto(`${proj.url}/nodes/cut`)
      await expect(clip("one")).toBeVisible({ timeout: 20_000 })
    }
    /** The pointer on `what`, once everything has glided to where it goes: a clip that comes in, the timeline as takes get their strip. */
    const point = async (what: Locator) => {
      await page.evaluate(() => Promise.allSettled(document.getAnimations().filter(({ playState, effect }) => playState === "running" && effect?.getComputedTiming().endTime !== Infinity).map(({ finished }) => finished)).then(() => {}))
      await what.hover()
    }
    const drag = async (what: Locator, to: () => Promise<number>) => {
      await point(what)
      const { y, height } = (await what.boundingBox())!
      await page.mouse.down()
      await page.mouse.move(await to(), y + height / 2, { steps: 12 })
      await page.mouse.up()
    }
    const files = await page.context().newCDPSession(page)
    /** A picture from the computer, let go on the last clip's second half: behind it. */
    const drop = async (name: string) => {
      const last = page.locator(".tl-clip").last(), file = picture(name)
      const rail = await page.locator(".here-side").count()
      console.log(`RAIL before ${name}: ${rail}, ${rail ? (await page.locator(".here-side").innerText()).replace(/\s+/g, " ").slice(0, 80) : ""}; versions ${JSON.stringify(saved("cut").cut.versions ?? saved("cut").cut.approved ?? null).slice(0, 200)}`)
      await point(last)
      const { x, y, width, height } = (await last.boundingBox())!
      const sent: string[] = [], t0 = Date.now()
      const send = async (type: "dragEnter" | "dragOver" | "drop") => {
        await files.send("Input.dispatchDragEvent", { type, x: x + width * 0.8, y: y + height / 2, data: { items: [], files: [file], dragOperationsMask: 1 } })
        sent.push(`${type} answered ${Date.now() - t0}`)
      }
      for (const type of ["dragEnter", "dragOver", "drop"] as const) await send(type)
      try {
        await expect(clip(name)).toBeVisible()
      } catch (error) {
        const heard = () => page.evaluate(() => (window as unknown as { drags: unknown[] }).drags.slice(-8))
        console.log(`NODROP ${name} sent ${sent} heard ${JSON.stringify(await heard())}`)
        await send("dragOver")
        await page.waitForTimeout(300)
        await send("drop")
        await page.waitForTimeout(1500)
        console.log(`NODROP ${name} let go once more: there ${await clip(name).count()} heard ${JSON.stringify(await heard())}`)
        throw error
      }
    }
    /** Each change of the clip `name`, just dropped behind `was`, and the clips there are then. */
    const changes: Record<string, (name: string, was: string[]) => Promise<string[]>> = {
      trimmed: async (name, was) => {
        await drag(clip(name).locator(".tl-handle.out"), async () => { const { x, width } = (await clip(name).boundingBox())!; return x + width / 2 })
        const frames = Number(await clip(name).getAttribute("data-frames"))
        expect(frames).toBeLessThan(90)
        return [...was, `${name} ${frames}`]
      },
      removed: async (name, was) => {
        await clip(name).click()
        await page.getByRole("button", { name: "Delete clip" }).click()
        return was
      },
      moved: async (name, was) => {
        await drag(clip(name), async () => (await clip("one").boundingBox())!.x + 4)
        return was.flatMap((one) => (one === "one 90" ? [`${name} 90`, one] : [one]))
      },
    }

    let want = ["one 90", "two 90"]
    await open()
    page.on("request", (asked) => { if (asked.method() === "POST" && /runs|render/.test(asked.url())) console.log(`RAIL asked ${asked.url().replace(/.*\/v1/, "")} ${asked.postData()?.slice(0, 200)}`) })
    const t0 = Date.now(), came = await page.locator(".here-side").waitFor({ timeout: 12_000 }).then(() => true, () => false)
    console.log(`RAIL without a change: ${came} after ${Date.now() - t0}`)
    for (const when of ["coming", "there"]) {
      for (const [does, change] of Object.entries(changes)) {
        const name = `${does}_${when}`
        await hold("file")
        await drop(name)
        await waiting()
        if (when === "there") {
          await hold(name)
          await waiting()
        }
        want = await change(name, want)
        await expect.poll(shown, { message: `${name}, changed` }).toEqual(want)
        if (name === "trimmed_coming") {
          // Another writer adds a clip meanwhile.
          write([...clips(), "theirs"], saved("cut").cut.rev)
          want.push("theirs 90")
        }
        await hold(null)
        await expect.poll(() => (saved("") as Array<{ name: string; approved: number | null }>).find((box) => box.name === name)?.approved, { message: `${name}: its file is in the project` }).toBe(1)
        await expect.poll(clips, { message: `${name}, in the project` }).toEqual(want.map((one) => one.split(" ")[0]))
        await expect.poll(shown, { message: `${name}, saved` }).toEqual(want)
      }
      await shots.snap(page, `clips_${when}`)
      await open()
      await expect.poll(shown, { message: `opened again after "${when}"` }).toEqual(want)
    }
    const rail = (await page.locator(".here-side").boundingBox())!, onRail = picture("on_rail")
    for (const type of ["dragEnter", "dragOver", "drop"] as const)
      await files.send("Input.dispatchDragEvent", { type, x: rail.x + rail.width / 2, y: rail.y + rail.height * 0.8, data: { items: [], files: [onRail], dragOperationsMask: 1 } })
    await page.waitForTimeout(3000)
    console.log(`RAIL let go on it: clips ${JSON.stringify(clips())}, shown ${JSON.stringify(await shown())}, boxes ${(saved("") as Array<{ name: string }>).map(({ name }) => name).join(" ")}`)
    health.assertClean("UI-5 clips")
  } finally {
    proj.cleanup()
  }
})

test("UI-5: A card shows the picture dropped on it last after a reload, and none was approved by it", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_looked")
  const pictures = [40, 48, 56].map((width) => {
    fs.mkdirSync(testInfo.outputDir, { recursive: true })
    const file = path.join(testInfo.outputDir, `${width}.png`)
    fs.writeFileSync(file, makeTestPng(width))
    return { file, width }
  })
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, `shot:\n  kind: image\n  takes:\n    - file: ${pictures[0].file}\n`)
    const box = () => (JSON.parse(runCozy(["get", "--json"], proj.projectDir)).nodes as Array<{ name: string; approved: number | null; latest: string }>).find(({ name }) => name === "shot")
    /** The picture on the card, by its width. */
    const shows = () => readInspection(page, (insp) => insp.cards().find(({ name }) => name === "shot")?.rendered?.media.width)
    await page.goto(proj.url)
    await waitForCanvasReady(page)
    await expect.poll(shows).toBe(pictures[0].width)
    const files = await page.context().newCDPSession(page)
    for (const [i, { file, width }] of pictures.slice(1).entries()) {
      const at = (await readInspection(page, (insp) => insp.pointFor("shot", "body")))!
      for (const type of ["dragEnter", "dragOver", "drop"] as const)
        await files.send("Input.dispatchDragEvent", { type, x: at.x, y: at.y, data: { items: [], files: [file], dragOperationsMask: 1 } })
      await expect.poll(() => box()?.latest).toMatch(new RegExp(`^${i + 2} `))
      await expect.poll(shows).toBe(width)
    }
    await shots.snap(page, "dropped_last")
    expect(box()?.approved).toBe(1)
    await page.reload()
    await waitForCanvasReady(page)
    await expect.poll(shows).toBe(pictures[2].width)
    await shots.snap(page, "after_a_reload")
    expect(box()?.approved).toBe(1)
    health.assertClean("UI-5 looked at last")
  } finally {
    proj.cleanup()
  }
})

test("UI-5: What is typed while an encrypted project is covered goes in where it was typed, and is dropped if the project is locked", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_typing")
  const other = createScratchProject("ui5_typing_other")
  type Stream = { down: boolean; cut: Array<() => void>; vault: Array<() => void> | null }
  const stream = <T,>(what: (stream: Stream) => T) => page.evaluate(`(${what})(window.eventStream)`) as Promise<T>
  const prompt = () => {
    const { nodes } = JSON.parse(runCozy(["get", "shot", "--json"], proj.projectDir))
    return nodes.shot["qwen-image-2/image"].prompt as string
  }
  const field = page.locator('[data-focused-asset="shot"] .focus-body .mention-text').first()
  const kept = page.getByText("What you type is kept")
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, 'hat:\n  kind: image\nshot:\n  kind: image\n  qwen-image-2/image:\n    prompt: "a red fox on a pier"\n')
    // The page's event stream, for the test to break and to keep away, and what a project's vault says, for it to hold back.
    await page.addInitScript(() => {
      const own = window.fetch, stream: Stream = { down: false, cut: [], vault: null }
      Object.assign(window, { eventStream: stream })
      window.fetch = (input, init) => {
        if (stream.vault && String(input).endsWith("/vault")) return new Promise<void>((go) => stream.vault?.push(go)).then(() => own(input, init))
        if (!String(input).endsWith("/v1/events")) return own(input, init)
        if (stream.down) return Promise.reject(new TypeError("Failed to fetch"))
        const cut = new AbortController()
        stream.cut.push(() => cut.abort())
        return own(input, { ...init, signal: AbortSignal.any([cut.signal, ...(init?.signal ? [init.signal] : [])]) })
      }
    })
    const breakOff = () => stream((stream) => {
      stream.down = true
      for (const cut of stream.cut.splice(0)) cut()
    })
    const back = () => stream((stream) => { stream.down = false })

    await page.goto(`${proj.url}/nodes/shot`)
    await expect(field).toBeVisible({ timeout: 20_000 })
    await field.click()
    await page.keyboard.press("End")
    for (const _ of " on a pier") await page.keyboard.press("ArrowLeft")
    await page.keyboard.type(", quick")
    await breakOff()
    await expect(field).toBeHidden()
    await page.keyboard.type(" and  sly\nwith <hat>")
    await expect(kept).toBeVisible()
    expect(await page.locator("body").innerText()).not.toContain("pier")
    await shots.snap(page, "typed_under_the_cover")
    await back()
    await expect(field).toBeVisible({ timeout: 20_000 })
    await expect(kept).toHaveCount(0)
    await page.keyboard.type(" sits")
    // Two spaces after a name, as without a cover: closing it puts one there.
    await expect.poll(prompt).toBe("a red fox, quick and  sly\nwith <hat>  sits on a pier")

    await breakOff()
    await expect(field).toBeHidden()
    for (const _ of " sits") await page.keyboard.press("Backspace")
    await page.keyboard.type(" waits")
    await back()
    await expect.poll(prompt, { timeout: 20_000 }).toBe("a red fox, quick and  sly\nwith <hat>  waits on a pier")

    // Back at the page while its stream is still gone, though Calcifer answers: a lock wouldn't be heard, so it stays covered.
    await breakOff()
    await expect(field).toBeHidden()
    const asked = page.waitForResponse((answer) => answer.url().endsWith("/vault"))
    await page.evaluate(() => { document.dispatchEvent(new Event("visibilitychange")) })
    await asked
    await page.evaluate(() => new Promise<void>((done) => setTimeout(() => requestAnimationFrame(() => requestAnimationFrame(() => done())))))
    await expect(field).toBeHidden()
    await back()
    await expect(field).toBeVisible({ timeout: 20_000 })

    // A real restart, with a letter every 35 ms all the way.
    const words = " for the boat that never came back from the far side of the bay"
    await health.expectNoAnswer(async () => {
      const restarted = new Promise<void>((done) => execFile("cozy", ["restart"], { cwd: proj.projectDir }, () => done()))
      await page.keyboard.type(words, { delay: 35 })
      await restarted
      await expect(field).toBeVisible({ timeout: 20_000 })
    })
    await expect.poll(prompt, { timeout: 20_000 }).toBe(`a red fox, quick and  sly\nwith <hat>  waits${words} on a pier`)

    // Another project opens at a box of the same name: what was typed for the first one doesn't go into it.
    runCozy(["apply", "-f", "-"], other.projectDir, 'shot:\n  kind: image\n  qwen-image-2/image:\n    prompt: "another project"\n')
    const goTo = (to: string) => page.evaluate((to) => { history.pushState({}, "", to); dispatchEvent(new PopStateEvent("popstate")) }, to)
    await goTo(`${other.url}/nodes/shot`)
    await expect(field).toHaveText("another project", { timeout: 20_000 })
    await goTo(`${proj.url}/nodes/shot`)
    await expect(field).toContainText("a red fox", { timeout: 20_000 })
    await field.click()
    // Typing goes on while the other one opens, covered until its vault has answered.
    await stream((stream) => { stream.vault = [] })
    await goTo(`${other.url}/nodes/shot`)
    await expect(field).toBeHidden()
    await page.keyboard.type(" secret")
    await expect.poll(() => stream((stream) => stream.vault?.length)).toBeGreaterThan(0)
    await stream((stream) => {
      const held = stream.vault ?? []
      stream.vault = null
      for (const go of held) go()
    })
    await expect(field).toHaveText("another project", { timeout: 20_000 })
    expect(runCozy(["get", "shot", "--json"], other.projectDir)).not.toContain("secret")
    await goTo(`${proj.url}/nodes/shot`)
    await expect(field).toContainText("a red fox", { timeout: 20_000 })
    await field.click()
    // What the page shows now may just be on its way to the stream that breaks off, and that one is gone.
    await health.expectHttpStatus(404, async () => {
      await breakOff()
      await expect(field).toBeHidden()
      await page.keyboard.type(" secret")
      await expect(kept).toBeVisible()
      await goTo(`${other.url}/nodes/shot`)
      await back()
      await expect(field).toHaveText("another project", { timeout: 20_000 })
    })
    await expect(page.getByText("What you typed just now is lost: another project is open.").first()).toBeVisible()
    expect(runCozy(["get", "shot", "--json"], other.projectDir)).not.toContain("secret")
    expect(prompt()).not.toContain("secret")
    await goTo(`${proj.url}/nodes/shot`)
    await expect(field).toContainText("a red fox", { timeout: 20_000 })
    await field.click()

    await breakOff()
    await expect(field).toBeHidden()
    await page.keyboard.type(" unseen")
    await page.evaluate(() => {
      new MutationObserver(() => { if (document.querySelector(".focus-viewport")) document.documentElement.dataset.uncovered = "" }).observe(document.body, { subtree: true, childList: true })
    })
    await health.expectHttpStatus(409, async () => {
      runCozy(["lock", proj.projectDir], proj.supportDir)
      await back()
      await expect(page.getByText("This project is locked.")).toBeVisible({ timeout: 20_000 })
      await expect(page.getByText("What you typed just now is lost: the project is locked.")).toBeVisible()
      await shots.snap(page, "typed_and_locked")
    })
    expect(await page.locator("html").getAttribute("data-uncovered"), "a locked project showed for a moment").toBeNull()
    expect(await page.content()).not.toContain("unseen")

    health.assertClean("UI-5 typing under the cover")
  } finally {
    other.cleanup()
    proj.cleanup()
  }
})
