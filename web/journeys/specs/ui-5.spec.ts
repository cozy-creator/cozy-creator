import { expect, test } from "@playwright/test"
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

test("UI-5: Another writer's photo stays when a read of its box is answered late", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-5", testInfo)
  const proj = createScratchProject("ui5_late")
  type Late = { hold: boolean; waiting: Array<() => void> }
  const late = <T,>(what: (late: Late) => T) => page.evaluate(`(${what})(window.lateReads)`) as Promise<T>
  /** The Character `hero` as the project has it, and `photos` in it by another writer, as `cozy get` and `cozy apply` do it. */
  const hero = () => JSON.parse(runCozy(["get", "hero", "--json"], proj.projectDir)).nodes.hero as { rev: string; character: { raws: string[] } }
  const looks = JSON.stringify([{ id: "default", name: "Default", prompt: "", takes: [] }])
  const write = (photos: string[], rev = "") =>
    runCozy(["apply", "-f", "-"], proj.projectDir, `hero:\n  kind: image\n${rev && `  rev: "${rev}"\n`}  character:\n    raws: ${JSON.stringify(photos)}\n    looks: ${looks}\n`)
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, ["n1", "n2", "n3", "hat"].map((name) => `${name}:\n  kind: image\n`).join(""))
    write(["<n1>", "<n2>", "<n3>"])
    // While `hold`, what Calcifer answered to a read of boxes waits here for the test to hand it on.
    await page.addInitScript(() => {
      const own = window.fetch, late: Late = { hold: false, waiting: [] }
      Object.assign(window, { lateReads: late })
      window.fetch = async (...asked) => {
        const answer = await own(...asked)
        if (!late.hold || !answer.url.endsWith("/read")) return answer
        await answer.clone().text()
        await new Promise<void>((go) => late.waiting.push(go))
        return answer
      }
    })
    await page.goto(`${proj.url}/nodes/hero`)
    const photo = (name: string) => page.locator('[data-focused-asset="hero"]').getByRole("button", { name: `Remove ${name} from references` })
    await expect(photo("n3")).toBeVisible({ timeout: 20_000 })

    await late((reads) => { reads.hold = true })
    await photo("n1").click()
    await expect.poll(() => late((reads) => reads.waiting.length)).toBe(1)
    const { rev, character } = hero()
    expect(character.raws).toEqual(["<n2>", "<n3>"])
    write(["<n2>", "<n3>", "<hat>"], rev)
    await expect(photo("hat")).toBeVisible()
    await late((reads) => {
      reads.hold = false
      for (const go of reads.waiting.splice(0)) go()
      return new Promise<void>((done) => setTimeout(() => requestAnimationFrame(() => requestAnimationFrame(() => done()))))
    })
    await shots.snap(page, "late_read_landed")
    await photo("n2").click()
    await expect.poll(() => hero().character.raws).not.toContain("<n2>")
    expect(hero().character.raws).toEqual(["<n3>", "<hat>"])
    await expect(photo("hat")).toBeVisible()

    health.assertClean("UI-5 late read")
  } finally {
    proj.cleanup()
  }
})
