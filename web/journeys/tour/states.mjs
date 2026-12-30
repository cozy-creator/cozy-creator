import { execFileSync } from "node:child_process"
import fs from "node:fs"
import { cozy, HOME, start } from "./kit.mjs"
const dir = `${HOME}/Harbour`; fs.writeFileSync(`${HOME}/pass`, "abc\n", { mode: 0o600 })
const k = await start(), { page, snap, step, menu } = k, drawer = page.locator("aside.drawer")
const made = (...a) => JSON.parse(cozy("new", ...a, "--no-open", "--json").trim().split("\n").pop())
const plain = made(dir, "--unencrypted"), sealed = made(`${HOME}/Diary`, "--passphrase-file", `${HOME}/pass`)
execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=512x384", "-frames:v", "1", `${HOME}/lamp.png`])
fs.writeFileSync(`${HOME}/boxes.yaml`, `lamp:\n  kind: image\n  takes:\n    - file: ${HOME}/lamp.png\n  description: "a brass lamp"\nnote:\n  kind: text\n  text: "Something else"\n`)
execFileSync(process.env.COZY_BIN, ["apply", "-f", `${HOME}/boxes.yaml`], { cwd: dir, stdio: "inherit" })
const insp = (fn) => page.evaluate(`(() => { const insp = document.querySelector(".canvas-root").canvasInspection; return (${fn})(insp) })()`)
await step("bin", async () => {
  await page.goto(`/p/${plain.code}`); await page.waitForTimeout(3500); await snap("two-boxes")
  const at = async (n) => await insp(`(i) => i.pointFor(${JSON.stringify(n)}, "body")`)
  await page.getByRole("button", { name: "Recently deleted" }).click(); await snap("bin-empty", { of: ".gone-list" }); await page.keyboard.press("Escape")
  for (const n of ["lamp", "note"]) { const p = await at(n); await page.mouse.click(p.x, p.y); await page.keyboard.press("Delete"); await page.waitForTimeout(700) }
  k.say("undo says:", await page.locator(".history button[aria-label=Undo]").getAttribute("title"))
  await page.locator(".history button[aria-label=Undo]").hover(); await page.waitForTimeout(900); await snap("after-delete")
  await page.getByRole("button", { name: "Recently deleted" }).click(); await snap("bin-two", { of: ".gone-list" })
  await page.getByRole("button", { name: "Delete lamp now" }).click(); await snap("bin-asks", { of: ".gone-list" }); await page.keyboard.press("Escape"); await page.keyboard.press("Escape")
  await page.keyboard.press("Control+z"); await page.waitForTimeout(800); await page.keyboard.press("Control+z"); await page.waitForTimeout(800); await snap("undone"); k.say("redo says:", await page.locator(".history button[aria-label=Redo]").getAttribute("title"))
})
await step("assets", async () => { await menu("Assets"); await page.waitForTimeout(900); await snap("assets", { of: "aside.drawer" }); await drawer.locator(".assetrow").first().click({ button: "right" }); await snap("assets-menu"); await page.keyboard.press("Escape") })
await step("settings", async () => { await menu(/^Settings$/); await page.waitForTimeout(1500); await snap("settings", { of: "aside.drawer" }); const f = page.getByLabel("GB for Cozy's models"); k.say("budget field holds:", await f.inputValue()); await f.fill("40"); await snap("settings-40", { of: "aside.drawer" }); await page.keyboard.press("Enter"); await page.waitForTimeout(1200); await snap("settings-40-saved", { of: "aside.drawer" }); await f.fill("99999"); await page.keyboard.press("Enter"); await page.waitForTimeout(1200); await snap("settings-99999", { of: "aside.drawer" }); await f.fill("0"); await snap("settings-0", { of: "aside.drawer" }); await drawer.getByRole("radio", { name: /^(Off|Don't rewrite)$/ }).click(); await page.waitForTimeout(700); await snap("settings-rewrite-off", { of: "aside.drawer" }) })
await step("unlocking", async () => {
  await page.goto(`/p/${sealed.code}`); await page.waitForTimeout(4000); await snap("sealed"); if (await page.getByRole("button", { name: "Menu", exact: true }).isVisible()) { await menu(); const l = page.getByRole("menuitem", { name: "Lock project" }); if (await l.count()) await l.click(); else await page.keyboard.press("Escape") }
  await page.locator('main.gate [data-vault-state="locked"]').waitFor({ timeout: 30000 }); await snap("locked"); await page.locator("main.gate summary").click().catch(() => {}); await page.waitForTimeout(400); await snap("locked-when"); await k.small(); await snap("locked-small"); await k.large()
  const p = page.locator("main.gate input[type=password]").first(); await p.fill("wrong"); await page.keyboard.press("Enter"); await page.waitForTimeout(5000); await snap("wrong-passphrase")
  await p.fill("abc"); await page.keyboard.press("Enter"); await page.waitForTimeout(6000); await snap("unlocked")
})
await step("sealed settings", async () => { await menu("Project settings"); await page.waitForTimeout(1200); await page.setViewportSize({ width: 1440, height: 1800 }); for (const d of await drawer.locator("details.sect > summary").all()) await d.click(); await snap("sealed-settings", { of: "aside.drawer" }); const p = drawer.locator("details input[type=password]"); await p.nth(0).fill("one"); await p.nth(1).fill("two"); await snap("sealed-passphrases-differ", { of: "aside.drawer" }); await k.large(); await page.keyboard.press("Escape") })
await step("restarted", async () => {
  const holder = execFileSync("sh", ["-c", `find ${HOME} -name calcifer.lock.holder 2>/dev/null || true`], { encoding: "utf8" }).trim().split("\n")[0]
  process.kill(JSON.parse(fs.readFileSync(holder, "utf8")).pid, "SIGKILL"); await page.waitForTimeout(1500); await snap("cozy-gone"); await page.waitForTimeout(12000); await snap("cozy-gone-longer")
  cozy("open", "--port", process.env.PORT, "--json"); await page.waitForTimeout(6000); await snap("cozy-back"); await menu("Project settings"); await page.waitForTimeout(1500); await snap("cozy-back-settings", { of: "aside.drawer" })
  const s = drawer.locator("summary", { hasText: "Replace recovery secret" }); if (await s.count()) { await s.click(); await drawer.getByRole("button", { name: "Make a new recovery secret" }).click(); await page.waitForTimeout(2500); await snap("reauth", { of: "aside.drawer" }); const p = drawer.locator("input[type=password]").first(); await p.fill("abc"); await page.keyboard.press("Enter"); await page.waitForTimeout(4000); await snap("reauth-given", { of: "aside.drawer" }); if (!(await drawer.getByRole("button", { name: "Make a new recovery secret" }).isVisible())) await s.click(); await drawer.getByRole("button", { name: "Make a new recovery secret" }).click(); await page.waitForTimeout(3000); await snap("reauth-done", { of: "aside.drawer" }) }
})
await step("encrypt", async () => { await page.goto(`/p/${plain.code}/project-settings`); await page.waitForTimeout(3000); const p = drawer.locator("input[type=password]"); await p.nth(0).fill("one"); await p.nth(1).fill("two"); await page.setViewportSize({ width: 1440, height: 1500 }); await snap("encrypt-differ", { of: "aside.drawer" }); await p.nth(1).fill("one"); await page.keyboard.press("Enter"); await page.waitForTimeout(9000); await snap("encrypted-now", { of: "aside.drawer" }); await k.large() })
await step("moved folder", async () => {
  const moved = made(`${HOME}/Attic`, "--unencrypted"); fs.writeFileSync(`${HOME}/one.yaml`, `box:\n  kind: text\n  text: "From the attic"\n`); execFileSync(process.env.COZY_BIN, ["apply", "-f", `${HOME}/one.yaml`], { cwd: `${HOME}/Attic`, stdio: "inherit" })
  cozy("config", "ls"); fs.mkdirSync(`${HOME}/away`); fs.cpSync(`${HOME}/Attic`, `${HOME}/away/Other`, { recursive: true })
  for (const [name, folder] of [["a folder Cozy hasn't seen", `${HOME}/away/Other`], ["a locked one", `${HOME}/Diary`]]) {
    if (name === "a locked one") cozy("lock", folder)
    await page.goto("/"); await page.waitForTimeout(1500); await page.getByRole("button", { name: "New project", exact: true }).click(); const m = page.locator("section.new-project"); await m.getByLabel("Create without encryption").check(); await m.getByLabel("New project's folder").fill(folder); await page.keyboard.press("Enter"); await page.waitForTimeout(2000)
    const b = m.getByRole("button", { name: "Open it" }); k.say(name, "offers to open it:", String(await b.count())); if (await b.count()) await b.click(); await page.waitForTimeout(4000); await snap(`opened-${name.replaceAll(/\W+/g, "-")}`)
  }
})
await k.end()
