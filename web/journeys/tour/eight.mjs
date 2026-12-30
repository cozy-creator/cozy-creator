import { execFileSync } from "node:child_process"
import fs from "node:fs"
import { cozy, HOME, start } from "./kit.mjs"
// The eight points, the same steps with the program before and after.
fs.writeFileSync(`${HOME}/pass`, "abc\n", { mode: 0o600 })
const k = await start(), { page, step, say } = k, drawer = page.locator("aside.drawer"), D = { of: "aside.drawer" }
const made = (...a) => JSON.parse(cozy("new", ...a, "--no-open", "--json").trim().split("\n").pop())
const has = async (what) => (await what.count()) > 0
await step("1 models", async () => { await page.goto("/"); await page.waitForTimeout(2000); await k.menu(); await k.snap("1-menu"); await page.getByRole("menuitem", { name: /^(Installations|Models)$/ }).click(); await page.waitForTimeout(4000); await k.snap("1-models", D); await k.small(); await k.snap("1-models-1280", D); await k.large() })
await step("2 datasets", async () => { say("2 Datasets tab:", String(await has(drawer.getByRole("link", { name: "Datasets", exact: true })))); await page.goto("/datasets"); await page.waitForTimeout(3000); say("2 /datasets leads to", page.url().replace(k.url, "")); await k.snap("2-datasets") })
await step("3 more models", async () => {
  const more = drawer.getByText("More models", { exact: true })
  await page.goto("/packages"); await page.waitForTimeout(5000); say("3 none to install, tab there:", String(await has(more))); await k.snap("3-none", D)
  const stub = async (r) => r.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ packages: [{ package: "acme/sketch", release: "0.1.0", summary: "Draws a pencil sketch of a picture", tools: ["acme/sketch/draw"], installed: false, builtin: false, wasm: true }], older: 0 }) })
  await page.route("**/v1/tools/browse?*", stub); await page.goto("/packages"); await page.waitForTimeout(3500); say("3 one to install, tab there:", String(await has(more))); await more.first().click(); await page.waitForTimeout(2000); await k.snap("3-one", D); await page.unroute("**/v1/tools/browse?*", stub)
})
const plain = made(`${HOME}/Harbour`, "--unencrypted"), sealed = made(`${HOME}/Diary`, "--passphrase-file", `${HOME}/pass`)
await step("4 other apps", async () => { await page.goto(`/p/${plain.code}/project-settings`); await page.waitForTimeout(3000); await page.setViewportSize({ width: 1440, height: 1100 }); await k.snap("4-other-apps", D); const s = drawer.locator("summary", { hasText: "Use in other apps" }); if (await has(s)) { await s.click(); await k.snap("4-other-apps-open", D) } await k.large() })
await step("5 open a folder", async () => {
  const mail = `${HOME}/from another computer`; fs.mkdirSync(mail)
  cozy("new", `${HOME}/Journal`, "--passphrase-file", `${HOME}/pass`, "--no-open", "--json"); cozy("lock", `${HOME}/Journal`); fs.renameSync(`${HOME}/Journal`, `${mail}/Travel diary`); cozy("lock", `${HOME}/Diary`); fs.cpSync(`${HOME}/Diary`, `${mail}/Diary, backup`, { recursive: true }); cozy("unlock", `${HOME}/Diary`, "--passphrase-file", `${HOME}/pass`); cozy("new", `${HOME}/Attic`, "--unencrypted", "--no-open", "--json"); fs.cpSync(`${HOME}/Attic`, `${mail}/Attic film`, { recursive: true })
  await page.goto("/projects"); await page.waitForTimeout(2500); await k.snap("5-projects", D); const s = drawer.locator("summary", { hasText: "Open a folder" }); if (!(await has(s))) return say("5 no way to open a folder")
  for (const [n, folder] of [["nothing-there", `${mail}/nothing`], ["plain", `${mail}/Attic film`], ["a-copy", `${mail}/Diary, backup`], ["locked", `${mail}/Travel diary`]]) { await page.goto("/projects"); await page.waitForTimeout(1500); await s.click(); await drawer.getByLabel("Folder of a project").fill(folder); await page.keyboard.press("Enter"); await page.waitForTimeout(3500); await k.snap(`5-${n}`); say("5", n, "leads to", page.url().replace(k.url, ""), "| asks for a passphrase:", String(await has(page.locator('main.gate input[type="password"]')))) }
  const p = page.locator('main.gate input[type="password"]').first(); await p.fill("abc"); await page.keyboard.press("Enter"); await page.waitForTimeout(6000); await k.snap("5-locked-unlocked"); say("5 projects now:", (await page.locator(".ptab").allInnerTexts()).join(", "))
})
await step("6 encrypt", async () => { await page.goto("/"); await page.waitForTimeout(1500); await page.getByRole("button", { name: "New project", exact: true }).click(); await k.snap("6-new-project"); await k.small(); await k.snap("6-new-project-1280"); await k.large(); const box = page.locator("section.new-project input[type=checkbox]"); say("6 ticked:", String(await box.isChecked()), "passphrases asked:", String(await page.locator("section.new-project input[type=password]").count())); await box.click(); await k.snap("6-other-way"); say("6 after a click ticked:", String(await box.isChecked()), "passphrases asked:", String(await page.locator("section.new-project input[type=password]").count())); await page.keyboard.press("Escape") })
await step("7 download", async () => {
  await page.goto("/models/black-forest-labs%2Fflux-3-klein"); await page.waitForTimeout(5000); await k.snap("7-model", D)
  const sent = []; await page.route(/\/v1\/(jobs|runs)/, async (r) => { if (r.request().method() !== "POST") return r.continue(); sent.push(r.request().postData()); return r.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ error: { kind: "conflict", code: "stopped_here", message: "Stopped by the trial" } }) }) })
  const s = drawer.locator("summary", { hasText: "Choose the version" }); if (await has(s)) await s.click(); await page.waitForTimeout(400); await k.snap("7-model-choosing", D)
  await drawer.getByLabel("Precision").selectOption("int8"); await drawer.getByLabel("Machine").selectOption("local"); await k.snap("7-model-chosen", D); sent.length = 0; await drawer.getByRole("button", { name: /^Download/ }).click(); await page.waitForTimeout(1500); say("7 with a choice it asks for:", sent.join("  then  "))
  await page.reload(); await page.waitForTimeout(4000); sent.length = 0; await drawer.getByRole("button", { name: /^Download/ }).click(); await page.waitForTimeout(1500); say("7 the button alone asks for:", sent.join("  then  "))
})
await step("8 private window", async () => { await page.goto(`/p/${plain.code}/project-settings`); await page.waitForTimeout(3000); await page.setViewportSize({ width: 1440, height: 1100 }); say("8 said before encrypting:", String(await has(drawer.getByText("private window")))); await k.snap("8-before-encrypting", D); cozy("unlock", `${HOME}/Diary`, "--passphrase-file", `${HOME}/pass`); await page.goto(`/p/${sealed.code}/project-settings`); await page.waitForTimeout(3500); say("8 said in an encrypted one:", String(await has(drawer.getByText("private window")))); await k.snap("8-encrypted", D); await k.large() })
await k.end()
