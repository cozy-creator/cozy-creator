import { execFileSync } from "node:child_process"
import fs from "node:fs"
import { cozy, HOME, start } from "./kit.mjs"
// A project opened with times of its own keeps them over a restart of Cozy and the passphrase entered once more in Project settings.
fs.writeFileSync(`${HOME}/pass`, "abc\n", { mode: 0o600 })
const k = await start(), { page, snap, step, menu } = k, drawer = page.locator("aside.drawer"), dir = `${HOME}/Diary`
const sealed = JSON.parse(cozy("new", dir, "--passphrase-file", `${HOME}/pass`, "--no-open", "--json").trim().split("\n").pop())
const status = () => { const { state, idle_timeout_s, expires_at_ms } = JSON.parse(execFileSync(process.env.COZY_BIN, ["vault", "status", "--json"], { cwd: dir, encoding: "utf8" })); return { state, idle_timeout_s, expires_at_ms } }
await step("times", async () => {
  // Never idle, so that what's said to end it is its hour.
  for (const [idle, most] of [["0", "3600"], ["300", "3600"]]) {
    cozy("lock", dir); cozy("unlock", dir, "--passphrase-file", `${HOME}/pass`, "--idle", idle, "--max-duration", most)
    await page.goto(`/p/${sealed.code}`); await page.waitForTimeout(4000); const before = status()
    const holder = execFileSync("sh", ["-c", `find ${HOME} -name calcifer.lock.holder 2>/dev/null || true`], { encoding: "utf8" }).trim().split("\n")[0]
    process.kill(JSON.parse(fs.readFileSync(holder, "utf8")).pid, "SIGKILL"); await page.waitForTimeout(12000)
    cozy("open", "--port", process.env.PORT, "--json"); await page.waitForTimeout(6000); await menu("Project settings"); await page.waitForTimeout(1500)
    const s = drawer.locator("summary", { hasText: "Replace recovery secret" }); await s.click(); await drawer.getByRole("button", { name: "Make a new recovery secret" }).click(); await page.waitForTimeout(2500); await snap(`asks-${idle}`, { of: "aside.drawer" })
    k.say(idle, "offers times:", String(await drawer.locator("summary", { hasText: "When to lock again" }).count()))
    await drawer.locator("input[type=password]").first().fill("abc"); await page.keyboard.press("Enter"); await page.waitForTimeout(5000); const after = status()
    k.say(idle, "before", JSON.stringify(before), "after", JSON.stringify(after)); await snap(`after-${idle}`, { of: "aside.drawer" }); await page.keyboard.press("Escape")
  }
})
// Its hour passes while another key is made on the page: the secret is still shown, and a second tab hears of the lock.
await step("passes meanwhile", async () => {
  const view = JSON.parse(execFileSync(process.env.COZY_BIN, ["vault", "status", "--json"], { cwd: dir, encoding: "utf8" })).view
  execFileSync("sh", ["-c", `head -c 500M /dev/urandom > '${view}/large.bin'`])
  cozy("lock", dir); cozy("unlock", dir, "--passphrase-file", `${HOME}/pass`, "--idle", "0", "--max-duration", "25"); const opened = Date.now()
  const other = await k.context.newPage(); await other.goto(`/p/${sealed.code}`); await page.goto(`/p/${sealed.code}/project-settings`); await page.waitForTimeout(3500)
  const key = drawer.locator("details", { hasText: "Change the encryption key" }); await key.locator("summary").click(); const p = key.locator("input[type=password]"); await p.nth(0).fill("another"); await p.nth(1).fill("another")
  await page.waitForTimeout(Math.max(0, opened + 23500 - Date.now())); k.say("meanwhile, before:", JSON.stringify(status())); await key.getByRole("button", { name: "Re-encrypt project" }).click()
  const secret = page.locator('section[aria-label="Save recovery secret"]'); await secret.waitFor({ timeout: 120000 }).catch(() => k.say("WRONG: no recovery secret on the page")); await page.waitForTimeout(3000)
  k.say("meanwhile, after:", JSON.stringify(status()), "secret shown:", String(await secret.count()), "second tab locked:", String(await other.locator('[data-vault-state="locked"]').count())); await snap("passed-meanwhile"); await other.screenshot({ path: process.env.OUT + "/second-tab.png" })
  fs.writeFileSync(`${HOME}/secret`, (await secret.locator("pre").innerText()).trim() + "\n", { mode: 0o600 }); await secret.getByRole("checkbox").check(); await secret.getByRole("button", { name: "Done" }).click(); await page.waitForTimeout(1500); await snap("passed-meanwhile-done")
  cozy("unlock", dir, "--recovery-file", `${HOME}/secret`); k.say("opened with that secret:", JSON.stringify(status()))
})
await k.end()
