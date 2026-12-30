import { execSync } from "node:child_process"
import fs from "node:fs"
import { cozy, HOME, start } from "./kit.mjs"
// A drive with two projects goes and comes back, the same steps before and after.
const sh = (line) => { try { return execSync(line, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }) } catch (e) { console.log("!! sh", line, String(e.stderr)); return "" } }
const drive = `${HOME}/Film drive`
fs.writeFileSync(`${HOME}/pass`, "abc\n", { mode: 0o600 }); fs.mkdirSync(drive)
sh(`truncate -s 200M "${HOME}/drive.img" && mkfs.ext4 -q "${HOME}/drive.img"`)
const on = () => sh(`sudo mount -o loop "${HOME}/drive.img" "${drive}" && sudo chown $(id -u) "${drive}"`), off = () => sh(`sudo umount -l "${drive}"`)
on()
const k = await start(), { page, step, say } = k, drawer = page.locator("aside.drawer"), D = { of: "aside.drawer" }
const made = (...a) => JSON.parse(cozy("new", ...a, "--no-open", "--json").trim().split("\n").pop())
made(`${HOME}/Harbour`, "--unencrypted"); const attic = made(`${drive}/Attic`, "--unencrypted"); made(`${drive}/Diary`, "--passphrase-file", `${HOME}/pass`); cozy("lock", `${drive}/Diary`)
const list = async (name) => { await page.goto("/projects"); await page.waitForTimeout(3000); await k.snap(name, D) }
await step("there", () => list("there"))
await step("opened", async () => { await page.goto(`/p/${attic.code}`); await page.waitForTimeout(3000) })
off(); await page.waitForTimeout(4000)
await step("shown", () => k.snap("shown-as-it-goes"))
await step("away", () => list("away"))
await step("by its address", async () => { await page.goto(`/p/${attic.code}`); await page.waitForTimeout(3000); await k.snap("by-its-address") })
const remove = drawer.getByRole("button", { name: "Remove from list", exact: true })
await step("asks", async () => { await list("again"); if (!(await remove.count())) return say("nothing to remove"); await drawer.locator("li.away", { hasText: "Diary" }).getByRole("button", { name: "Remove from list" }).click(); await page.waitForTimeout(500); await k.snap("asks", D) })
await step("removed", async () => { if (!(await remove.count())) return; await drawer.locator(".confirm").getByRole("button", { name: "Remove from list" }).click(); await page.waitForTimeout(2000); await k.snap("removed", D); await k.small(); await k.snap("removed-1280"); await k.large() })
on()
await step("back", async () => { await list("back"); const row = drawer.getByRole("link", { name: "Attic" }); if (!(await row.count())) return say("Attic isn't back"); await row.click(); await page.waitForTimeout(3000); await k.snap("back-opened"); say("same address:", String(page.url().includes(attic.code))) })
await k.end(); off()
