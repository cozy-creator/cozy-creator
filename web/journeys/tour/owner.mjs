import { start } from "./kit.mjs"
// Told to the page only: nothing is deleted, and its Hub knows nobody.
const k = await start({ as: { account: "mara", balance_usd_micros: null, billing: "unmetered", buy_credits: null, device_key: "k", email: "mara@example.com", logged_in: true, orgs: ["black-forest-labs"] } }), { page, snap, step } = k
for (const [name, whose] of [["black-forest-labs/flux-3-klein", "its own org, no checkpoint said"], ["anwoj/flux3-klein-identity-v1", "somebody else's"]])
  await step(name, async () => { await page.goto(`/models/${encodeURIComponent(name)}`); await page.waitForTimeout(5000); k.say(name, whose, "offers Delete:", String(await page.locator("aside.drawer").getByRole("button", { name: `Delete ${name}` }).count())); await snap(whose.replaceAll(/\W+/g, "-"), { of: "aside.drawer" }) })
await page.route("**/v1/projects", (r) => r.request().method() === "GET" ? r.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ error: { kind: "unavailable", code: "down", message: "down" } }) }) : r.continue())
await step("projects unread", async () => { await page.goto("/"); await page.waitForTimeout(12000); await snap("projects-unread"); k.say("button:", String(await page.getByRole("button", { name: /^Start/ }).count())) })
await k.end()
