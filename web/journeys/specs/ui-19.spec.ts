import { expect, type Page, test } from "@playwright/test"
import { CHAT_TOOL, createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "../harness"

const asked = (page: Page) => page.locator("section.focus-viewport .chat .chat-asked")

test("UI-19: a chat says that a picture it was shown was deleted for good, and still shows the others", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-19", testInfo)
  const proj = createScratchProject("ui19_deleted_in_chat")
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, `${filed(proj, "lamp", "image", "testsrc=size=512x384")}${filed(proj, "pier", "image", "color=c=teal:size=512x384")}chat:\n  kind: text\n  ${CHAT_TOOL}:\n    prompt: ""\n`)
    // No model answers here, so the question about both pictures is put on what Calcifer says of the chat, and that one is gone once the test says so.
    await page.addInitScript(() => {
      const own = window.fetch
      window.fetch = async (...sent) => {
        const answer = await own(...sent)
        if (!answer.ok || !/\/v1\/projects\/[^/?]+(\?|$)/.test(answer.url) || !answer.headers.get("Content-Type")?.includes("application/json")) return answer
        const body = await answer.text()
        const state = body ? JSON.parse(body) : null
        const rows = (state?.assets ?? []) as { name: string; prefixes?: { main?: { sha256: string } }[] }[]
        const chat = rows.find((row) => row.name === "chat")
        if (chat) {
          for (const name of ["lamp", "pier"]) {
            const sha256 = rows.find((row) => row.name === name)?.prefixes?.[0]?.main?.sha256
            if (sha256) sessionStorage.setItem(name, sha256)
          }
          const files = ["lamp", "pier"].flatMap((name) => sessionStorage.getItem(name) ?? [])
          Object.assign(chat, { prefixes: [{ number: 1, id: "project-0123456789abcdef0123456789abcdef", prefix: "", asked: { text: "Which is brighter, <lamp> or <pier>?", files }, failure: { kind: "capacity", code: "out_of_memory", message: "The GPU ran out of memory." } }] })
          if (sessionStorage.getItem("gone")) state.deleted_files = [sessionStorage.getItem("lamp")]
        }
        return new Response(JSON.stringify(state), answer)
      }
    })
    await page.goto(`${proj.url}/nodes/chat`)
    await expect(asked(page).locator(".chat-files img")).toHaveCount(2)
    await shots.snap(page, "both")

    await page.goto(proj.url)
    runCozy(["delete", "lamp"], proj.projectDir)
    await page.getByRole("button", { name: "Recently deleted" }).click()
    const list = page.getByRole("dialog", { name: "Recently deleted" })
    await list.getByRole("button", { name: "Delete lamp now" }).click()
    await page.getByRole("alertdialog", { name: "Delete for good" }).getByRole("button", { name: "Delete for good" }).click()
    await expect(list).toContainText("Nothing.")

    await page.evaluate(() => sessionStorage.setItem("gone", "1"))
    await page.goto(`${proj.url}/nodes/chat`)
    await expect(asked(page).locator(".chat-files")).toHaveText("Deleted")
    await expect(asked(page).locator(".chat-files img")).toHaveCount(1)
    await expect(asked(page).locator("p")).toContainText("Which is brighter")
    await shots.snap(page, "one_deleted")
    health.assertClean("at the end")
  } finally {
    await page.close()
    proj.cleanup()
  }
})
