import { expect, type Page, test } from "@playwright/test"
import { CHAT_TOOL, createScratchProject, filed, PageHealthGuard, runCozy, StepScreenshots } from "../harness"

const asked = (page: Page) => page.locator("section.focus-viewport .chat .chat-asked")
/** The chat is there to be seen, no more on its way in. */
const opened = async (page: Page) => {
  await expect(asked(page).locator(".chat-files")).toBeVisible()
  const top = async () => (await asked(page).boundingBox())?.y
  await expect.poll(async () => { const was = await top(); await page.waitForTimeout(300); return was !== undefined && was === (await top()) }).toBe(true)
}

test("UI-19: a chat says that a picture it was shown was deleted for good, and still shows the others", async ({ page }, testInfo) => {
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-19", testInfo)
  const proj = createScratchProject("ui19_deleted_in_chat")
  try {
    runCozy(["apply", "-f", "-"], proj.projectDir, `${filed(proj, "lamp", "image", "testsrc=size=512x384")}${filed(proj, "pier", "image", "color=c=teal:size=512x384")}chat:\n  kind: text\n  ${CHAT_TOOL}:\n    prompt: ""\n`)
    // No model answers here, so the question about both pictures is put on what Calcifer says of the chat, and that one is gone once the test says so.
    await page.addInitScript(() => {
      const own = window.fetch
      const kept = (name: string) => sessionStorage.getItem(name) ?? ""
      type Row = { name?: string; kind?: string; prefixes?: { main?: { sha256: string } }[]; busy?: boolean; absent?: number; deleted_files?: string[] }
      const each = (value: unknown, look: (row: Row) => void): void => {
        if (Array.isArray(value)) return value.forEach((one) => each(one, look))
        if (!value || typeof value !== "object") return
        look(value as Row)
        Object.values(value).forEach((one) => each(one, look))
      }
      const marked = (json: string) => {
        const said = JSON.parse(json)
        each(said, (row) => {
          const sha256 = row.prefixes?.[0]?.main?.sha256
          if (sha256 && (row.name === "lamp" || row.name === "pier")) sessionStorage.setItem(row.name, sha256)
        })
        each(said, (row) => {
          if (row.name === "chat" && row.kind === "text" && kept("lamp")) {
            const asked = { text: "Which is brighter, <lamp> or <pier>?", files: [kept("lamp"), kept("pier")] }
            Object.assign(row, { versions: 1, last_number: 1, prefixes: [{ number: 1, id: "project-0123456789abcdef0123456789abcdef", prefix: "", asked, failure: { kind: "capacity", code: "out_of_memory", message: "The GPU ran out of memory." } }] })
          }
          if (kept("gone") && "busy" in row && "absent" in row) row.deleted_files = [kept("lamp")]
        })
        return JSON.stringify(said)
      }
      // Its rows come with the answers and with the events.
      const told = (body: ReadableStream<Uint8Array>) => {
        let rest = ""
        const line = (one: string) => (one.startsWith("data:") && one.slice(5).trim().startsWith("{") ? `data: ${marked(one.slice(5))}` : one)
        const lines = new TransformStream<string, string>({
          transform(text, to) {
            const all = (rest + text).split("\n")
            rest = all.pop() ?? ""
            if (all.length) to.enqueue(`${all.map(line).join("\n")}\n`)
          },
          flush(to) { if (rest) to.enqueue(line(rest)) },
        })
        return body.pipeThrough(new TextDecoderStream() as TransformStream<Uint8Array, string>).pipeThrough(lines).pipeThrough(new TextEncoderStream())
      }
      window.fetch = async (...sent) => {
        const answer = await own(...sent)
        const type = answer.headers.get("Content-Type") ?? ""
        if (!answer.ok) return answer
        if (type.includes("text/event-stream") && answer.body) return new Response(told(answer.body), answer)
        if (!answer.url.includes("/v1/projects/") || !type.includes("application/json")) return answer
        const body = await answer.text()
        return new Response(body ? marked(body) : null, answer)
      }
    })
    // The first event about the chat can come before the pictures' hashes are known, so they're learned first.
    await page.goto(proj.url)
    await page.waitForFunction(() => sessionStorage.getItem("lamp") && sessionStorage.getItem("pier"))
    await page.goto(`${proj.url}/nodes/chat`)
    await expect(asked(page).locator(".chat-files img")).toHaveCount(2)
    await opened(page)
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
    await opened(page)
    await shots.snap(page, "one_deleted")
    health.assertClean("at the end")
  } finally {
    await page.close()
    proj.cleanup()
  }
})
