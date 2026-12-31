import { expect, type Page, test } from "@playwright/test"
import { CHAT_TOOL, createScratchProject, GPU_MACHINE, PageHealthGuard, readInspection, runCozy, StepScreenshots, waitForCanvasReady } from "../harness"


const AGENT = `agent:
  kind: text
  ${CHAT_TOOL}:
    prompt: ""
    tools:
      functions:
        - name: get_weather
          description: The weather in one city now.
          parameters: {type: object, properties: {city: {type: string}}, required: [city]}
`

const chat = (page: Page) => page.locator("section.focus-viewport .chat")
const turns = (page: Page) => chat(page).locator(".chat-turn")
const composer = (page: Page) => chat(page).getByRole("textbox", { name: "Message" })

/** Types a question and sends it with Enter; the answer once it's whole. */
async function say(page: Page, words: string): Promise<string> {
  await composer(page).click()
  await page.keyboard.type(words)
  await page.keyboard.press("Enter")
  await expect(composer(page)).toHaveText("")
  const turn = turns(page).last()
  await expect(turn.locator(".chat-asked")).toContainText(words)
  await expect(turn).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
  await expect(turn.locator(".chat-answer .md")).toBeVisible()
  return (await turn.locator(".chat-answer .md").innerText()).trim()
}

test("@gpu UI-6: a chat box talked to on the canvas: streamed, stopped, asked again, edited, there after a reload, and gone on with what its calls returned", async ({ page }, testInfo) => {
  test.setTimeout(600_000)
  const health = new PageHealthGuard(page)
  const shots = new StepScreenshots("ui-6", testInfo)
  const proj = createScratchProject("ui6_chat")
  try {
    runCozy(["machine", "use", GPU_MACHINE], proj.projectDir)
    runCozy(["apply", "-f", "-"], proj.projectDir, `chat:\n  kind: text\n  ${CHAT_TOOL}:\n    prompt: ""\n`)
    await page.goto(proj.url)
    await waitForCanvasReady(page)

    // 1. Opened from the canvas, the caret is in its message.
    const at = await readInspection(page, (insp) => insp.pointFor("chat", "body"))
    if (!at) throw new Error("the chat box isn't on the canvas")
    await page.mouse.dblclick(at.x, at.y)
    await expect(chat(page)).toBeVisible()
    await expect(composer(page)).toBeFocused()
    for (const name of ["Settings", "New conversation"]) {
      const button = chat(page).getByRole("button", { name })
      const covered = await button.evaluate((held) => {
        const at = held.getBoundingClientRect()
        return [at.left + 4, at.right - 4].some((x) => !held.contains(document.elementFromPoint(x, at.top + at.height / 2)))
      })
      expect(covered, `${name} is covered`).toBe(false)
    }
    await shots.snap(page, "empty")

    // 2. The answer appears as it is written, not all at once.
    await page.keyboard.type("My name is Wren and I keep three goats. Write two short paragraphs about keeping goats, then a list of five names for them.")
    await page.keyboard.press("Enter")
    const first = turns(page).first()
    const seen = new Set<number>()
    await expect.poll(async () => {
      const words = await first.locator(".chat-answer .md").innerText().catch(() => "")
      if (words) seen.add(words.length)
      if (seen.size === 4) await shots.snap(page, "being_written")
      return await first.getAttribute("data-writing")
    }, { timeout: 300_000, intervals: [60] }).toBeNull()
    expect(seen.size, "sizes the answer was seen at while it was written").toBeGreaterThan(4)
    await expect(first.locator(".chat-answer li")).toHaveCount(5)
    await shots.snap(page, "first_answer")

    // 3. It remembers, and Shift+Enter is a new line.
    expect(await say(page, "What is my name, and how many goats do I keep? One sentence.")).toMatch(/Wren[\s\S]*(three|3)/i)
    await composer(page).click()
    await page.keyboard.type("one")
    await page.keyboard.press("Shift+Enter")
    await page.keyboard.type("two")
    await expect(turns(page)).toHaveCount(2)
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.press("Backspace")

    // 4. Stopped, an answer stays as far as it got, and the chat goes on from it.
    await page.keyboard.type("Count from 1 to 400, one number on each line, nothing else.")
    await page.keyboard.press("Enter")
    const counted = turns(page).nth(2)
    await expect.poll(() => counted.locator(".chat-answer .md").innerText().catch(() => ""), { timeout: 240_000 }).toMatch(/^12$/m)
    await chat(page).getByRole("button", { name: "Stop" }).click()
    await expect(counted).not.toHaveAttribute("data-writing", /.*/, { timeout: 60_000 })
    await expect(counted).toContainText("You stopped this answer here.")
    await expect(counted.locator(".chat-answer .md")).toContainText("12")
    await expect(counted.locator(".chat-answer .md")).not.toContainText("400")
    expect(await counted.locator(".chat-answer .md").innerText(), "one number on each line").toMatch(/^10\n11\n12$/m)
    await shots.snap(page, "stopped")
    // Not "what were you counting up to": stopped at 22, the model is as likely to say 22.
    expect(await say(page, "What number did I ask you to count to? Just the number.")).toContain("400")

    // 5. Answered again, both answers are there, and an edited question is asked in the first one's place.
    const last = turns(page).last()
    await last.getByRole("button", { name: "Answer again" }).click()
    await expect(turns(page).last().getByRole("group", { name: "Answer 2 of 2" })).toBeVisible({ timeout: 240_000 })
    await expect(turns(page)).toHaveCount(4)
    await turns(page).nth(1).getByRole("button", { name: "Edit question" }).click()
    await expect(composer(page)).toContainText("What is my name")
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.type("Which animals do I keep? One word.")
    await page.keyboard.press("Enter")
    await expect(turns(page)).toHaveCount(2)
    await expect(turns(page).last()).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    await expect(turns(page).last().locator(".chat-answer")).toContainText(/goat/i)
    await shots.snap(page, "edited")
    await turns(page).last().getByRole("button", { name: "Previous answer" }).click()
    await expect(turns(page)).toHaveCount(4)

    // 6. Escape leaves an edit, and what was being typed comes back; it doesn't leave the chat.
    await composer(page).click()
    await page.keyboard.type("half a thought")
    await turns(page).last().getByRole("button", { name: "Edit question" }).click()
    await expect(composer(page)).toContainText("What number did I ask")
    await page.keyboard.press("Escape")
    await expect(composer(page)).toHaveText("half a thought")
    await expect(turns(page)).toHaveCount(4)
    await page.keyboard.press("ControlOrMeta+a")
    await page.keyboard.press("Backspace")

    // 7. Stopped at once, the question is still there to ask again.
    await page.keyboard.type("Name one goat cheese.")
    await page.keyboard.press("Enter")
    await chat(page).getByRole("button", { name: "Stop" }).click()
    await expect(turns(page)).toHaveCount(5)
    await expect(turns(page).last()).not.toHaveAttribute("data-writing", /.*/, { timeout: 60_000 })
    await expect(turns(page).last().locator(".chat-asked")).toContainText("Name one goat cheese.")
    await shots.snap(page, "stopped_at_once")
    await turns(page).last().getByRole("button", { name: "Answer again" }).click()
    await expect(turns(page).last()).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    await expect(turns(page).last().locator(".chat-answer .md")).toBeVisible()
    await expect(turns(page)).toHaveCount(5)

    // An answer read as it came isn't announced over the box it's in.
    await expect(page.locator(".notes-bell")).toHaveAttribute("aria-label", "Notifications")

    // 8. A new conversation knows nothing of the first, and a reload brings the newest back.
    await chat(page).getByRole("button", { name: "New conversation" }).click()
    await expect(turns(page)).toHaveCount(0)
    await chat(page).getByRole("button", { name: "Back to the last conversation" }).click()
    await expect(turns(page)).toHaveCount(5)
    await chat(page).getByRole("button", { name: "New conversation" }).click()
    expect(await say(page, "Do you know my name? Answer yes or no, then the name if you know it.")).not.toContain("Wren")
    await page.reload()
    await expect(turns(page)).toHaveCount(1, { timeout: 30_000 })
    await turns(page).first().getByRole("button", { name: "Previous conversation" }).click()
    await expect(turns(page).first()).toContainText("My name is Wren")
    await shots.snap(page, "after_reload")

    // 9. What's written while it answers waits in line, through a reload too, and is asked in turn (cl-1743).
    const before = await turns(page).count()
    await composer(page).click()
    await page.keyboard.type("Count from 1 to 400, one number on each line, nothing else.")
    await page.keyboard.press("Enter")
    await expect(turns(page)).toHaveCount(before + 1)
    await expect(turns(page).last().locator(".chat-answer .md")).toBeVisible({ timeout: 240_000 })
    const line = chat(page).locator(".chat-line li")
    for (const words of ["My neighbour's goat is called Basil. Answer only: noted.", "What is my neighbour's goat called? One word."]) {
      await page.keyboard.type(words)
      await expect(chat(page).getByRole("button", { name: "Stop" })).toBeVisible()
      await page.keyboard.press("Enter")
      await expect(composer(page)).toHaveText("")
    }
    await expect(line).toHaveCount(2)
    await shots.snap(page, "in_line")
    await page.reload()
    await expect(line).toHaveCount(2, { timeout: 30_000 })
    await expect(turns(page)).toHaveCount(before + 3, { timeout: 240_000 })
    await expect(turns(page).last()).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    await expect(turns(page).last().locator(".chat-answer .md")).toContainText(/Basil/i)
    await expect(line).toHaveCount(0)
    await shots.snap(page, "line_answered")

    // 10. Thinking, turned on in Settings, shows as it's thought and folds away once it answers.
    await chat(page).getByRole("button", { name: "Settings" }).click()
    await expect(chat(page).locator(".chat-settings")).not.toContainText("Prompt")
    await chat(page).locator(".chat-settings").getByLabel("Thinking").check({ force: true })
    await chat(page).getByRole("button", { name: "Settings" }).click()
    await composer(page).click()
    await page.keyboard.type("Is 91 a prime number? Answer with a Markdown table of its factors.")
    await page.keyboard.press("Enter")
    await expect(turns(page).last().locator(".chat-thought")).toContainText("91", { timeout: 60_000 })
    await shots.snap(page, "thinking")
    await expect(turns(page).last()).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    await expect(turns(page).last().locator(".chat-thought")).toHaveCount(0)
    await expect(turns(page).last().locator(".chat-answer table")).toContainText("13")
    await shots.snap(page, "thought")

    // 11. At rest on the canvas, its box shows the answer.
    await page.getByRole("button", { name: "Up to the canvas" }).click()
    await waitForCanvasReady(page)
    await shots.snap(page, "on_the_canvas")

    // 12. A box with functions shows each call and what it returned, and answers from it. Looking at them changes no draft.
    runCozy(["apply", "-f", "-"], proj.projectDir, AGENT)
    await expect.poll(() => readInspection(page, (insp) => insp.pointFor("agent", "body"))).toBeTruthy()
    await page.keyboard.press("f")
    await waitForCanvasReady(page)
    const agent = await readInspection(page, (insp) => insp.pointFor("agent", "body"))
    await page.mouse.dblclick(agent!.x, agent!.y)
    await expect(composer(page)).toBeFocused()
    await page.keyboard.type("What is the weather in Oslo and in Lima right now?")
    await page.keyboard.press("Enter")
    const calling = turns(page).first()
    await expect(calling).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    const calls = calling.locator(".chat-answer .chat-call")
    await expect(calls).toHaveCount(2)
    await expect(calls.nth(0)).toContainText(/get_weather[\s\S]*Oslo/)
    await expect(calls.nth(1)).toContainText(/get_weather[\s\S]*Lima/)
    const send = calling.locator(".chat-return").getByRole("button", { name: "Send" })
    await expect(send).toBeDisabled()
    await shots.snap(page, "called")
    await composer(page).click()
    await page.keyboard.type("half a thought")
    await calls.nth(0).getByRole("textbox").click()
    await page.keyboard.type('{"temperature_c": -7, "sky": "snow"}')
    await calls.nth(1).getByRole("textbox").click()
    await page.keyboard.type('{"temperature_c": 23, "sky": "clear"}')
    await send.click()
    await expect(turns(page)).toHaveCount(2)
    const told = turns(page).last()
    await expect(told).not.toHaveAttribute("data-writing", /.*/, { timeout: 240_000 })
    await expect(told.locator(".chat-call[data-returned]")).toHaveCount(2)
    await expect(told.locator(".chat-answer .md")).toContainText(/7/)
    await expect(told.locator(".chat-answer .md")).toContainText(/23/)
    await expect(calling.getByRole("textbox")).toHaveCount(0)
    await expect(composer(page)).toHaveText("half a thought")
    await shots.snap(page, "returned")
    await page.reload()
    await expect(turns(page).last().locator(".chat-call[data-returned]")).toHaveCount(2, { timeout: 30_000 })
    await expect(turns(page).first().locator(".chat-answer .chat-call")).toHaveCount(2)
    await expect(composer(page)).toHaveText("half a thought")
    await shots.snap(page, "calls_after_reload")

    // 13. Another app on this computer needs only the project's address, whatever it sends as a key (cl-1485).
    await page.getByRole("button", { name: "Menu" }).click()
    await page.getByRole("menuitem", { name: "Project settings" }).click()
    const address = (await page.locator(".sect", { hasText: "Use in other apps" }).locator("code").innerText()).trim()
    await page.locator(".sect", { hasText: "Use in other apps" }).scrollIntoViewIfNeeded()
    await shots.snap(page, "address_for_apps")
    const app = await fetch(`${address}/responses`, {
      method: "POST",
      headers: { authorization: "Bearer anything", "content-type": "application/json" },
      body: JSON.stringify({ model: CHAT_TOOL, input: "What is the capital of France? One word.", reasoning: { effort: "none" } }),
    })
    const said = await app.text()
    expect(app.status, said).toBe(200)
    expect(said).toContain("Paris")
    health.assertClean("UI-6")
  } finally {
    proj.cleanup()
  }
})
