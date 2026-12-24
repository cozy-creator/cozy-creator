import type { JsonValue, Run, RunEvent } from "../../api/calcifer"
import type { Client } from "../../api/client"
import { follow } from "../../panels/follow"
import type { CanvasStore } from "../CanvasStore"
import type { Character, CharacterTake, Look } from "./model"
import { collectViews } from "./references"

type Input = Record<string, JsonValue>
type Status = (message: string) => void

// All steps go through the project's normal scheduler, cancellation and output store.
// The editable shot prompt and its enhancer never pass through this workflow.
function steps(client: Client, project: string, on: string[], status: Status, signal: AbortSignal) {
  const runIds: string[] = []
  async function run(target: string, input: Input, task: string): Promise<Run> {
    signal.throwIfAborted()
    status(task)
    const request = { on, input, target, no_enhance: true }
    const submitted = await client.submit(project, request, crypto.randomUUID())
    const id = submitted.run.id
    runIds.push(id)
    const address = { project, run: id }
    const cancel = () => { void client.cancelRun(address).catch(() => {}) }
    signal.addEventListener("abort", cancel, { once: true })
    if (signal.aborted) cancel()
    try {
      signal.throwIfAborted()
      let ended = false
      let after = 0
      if (submitted.run.settled_at_ms == null) {
        await follow(signal, () => client.runEvents(address, after, signal), (data) => {
          const event = JSON.parse(data) as RunEvent
          if ("sequence_number" in event) after = Math.max(event.sequence_number, after)
          if (event.type === "run.progress" && event.progress.stage) status(task + " · " + event.progress.stage)
          if (["run.failed", "run.canceled", "run.completed"].includes(event.type)) ended = true
        }, () => ended, () => {})
      }
      signal.throwIfAborted()
      const done = await client.runFull(address, signal)
      if (done.status !== "completed") throw new Error(done.reason?.message || task + " · " + done.status)
      return done
    } finally {
      signal.removeEventListener("abort", cancel)
    }
  }
  const ask = async (images: string[], prompt: string, task: string) => {
    const result = await run("_/qwen4/ask", { images, prompt, thinking: false, temperature: 0, max_tokens: 384 }, task)
    const value = result.result
    const outputs = value && typeof value === "object" && "texts" in value ? value.texts : null
    const text = (Array.isArray(outputs) && typeof outputs[0] === "string"
      ? outputs[0]
      : result.text?.map((item) => item.text).join("") ?? "").trim()
    if (!text) throw new Error("No reply while " + task.toLowerCase())
    return text
  }
  const image = async (images: string[], text: string, task: string) => {
    const references = images.map((file, i) => ({ key: "View" + (i + 1), type: "image", role: "reference", file }))
    const result = await run("_/qwen-image-2/image", {
      prompt: { text, references }, aspect_ratio: "1:1", megapixels: 3,
    }, task)
    const file = result.output.find((item) => item.media_type.startsWith("image/") && item.sha256)
    if (!file?.sha256) throw new Error("The sheet did not reach the project. Check " + result.name)
    return file.sha256
  }
  return { ask, image, runIds }
}

const bodyPrompt = "Photographic character turnaround of one person. Use the head detail for facial identity only. Match the actual facial structure, skin, hairline and proportions. Exactly two full-length views side by side on a seamless pale gray studio background. Left: standing straight facing the lens, feet apart, arms relaxed away from the sides, hands empty. Right: the same person in the identical outfit turned 180 degrees, directly from behind. Same scale, whole head and shoes visible, heels on one baseline. Soft even light, neutral expression. No source background, carried objects, lettering, seams, extra panels or other people."
const facePrompt = "Photographic facial expression sheet of one person. Match the exact identity of the close-up, including eye spacing, teeth, asymmetry, skin texture and hair. Four equal tight headshots in an aligned two-by-two grid on a plain light gray seamless background. Top row: a relaxed neutral expression facing forward, then in profile. Bottom row: the natural smile of this same person facing forward, then three-quarter view. Show the entire head and chin in every view. Even lighting. No lettering, accessories from the background, frames or other people."
const describe = "These two reference sheets show one character. Write one short factual appearance description under 65 words for reuse in future scenes. Describe distinctive facial features, hairstyle, build, outfit, footwear and colors. Omit expressions, poses, camera, backdrop and image layout. Write only plain prose. No headers, tags or instructions."
const changeFace = "Does the requested change affect the head, face, hair, age, makeup, headwear or facial features? Answer only yes or no. A clothing-only change below the neck is no. Request: "

export async function prepareCharacter(
  store: CanvasStore, name: string, character: Character, look: Look,
  status: Status, signal: AbortSignal, client: Client,
): Promise<CharacterTake> {
  const project = store.projectId
  const on = store.ports.machines()
  if (!project || !on.length) {
    store.ports.askMachine()
    throw new Error("Choose a render machine to prepare this Look.")
  }
  const { ask, image, runIds } = steps(client, project, on, status, signal)
  const parent = character.looks.find((item) => item.id === look.sourceLookId)
  const from = parent?.takes.find((take) => take.id === (look.fromTakeId ?? parent.approved))
  if (look.id !== "default" && !from) throw new Error("Approve a source Look first.")
  const change = look.prompt.trim()
  let face = from?.face
  let sources = from?.sources
  if (!sources?.length) sources = await collectViews(client, store, project, name, character.raws, ask, status, signal)
  const [head, wide] = sources
  const guide = from ? "The first image is the starting outfit. The second is the approved identity. " :
    "The first image is the wider reference for build and clothing. The second is the face detail. "
  const outfit = change ? "Apply only this change to the appearance: " + change : "Preserve the original clothing and colors."
  const body = await image([from?.body ?? wide, head], guide + bodyPrompt + " " + outfit, "Generating front and back")
  if (face && change) {
    const response = await ask([], changeFace + change, "Checking which views changed")
    if (!/^no\b/i.test(response)) face = undefined
  }
  if (!face) {
    const request = from ? "Apply the requested head changes consistently with the new body sheet. " + change : ""
    face = await image([head, wide, body], "The first image is the identity reference. The last shows the chosen appearance. " + facePrompt + " " + request, "Preparing expressions")
  }
  const description = (await ask([body, face], describe, "Describing the Look")).replace(/\s+/g, " ")
  return { id: crypto.randomUUID(), face, body, prompt: look.prompt, description, sources, runIds }
}
