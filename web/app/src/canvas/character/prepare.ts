import type { JsonValue, Run } from "../../api/calcifer"
import type { ProjectRun } from "../../api/client"
import type { Connection } from "../../app/Connection"
import type { CanvasStore } from "../CanvasStore"
import type { Character, CharacterTake, Look } from "./model"
import { say } from "../../ui/notes"
import { collectViews } from "./references"

type Input = Record<string, JsonValue>
type Status = (message: string) => void

// A run can finish before the page subscribes, or while its event stream is
// reconnecting. Catch up after subscribing and on resync without holding the
// browser's one cross-tab log slot for an entire preparation.
async function waitForRun(
  { client, stream }: Connection, address: ProjectRun, id: string,
  signal: AbortSignal, status: Status, task: string,
) {
  signal.throwIfAborted()
  await new Promise<void>((resolve, reject) => {
    const stop = new AbortController()
    const close = () => {
      stop.abort()
      unsubscribe()
      unwatch()
      signal.removeEventListener("abort", abort)
    }
    const abort = () => { close(); reject(signal.reason) }
    const inspect = (run: Run) => {
      if (stop.signal.aborted || run.id !== id) return
      if (run.status === "queued" || run.status === "in_progress") {
        if (run.progress?.stage) status(task + " · " + run.progress.stage)
      } else if (run.status === "completed" && run.output.some((o) => !o.checkpoint && !o.stays && !o.url && !o.export_error)) {
        // A completed remote computation can still owe the project an output.
        // The next step can only resolve its digest after local export (OutputItem::owed).
        status(task + " · saving to project")
      } else {
        close()
        resolve()
      }
    }
    const refresh = () => {
      void client.run(address, stop.signal).then(inspect, (err) => {
        if (!stop.signal.aborted && stream.health.get().state === "live") { close(); reject(err) }
      })
    }
    const unsubscribe = stream.subscribe((event) => {
      if (event.type === "run.updated") inspect(event.run)
      if (event.type === "resync") refresh()
    })
    const unwatch = stream.health.subscribe(() => {
      if (stream.health.get().state === "live") refresh()
      if (stream.health.get().state === "signed_out") { close(); reject(new Error("Sign in to resume.")) }
    })
    signal.addEventListener("abort", abort, { once: true })
    refresh()
  })
}

// All steps go through the project's normal scheduler, cancellation and output store.
// The editable shot prompt and its enhancer never pass through this workflow.
function steps(connection: Connection, project: string, on: string[], status: Status, signal: AbortSignal) {
  const { client } = connection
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
      await waitForRun(connection, address, id, signal, status, task)
      signal.throwIfAborted()
      const done = await client.runFull(address, signal)
      if (done.status !== "completed") throw new Error(done.reason?.message || task + " · " + done.status)
      for (const item of done.output) {
        if (item.export_error) throw new Error(item.export_error)
        if (item.media_type.startsWith("image/") && !item.url) throw new Error("The image is unavailable in this project.")
      }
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
  const upscale = async (image: string) => {
    const result = await run("_/upscale-models/upscale_image", { image, resolution: "1080p" }, "Upscaling face detail")
    const output = result.output.find((item) => item.media_type.startsWith("image/"))
    if (!output?.sha256) throw new Error("Missing upscaled output.")
    return output.sha256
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
  return { ask, image, upscale, runIds }
}

const bodyPrompt = "Studio catalog photograph. Two head-to-toe views of exactly one adult in a single seamless picture, facing the lens at left and directly away at right. The person at left stands square to camera, head upright and level, eyes straight at lens, relaxed cheeks, closed lips at rest. Both hands open, arms a little clear of the sides, feet shoulder width, both soles on the same ground. Both bodies the same height. The head detail in <image2> shows this person's identity. Copy their actual facial proportions, skin texture, hairline, color and age. Take their clothing and build from <image1>. Pose them afresh, remove props and scenery, create a light gray photo studio with soft even light. Full shoes and top of head visible. No extra figures, details, lettering or borders."
const facePrompt = "One person, four separate studio head-and-shoulders photographs. Silent contact print of exactly two rows and two columns. Use <image1> for precise facial likeness, the last reference for appearance. Match the identity, ears, nose, visible tooth spacing, age, natural skin texture and hairstyle in all four views. Show the full hair, neck and clothed shoulders in each photo. Even light, plain neutral gray background, no text, props or borders."
const faceLayout = "Top left: relaxed face directly toward camera, lips together. Top right: strict 90-degree side profile facing right, one eye visible, the nose in silhouette, lips still closed. Bottom left: directly facing camera showing the person's characteristic broad toothy smile. Bottom right: the exact same smile with teeth still visible at a three-quarter angle."
const describe = "These two reference sheets show one character. Write one short factual appearance description under 65 words for reuse in future scenes. Describe distinctive facial features, hairstyle, build, outfit, footwear and colors. Omit expressions, poses, camera, backdrop and image layout. Write only plain prose. No headers, tags or instructions."
const changeFace = "Does the requested change affect the head, face, hair, age, makeup, headwear or facial features? Answer only yes or no. A clothing-only change below the neck is no. Request: "

export async function prepareCharacter(
  store: CanvasStore, name: string, character: Character, look: Look,
  status: Status, signal: AbortSignal, connection: Connection,
): Promise<CharacterTake> {
  const project = store.projectId
  const on = store.ports.machines()
  if (!project || !on.length) {
    store.ports.askMachine()
    throw new Error("Choose a render machine to prepare this Look.")
  }
  const { ask, image, upscale, runIds } = steps(connection, project, on, status, signal)
  const parent = character.looks.find((item) => item.id === look.sourceLookId)
  const from = parent?.takes.find((take) => take.id === (look.fromTakeId ?? parent.approved))
  if (look.id !== "default" && !from) throw new Error("Approve a source Look first.")
  const change = look.prompt.trim()
  let face = from?.face
  if (face && change) {
    const response = await ask([], changeFace + change, "Checking which views changed")
    if (!/^no\b/i.test(response)) face = undefined
  }
  let evidence = from?.evidence
  let sources = from?.sources
  if (!sources?.length && !from) {
    const views = await collectViews(connection.client, store, project, name, character.raws, ask, status, signal)
    evidence = views.evidence
    sources = [views.head, views.wide, ...views.expressions]
    const primary = evidence.find((view) => view.role === "head")
    if (primary?.box && Math.max(primary.box[2], primary.box[3]) < 512) {
      try {
        const digest = await upscale(views.head)
        evidence.push({ ...primary, role: "upscaled", digest })
      } catch (err) {
        signal.throwIfAborted()
        say("Upscaling unavailable. Keeping the original head crop.", err)
      }
    }
  }
  // Selecting another outfit should never start a chain of edits to edited faces.
  const [original, wide, ...expressions] = sources?.length ? sources : from ? [from.face, from.body] : []
  if (!original || !wide) throw new Error("The starting Look has no usable identity or clothing reference.")
  const head = evidence?.find((v) => v.role === "upscaled")?.digest ?? original
  const refs = [...new Set([from?.body ?? wide, head, ...(from ? [from.face] : [])])]
  const guide = from
    ? "The first view shows the starting outfit. Preserve the approved face sheet's hairstyle and makeup, changing only what is requested. " : ""
  const setup = refs.length === 1 ? bodyPrompt.replace("<image2>", "<image1>") : bodyPrompt
  const outfit = change ? " Apply only this change to the appearance: " + change : ""
  const body = await image(refs, guide + setup + outfit, "Generating front and back")
  if (!face) {
    const views = [...new Set([head, ...expressions, ...(from ? [from.face] : []), body])]
    const viewNumber = (role: string) => {
      const digest = evidence?.find((v) => v.role === role)?.digest
      return digest ? views.indexOf(digest === original ? head : digest) + 1 : 0
    }
    const smile = viewNumber("smile"), neutral = viewNumber("neutral")
    const roles = smile && neutral && smile !== neutral
      ? "The real smile is in <image" + smile + ">. The relaxed expression is in <image" + neutral + ">."
      : ""
    const request = change ? "Apply these changes consistently to every view: " + change : ""
    const text = [facePrompt, roles, faceLayout, request].filter(Boolean).join(" ")
    face = await image(views, text, "Generating facial expressions")
  }
  let description = ""
  try {
    description = (await ask([body, face], describe, "Describing the Look")).replace(/\s+/g, " ")
  } catch (err) {
    signal.throwIfAborted()
    say("Both sheets are ready. Enter a description for this take.", err)
  }
  return { id: crypto.randomUUID(), face, body, prompt: look.prompt, description, sources, evidence, runIds }
}
