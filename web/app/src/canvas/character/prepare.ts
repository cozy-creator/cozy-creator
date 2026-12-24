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
      if (submitted.run.settled_at_ms == null) await waitForRun(connection, address, id, signal, status, task)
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

const bodyPrompt = "Photographic character turnaround of one person. Use the head detail for facial identity only. Match the actual facial structure, skin, hairline and proportions. Exactly two full-length views side by side on a seamless pale gray studio background. Left: standing straight facing the lens, feet apart, arms relaxed away from the sides, hands empty. Right: the same person in the identical outfit turned 180 degrees, directly from behind. Same scale, whole head and shoes visible, heels on one baseline. Soft even light, neutral expression. No source background, carried objects, lettering, seams, extra panels or other people."
const facePrompt = "Photographic facial expression sheet of one person. Match the exact identity of the close-up, including eye spacing, teeth, asymmetry, skin texture and hair. Four equal tight headshots in an aligned two-by-two grid on a plain light gray seamless background. Top row: a relaxed neutral expression facing forward, then in profile. Bottom row: the natural smile of this same person facing forward, then three-quarter view. Show the entire head and chin in every view. Even lighting. No lettering, accessories from the background, frames or other people."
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
  const [original, wide, ...expressions] = sources ?? [from!.face, from!.body]
  const head = evidence?.find((v) => v.role === "upscaled")?.digest ?? original
  const refs = [...new Set([from?.body ?? wide, head, ...(from ? [from.face] : [])])]
  const guide = from
    ? "Use <image1> for the outfit and the approved facial sheet for the current hairstyle and makeup. The original crop is identity evidence only. "
    : "Recreate the person in <image1>. Use <image2> for the exact face. "
  const outfit = change ? "Apply only this change to the appearance: " + change : "Preserve the original clothing and colors."
  const body = await image(refs, guide + bodyPrompt + " " + outfit, "Generating front and back")
  if (!face) {
    const views = [...new Set([head, ...expressions, ...(from ? [from.face] : []), body])]
    const roles = views.map((digest, i) => {
      const observed = evidence?.find((v) => v.digest === (digest === head ? original : digest)
        && (v.role === "neutral" || v.role === "smile"))
      return observed ? "Copy the person's own " + observed.role + " expression from <image" + (i + 1) + ">. " : ""
    }).join("")
    const request = change ? "Apply these changes consistently to every view: " + change : ""
    face = await image(views, "The first image is the identity reference. The last shows the chosen appearance. " + facePrompt + " " + roles + request, "Preparing expressions")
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
