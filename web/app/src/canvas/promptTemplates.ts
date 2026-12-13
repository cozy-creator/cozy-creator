import type { Tool, ToolField } from "../api/calcifer"
import { fullRows } from "./controls"
import type { Row } from "./text"

/**
 * Starter prompt examples and clear-state placeholders for models that use structured
 * prompt templates. Plain natural-language models (SDXL, FLUX, Qwen-Image, P-H3-Image,
 * LTX-2.5, etc.) intentionally stay empty.
 *
 * Every syntax element here is verified against `crates/cozy-runtime/src/*_app.rs`,
 * `crates/models`, and `crates/api/builtins/*.json`, and avoids unreserved `<name>`
 * tokens that Calcifer would flag as missing project mentions.
 */
interface PromptTemplateSpec {
  /** Concise editable example pre-filled only when creating a brand-new blank box. */
  starter?: Record<string, string | Row[]>
  /** Multi-line placeholder shown when a prompt field is cleared; keyed by normalized place (`beats.description`). */
  placeholders: Record<string, string>
}

const PROMPT_TEMPLATES: Record<string, PromptTemplateSpec> = {
  "minimax-h3/generate": {
    starter: {
      summary: "A sunlit harbor pier at golden hour, 35mm film, warm cinematic grade.",
      beats: [
        {
          description: [
            "[Shot 1] Medium shot of a sailor coiling rope on the pier as the camera slowly pushes in.",
            "At 00:05.000, she looks up and says, <d><English>The tide is turning.<d>",
          ].join("\n"),
        },
      ],
    },
    placeholders: {
      summary: "Overall scene, style, and references shared across the shot (keep camera moves inside beats).",
      "beats.description": [
        "[Shot 1] Describe camera, subject, and action.",
        "At 00:05.000, timed beat or <d><English>spoken dialogue<d>",
      ].join("\n"),
    },
  },
  "minimax-h3/edit": {
    starter: {
      summary: "Transform the lighting to moody twilight rain while preserving the guide camera motion.",
      beats: [
        {
          description: [
            "[Shot 1] Rain streaks across the frame and wet reflections shimmer on the ground.",
            "At 00:05.000, warm streetlamps flicker on in the background.",
          ].join("\n"),
        },
      ],
    },
    placeholders: {
      summary: "Overall edit goal across the plate (mention reference assets as <name>).",
      "beats.description": [
        "[Shot 1] Describe what changes in this beat over the guide plate.",
        "At 00:05.000, timed change or <d><English>dialogue<d>",
      ].join("\n"),
    },
  },
  "minimax-h3-image/generate": {
    starter: {
      instructions:
        "Editorial portrait in warm golden-hour window light, crisp 35mm film grain, shallow depth of field.",
    },
    placeholders: {
      instructions:
        "Describe the image, or mention canvas images with <name> (e.g. \"A warm portrait of <hero> in rain\"; with Prompt upsampling off, name subjects inline like <Subject 1>).",
    },
  },
  "fibo-2/image": {
    starter: {
      instructions: [
        "{",
        '  "short_description": "A ceramic mug of steaming tea on a sunlit wooden table",',
        '  "lighting": { "conditions": "warm morning window light" },',
        '  "style_medium": "photograph"',
        "}",
      ].join("\n"),
    },
    placeholders: {
      instructions: [
        "{",
        '  "short_description": "Scene overview (or type plain text to let Fibo upsample it)",',
        '  "lighting": { "conditions": "soft natural daylight" },',
        '  "style_medium": "photograph"',
        "}",
      ].join("\n"),
    },
  },
  "hy-nomas/generate": {
    starter: {
      prompt: [
        "{",
        '  "Style": "cinematic 35mm",',
        '  "perspective_view": "first-person",',
        '  "visual_description_long": "Walking down a quiet rain-slicked alley at dusk as warm shop lanterns glow ahead."',
        "}",
      ].join("\n"),
    },
    placeholders: {
      prompt: [
        "{",
        '  "Style": "cinematic 35mm",',
        '  "perspective_view": "first-person",',
        '  "visual_description_long": "Scene description (or plain text, auto-wrapped into JSON)"',
        "}",
      ].join("\n"),
    },
  },
}

/** Normalize `<org|local|_>/pkg/fn@release` -> `pkg/fn` for template lookup. */
export function canonicalToolId(toolId: string | null | undefined): string {
  if (!toolId) return ""
  const withoutRelease = (toolId.trim().split("@")[0] ?? "").replace(/^\/+|\/+$/g, "")
  if (!withoutRelease) return ""
  const parts = withoutRelease.split("/").filter(Boolean)
  return (parts.length >= 2 ? parts.slice(-2).join("/") : parts[0] ?? "").toLowerCase()
}

/** Whether a field value holds no user-written prompt text or custom list structure (empty string or untouched default list rows). */
export function isEmptyPromptFieldValue(value: unknown, schemaField?: ToolField): boolean {
  if (value == null) return true
  if (typeof value === "string") return value.trim() === ""
  if (Array.isArray(value)) {
    if (value.length === 0) return true
    if (schemaField?.type === "group" && schemaField.list) {
      const defaults = fullRows(schemaField, [])
      if (value.length !== defaults.length) return false
      return value.every((item, index) => {
        if (item == null) return true
        if (typeof item !== "object" || Array.isArray(item)) return false
        const row = item as Record<string, unknown>
        const fallback = defaults[index] ?? {}
        return Object.entries(row).every(([key, v]) => {
          if (v == null) return true
          if (typeof v === "string") return v.trim() === ""
          return JSON.stringify(v) === JSON.stringify(fallback[key])
        })
      })
    }
    return value.every((item) => {
      if (item == null) return true
      if (typeof item === "string") return item.trim() === ""
      if (typeof item === "object") {
        return Object.values(item as Record<string, unknown>).every((v) => typeof v !== "string" || v.trim() === "")
      }
      return false
    })
  }
  return false
}

/** Normalize an indexed field place (`beats.0.description`) to its template key (`beats.description`). */
function templatePlace(place: string): string {
  return place.replace(/\.\d+(?=\.|$)/g, "")
}

/** Starter prompt fields for a brand-new blank box of `tool`, merged with schema list defaults. */
export function starterPromptFields(tool: Tool): Record<string, unknown> {
  const starter = PROMPT_TEMPLATES[canonicalToolId(tool.id)]?.starter
  if (!starter) return {}
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(starter)) {
    const schemaField = tool.fields.find((field) => field.field === key)
    if (!schemaField) continue
    if (Array.isArray(value) && schemaField.type === "group" && schemaField.list) {
      const defaults = fullRows(schemaField, [])
      out[key] = value.map((row, index) => ({ ...(defaults[index] ?? {}), ...row }))
    } else if (typeof value === "string" && (schemaField.type === "prompt" || schemaField.type === "words")) {
      out[key] = value
    }
  }
  return out
}

/** Starter prompt fields filtered to only those keys currently empty in `existing`. */
export function emptyStarterPromptFields(tool: Tool, existing: Record<string, unknown>): Record<string, unknown> {
  const starters = starterPromptFields(tool)
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(starters)) {
    const schemaField = tool.fields.find((field) => field.field === key)
    if (isEmptyPromptFieldValue(existing[key], schemaField)) out[key] = value
  }
  return out
}

/** Placeholder text for a prompt/words field, preferring the model's template hint over a plain label. */
export function promptPlaceholder(toolId: string | null | undefined, place: string, fallback?: string | null): string | undefined {
  const spec = PROMPT_TEMPLATES[canonicalToolId(toolId)]
  const hint = spec?.placeholders[templatePlace(place)]
  return hint ?? fallback ?? undefined
}
