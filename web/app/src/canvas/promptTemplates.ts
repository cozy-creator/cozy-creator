import type { Tool } from "../api/calcifer"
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
    placeholders: {
      instructions:
        "Describe the image, or mention canvas images with <name> (with Prompt upsampling off, name subjects inline like <Subject 1>).",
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

/** Normalize `_/pkg/fn@release` -> `pkg/fn` for template lookup. */
export function canonicalToolId(toolId: string | null | undefined): string {
  if (!toolId) return ""
  const withoutRelease = toolId.trim().split("@")[0] ?? ""
  return withoutRelease.replace(/^_\//, "").toLowerCase()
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

/** Placeholder text for a prompt/words field, preferring the model's template hint over a plain label. */
export function promptPlaceholder(toolId: string | null | undefined, place: string, fallback?: string | null): string | undefined {
  const spec = PROMPT_TEMPLATES[canonicalToolId(toolId)]
  const hint = spec?.placeholders[templatePlace(place)]
  return hint ?? fallback ?? undefined
}
