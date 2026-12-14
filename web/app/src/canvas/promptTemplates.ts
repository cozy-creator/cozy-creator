import type { Tool, ToolField } from "../api/calcifer"
import { fullRows } from "./controls"
import type { Row } from "./text"

/**
 * Starter prompt examples and clear-state placeholders for models that use structured
 * prompt templates. Plain natural-language models (SDXL, FLUX, Qwen-Image, P-H3-Image,
 * LTX-2.5, etc.) intentionally stay empty.
 *
 * MiniMax-H3 templates follow the official guides verbatim:
 * - T2VA / I2VA / FL2VA / L2VA: `MiniMaxAI/MiniMax-H3/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`
 * - Full-Reference & Video Editing: `MiniMaxAI/MiniMax-H3/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`
 * - Image T2I & Reference Editing: `MiniMax-AI/MiniMax-H3-Image/skills/h3-image-prompt-writing/references/{t2i-en.txt,edit-en.txt}`
 *
 * Every syntax element is also checked against Calcifer's mention parser (`crates/calcifer/src/project/graph.rs`
 * and `crates/api/builtins/*.json` `reserved` tags) so starters never trigger spurious missing-mention warnings.
 */
interface PromptTemplateSpec {
  /** Concise editable example pre-filled only when creating a brand-new blank box. */
  starter?: Record<string, string | Row[]>
  /** Starter keys populated ONLY on a brand-new blank box (never injected into tool swaps, existing media, or `madeFrom` drops). */
  blankOnly?: readonly string[]
  /** Multi-line placeholder shown when a prompt field is cleared; keyed by normalized place (`beats.description`). */
  placeholders: Record<string, string>
}

const PROMPT_TEMPLATES: Record<string, PromptTemplateSpec> = {
  "minimax-h3/generate": {
    // Official T2VA Case 1 from `VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (§2.1, §2.2, §4.1–4.7, §5):
    // T2VA starter leaves `summary` empty and opens with `[Shot 1]` style + composition, natural camera
    // motion (type + amplitude + speed), speaker `(S1)` + `<d>[Language] ...</d>`, `[Shot 2] At MM:SS.mmm,`,
    // plus `soundscape` (`overall_soundscape`) and `music` (`non_diegetic_music`).
    // Because `summary` starts blank, its placeholder immediately shows the official 3-block Ref2VA
    // template (`subject_definitions:`, `summary:` with `[reference generation]`, `retention_analysis:`)
    // from `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (§3, §5).
    starter: {
      beats: [
        {
          description: [
            "[Shot 1] Live-action, cinematic, a medium-wide shot frames a baker opening the shutters of a small street bakery before sunrise. The camera pushes in with small amplitude at slow speed as the middle-aged baker with a calm, slightly raspy voice (S1) places a fresh loaf on the wooden counter and says: <d>[English] First batch of the morning.</d>",
            "[Shot 2] At 00:05.000, the camera cuts to a close-up of steam rising from the sliced bread while the baker's final words carry over from the previous shot.",
          ].join("\n"),
        },
      ],
      soundscape:
        "Wooden shutters scrape open over a quiet street as trays clink softly inside the bakery. The doorbell rings once, followed by light footsteps and the crisp sound of bread being sliced.",
      music:
        "A soft acoustic-guitar pattern at a moderate tempo, joined by sparse upright-bass notes and a gentle fade at the end.",
    },
    blankOnly: ["soundscape", "music"],
    placeholders: {
      summary: [
        "subject_definitions:",
        "<asset> is the character shown in <Picture 1>.",
        "summary:",
        "[reference generation] One-sentence overview of the target shot and how each <asset> is used.",
        "retention_analysis:",
        "<asset>: fully_preserved - keep the subject's identity and look; place them in the new scene and motion.",
        "(Optional: leave blank for plain text-to-video, or omit subject_definitions/retention_analysis to let Cozy auto-fill them from <asset> mentions.)",
      ].join("\n"),
      "beats.description": [
        "[Shot 1] Style, initial composition, subjects, action, and camera motion (e.g. pushes in with small amplitude at slow speed). Speaker (S1) says: <d>[English] verbatim dialogue.</d>",
        "[Shot 2] At 00:05.000, the camera cuts to ... (use <scenetrans> across cuts, <cutoff> if truncated, \"quoted text\" for visible signs)",
      ].join("\n"),
      soundscape:
        "1–4 sentences of ambient sound, physical action sounds, and non-verbal human sounds across the video (no dialogue or music; leave blank for N/A).",
      music:
        "1–3 sentences of audience-only background music: instrumentation, tempo, rhythm, and dynamics (no abstract mood words; leave blank for N/A).",
    },
  },
  "minimax-h3/edit": {
    // Official Video Editing structure from `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (§3, §5) and
    // Cozy's plate-edit pipeline (`plates.rs` / `minimax_h3_app.rs`, where the guide `plate` travels
    // via DiT `guide_rows` rather than Qwen3-VL `<Video 1>`): avoid unbound `<Video 1>` labels,
    // keep `[video editing]` truthful, and use plain `At MM:SS.mmm,` for continuous timed changes.
    starter: {
      summary:
        "[video editing] Replace the daylight exterior with steady twilight rain and warm streetlamp reflections while preserving the subject's motion, framing, and camera movement.",
      beats: [
        {
          description: [
            "[Shot 1] Live-action, cinematic, cool twilight ambient light and steady falling rain replace the original daylight while preserving the subject's performance, framing, and camera movement. Raindrops streak across the frame and shimmer on the wet pavement as warm streetlamps reflect in the puddles.",
            "At 00:05.000, wind blows mist through the lamp glow and wet surfaces darken as the rain intensifies.",
          ].join("\n"),
        },
      ],
    },
    placeholders: {
      summary: [
        "subject_definitions:",
        "<asset> is the character shown in <Picture 1>.",
        "summary:",
        "[video editing + reference generation] Summarize what changes over the guide plate, what stays preserved, and how each <asset> is used (or [video editing] for plate-only edits with no image refs).",
        "retention_analysis:",
        "<asset>: fully_preserved - keep the subject's identity and look while following the guide plate's motion and framing.",
        "(Optional: omit subject_definitions/retention_analysis to let Cozy auto-fill them from <asset> mentions.)",
      ].join("\n"),
      "beats.description": [
        "[Shot 1] Describe visual style, visible changes over the plate, preserved elements, and synchronized sound.",
        "At 00:05.000, continuous timed change (or [Shot 2] At 00:05.000, the shot cuts to ...; speaker (S1) says: <d>[English] verbatim dialogue.</d>)",
      ].join("\n"),
    },
  },
  "minimax-h3-image/generate": {
    // Official T2I structure from `MiniMax-AI/MiniMax-H3-Image/skills/h3-image-prompt-writing/references/t2i-en.txt`:
    // Task/medium before style -> layout & viewpoint -> concrete physical state/contact -> visible light/materials -> explicit text or no-text statement.
    starter: {
      instructions:
        "A naturalistic photograph of a woman potter seated at a pottery wheel in a sunlit workshop, viewed from her left side at hand level. A medium composition frames her profile, shoulders, forearms, hands, and the complete bowl centered on the wheel head. She leans slightly forward and looks down as her left hand supports the outer wall while the fingertips of her right hand shape the inner rim, wet slip catching fine concentric ridges in the clay. Soft sunlight enters from a side window, highlighting the moisture on the clay and casting gentle shadows beneath her wrists, while a worn wooden workbench and shelves recede out of focus behind her. Warm earth tones, natural skin texture, and subtle workshop wear. The image contains no text, letters, or numbers.",
    },
    placeholders: {
      instructions: [
        "T2I: State what the image is, layout/viewpoint, subjects and physical action, then concrete materials, lighting, and exact \"quoted text\" (or \"The image contains no text, letters, or numbers.\").",
        "Edit with <asset> references: Define each <Subject 1> from <asset>, start with \"The target image...\", state what is fully/partially preserved, then describe the changed details.",
      ].join("\n"),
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

/** Starter prompt fields filtered to only those keys currently empty in `existing`.
 *  `blankOnly` keys (such as below-the-fold `soundscape`/`music` examples) are included only when
 *  `includeBlankOnly` is true (brand-new blank boxes), never on tool swaps or `madeFrom` drops. */
export function emptyStarterPromptFields(
  tool: Tool,
  existing: Record<string, unknown>,
  includeBlankOnly = false,
): Record<string, unknown> {
  const spec = PROMPT_TEMPLATES[canonicalToolId(tool.id)]
  const blankOnly = includeBlankOnly ? null : new Set(spec?.blankOnly ?? [])
  const starters = starterPromptFields(tool)
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(starters)) {
    if (blankOnly?.has(key)) continue
    const schemaField = tool.fields.find((field) => field.field === key)
    if (isEmptyPromptFieldValue(existing[key], schemaField)) out[key] = value
  }
  return out
}

/** On-demand starter example text for one prompt/words field (e.g. `instructions`, `beats.0.description`, `soundscape`). */
export function promptStarter(toolId: string | null | undefined, place: string): string | undefined {
  const starter = PROMPT_TEMPLATES[canonicalToolId(toolId)]?.starter
  if (!starter) return undefined
  const direct = starter[place]
  if (typeof direct === "string") return direct
  const normalized = templatePlace(place)
  const dot = normalized.indexOf(".")
  if (dot < 0) return undefined
  const group = starter[normalized.slice(0, dot)]
  const member = normalized.slice(dot + 1)
  if (!Array.isArray(group) || !group.length) return undefined
  const value = group[0]?.[member]
  return typeof value === "string" ? value : undefined
}

/** Placeholder text for a prompt/words field, preferring the model's template hint over a plain label. */
export function promptPlaceholder(toolId: string | null | undefined, place: string, fallback?: string | null): string | undefined {
  const spec = PROMPT_TEMPLATES[canonicalToolId(toolId)]
  const hint = spec?.placeholders[templatePlace(place)]
  return hint ?? fallback ?? undefined
}
