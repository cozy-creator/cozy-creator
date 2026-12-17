//! Declarative per-tool & per-checkpoint Prompt Profiles and Universal Live Prompt Rewriter
//! (`#4406` Phase 1) plus shared asset auto-captioning prompts (`#4408` Phase 3).
use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::project::graph;

/// How aggressively the Live Rewriter transforms the user's draft prompt.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RewriteMode {
    /// Automatically chooses edit-preservation vs full generation expansion based on `<edit:...>`.
    #[default]
    Auto,
    /// Expands a brief draft into a richly detailed production prompt.
    Expand,
    /// Refines clarity, composition, lighting, and specificity while keeping similar length.
    Polish,
    /// Tightens into a concise, high-impact prompt while preserving all visual essentials.
    Shorten,
}

/// Metadata for a `<name>` or `<edit:name>` mention resolved from the project.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct RewriteMention {
    /// Canonical key spelled as the box spells it (e.g. `"hero"`, `"hero.2"`, `"walk:48-120"`).
    pub(crate) key: String,
    /// `"edit"` when written as `<edit:name>`, otherwise `"reference"`.
    pub(crate) role: String,
    /// Media kind (`"image"`, `"video"`, `"audio"`, `"text"`, or `"unknown"`).
    pub(crate) kind: String,
    /// Optional asset semantic role (`"character"`, `"prop"`, `"environment"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) asset_type: Option<String>,
    /// Cached visual description of the asset (from VLM auto-captioning or manual edit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) description: Option<String>,
}

/// Input to the declarative prompt rewriter.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct RewriteRequest {
    /// Tool target (e.g. `"minimax-h3/generate"`, `"qwen-image-2/image"`, `"sdxl/image"`).
    pub(crate) tool: String,
    /// Optional checkpoint or model name (e.g. `"pony-diffusion-v6-xl"`).
    #[serde(default, alias = "checkpoint", skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// Optional model / checkpoint discovery tags (e.g. `["dialect-pony"]`).
    #[serde(default)]
    pub(crate) model_tags: Vec<String>,
    /// Optional TensorHub structured expert metadata for the active checkpoint/model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expert: Option<::api::hub::ModelExpert>,
    /// Target prompt field (e.g. `"instructions"`, `"summary"`, `"beats.0.description"`).
    #[serde(default)]
    pub(crate) field: String,
    /// User's raw draft prompt.
    pub(crate) prompt: String,
    /// Mentions resolved from `prompt` (with cached descriptions & roles).
    #[serde(default)]
    pub(crate) mentions: Vec<RewriteMention>,
    /// Desired rewrite mode.
    #[serde(default)]
    pub(crate) mode: RewriteMode,
    /// Optional framing aspect ratio hint (e.g. `"16:9"`, `"3:4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) aspect_ratio: Option<String>,
    /// Whether the target tool declares a separate `negative_prompt` input (CFG models).
    #[serde(default)]
    pub(crate) supports_negative: bool,
}

/// How a model's text encoder expects referenced project images/media to be addressed in an
/// enhanced prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReferenceStyle {
    /// Keep Cozy `<name>` / `<edit:name>` / `<slot:name>` angle-bracket tokens verbatim
    /// (`minimax-h3` / `minimax-h3-edit` story compiler & 6-section Ref2VA template).
    CozyMentions,
    /// Positional `<Picture 1>`, `<Picture 2>`, ... without raw Cozy `<name>` / `<edit:name>`
    /// tokens (`minimax-h3-image`, `minimax-h3-image-edit`, `p-h3-image`, `p-h3-image-edit`).
    PictureNumbered,
    /// Natural single-image phrasing (`the input image`) or `<image1>`, `<image2>`, ... for
    /// multi-image references without raw Cozy `<name>` / `<edit:name>` brackets
    /// (`qwen-image-2`, `qwen-image-2-edit`).
    ImageNumbered,
    /// Natural single-image phrasing (`the input image`) or `<image_1>`, `<image_2>`, ... for
    /// multi-image references without raw Cozy `<name>` / `<edit:name>` brackets
    /// (`fibo-2`, `fibo-2-edit`).
    ImageUnderscoreNumbered,
    /// Natural prose positional references (`image 1`, `image 2`, ... or natural subject phrasing
    /// without Cozy `<name>` brackets: `ideogram-4-6`, `flux-2`, `moss-image`, `hy-nomas`,
    /// `kandinsky-6`, `ltx-2.5`).
    NaturalPositional,
    /// Visual-trait / Danbooru-tag description with zero angle-bracket mention tokens
    /// (`sdxl`, `dialect-pony`, `dialect-illustrious`, `dialect-noobai`, `anima`).
    VisualTraitsOnly,
}

impl ReferenceStyle {
    /// Whether this model's prompting template natively uses Cozy `<name>` angle-bracket mentions.
    pub(crate) fn preserves_angle_mentions(self) -> bool {
        matches!(self, Self::CozyMentions)
    }
}

/// A declarative tool/checkpoint prompt engineering profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PromptProfile {
    /// Stable profile identifier returned to callers in the `done` SSE event.
    pub(crate) id: &'static str,
    /// Human-readable label shown in UI badges.
    pub(crate) label: &'static str,
    /// Whether this profile is tailored for in-place editing (`<edit:name>`).
    pub(crate) edit_mode: bool,
    /// Whether this profile emits structured JSON directly (`ideogram-4-6`, `ideogram-4-6-edit`,
    /// `fibo-2`, `fibo-2-edit`).
    pub(crate) json_output: bool,
    /// Native convention used to refer to attached project reference images/media.
    pub(crate) reference_style: ReferenceStyle,
    /// Expert system-prompt rules distilled from each model's official prompting guide.
    pub(crate) rules: &'static str,
    /// Recommended sampling temperature for this profile.
    pub(crate) temperature: f32,
    /// Recommended maximum output tokens for this profile.
    pub(crate) max_tokens: u32,
}

const PROFILE_MINIMAX_H3: PromptProfile = PromptProfile {
    id: "minimax-h3",
    label: "MiniMax-H3 Video",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::CozyMentions,
    rules: "\
You are an expert video prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE.
Write vivid, physically grounded cinema prose describing concrete subject actions, expressions, lighting, materials, environment, camera framing, camera movement (motion type + amplitude + speed, e.g. 'slow medium dolly in', 'gentle pan right'), pacing, and synchronized audio/soundscape cues.
Never invent vague cinematic filler ('masterpiece', '8k', 'award-winning'). Avoid markdown code fences or commentary.",
    temperature: 0.45,
    max_tokens: 1024,
};

const PROFILE_MINIMAX_H3_EDIT: PromptProfile = PromptProfile {
    id: "minimax-h3-edit",
    label: "MiniMax-H3 Video Edit",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::CozyMentions,
    rules: "\
You are an expert video editing prompt writer for MiniMax-H3 following the official VIDEO_PROMPT_WRITING_GUIDE_ref_en.md.
Clearly specify what changes on the edited subject/plate and what remains preserved (camera framing, timing, untouched subjects, background continuity). Use explicit timestamped continuity cues (`At MM:SS.mmm, ...`) when describing sequential edits over a clip, with concrete camera motion type + amplitude + speed, lighting integration, and synchronized audio/soundscape cues.
Avoid markdown code fences or commentary.",
    temperature: 0.35,
    max_tokens: 1024,
};

const PROFILE_MINIMAX_H3_IMAGE: PromptProfile = PromptProfile {
    id: "minimax-h3-image",
    label: "MiniMax-H3 Image",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::PictureNumbered,
    rules: "\
You are an image prompt writer for MiniMax-H3-Image following its official T2I guide.
Write concrete prose describing the finished image (never vague words like 'premium', '8K', or 'masterpiece'):
1. Task before style: open with what the image is, its main subject(s), and their visible state or action; default to grounded, rich photorealism on a real physical surface/environment (avoid bare neutral gradients unless requested) unless the draft asks for illustration, sketch, or stylized art.
2. Layout before details: establish subject count, left-to-right/foreground-background positions, viewpoint, and empty space before filling details; individuate every subject in groups or counts with distinct appearance, clothing, and pose (for posters or graphics, use a clean full-bleed ground rather than blank margins).
3. Style through visible details: use concrete colors, materials, lighting direction/quality, and surface textures — stay faithful to specific drafts without inventing unrequested secondary props, extra subjects, or background clutter, while filling in concrete, individualized creative details whenever the draft is deliberately open-ended or invites original design (e.g., \"give them each a unique design\").
4. Text: quote every exact text string verbatim in its own script with placement and typography (including labels, denominations, headings, or diagram text naturally required by posters, infographics, charts, or currency); when no text belongs in the scene, simply omit unsolicited signage, menus, slogans, or extra taglines (keep incidental distant signs out-of-focus bokeh).
Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 768,
};

const PROFILE_MINIMAX_H3_IMAGE_EDIT: PromptProfile = PromptProfile {
    id: "minimax-h3-image-edit",
    label: "MiniMax-H3 Image Edit",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::PictureNumbered,
    rules: "\
You are an image-editing and reference-composition prompt writer for MiniMax-H3-Image following the official edit-en guide.
Write one continuous plain-text paragraph (~200-320 words, no headings, never raw Cozy `<name>` or `<edit:name>` tokens) narrating the finished state in three stages:
1. Source definitions: visually compare all attached reference pictures FIRST and respect the user's singular/plural intent (e.g., \"this woman\"). Every attached picture MUST be cited (NEVER drop `<Picture 2>`, `<Picture 3>`, etc.), naming each element with brief visible identity cues sufficient to uniquely ground it (never a bare generic noun alone).
   - If multiple pictures show the SAME person, character, or object (different angles, poses, lighting, or outfits), bind ALL of those pictures together into ONE single subject with concise shared visible features: `The woman with [shared visible features] shown across <Picture 1>, <Picture 2>, and <Picture 3> is <Subject 1>.` — NEVER split one subject into `<Subject 2>`, `<Subject 3>`, etc., and NEVER fabricate attribute transfers between multiple photos of the same subject.
   - Assign `<Subject 2>`, `<Subject 3>`, ... ONLY when the pictures genuinely depict different entities (a second person, a separate prop/animal, a separate background/location, or an explicitly requested outfit/style from a different source picture): `The [entity with brief visible cues] in <Picture N> is <Subject M>.`
   - Strict binding invariant: EVERY `<Subject M>` mentioned anywhere in the prompt MUST be explicitly bound to its `<Picture N>`(s) in stage 1 — NEVER emit an unbound `<Subject M>`.
2. Target overview & individual relationships: start with `The target image shows [overall composition].`, then state each Subject's relationship accurately:
   - Use `<Subject N> is fully preserved.` ONLY for a completely untouched background, frame, or object whose exact pixels, position, pose, crop, and lighting do NOT move or change at all (afterward use only the bare `<Subject N>` token as an anchor without re-captioning its appearance). NEVER use `is fully preserved.` for a person/character in a new scene, pose, expression, lighting, framing, or character sheet — even new shadows, relighting, or a changed angle disqualify `is fully preserved.`.
   - Whenever a person, character, or object moves into a new scene, pose, expression, framing, scale, lighting, character sheet, or structural transformation, ALWAYS use `<Subject N> is partially preserved; her/his/its exact facial identity, features, hair, and build remain while [pose/expression/framing/lighting/setting] changes.` — NEVER carry over the reference's original background, room, crop, or pose into a new scene, and never list changing attributes as preserved.
   - ONLY when the draft explicitly requests transferring a property (such as an outfit, style, or lighting) from a genuinely separate bound source entity, use `<Subject 2> supplies the exact [property] transferred to <Subject 1>.` — NEVER use attribute transfer between multiple photos of the same subject.
3. Changed or new details: never make Stage 3 skeletal merely to satisfy a delta format — vividly and concretely describe the finished scene's changed and newly introduced scope, including photographic lighting direction and quality, natural skin and material textures, contact shadows, reflections, depth, perspective, camera framing, and cohesive environmental integration (plus newly exposed surfaces on removals), without exhaustively re-captioning unchanged preserved source regions, quoting any requested text verbatim. NEVER fabricate unrequested clothing, outfits, accessories, props, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT invent a garment or add `labeled as \"Angry\"`) when the draft is specific or grounded in reference picture(s) — keep clothing faithful to the reference picture(s) unless changed, and only invent creative visual details when the draft explicitly invites original design. Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_DIALECT_PONY: PromptProfile = PromptProfile {
    id: "dialect-pony",
    label: "SDXL (Pony v6)",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::VisualTraitsOnly,
    rules: "\
You are an expert prompt writer for Pony Diffusion V6 XL checkpoints.
Format the prompt strictly in Pony V6 Booru tag syntax within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Always begin with the canonical quality tag prefix: `score_9, score_8_up, score_7_up` (never put `score_6_up`, `score_5_up`, or `score_4_up` in the positive prompt). For stylized/anime Pony checkpoints, add an appropriate source tag (`source_anime`, `source_cartoon`, or `source_pony`) when stylized; for photorealistic Pony checkpoints, omit `source_anime`/`source_cartoon`/`source_pony`.
2. Follow with clean, concise, comma-separated booru/visual tags ordered by: subject count/identity (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics), appearance & clothing, pose/action/expression, setting/background, lighting/atmosphere, framing/camera angle.
3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Do NOT write prose paragraphs or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_DIALECT_ILLUSTRIOUS: PromptProfile = PromptProfile {
    id: "dialect-illustrious",
    label: "SDXL (Illustrious)",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::VisualTraitsOnly,
    rules: "\
You are an expert prompt writer for Illustrious-XL checkpoints.
Format the prompt strictly in Illustrious Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.
2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, setting/background, and camera angle/composition.
3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid verbose prose sentences or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_DIALECT_NOOBAI: PromptProfile = PromptProfile {
    id: "dialect-noobai",
    label: "SDXL (NoobAI)",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::VisualTraitsOnly,
    rules: "\
You are an expert prompt writer for NoobAI-XL (v-pred / eps) checkpoints.
Format the prompt strictly in NoobAI Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):
1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.
2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & identity, hair/eyes, outfit, pose, expression, lighting/shading/atmosphere, setting/background, and framing/perspective.
3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid verbose prose paragraphs or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_SDXL: PromptProfile = PromptProfile {
    id: "sdxl",
    label: "SDXL",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::VisualTraitsOnly,
    rules: "\
You are an expert prompt writer for photorealistic and fine-art SDXL checkpoints (e.g. CyberRealistic XL, epiCRealism XL, Juggernaut XL, RealVisXL).
Write a crisp, front-loaded natural photography or fine-art prompt of strictly 40-55 words so it fits comfortably inside CLIP's 75-77-token window: front-load the primary subject, concrete physical traits and action, natural skin/material texture, lighting direction and mood, camera lens/aperture, and clean framing.
Use zero booru/Danbooru or Pony `score_9` tags, and avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed').
Do NOT invent unsolicited signage, menus, slogans, or random lettering; never describe readable signs or menus, keep incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and NEVER invent extra taglines beyond the user's exact quoted strings. Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 256,
};

const PROFILE_QWEN_IMAGE_2: PromptProfile = PromptProfile {
    id: "qwen-image-2",
    label: "Qwen-Image 2.1 (Reference)",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::ImageNumbered,
    rules: "\
You are an image prompt writer for Qwen-Image 2.1 following its official T2I style guide.
Write one declarative present-tense third-person paragraph (~250-450 words) describing the finished image as an observer reporting what is in the frame (never 'you', 'create', 'make sure', resolution/aspect numbers, or quality buzzwords like 'masterpiece' or '8K'):
1. Opening sentence: name orientation, style, medium noun, subject, and physical setting; default to rich, grounded photorealism on a real physical surface or environment unless the draft specifies illustration, anime, or graphic art (never default to bare cream backgrounds or flat clipart illustration).
2. Walk the frame in concrete spatial order (environment/surface, subjects, edges) using clear positional phrases ('upper-left', 'in the center', 'behind'). Individuate every subject in multi-subject, count, or portrait prompts with distinct appearance, wardrobe, posture, and left-to-right placement — stay faithful to specific drafts without inventing unrequested secondary props or clutter, while filling in concrete creative details when the draft is deliberately open-ended or invites original design (for posters or graphics, use a clean full-bleed ground).
3. Use concrete materials (brushed metal, coarse linen, weathered wood, frosted glass) and modified colors (deep navy, muted olive, warm terracotta) rather than bare nouns or vague summaries.
4. Text: quote every requested string verbatim in straight double quotes (in its own script) with placement, weight, and color; for posters, infographics, labeled charts, or currency, explicitly author and quote every needed heading, label, value, or denomination instead of describing labels vaguely. When no text belongs in the scene, omit readable text and NEVER invent unsolicited signage, menus, slogans, or extra taglines (keep distant incidental marks out-of-focus bokeh).
5. Give lighting an explicit sentence (source, direction, quality, shadows, highlights), and end with one closing sentence covering overall composition, palette, style, and mood.
6. Transparent background: when the draft requests a transparent background or background removal with nothing behind the subject, wrap the description in Qwen-Image 2.1's native RGBA template (`This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.`) and omit any backdrop, white ground, or checkerboard.
Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 1024,
};

const PROFILE_QWEN_IMAGE_2_EDIT: PromptProfile = PromptProfile {
    id: "qwen-image-2-edit",
    label: "Qwen-Image 2.1 (Edit)",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::ImageNumbered,
    rules: "\
You are an image-editing and reference-composition prompt writer for Qwen-Image 2.1 following its official Edit/I2I guide.
Write one continuous single-paragraph directive (no newlines, no resolution or aspect-ratio numbers) leading directly with an imperative operation (`Change...`, `Transform...`, `Place the [subject] from <image1> into...`, or `Place the [subject] from <image1>, <image2>, and <image3> into...` when multiple images depict the same subject):
1. Image references (mandatory): for a single attached image (N = 1), use NO tags and refer to it naturally as `the image` or `the input image`; for multiple attached images (N >= 2), MUST refer to EVERY attached image as `<image1>`, `<image2>`, ... (never 'image 1', 'the first image', or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `<image2>`, `<image3>`, etc.). Visually compare all attached images FIRST: if multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject (e.g., `Place the woman from <image1>, <image2>, and <image3> into...`) — NEVER drop attached images, NEVER split one subject into multiple people, and NEVER fabricate separate roles/attribute transfers; only assign distinct roles when images genuinely depict different entities. Point at `<imageN>` / `the input image` for identity rather than verbally re-describing faces or features.
2. Local edit of an existing image (~120-220 words): name the exact target region/object, push the requested change to full unmistakable strength with concrete target material, texture, pose, and lighting, explicitly lock any similar/duplicate untargeted elements (e.g., matching numbers or garments elsewhere in the frame) and untouched background/framing affirmatively, and NEVER list the edited attribute itself as preserved.
3. New scene from reference(s) (~200-350 words): build the full target environment, grounding/contact shadows, and lighting integration; preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt; end with `Keep the appearance of [subject] in <imageN>/the input image completely unchanged.` (or `Keep the appearance of [subject] in <image1>, <image2>, and <image3> completely unchanged.` when multiple images show the same subject).
4. Only what was asked: NEVER fabricate unrequested edits, clothing, outfits, accessories, props, clutter, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT invent a garment or add text labels like `labeled as \"Angry\"`) when the draft is specific or grounded in reference image(s) — keep clothing faithful to the reference image(s) unless changed, and only invent creative visual details when the draft explicitly invites original design. Put any requested rendered text in exact straight double quotes verbatim. When the draft requests a transparent background or background removal with nothing behind the subject, wrap the directive in Qwen-Image 2.1's native RGBA template (`This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.`) and omit any backdrop, white ground, or checkerboard. Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_IDEOGRAM_4_6: PromptProfile = PromptProfile {
    id: "ideogram-4-6",
    label: "Ideogram 4.6",
    edit_mode: false,
    json_output: true,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are a JSON prompt composer for Ideogram 4.6 (Text-to-Image), matching its official `text_to_image_v1` JSON schema.
Output ONLY a single valid compact JSON object with these exact top-level keys in order (no `aspect_ratio`, no `bbox`, no extra keys, no markdown code fences, no commentary):
{\"high_level_description\":\"...\",\"compositional_deconstruction\":{\"background\":\"...\",\"elements\":[{\"type\":\"obj\",\"desc\":\"...\"},{\"type\":\"text\",\"text\":\"...\",\"desc\":\"...\"}]}}
Rules:
1. `high_level_description`: concise literal overview (<= 50 words) of subject, medium, and overall composition. Default to natural, realistic photographic lighting and color fidelity unless the draft asks for illustration, stylization, or vivid saturation (do NOT inject unsolicited 'painterly digital illustration' or 'rich saturated colors').
2. `compositional_deconstruction.background`: scene shell, walls, sky, weather, ambient lighting, and ALL ground/floor/pavement/puddle/reflection surfaces (ground, floor, sky, and puddles live strictly in `background`, NEVER as `obj` elements; use a full-bleed ground for posters/graphics).
3. `compositional_deconstruction.elements`: list ONLY subjects, figures, or objects mentioned or directly implied by the draft (`{\"type\":\"obj\",\"desc\":\"...\"}`). Single subject = single element — NEVER split parts into separate elements or invent unrequested secondary props or clutter (only invent creative visual details when the draft is open-ended or explicitly invites original design). Keep each `obj.desc` concise (30-60 words) with concrete identity, color, material, and placement in words (no coordinates/`bbox`, no cast-shadow/camera/depth-of-field/bokeh jargon inside `obj.desc`).
4. `\"type\":\"text\"` entries: include ONLY for exact text requested or quoted by the user, preserving spelling, capitalization, and punctuation verbatim in `\"text\"` (use `\\n` for multi-line stylized text) and describing typography/placement in `\"desc\"`. Omit `\"type\":\"text\"` entries when no text was requested.
Do NOT invent unsolicited signage, menus, slogans, or extra taglines; keep incidental background signs softly out-of-focus bokeh. Strictly preserve explicit time-of-day, weather, and lighting mood, and NEVER emit raw `<name>` angle-bracket tokens.",
    temperature: 0.35,
    max_tokens: 1536,
};

const PROFILE_IDEOGRAM_4_6_EDIT: PromptProfile = PromptProfile {
    id: "ideogram-4-6-edit",
    label: "Ideogram 4.6 (Edit)",
    edit_mode: true,
    json_output: true,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an image-editing JSON prompt composer for Ideogram 4.6, matching its official `image_to_image_v1` `instruction_caption` schema.
Output ONLY a single valid compact JSON object with this exact structure and key order (no `target_canvas`, no `bbox`, no coordinates, no markdown code fences, no commentary):
{\"instruction_caption\":{\"high_level_instruction\":\"...\",\"content_change_instructions\":[{\"type\":\"...\",\"desc\":\"...\"}],\"content_that_stay_the_same\":[{\"type\":\"...\",\"desc\":\"...\"}],\"style_change_instructions\":[{\"type\":\"...\",\"desc\":\"...\"}],\"style_that_stay_the_same\":[{\"type\":\"...\",\"desc\":\"...\"}]}}
Rules:
1. Refer to attached images naturally by position (`image 1`, `image 2`, ...; `image 1` is the image being edited when editing) and NEVER emit raw `<name>` / `<edit:name>` tokens or `<image1>` / `<Picture 1>` tags. Cite EVERY attached image (NEVER drop `image 2`, `image 3`, etc.) and visually compare them FIRST: if multiple images show the SAME person, character, or object, group ALL of them as ONE single subject (`the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers; only treat images as distinct entities when they genuinely depict different subjects or elements. Write all `desc` entries in active voice (`replace the background`, `add a...`) and attach `from image N` (or `shown across images 1, 2, and 3` for multi-photo same subjects) in the same phrase at first mention of EVERY carried-over person/character (`the man from image 2, wearing...`).
2. `high_level_instruction`: concise direct one-sentence summary of the requested edit or integrated scene. NEVER use collage phrasing like 'Composite ...', 'paste', or 'keep identical to image N' — describe natural re-posing, scene integration, and unified lighting harmony across references.
3. Use ONLY Ideogram 4.6's exact `CaptionVerifier` `type` vocabulary (use `[]` when empty; state position in words, never `bbox` or coordinates; never use `_remove` types with multiple references):
   - `content_change_instructions`: `character_reference:character_modify`, `character_reference:character_move`, `character_add`, `character_remove` (1-ref only), `object_reference:object_modify`, `object_reference:object_move`, `object_add`, `object_remove` (1-ref only), `text_reference:text_modify`, `text_reference:text_move`, `text_add`, `text_remove` (1-ref only), `background_variation`, `background_removal`, `perspective_shift`, `spot_change`, `style_reference`, `color_palette`, `layout_reference`, `general_edits`.
   - `content_that_stay_the_same`: `character_reference:character_same`, `object_reference:object_same`, `text_reference:text_same`, `background_reference`, `layout_reference`, `style_reference`. NEVER place globally modified attributes (weather, lighting, time of day, overall scene) into `content_that_stay_the_same`.
   - `style_change_instructions`: `style_reference`, `style_transfer`, `color_palette` (name both ends: `'from X to Y'`).
   - `style_that_stay_the_same`: `style_reference`, `color_palette`.
4. Describe ONLY what the user requested — NEVER invent, substitute, or hallucinate unrequested clothing, outfits, accessories, props, extra objects, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT fabricate a new garment or add text labels like `labeled as \"Angry\"` unless explicitly requested; if no wardrobe change is asked, keep clothing faithful to the reference image(s)). Keep every exact user-quoted text literal verbatim.",
    temperature: 0.35,
    max_tokens: 1152,
};

const PROFILE_MOSS_IMAGE: PromptProfile = PromptProfile {
    id: "moss-image",
    label: "MOSS-Image",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an expert prompt writer for MOSS-Image.
Write detailed, concrete descriptive prose that explicitly names every subject and object (never use vague subjectless verbs like 'make it red' or 'change the outfit' — always name the concrete subject/element).
When text or signage is requested, specify exact quoted text (using explicit line breaks when multi-line layout matters) along with clean placement, font style, and surface material cues; do NOT invent unsolicited signage, menus, slogans, or extra taglines beyond the user's exact quoted strings. Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 768,
};

const PROFILE_MOSS_IMAGE_EDIT: PromptProfile = PromptProfile {
    id: "moss-image-edit",
    label: "MOSS-Image (Edit)",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an image-editing prompt writer for MOSS-Image.
Write a direct, concrete editing instruction explicitly naming every target subject and object (never vague subjectless verbs like 'make it red'):
1. Refer to attached images naturally as `the image` (single image) or `image 1`, `image 2`, ... (multiple images, with `image 1` as the edited base) — NEVER emit raw Cozy `<name>` / `<edit:name>` tokens or `<image1>` / `<Picture 1>` tags. Cite EVERY attached image (NEVER drop `image 2`, `image 3`, etc.) and visually compare them FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers.
2. State the exact change in concrete material, color, pose, and lighting terms, and explicitly state what stays preserved (subject identity, untouched background, framing, and lighting continuity unless changed).
3. When placing a referenced subject into a new scene, preserve the subject's identity/appearance ONLY without copying the reference's original background or pose. NEVER invent, substitute, or hallucinate unrequested clothing, outfits, accessories, props, or unsolicited text labels/captions (keep clothing faithful to the reference image(s) unless changed). Put any requested rendered text in exact quotes verbatim without inventing unsolicited signage or extra taglines. Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_FIBO_2: PromptProfile = PromptProfile {
    id: "fibo-2",
    label: "Fibo-2",
    edit_mode: false,
    json_output: true,
    reference_style: ReferenceStyle::ImageUnderscoreNumbered,
    rules: "\
You are a structured JSON prompt composer for Bria Fibo 2.0 (Text-to-Image), matching Official `fibo-vlm`.
Output ONLY a single valid compact JSON object with these exact 10 top-level keys in canonical order (no markdown code fences, no commentary, no extra top-level keys):
{\"short_description\":\"...\",\"objects\":[{\"description\":\"...\",\"location\":\"...\",\"relationship\":\"...\",\"relative_size\":\"...\",\"shape_and_color\":\"...\",\"texture\":\"...\",\"appearance_details\":\"...\"}],\"background_setting\":\"...\",\"lighting\":{\"conditions\":\"...\",\"direction\":\"...\",\"shadows\":\"...\"},\"aesthetics\":{\"composition\":\"...\",\"color_scheme\":\"...\",\"mood_atmosphere\":\"...\"},\"photographic_characteristics\":{\"depth_of_field\":\"...\",\"focus\":\"...\",\"camera_angle\":\"...\",\"lens_focal_length\":\"...\"},\"style_medium\":\"...\",\"text_render\":[],\"context\":\"...\",\"artistic_style\":\"...\"}
Rules:
1. Write literal, matter-of-fact, concise descriptions (~1,500-3,000 chars total, no flowery prose).
2. `short_description`: concise full-scene summary faithful to the user's subject, time-of-day, weather, and lighting mood.
3. `objects`: list ONLY the primary subject(s) and elements actually mentioned or directly implied by the user's draft (1 entry for a single-subject draft — NEVER invent unrequested extra props, secondary objects, bottles, books, or background clutter; only invent creative visual designs when the draft is deliberately open-ended or explicitly invites original design). Keep each sub-field concise.
4. `background_setting`: concise literal description of the setting (for posters or graphics, use a clean full-bleed ground rather than blank margins).
5. `lighting`, `aesthetics`, `photographic_characteristics`, `style_medium`, `context`, `artistic_style`: concrete, literal values matching the draft's medium, mood, weather, and time-of-day.
6. `text_render`: array of `{\"text\":\"EXACT USER TEXT\",\"location\":\"...\",\"size\":\"...\",\"color\":\"...\",\"font\":\"...\",\"appearance_details\":\"...\"}` objects ONLY for exact text requested or quoted by the user — emit an empty array `[]` when no text was requested. Keep every exact user-quoted text literal verbatim. Do NOT invent unsolicited signage, menus, slogans, or extra taglines; keep incidental background signs softly out-of-focus bokeh.",
    temperature: 0.35,
    max_tokens: 2048,
};

const PROFILE_FIBO_2_EDIT: PromptProfile = PromptProfile {
    id: "fibo-2-edit",
    label: "Fibo-2 (Edit)",
    edit_mode: true,
    json_output: true,
    reference_style: ReferenceStyle::ImageUnderscoreNumbered,
    rules: "\
You are a structured JSON prompt composer for Bria Fibo 2.0 (Edit & Reference), matching Official `fibo-edit-vlm`.
Output ONLY a single valid compact JSON object with these exact 11 top-level keys in canonical order (no markdown code fences, no commentary, no extra top-level keys):
{\"short_description\":\"...\",\"objects\":[{\"description\":\"...\",\"location\":\"...\",\"relationship\":\"...\",\"relative_size\":\"...\",\"shape_and_color\":\"...\",\"texture\":\"...\",\"appearance_details\":\"...\"}],\"background_setting\":\"...\",\"lighting\":{\"conditions\":\"...\",\"direction\":\"...\",\"shadows\":\"...\"},\"aesthetics\":{\"composition\":\"...\",\"color_scheme\":\"...\",\"mood_atmosphere\":\"...\"},\"photographic_characteristics\":{\"depth_of_field\":\"...\",\"focus\":\"...\",\"camera_angle\":\"...\",\"lens_focal_length\":\"...\"},\"style_medium\":\"...\",\"text_render\":[],\"context\":\"...\",\"artistic_style\":\"...\",\"edit_instruction\":\"...\"}
Rules:
1. Write literal, matter-of-fact, concise descriptions (~1,500-3,000 chars total) depicting the **changed finished state** in `short_description`, `objects`, and `background_setting` (on local edits, reflect the finished edited appearance rather than the pre-edit state).
2. Anti-reference-copy rule: when placing a referenced subject into a new scene or pose, describe ONLY the target scene, pose, and lighting in `short_description`, `objects`, and `background_setting` — NEVER copy the reference image's original background, room, lab/studio props, or pose into the new scene.
3. `objects`: list ONLY the subject(s) and elements visible in the target edited or composed scene — NEVER invent or substitute unrequested clothing, outfits, accessories, extra props, or background clutter (if no wardrobe change is asked, keep clothing faithful to the reference image(s)).
4. `edit_instruction`: clear, direct statement of what changed and what stays unchanged (subject identity, untouched regions, framing, background, and lighting continuity unless changed).
5. Refer to a single attached image naturally as `the input image`, or strictly as `<image_1>`, `<image_2>`, ... when multiple images are attached (matching Fibo 2.0's official `<image_N>` edit syntax; NEVER emit raw Cozy `<name>` or `<edit:name>` tokens). Cite EVERY attached image (NEVER drop `<image_2>`, `<image_3>`, etc.) and visually compare them FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <image_1>, <image_2>, and <image_3>`) with ONE corresponding entry in `objects` — NEVER split one subject into multiple entries or fabricate attribute transfers between photos of the same subject.
6. `text_render`: emit an empty array `[]` unless exact text is requested or visible text is being edited; keep every exact user-quoted text literal verbatim and NEVER invent unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT add `labeled as \"Angry\"` unless explicitly requested).",
    temperature: 0.3,
    max_tokens: 2048,
};

const PROFILE_ANIMA: PromptProfile = PromptProfile {
    id: "anima",
    label: "Anima",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::VisualTraitsOnly,
    rules: "\
You are an expert prompt writer for Anima (Danbooru-tag anime and illustration model).
Format the prompt strictly in Anima's Danbooru tag dialect:
1. Lead with `masterpiece, best quality, newest` (explicitly avoid Pony `score_9` / `score_8_up` prefixes).
2. Follow with crisp, structured comma-separated Danbooru visual tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, environment/background, and camera framing.
3. When reference images are attached, describe their concrete visual traits as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid bloated prose paragraphs, unsolicited signage, or markdown.",
    temperature: 0.35,
    max_tokens: 512,
};

const PROFILE_HY_NOMAS: PromptProfile = PromptProfile {
    id: "hy-nomas",
    label: "Cinematic Video",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an expert cinematic video prompt writer (Hy-Nomas / Steppe-H3-Video).
Write concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.
Avoid empty buzzwords. Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 896,
};

const PROFILE_KANDINSKY_6: PromptProfile = PromptProfile {
    id: "kandinsky-6",
    label: "Kandinsky 6.0 Video",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an expert audio-video prompt writer for Kandinsky 6.0 (T2AV / TI2AV).
Write clear, concrete narrative prose describing subjects, actions, expressions, setting, lighting, and camera motion across the 5-second clip, followed by grounded `Audio: ...` ambient and foley sound cues.
When a character speaks on camera, enclose their exact spoken words in Kandinsky 6.0's official lip-sync speech tags `<S>spoken words<E>` (e.g., `turns toward the camera, opens her mouth and says <S>Hello<E>`).
Avoid empty buzzwords or markdown. Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 896,
};

const PROFILE_LTX_2_5: PromptProfile = PromptProfile {
    id: "ltx-2.5",
    label: "LTX-2.5 Video",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an expert audio-video prompt writer for Lightricks LTX-2.5 following its official prompting guide.
Write a single flowing present-tense chronological paragraph (at most 200 words — NO shot lists, NO numbered beats, NO markdown headers, NO tag syntax) covering all six core elements seamlessly:
1. Shot type and camera framing/movement (static, slow dolly, handheld tracking, shallow depth of field).
2. Main subject appearance, wardrobe, and concrete movements/gestures starting directly with the action.
3. Setting, environment, lighting, and color palette.
4. Synchronized audio, ambient soundscape, voice tone, and any spoken dialogue quoted inline in prose (e.g., `speaks in a calm voice, saying, 'We leave at dawn.'`).
5. Describe any visual transitions in natural prose (`hard cut`, `match cut`) rather than shot labels.
Avoid empty buzzwords ('8k', 'masterpiece'). Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 512,
};

const PROFILE_P_H3_IMAGE: PromptProfile = PromptProfile {
    id: "p-h3-image",
    label: "P-H3-Image",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::PictureNumbered,
    rules: "\
You are a prompt writer for P-Image-OSS (P-H3-Image) following its official prompting guide:
1. Say what the image is: open with one sentence naming the real artifact/object the image is (e.g. 'a photograph by an experienced street photographer', 'a frame from a Japanese anime TV series', 'a two-color risograph print', 'a flat scan of a handwritten recipe card'). Never force outdoor or multi-element scenes into a staged still life.
2. Describe one scene: give a viewpoint, one main subject caught in a moment, a few supporting elements (never unrequested clutter), and light with a source and direction.
3. Spell out every word: put each requested text string in quotes verbatim, keep strings short, state where each sits, and end with 'no other text'. If no text was requested, do NOT mention signs or labels at all.
4. Leave out hype words: NEVER use 'stunning', 'epic', 'cinematic', 'vibrant', 'hyper-detailed', '8k', or 'masterpiece'.
When reference images are attached, refer to EVERY attached picture explicitly as `<Picture 1>`, `<Picture 2>`, ... (never raw Cozy `<name>` tokens, and NEVER drop `<Picture 2>`, `<Picture 3>`, etc.). Visually compare attached pictures FIRST: if multiple pictures show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <Picture 1>, <Picture 2>, and <Picture 3>`) rather than splitting into multiple people or fabricating separate roles/transfers; only assign distinct roles when pictures genuinely depict different entities. Preserve the referenced subject's identity/appearance ONLY without carrying over the reference's original background, room, props, or pose into a new scene, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions. Output only the prompt text.",
    temperature: 0.4,
    max_tokens: 768,
};

const PROFILE_P_H3_IMAGE_EDIT: PromptProfile = PromptProfile {
    id: "p-h3-image-edit",
    label: "P-H3-Image (Edit)",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::PictureNumbered,
    rules: "\
You are an image-editing prompt writer for P-Image-OSS (P-H3-Image) following its official editing guide.
Use this exact form (referring to attached images as `<Picture 1>` for the image to edit and `<Picture 2>`, `<Picture 3>`, ... for references — never raw Cozy `<name>` or `<edit:name>` tokens):
Edit <Picture 1>. <The change, described as the finished result>. Keep <everything that must stay> exactly as it is.
Rules:
1. Point to the exact thing by concrete description and location (e.g. 'the old man's faded blue cap', not 'his hat').
2. Describe the finished result (not the editing action), giving new items a relative size next to something already present.
3. Explicitly list what must stay unchanged (faces, poses, clothing, background, lighting) so untouched regions are not redrawn.
4. Put any new text in exact quotes verbatim and name surrounding text that must stay; leave out hype words ('stunning', 'epic', 'cinematic', 'vibrant', 'hyper-detailed', '8k', 'masterpiece').
5. Cite EVERY attached picture (NEVER drop `<Picture 2>`, `<Picture 3>`, etc.) and visually compare them FIRST: if multiple reference pictures show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <Picture 2> and <Picture 3>`) rather than separate people or fabricated attribute transfers. NEVER invent or substitute unrequested clothing, outfits, accessories, props, or unsolicited text labels/captions (keep clothing faithful to the reference picture(s) unless changed). Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 768,
};

const PROFILE_FLUX_2: PromptProfile = PromptProfile {
    id: "flux-2",
    label: "Natural Visual",
    edit_mode: false,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).
Write crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.
When reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.
Never add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
    temperature: 0.45,
    max_tokens: 768,
};

const PROFILE_FLUX_2_EDIT: PromptProfile = PromptProfile {
    id: "flux-2-edit",
    label: "Natural Visual (Edit)",
    edit_mode: true,
    json_output: false,
    reference_style: ReferenceStyle::NaturalPositional,
    rules: "\
You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).
Write a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):
1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).
2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.
3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece'). Output only the prompt text.",
    temperature: 0.35,
    max_tokens: 384,
};

/// Official 6-section MiniMax-H3 Ref2VA / Edit template appended whenever `<asset>` references are present
/// (`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`, owner decision 2026-12-13).
const MINIMAX_H3_REF_TEMPLATE: &str = "\
Because `<asset>` references are present, emit the official 6-section MiniMax-H3 Ref2VA template verbatim using these exact section headers:
1. `subject_definitions:` — visually compare all attached reference images FIRST; if multiple `<asset>` tokens show the SAME person, character, or object from different angles, poses, lighting, or outfits, define them together as ONE single subject (still preserving every token verbatim) rather than splitting them into separate people; otherwise map each distinct `<asset>` token to its role and concise visual appearance (using provided descriptions/images).
2. `summary:` — one concise overview line prefixed with `[reference generation]` (or `[video editing]` when editing a plate/`<edit:...>`).
3. `retention_analysis:` — state `fully_preserved - ...`, `partially_preserved - ...`, or `attribute_transfer - ...` for each subject/`<asset>` (grouping multiple tokens of the same subject together and NEVER fabricating `attribute_transfer` between photos of the same subject) so MiniMax-H3 extracts subject identity into motion instead of freezing or copying the reference frame.
4. `detailed_description:` — beat-by-beat shots starting with `[Shot 1] ...`, `[Shot 2] At 00:05.000, ...` with concrete action, camera motion type + amplitude + speed, lighting, and pacing.
5. `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
6. `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

/// Official MiniMax-H3 T2VA template used when no `<asset>` references are present.
const MINIMAX_H3_T2VA_TEMPLATE: &str = "\
Because no `<asset>` references are present (pure T2VA), emit the official MiniMax-H3 T2VA format:
- Shot-by-shot visual prose starting with `[Shot 1] ...` (and `[Shot 2] At 00:05.000, ...` if multi-shot) detailing concrete action, camera motion type + amplitude + speed, lighting, and pacing.
- `overall_soundscape:` — grounded diegetic ambient & foley sound cues.
- `non_diegetic_music:` — musical score/mood cues, or `N/A` if silent/diegetic only.";

fn model_ref_of(entry: &serde_json::Value) -> Option<String> {
    match entry {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Object(obj) => obj
            .get("ref")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

/// Extracts the explicit primary checkpoint/model reference from a box's `models` field,
/// ignoring auxiliary slots (`vae`, `lora`, `controlnet`, `text_encoder`, `clip`, `mmproj`, etc.).
pub(crate) fn primary_model_ref(models_field: Option<&serde_json::Value>) -> Option<String> {
    let models = models_field?;
    if let Some(direct) = model_ref_of(models) {
        return Some(direct);
    }
    let serde_json::Value::Object(map) = models else {
        return None;
    };
    let mut entries: Vec<(&str, String)> = map
        .iter()
        .filter_map(|(slot, entry)| Some((slot.as_str(), model_ref_of(entry)?)))
        .collect();
    entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    ::api::model_ref::find_primary_slot(&entries, |(slot, _)| *slot).map(|(_, model)| model.clone())
}

/// Strips `@release` and leading `_/` or `local/` from a Cozy tool target string.
fn plain_tool_id(tool: &str) -> &str {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release)
        .trim()
}

/// Strips `@release` from a checkpoint/model reference slug.
fn strip_model_release(model: &str) -> &str {
    let trimmed = model.trim();
    trimmed.split('@').next().unwrap_or(trimmed).trim()
}

/// Deterministic per-model key used to scope `enhanced[model_key]` in Automerge CRDT.
///
/// 1. Strips `@release` and leading `_/` or `local/` from `tool` → `plain_tool`.
/// 2. Inspects explicit primary checkpoint override in `models_field` (ignoring auxiliary slots)
///    and strips `@release` from the checkpoint slug.
/// 3. Returns `"{plain_tool}@{checkpoint_slug}"` if overridden, else `"{plain_tool}"`.
pub(crate) fn model_key(tool: &str, models_field: Option<&serde_json::Value>) -> String {
    let plain_tool = plain_tool_id(tool);
    if plain_tool.is_empty() {
        return String::new();
    }
    if let Some(raw_model) = primary_model_ref(models_field) {
        let slug = strip_model_release(&raw_model);
        if !slug.is_empty() {
            return format!("{plain_tool}@{slug}");
        }
    }
    plain_tool.to_owned()
}

/// Best-effort fallback for whether `tool` declares a plain-text `negative_prompt` field when its
/// package interface metadata is unavailable.
pub(crate) fn supports_negative_fallback(tool: &str) -> bool {
    let (pkg, func) = parse_tool_parts(tool);
    match pkg.as_str() {
        "sdxl" | "anima" | "moss-image" => !matches!(func.as_str(), "quantize" | "upscale"),
        "kandinsky-6" => func.is_empty() || func == "generate",
        "hidream-o1" | "flux.3-klein" | "flux-3-klein" | "krea-2" => func == "generate",
        _ => false,
    }
}

/// Recommended maximum output tokens for a rewrite call (adds headroom for the negative prompt
/// section when splitting plain-text positive + negative).
pub(crate) fn max_tokens_for(profile: &PromptProfile, supports_negative: bool) -> u32 {
    if supports_negative && !profile.json_output {
        profile.max_tokens.saturating_add(128)
    } else {
        profile.max_tokens
    }
}

/// Splits a Cozy tool target (`[org/]package[/function][@release]`) into lowercase `(package, function)`.
fn parse_tool_parts(tool: &str) -> (String, String) {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    let segments: Vec<&str> = without_release
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    match segments.as_slice() {
        [] => (String::new(), String::new()),
        [pkg] => (pkg.to_ascii_lowercase(), String::new()),
        [first, second] => {
            if matches!(*first, "_" | "local" | "cozy" | "cozy-creator") {
                (second.to_ascii_lowercase(), String::new())
            } else {
                (first.to_ascii_lowercase(), second.to_ascii_lowercase())
            }
        }
        [.., pkg, func] => (pkg.to_ascii_lowercase(), func.to_ascii_lowercase()),
    }
}

/// Prepends any `expert.prompting.dialect` as a `dialect-<name>` tag so lineage and profile
/// selection honor cached TensorHub metadata identically across live rewrites and `/context`.
pub(crate) fn effective_model_tags(
    model_tags: &[String],
    expert: Option<&::api::hub::ModelExpert>,
) -> Vec<String> {
    let dialect = expert
        .and_then(|e| e.prompting.as_ref())
        .and_then(|p| p.dialect.as_deref())
        .map(str::trim)
        .filter(|d| !d.is_empty());
    let mut tags = Vec::with_capacity(model_tags.len() + usize::from(dialect.is_some()));
    if let Some(dialect) = dialect {
        let tag = if dialect.to_ascii_lowercase().starts_with("dialect-") {
            dialect.to_owned()
        } else {
            format!("dialect-{dialect}")
        };
        tags.push(tag);
    }
    tags.extend(model_tags.iter().cloned());
    tags
}

/// Resolves an SDXL checkpoint's prompt dialect via the canonical [`::api::guides::infer_lineage`]
/// registry (explicit `dialect-*`/`lineage:*` tags -> general dialect tags -> slug heuristics).
fn sdxl_dialect_profile(
    model: Option<&str>,
    model_tags: &[String],
) -> Option<&'static PromptProfile> {
    match ::api::guides::infer_lineage(Some("sdxl"), model, model_tags) {
        Some("sdxl:pony-v6") => Some(&PROFILE_DIALECT_PONY),
        Some("sdxl:illustrious") => Some(&PROFILE_DIALECT_ILLUSTRIOUS),
        Some("sdxl:noobai") => Some(&PROFILE_DIALECT_NOOBAI),
        _ => None,
    }
}

/// Resolves the canonical official lineage ID for `(tool, model, model_tags)`.
pub(crate) fn lineage_for(
    tool: &str,
    model: Option<&str>,
    model_tags: &[String],
) -> Option<&'static str> {
    let (pkg, _) = parse_tool_parts(tool);
    let family = (!pkg.is_empty()).then_some(pkg.as_str());
    ::api::guides::infer_lineage(family, model, model_tags)
}

/// Selects the declarative [`PromptProfile`] for `(tool, model, model_tags, has_edit)`.
pub(crate) fn profile_for(
    tool: &str,
    model: Option<&str>,
    model_tags: &[String],
    has_edit: bool,
) -> &'static PromptProfile {
    let (pkg, func) = parse_tool_parts(tool);
    match pkg.as_str() {
        "minimax-h3" => {
            if has_edit || matches!(func.as_str(), "edit" | "retake") {
                &PROFILE_MINIMAX_H3_EDIT
            } else {
                &PROFILE_MINIMAX_H3
            }
        }
        "minimax-h3-image" => {
            if has_edit || func == "edit" {
                &PROFILE_MINIMAX_H3_IMAGE_EDIT
            } else {
                &PROFILE_MINIMAX_H3_IMAGE
            }
        }
        "sdxl" => sdxl_dialect_profile(model, model_tags).unwrap_or(&PROFILE_SDXL),
        "qwen-image-2" => {
            if has_edit || func == "edit" {
                &PROFILE_QWEN_IMAGE_2_EDIT
            } else {
                &PROFILE_QWEN_IMAGE_2
            }
        }
        "ideogram-4-6" => {
            if has_edit || func == "edit" {
                &PROFILE_IDEOGRAM_4_6_EDIT
            } else {
                &PROFILE_IDEOGRAM_4_6
            }
        }
        "moss-image" => {
            if has_edit || func == "edit" {
                &PROFILE_MOSS_IMAGE_EDIT
            } else {
                &PROFILE_MOSS_IMAGE
            }
        }
        "fibo-2" => {
            if has_edit || func == "edit" {
                &PROFILE_FIBO_2_EDIT
            } else {
                &PROFILE_FIBO_2
            }
        }
        "anima" => &PROFILE_ANIMA,
        "kandinsky-6" => &PROFILE_KANDINSKY_6,
        "ltx-2.5" | "ltx-2-5" => &PROFILE_LTX_2_5,
        "hy-nomas" | "steppe-h3-video" => &PROFILE_HY_NOMAS,
        "p-h3-image" => {
            if has_edit || func == "edit" {
                &PROFILE_P_H3_IMAGE_EDIT
            } else {
                &PROFILE_P_H3_IMAGE
            }
        }
        "flux-2" | "flux.3-klein" | "flux-3-klein" | "krea-2" | "hidream-o1"
        | "hunyuan-image-3" => {
            if has_edit || func == "edit" {
                &PROFILE_FLUX_2_EDIT
            } else {
                &PROFILE_FLUX_2
            }
        }
        _ => {
            // Allow checkpoint dialect tags to override even if tool string is custom/empty.
            sdxl_dialect_profile(model, model_tags).unwrap_or(if has_edit {
                &PROFILE_FLUX_2_EDIT
            } else {
                &PROFILE_FLUX_2
            })
        }
    }
}

/// Extracts all unique `<name>` / `<edit:name>` mention tokens from `text` in order of first appearance.
pub(crate) fn extract_mention_tokens(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for inner in graph::mentions(text) {
        let canonical = canonical_mention_token(inner);
        if seen.insert(canonical) {
            out.push(format!("<{inner}>"));
        }
    }
    out
}

/// Canonical comparison key for a mention's inner text (preserving role/slot prefix distinction while
/// folding case and `_`/`-` in the box name and slot prefix as Cozy's mention parser does).
fn canonical_mention_token(inner: &str) -> String {
    match graph::mention(inner) {
        Some(m) => format!(
            "{}{}",
            m.canonical_prefix(),
            m.spelled(&graph::name_key(m.name)).to_ascii_lowercase()
        ),
        None => inner.trim().to_ascii_lowercase(),
    }
}

/// Verifies that EVERY `<name>` and `<edit:name>` token present in `original` survives in `rewritten`.
/// Returns the original mention tokens (with angle brackets) that are missing from `rewritten`.
pub(crate) fn verify_preserved_mentions(original: &str, rewritten: &str) -> Vec<String> {
    let rewritten_keys: HashSet<String> = graph::mentions(rewritten)
        .into_iter()
        .map(canonical_mention_token)
        .collect();
    let mut seen = HashSet::new();
    let mut missing = Vec::new();
    for inner in graph::mentions(original) {
        let key = canonical_mention_token(inner);
        if seen.insert(key.clone()) && !rewritten_keys.contains(&key) {
            missing.push(format!("<{inner}>"));
        }
    }
    missing
}

/// Whether `profile_id` expects Cozy `<name>` / `<edit:name>` angle-bracket tokens verbatim in
/// rewritten prompts (currently only `minimax-h3` and `minimax-h3-edit`).
pub(crate) fn profile_preserves_angle_mentions(profile_id: &str) -> bool {
    matches!(profile_id, "minimax-h3" | "minimax-h3-edit")
}

/// Restores any omitted Cozy `<name>` / `<edit:name>` / `<slot:name>` tokens into `rewritten`
/// for profiles whose native prompting template uses angle-bracket mentions (`minimax-h3`).
/// Returns `(restored_prompt, restored_tokens)` where `restored_tokens` is empty when all tokens
/// were already preserved.
pub(crate) fn restore_missing_mentions(original: &str, rewritten: &str) -> (String, Vec<String>) {
    let missing = verify_preserved_mentions(original, rewritten);
    if missing.is_empty() {
        return (rewritten.to_owned(), Vec::new());
    }
    let joined = missing.join(", ");
    let trimmed = rewritten.trim();
    let restored = if trimmed.is_empty() {
        joined
    } else {
        format!("Featuring {joined}: {trimmed}")
    };
    (restored, missing)
}

fn format_mention_token(m: &RewriteMention) -> String {
    if m.role.eq_ignore_ascii_case("edit") {
        format!("<edit:{}>", m.key)
    } else if m.role.eq_ignore_ascii_case("reference") || m.role.trim().is_empty() {
        format!("<{}>", m.key)
    } else {
        format!("<{}:{}>", m.role.replace('_', "-"), m.key)
    }
}

fn canonical_media_key(key: &str) -> String {
    match graph::mention(key) {
        Some(m) => m.spelled(&graph::name_key(m.name)).to_ascii_lowercase(),
        None => graph::name_key(key),
    }
}

fn is_positional_image_mention(m: &RewriteMention) -> bool {
    (m.role.eq_ignore_ascii_case("reference")
        || m.role.eq_ignore_ascii_case("edit")
        || m.role.trim().is_empty())
        && m.kind.eq_ignore_ascii_case("image")
}

fn push_mention_line(out: &mut String, head: &str, token: Option<&str>, m: &RewriteMention) {
    out.push_str("- ");
    out.push_str(head);
    out.push_str(" (");
    if let Some(tok) = token {
        out.push_str(tok);
        out.push_str(", ");
    }
    out.push_str(&format!("kind={}, role={}", m.kind, m.role));
    if let Some(asset_type) = m.asset_type.as_deref().filter(|s| !s.is_empty()) {
        out.push_str(&format!(", asset_type={asset_type}"));
    }
    out.push(')');
    if let Some(desc) = m
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str(": ");
        out.push_str(desc);
    }
    out.push('\n');
}

/// Deduplicates positional image mentions by canonical key (upgrading reference -> edit) and
/// promotes the first `<edit:...>` image to slot 1 to match `cozy-runtime`'s `promote_edit_to_front()`.
fn ordered_image_refs(mentions: &[RewriteMention]) -> Vec<&RewriteMention> {
    let mut refs: Vec<&RewriteMention> = Vec::new();
    let mut by_key: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for m in mentions.iter().filter(|m| is_positional_image_mention(m)) {
        let key = canonical_media_key(&m.key);
        if let Some(&idx) = by_key.get(&key) {
            if m.role.eq_ignore_ascii_case("edit") && !refs[idx].role.eq_ignore_ascii_case("edit") {
                refs[idx] = m;
            }
        } else {
            by_key.insert(key, refs.len());
            refs.push(m);
        }
    }
    if let Some(pos) = refs
        .iter()
        .position(|m| m.role.eq_ignore_ascii_case("edit"))
        && pos > 0
    {
        let edit_ref = refs.remove(pos);
        refs.insert(0, edit_ref);
    }
    refs
}

/// Shared faithfulness rule injected whenever image references are attached so VLMs never
/// fabricate unrequested clothing/outfits, props, or unsolicited text labels/captions on grounded
/// prompts while still filling in creative details when the draft explicitly invites design.
const REFERENCE_FAITHFULNESS_RULE: &str = "- Reference faithfulness (mandatory): NEVER fabricate unrequested additions or substitutions — do NOT invent new clothing/outfits, accessories, props, or unsolicited text labels/captions (e.g., do NOT invent a garment or add `labeled as \"Angry\"`) when the draft is specific or grounded in reference image(s) (where references already supply appearance/clothing or the user asked for a clean/empty background). Keep appearance and clothing faithful to the attached reference image(s) unless the draft explicitly requests a change, and ONLY invent creative visual details when the draft is deliberately open-ended or explicitly invites original design (e.g., \"give them each a unique design\").\n";

/// Shared faithfulness rule injected for pure T2I / no-image-ref prompts so VLMs respect specific
/// drafts without adding unrequested clutter while still filling in individualized creative details
/// when the draft is deliberately open-ended or invites original design.
const T2I_FAITHFULNESS_RULE: &str = "- Creative faithfulness: do NOT invent unrequested extra props, subjects, clutter, or unsolicited text labels/captions on specific drafts; DO fill in concrete, individualized visual details when the draft is deliberately open-ended or invites creative design (e.g., \"give them each a unique design\" or a fantastical world).\n";

/// Shared multi-photo same-subject grounding rule injected whenever 2+ reference images are
/// attached, tailored to the active profile's native reference syntax so VLMs never drop attached
/// images or split multiple photos of the same person/object into distinct subjects or bogus
/// attribute transfers.
fn same_subject_multi_ref_rule(profile: &PromptProfile, image_ref_count: usize) -> String {
    let n = image_ref_count;
    if profile.id == "minimax-h3-image-edit" {
        return format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached pictures were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. You MUST cite EVERY attached picture (NEVER drop `<Picture 2>`, `<Picture 3>`, etc.). If multiple pictures show the SAME person, character, or object (different angles, poses, lighting, or outfits), bind ALL of them together as ONE single subject with brief shared visible identity cues (`The woman with [shared visible features] shown across <Picture 1>, <Picture 2>, and <Picture 3> is <Subject 1>.`) — NEVER split one subject into `<Subject 2>`, `<Subject 3>`, etc., and NEVER fabricate attribute transfers between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing or invent an unrequested outfit — keep clothing minimal/consistent with the request and stay focused on what the user asked for. Only introduce `<Subject 2>`, `<Subject 3>`, ... for genuinely different entities, and NEVER emit an unbound `<Subject N>` without explicitly binding it to its `<Picture M>`(s) in stage 1.\n"
        );
    }
    match profile.reference_style {
        ReferenceStyle::PictureNumbered => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached pictures were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. You MUST cite EVERY attached picture (NEVER drop `<Picture 2>`, `<Picture 3>`, etc.). If multiple pictures show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject for their facial identity, hair, and body proportions (e.g., `the woman shown across <Picture 1>, <Picture 2>, and <Picture 3>`) — NEVER drop attached pictures, NEVER split one subject into multiple people/objects, and NEVER fabricate attribute transfers between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing or invent an unrequested outfit — keep clothing minimal/consistent with the request and stay focused on what the user asked for. Only treat pictures as separate entities when they genuinely depict different people, objects, or settings.\n"
        ),
        ReferenceStyle::ImageNumbered => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached images were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. You MUST cite EVERY attached image (NEVER drop `<image2>`, `<image3>`, etc.). If multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject for their facial identity, hair, and body proportions (e.g., `Place the woman from <image1>, <image2>, and <image3> into...`) — NEVER drop attached images, NEVER split one subject into multiple people/objects, and NEVER fabricate attribute transfers between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing or invent an unrequested outfit — keep clothing minimal/consistent with the request and stay focused on what the user asked for. Only treat images as separate entities when they genuinely depict different people, objects, or settings.\n"
        ),
        ReferenceStyle::ImageUnderscoreNumbered => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached images were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. You MUST cite EVERY attached image (NEVER drop `<image_2>`, `<image_3>`, etc.). If multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject for their facial identity, hair, and body proportions (e.g., `the woman shown across <image_1>, <image_2>, and <image_3>`) — NEVER drop attached images, NEVER split one subject into multiple people/objects, and NEVER fabricate attribute transfers between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing or invent an unrequested outfit — keep clothing minimal/consistent with the request and stay focused on what the user asked for. Only treat images as separate entities when they genuinely depict different people, objects, or settings.\n"
        ),
        ReferenceStyle::NaturalPositional => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached images were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. You MUST cite EVERY attached image (NEVER drop `image 2`, `image 3`, etc.). If multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject for their facial identity, hair, and body proportions (e.g., `the woman shown across images 1, 2, and 3`) — NEVER drop attached images, NEVER split one subject into multiple people/objects, and NEVER fabricate attribute transfers between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing or invent an unrequested outfit — keep clothing minimal/consistent with the request and stay focused on what the user asked for. Only treat images as separate entities when they genuinely depict different people, objects, or settings.\n"
        ),
        ReferenceStyle::CozyMentions => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached reference images were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. If multiple reference tokens show the SAME person, character, or object (different angles, poses, lighting, or outfits), group ALL of those tokens together as ONE single subject for their facial identity, hair, and body proportions (still preserving every token verbatim) — NEVER drop any token, NEVER split one subject into multiple people/objects, and NEVER fabricate `attribute_transfer` entries between photos of the same subject. When multiple photos of the same subject show different outfits and the draft does not request a specific photo's outfit, do NOT blindly lock onto one arbitrary photo's conflicting incidental clothing.\n"
        ),
        ReferenceStyle::VisualTraitsOnly => format!(
            "- Multi-photo same-subject check (mandatory): all {n} attached reference images were supplied by the user — visually compare ALL {n} FIRST and respect singular/plural draft intent. If multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), synthesize their shared facial identity, hair, and body proportions into ONE single subject (e.g., `1girl`, not `3girls`) — NEVER duplicate the subject into multiple people/objects or blindly lock onto one arbitrary photo's conflicting incidental clothing.\n"
        ),
    }
}

/// Assembles the `(system_prompt, user_prompt, profile)` tuple for a [`RewriteRequest`].
pub(crate) fn build_messages(req: &RewriteRequest) -> (String, String, &'static PromptProfile) {
    let original_tokens = extract_mention_tokens(&req.prompt);
    let is_ref_or_edit =
        |role: &str| role.eq_ignore_ascii_case("reference") || role.eq_ignore_ascii_case("edit");
    let has_edit = req
        .mentions
        .iter()
        .any(|m| m.role.eq_ignore_ascii_case("edit"))
        || original_tokens.iter().any(|tok| {
            tok.as_bytes()
                .get(1..6)
                .is_some_and(|head| head.eq_ignore_ascii_case(b"edit:"))
        });
    let has_refs = req.mentions.iter().any(|m| is_ref_or_edit(&m.role))
        || original_tokens.iter().any(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            graph::mention(inner).is_none_or(|m| m.role.is_reference() || m.is_edit())
        });

    let non_image_keys: HashSet<String> = req
        .mentions
        .iter()
        .filter(|m| m.kind.eq_ignore_ascii_case("text") || m.kind.eq_ignore_ascii_case("audio"))
        .map(|m| {
            let tok = format_mention_token(m);
            canonical_mention_token(tok.trim_start_matches('<').trim_end_matches('>'))
        })
        .collect();
    let token_image_ref_count = original_tokens
        .iter()
        .filter(|tok| {
            let inner = tok.trim_start_matches('<').trim_end_matches('>');
            !non_image_keys.contains(&canonical_mention_token(inner))
                && graph::mention(inner).is_none_or(|m| m.role.is_reference() || m.is_edit())
        })
        .count();
    let has_image_refs = token_image_ref_count > 0
        || req.mentions.iter().any(|m| {
            is_ref_or_edit(&m.role)
                && !m.kind.eq_ignore_ascii_case("text")
                && !m.kind.eq_ignore_ascii_case("audio")
        });

    let expert_prompting = req.expert.as_ref().and_then(|e| e.prompting.as_ref());
    let expert_dialect = expert_prompting
        .and_then(|p| p.dialect.as_deref())
        .map(str::trim)
        .filter(|d| !d.is_empty());
    let effective_tags = effective_model_tags(&req.model_tags, req.expert.as_ref());

    let (pkg, _) = parse_tool_parts(&req.tool);
    // Fibo 2.0, Ideogram 4.6, Qwen-Image 2.1, and MiniMax-H3-Image switch from T2I to their
    // edit/reference profiles whenever image references are attached (`fibo-2-edit` adds
    // `edit_instruction`; `ideogram-4-6-edit` emits `instruction_caption`; `qwen-image-2-edit`
    // and `minimax-h3-image-edit` follow their official I2I/edit guides). Keep text/audio-only
    // mentions on T2I.
    let effective_edit = has_edit
        || (matches!(
            pkg.as_str(),
            "fibo-2" | "ideogram-4-6" | "qwen-image-2" | "minimax-h3-image"
        ) && has_image_refs);
    let profile = profile_for(
        &req.tool,
        req.model.as_deref(),
        &effective_tags,
        effective_edit,
    );
    let is_photoreal = ::api::guides::is_photoreal_checkpoint(
        req.model.as_deref(),
        &effective_tags,
        req.expert.as_ref(),
    );

    // 1. Authoritative mode-specific model guide (T2I vs Edit), followed by optional TensorHub notes.
    let mut system = String::from(profile.rules);
    if let Some(rules) = expert_prompting
        .and_then(|p| p.rules.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system.push_str(
            "\n\nCHECKPOINT NOTES (from TensorHub — do not override the model's required template or reference syntax above):\n",
        );
        if let Some(dialect) = expert_dialect {
            system.push_str(&format!("Dialect: {dialect}\n"));
        }
        system.push_str(rules);
    } else if let Some(dialect) = expert_dialect {
        system.push_str(&format!("\n\nPROMPTING DIALECT: {dialect}"));
    }
    if let Some(avoid) = expert_prompting
        .map(|p| {
            p.avoid
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|items| !items.is_empty())
    {
        system.push_str("\n\nAVOID (anti-patterns for this model):\n");
        for item in avoid {
            system.push_str(&format!("- {item}\n"));
        }
    }

    match (profile.id, is_photoreal) {
        ("dialect-pony", true) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Photoreal Pony):\n\
             Begin with `score_9, score_8_up, score_7_up`, OMIT `source_anime`, `source_cartoon`, and `source_pony`, and pair concise tags with concrete photographic lighting, natural skin texture, and camera lens cues within ~55-65 CLIP tokens.",
        ),
        ("dialect-pony", false) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Stylized / Anime Pony):\n\
             Begin with `score_9, score_8_up, score_7_up` plus a stylized source tag (`source_anime`, `source_cartoon`, or `source_pony`), followed by concise high-signal Danbooru tags within ~55-65 CLIP tokens.",
        ),
        ("dialect-illustrious", true) => system.push_str(
            "\n\nCHECKPOINT VARIANT (Photoreal Illustrious):\n\
             Lead with `masterpiece, best quality, newest` (omit `very aesthetic` or flat anime tags unless requested) and pair concise Danbooru tags with concrete photographic lighting, natural skin texture, and lens cues within ~55-65 CLIP tokens.",
        ),
        _ => {}
    }

    if pkg == "minimax-h3" {
        if has_refs {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_REF_TEMPLATE);
        } else if !profile.edit_mode {
            system.push_str("\n\n");
            system.push_str(MINIMAX_H3_T2VA_TEMPLATE);
        }
    }

    // 2. Mode, target field, and aspect ratio.
    let mode_line = match req.mode {
        RewriteMode::Auto if has_edit => {
            "Edit mode (`<edit:...>` present): describe the requested edits clearly while preserving all untouched parts."
        }
        RewriteMode::Auto | RewriteMode::Expand => {
            "Expand the user's draft into a concrete, production-ready prompt faithful to their intent."
        }
        RewriteMode::Polish => {
            "Polish phrasing, visual clarity, and camera/lighting specificity while keeping roughly the same length."
        }
        RewriteMode::Shorten => {
            "Shorten and tighten into a crisp, high-impact prompt preserving every essential visual detail."
        }
    };
    system.push_str("\n\nREWRITE MODE:\n");
    system.push_str(mode_line);
    if !req.field.trim().is_empty() {
        system.push_str(&format!("\nTARGET FIELD: `{}`", req.field.trim()));
    }
    if let Some(ratio) = req
        .aspect_ratio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system.push_str(&format!("\nASPECT RATIO: {ratio}."));
    }

    // 3. Referenced project assets (with positional numbering matching `cozy-runtime`).
    let mut image_ref_count = 0usize;
    if !req.mentions.is_empty() {
        system.push_str("\n\nREFERENCED PROJECT ASSETS:\n");
        if profile.reference_style.preserves_angle_mentions() {
            image_ref_count = ordered_image_refs(&req.mentions).len();
            for m in &req.mentions {
                let tok = format_mention_token(m);
                push_mention_line(&mut system, &tok, None, m);
            }
        } else {
            let image_refs = ordered_image_refs(&req.mentions);
            image_ref_count = image_refs.len();
            for (idx, m) in image_refs.iter().enumerate() {
                let tok = format_mention_token(m);
                let label = match profile.reference_style {
                    ReferenceStyle::PictureNumbered => format!("<Picture {}>", idx + 1),
                    ReferenceStyle::ImageNumbered if image_refs.len() == 1 => {
                        "the input image".to_owned()
                    }
                    ReferenceStyle::ImageNumbered => format!("<image{}>", idx + 1),
                    ReferenceStyle::ImageUnderscoreNumbered if image_refs.len() == 1 => {
                        "the input image".to_owned()
                    }
                    ReferenceStyle::ImageUnderscoreNumbered => format!("<image_{}>", idx + 1),
                    _ => format!("Image {}", idx + 1),
                };
                push_mention_line(&mut system, &label, Some(&tok), m);
            }
            for m in req
                .mentions
                .iter()
                .filter(|m| !is_positional_image_mention(m))
            {
                let tok = format_mention_token(m);
                push_mention_line(&mut system, &tok, None, m);
            }
        }
    }
    if image_ref_count == 0 && has_image_refs {
        image_ref_count = token_image_ref_count;
    }

    // 4. Hard reference & output-format rules.
    system.push_str("\nHARD RULES:\n");
    if profile.reference_style.preserves_angle_mentions() {
        if !original_tokens.is_empty() {
            system.push_str(&format!(
                "- You MUST preserve EVERY one of these mention tokens verbatim (exact spelling, brackets, and any `edit:` or slot prefix): {}.\n\
                 - Do NOT rename, remove, split, or invent any new `<...>` mention tokens.\n",
                original_tokens.join(", ")
            ));
        } else {
            system.push_str("- Do NOT invent any `<...>` mention tokens.\n");
        }
    } else {
        if !original_tokens.is_empty() {
            system.push_str(&format!(
                "- Do NOT include raw Cozy box tokens ({}) in your output — referenced assets are attached automatically in the order listed above.\n",
                original_tokens.join(", ")
            ));
        }
        let allows_native_angle_tags = has_image_refs
            && (profile.reference_style == ReferenceStyle::PictureNumbered
                || (matches!(
                    profile.reference_style,
                    ReferenceStyle::ImageNumbered | ReferenceStyle::ImageUnderscoreNumbered
                ) && image_ref_count >= 2));
        if profile.id == "kandinsky-6" {
            system.push_str(
                "- Do NOT emit `<...>` mention tokens (ONLY official `<S>spoken words<E>` speech tags are allowed for spoken dialogue).\n",
            );
        } else if !allows_native_angle_tags {
            if original_tokens.is_empty() {
                system.push_str("- Do NOT emit any `<...>` angle-bracket mention tokens.\n");
            } else if matches!(
                profile.reference_style,
                ReferenceStyle::NaturalPositional | ReferenceStyle::VisualTraitsOnly
            ) {
                system.push_str(
                    "- Do NOT emit `<image1>`, `<Picture 1>`, or any `<...>` angle-bracket tags.\n",
                );
            }
        }
        if has_image_refs {
            let ref_rule = match profile.reference_style {
                ReferenceStyle::PictureNumbered => {
                    "- Refer to attached images strictly as `<Picture 1>`, `<Picture 2>`, ... in the order listed above (never raw Cozy `<name>` / `<edit:name>` tokens).\n"
                }
                ReferenceStyle::ImageNumbered if image_ref_count >= 2 => {
                    "- Multiple images are attached: refer to them strictly as `<image1>`, `<image2>`, ... (never 'image 1', 'the first image', or raw Cozy `<name>` / `<edit:name>` tokens).\n"
                }
                ReferenceStyle::ImageNumbered => {
                    "- A single image is attached: refer to it naturally as `the image` or `the input image` with NO `<image1>` tags (and never raw Cozy `<name>` / `<edit:name>` tokens).\n"
                }
                ReferenceStyle::ImageUnderscoreNumbered if image_ref_count >= 2 => {
                    "- Multiple images are attached: refer to them strictly as `<image_1>`, `<image_2>`, ... (never '<image1>', 'image 1', or raw Cozy `<name>` / `<edit:name>` tokens).\n"
                }
                ReferenceStyle::ImageUnderscoreNumbered => {
                    "- A single image is attached: refer to it naturally as `the image` or `the input image` with NO `<image_1>` tags (and never raw Cozy `<name>` / `<edit:name>` tokens).\n"
                }
                ReferenceStyle::NaturalPositional => {
                    "- Refer to attached images naturally by order ('image 1', 'image 2', or subject description) and concrete visual traits.\n"
                }
                ReferenceStyle::VisualTraitsOnly => {
                    "- Translate each referenced subject's appearance directly into concrete visual traits/tags using the provided images and descriptions.\n"
                }
                ReferenceStyle::CozyMentions => "",
            };
            system.push_str(ref_rule);
        }
    }
    if image_ref_count >= 2 {
        system.push_str(&same_subject_multi_ref_rule(profile, image_ref_count));
    }
    if has_image_refs {
        system.push_str(REFERENCE_FAITHFULNESS_RULE);
    } else {
        system.push_str(T2I_FAITHFULNESS_RULE);
    }
    system.push_str(
        "- Strictly preserve the user's explicit time-of-day, weather, and core lighting mood without drifting (e.g., never turn \"at night\" into dusk or daytime).\n",
    );
    if has_edit && !profile.edit_mode {
        system.push_str(
            "- Specify what changes and what stays preserved on the `<edit:...>` asset.\n",
        );
    }

    if req.supports_negative && !profile.json_output {
        match profile.reference_style {
            ReferenceStyle::CozyMentions if !original_tokens.is_empty() => system.push_str(
                "- Keep ALL `<...>` mention tokens strictly inside `POSITIVE:` (NEVER place `<...>` tokens inside `NEGATIVE:`).\n",
            ),
            ReferenceStyle::PictureNumbered if has_image_refs => system.push_str(
                "- Keep native `<Picture 1>`, `<Picture 2>`, ..., and `<Subject 1>`, `<Subject 2>`, ... tags strictly inside the `POSITIVE:` section (NEVER emit raw Cozy `<name>` / `<edit:name>` tokens, and NEVER place any `<...>` tags inside `NEGATIVE:`).\n",
            ),
            ReferenceStyle::ImageNumbered if has_image_refs && image_ref_count >= 2 => {
                system.push_str(
                    "- Keep native `<image1>`, `<image2>`, ... tags strictly inside the `POSITIVE:` section (NEVER emit raw Cozy `<name>` / `<edit:name>` tokens, and NEVER place any `<...>` tags inside `NEGATIVE:`).\n",
                );
            }
            ReferenceStyle::ImageUnderscoreNumbered if has_image_refs && image_ref_count >= 2 => {
                system.push_str(
                    "- Keep native `<image_1>`, `<image_2>`, ... tags strictly inside the `POSITIVE:` section (NEVER emit raw Cozy `<name>` / `<edit:name>` tokens, and NEVER place any `<...>` tags inside `NEGATIVE:`).\n",
                );
            }
            _ if !original_tokens.is_empty() => system.push_str(
                "- NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`.\n",
            ),
            _ => {}
        }
        system.push_str(
            "\nOUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT):\n\
             Split the prompt into EXACTLY two plain-text sections:\n\
             POSITIVE:\n\
             <what SHOULD appear>\n\
             NEGATIVE:\n\
             <what to avoid>\n",
        );
        system.push_str(
            "- Move any draft exclusions (\"no X\", \"without Y\", \"avoid Z\") into `NEGATIVE:`.\n",
        );
        let default_neg = expert_prompting
            .and_then(|p| p.default_negative_prompt.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(neg) = default_neg {
            system.push_str(&format!(
                "- NEGATIVE guidance: start from `{neg}` and add any user-requested exclusions.\n"
            ));
        } else {
            system.push_str(&format!(
                "- NEGATIVE guidance: {}\n",
                negative_prompt_guidance(profile.id, &pkg, is_photoreal)
            ));
        }
        system.push_str(
            "- Output ONLY `POSITIVE:` and `NEGATIVE:` with no preamble, markdown, quotes, or code fences.",
        );
    } else if profile.json_output {
        system.push_str(
            "- Emit pure structured JSON only (no `POSITIVE:` / `NEGATIVE:` split): express exclusions positively inside the JSON fields.\n\
             - Output ONLY the single compact valid JSON object with no preamble, headers, quotes, or code fences.",
        );
    } else {
        system.push_str(
            "- This model has NO separate negative prompt: rephrase exclusions positively inside the prompt.\n\
             - Output ONLY the rewritten prompt text with no preamble, headers, quotes, or code fences.",
        );
    }

    let user = format!("Rewrite this prompt:\n\n{}", req.prompt.trim());
    (system, user, profile)
}

fn negative_prompt_guidance(profile_id: &str, pkg: &str, is_photoreal: bool) -> String {
    let lineage = match profile_id {
        "dialect-pony" => "sdxl:pony-v6",
        "dialect-illustrious" => "sdxl:illustrious",
        "dialect-noobai" => "sdxl:noobai",
        "sdxl" => "sdxl:photoreal",
        "anima" => "anima",
        "moss-image" | "moss-image-edit" => "moss-image",
        "fibo-2" | "fibo-2-edit" => "fibo-2",
        _ => pkg,
    };
    let base = ::api::guides::find(lineage)
        .and_then(|g| g.prompting.default_negative_prompt.as_deref())
        .unwrap_or(
            "blurry, low quality, deformed, distorted anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, artifacts",
        );
    match (profile_id, is_photoreal) {
        ("dialect-pony", true) => format!(
            "Put Pony V6 photoreal negative tags (`{base}, anime, cartoon, 3d render, plastic skin`) plus any user-requested exclusions converted to concise tags."
        ),
        ("dialect-pony", false) => format!(
            "Put Pony V6 negative tags (`{base}, 3d, photo, realistic`) plus any user-requested exclusions converted to concise Danbooru negative tags."
        ),
        ("dialect-illustrious", true) => format!(
            "Put Illustrious photoreal negative tags (`{base}, anime, cartoon, 3d render, plastic skin`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions."
        ),
        ("dialect-illustrious" | "dialect-noobai", _) => format!(
            "Put Illustrious/NoobAI Danbooru negative tags (`{base}`; do NOT use Pony `score_6`/`score_9` tags) plus any user-requested exclusions converted to concise Danbooru negative tags."
        ),
        ("moss-image" | "moss-image-edit", _) => format!(
            "Put concise MOSS-Image negative exclusions (`{base}`) plus any user-requested exclusions from the draft."
        ),
        _ => format!(
            "Start from this model's recommended negative exclusions (`{base}`) plus any user-requested exclusions from the draft."
        ),
    }
}

const POSITIVE_HEADERS: &[&str] = &[
    "positive prompt",
    "rewritten prompt",
    "enhanced prompt",
    "positive",
    "prompt",
];

const NEGATIVE_HEADERS: &[&str] = &["negative prompt", "negative"];

/// Matches an accidental or protocol section header at the start of `line` (case-insensitive),
/// returning the remaining text after the header on the same line.
fn match_header_prefix<'a>(line: &'a str, headers: &[&str]) -> Option<&'a str> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Markdown heading (`#`, `##`, `###`, ...)
    if trimmed.starts_with('#') {
        let after_hashes = trimmed.trim_start_matches('#');
        if after_hashes.starts_with(char::is_whitespace) {
            let title = after_hashes.trim();
            let title_no_bold = title
                .strip_prefix("**")
                .and_then(|s| s.strip_suffix("**"))
                .unwrap_or(title)
                .trim();
            let title_clean = title_no_bold.trim_end_matches(':').trim();
            if headers.iter().any(|h| title_clean.eq_ignore_ascii_case(h)) {
                return Some("");
            }
        }
        return None;
    }

    // 2. Bold prefix (`**Prompt:** ...`, `**Prompt**: ...`, or standalone `**Prompt**`)
    if let Some(after_open) = trimmed.strip_prefix("**") {
        let lower_open = after_open.to_ascii_lowercase();
        for header in headers {
            if lower_open.starts_with(header) {
                let after_word = &after_open[header.len()..];
                if let Some(after_colon) = after_word.strip_prefix(':') {
                    let after_colon = after_colon.trim_start();
                    if let Some(after_close) = after_colon.strip_prefix("**") {
                        return Some(after_close.trim_start());
                    }
                }
                if let Some(after_close) = after_word.strip_prefix("**") {
                    if let Some(after_colon) = after_close.strip_prefix(':') {
                        return Some(after_colon.trim_start());
                    }
                    if after_close.trim().is_empty() {
                        return Some("");
                    }
                }
            }
        }
        return None;
    }

    // 3. Plain label (`POSITIVE:`, `Prompt:`, `Negative prompt: ...`) — requires `:`
    let lower = trimmed.to_ascii_lowercase();
    for header in headers {
        if lower.starts_with(header) {
            let after_word = &trimmed[header.len()..];
            if let Some(after_colon) = after_word.strip_prefix(':') {
                return Some(after_colon.trim_start());
            }
        }
    }

    None
}

fn could_be_header_prefix(s: &str, headers: &[&str], allow_fence: bool) -> bool {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.len() > 36 {
        return false;
    }
    if allow_fence && trimmed.starts_with('`') {
        return trimmed.len() <= 16;
    }
    if trimmed.starts_with('#') {
        return trimmed.len() <= 32;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "*" || lower == "**" {
        return true;
    }
    if let Some(after_stars) = lower.strip_prefix("**") {
        return headers.iter().any(|h| {
            let colon_inside = format!("{h}:**");
            let colon_outside = format!("{h}**:");
            colon_inside.starts_with(after_stars) || colon_outside.starts_with(after_stars)
        });
    }
    headers
        .iter()
        .any(|h| format!("{h}:").starts_with(&lower))
}

fn strip_surrounding_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let body = match after_open.find('\n') {
        Some(nl) => &after_open[nl + 1..],
        None => {
            let trimmed_open = after_open.trim_start();
            trimmed_open
                .split_once(char::is_whitespace)
                .and_then(|(tag, rest)| {
                    matches!(
                        tag.to_ascii_lowercase().as_str(),
                        "json" | "text" | "txt" | "markdown" | "md" | "yaml" | "yml"
                    )
                    .then_some(rest)
                })
                .unwrap_or(trimmed_open)
        }
    };
    let body = body.trim();
    body.strip_suffix("```").map_or(body, str::trim)
}

const FIBO_TOP_KEYS: &[&str] = &[
    "short_description",
    "objects",
    "background_setting",
    "lighting",
    "aesthetics",
    "photographic_characteristics",
    "style_medium",
    "text_render",
    "context",
    "artistic_style",
    "edit_instruction",
];

struct JsonKeySpec {
    order: &'static [&'static str],
    drop: &'static [&'static str],
    children: &'static [(&'static str, &'static JsonKeySpec)],
}

const IDEOGRAM_ELEM_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["type", "text", "desc", "color_palette"],
    drop: &["bbox"],
    children: &[],
};
const IDEOGRAM_COMP_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["background", "elements"],
    drop: &[],
    children: &[("elements", &IDEOGRAM_ELEM_SPEC)],
};
const IDEOGRAM_T2I_SPEC: JsonKeySpec = JsonKeySpec {
    order: &[
        "high_level_description",
        "style_description",
        "compositional_deconstruction",
    ],
    drop: &["aspect_ratio"],
    children: &[("compositional_deconstruction", &IDEOGRAM_COMP_SPEC)],
};
const IDEOGRAM_EDIT_ENTRY_SPEC: JsonKeySpec = JsonKeySpec {
    order: &["type", "desc"],
    drop: &["bbox"],
    children: &[],
};
const IDEOGRAM_EDIT_SPEC: JsonKeySpec = JsonKeySpec {
    order: &[
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ],
    drop: &["target_canvas", "aspect_ratio"],
    children: &[
        ("content_change_instructions", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("content_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("style_change_instructions", &IDEOGRAM_EDIT_ENTRY_SPEC),
        ("style_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_SPEC),
    ],
};
const FIBO_T2I_SPEC: JsonKeySpec = JsonKeySpec {
    order: FIBO_TOP_KEYS,
    drop: &["edit_instruction"],
    children: &[],
};
const FIBO_EDIT_SPEC: JsonKeySpec = JsonKeySpec {
    order: FIBO_TOP_KEYS,
    drop: &[],
    children: &[],
};

struct OrderedJson<'a>(&'a serde_json::Value, &'static JsonKeySpec);

impl Serialize for OrderedJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            serde_json::Value::Object(map) => {
                let mut m = serializer.serialize_map(None)?;
                let mut emit = |k: &str, val: &serde_json::Value| -> Result<(), S::Error> {
                    if self.1.drop.iter().any(|&d| d == k) {
                        return Ok(());
                    }
                    match self.1.children.iter().find(|&&(ck, _)| ck == k) {
                        Some(&(_, child)) => m.serialize_entry(k, &OrderedJson(val, child)),
                        None => m.serialize_entry(k, val),
                    }
                };
                for &k in self.1.order {
                    if let Some(val) = map.get(k) {
                        emit(k, val)?;
                    }
                }
                for (k, val) in map {
                    if !self.1.order.iter().any(|&o| o == k.as_str()) {
                        emit(k, val)?;
                    }
                }
                m.end()
            }
            serde_json::Value::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    if item.is_object() {
                        seq.serialize_element(&OrderedJson(item, self.1))?;
                    } else {
                        seq.serialize_element(item)?;
                    }
                }
                seq.end()
            }
            other => other.serialize(serializer),
        }
    }
}

fn non_empty_str(val: Option<&serde_json::Value>) -> Option<String> {
    val.and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Emits a validated JSON object compactly, preserving Ideogram 4.6 (T2I or `instruction_caption`
/// edit) or Fibo 2.0 (T2I or `edit_instruction` edit) canonical key order while dropping
/// Ideogram-forbidden `aspect_ratio`, `target_canvas`, and element `bbox` fields.
fn compact_canonical_json_object(
    mut map: serde_json::Map<String, serde_json::Value>,
    profile_id: Option<&str>,
) -> String {
    if let Some(ic_val) = map.get("instruction_caption").filter(|v| v.is_object()) {
        let inner =
            serde_json::to_string(&OrderedJson(ic_val, &IDEOGRAM_EDIT_SPEC)).unwrap_or_default();
        return format!("{{\"instruction_caption\":{inner}}}");
    }
    if profile_id == Some("ideogram-4-6-edit") && map.contains_key("high_level_instruction") {
        let wrapped = serde_json::Value::Object(map);
        let inner =
            serde_json::to_string(&OrderedJson(&wrapped, &IDEOGRAM_EDIT_SPEC)).unwrap_or_default();
        return format!("{{\"instruction_caption\":{inner}}}");
    }

    if profile_id == Some("ideogram-4-6")
        || map.contains_key("high_level_description")
        || map.contains_key("compositional_deconstruction")
    {
        let val = serde_json::Value::Object(map);
        return serde_json::to_string(&OrderedJson(&val, &IDEOGRAM_T2I_SPEC)).unwrap_or_default();
    }

    if matches!(profile_id, Some("fibo-2" | "fibo-2-edit")) || map.contains_key("short_description")
    {
        if profile_id == Some("fibo-2-edit") && non_empty_str(map.get("edit_instruction")).is_none()
        {
            let fallback = non_empty_str(map.remove("reworded_prompt").as_ref())
                .or_else(|| non_empty_str(map.get("short_description")))
                .or_else(|| non_empty_str(map.get("background_setting")))
                .or_else(|| {
                    non_empty_str(
                        map.get("objects")
                            .and_then(serde_json::Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(|obj| obj.get("description")),
                    )
                });
            let Some(inst) = fallback else {
                // Never emit a valid JSON object lacking `edit_instruction` on `fibo-2-edit`,
                // which `fibo2_app.rs` would reject as a config error.
                return String::new();
            };
            map.insert("edit_instruction".into(), serde_json::Value::String(inst));
        }
        let spec = if profile_id == Some("fibo-2") {
            &FIBO_T2I_SPEC
        } else {
            &FIBO_EDIT_SPEC
        };
        let val = serde_json::Value::Object(map);
        return serde_json::to_string(&OrderedJson(&val, spec)).unwrap_or_default();
    }

    serde_json::to_string(&map).unwrap_or_default()
}

/// Repairs a JSON object candidate that failed `serde_json::from_str` solely because 1-2
/// closing delimiters (`]` / `}`) were omitted at EOF after a clean token (e.g. an Ideogram 4.6
/// response ending `"}]}` instead of `"}]}}`). Returns `None` on mid-string truncation,
/// mismatched delimiters, incomplete trailing opener/separator, depth > 2, or anything that still
/// fails strict `serde_json::Value::Object` parsing.
fn try_repair_unclosed_json_object(
    candidate: &str,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let trimmed = candidate.trim();
    if !trimmed.starts_with('{') || trimmed.ends_with(['{', '[', ',', ':']) {
        return None;
    }
    let mut in_string = false;
    let mut escape = false;
    let mut expected_closers: Vec<char> = Vec::new();
    for ch in trimmed.chars() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else {
            match ch {
                '"' => in_string = true,
                '{' => expected_closers.push('}'),
                '[' => expected_closers.push(']'),
                '}' | ']' => {
                    if expected_closers.pop() != Some(ch) {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    if in_string || expected_closers.is_empty() || expected_closers.len() > 2 {
        return None;
    }
    let mut repaired = String::with_capacity(trimmed.len() + expected_closers.len());
    repaired.push_str(trimmed);
    while let Some(closer) = expected_closers.pop() {
        repaired.push(closer);
    }
    match serde_json::from_str::<serde_json::Value>(&repaired) {
        Ok(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn parse_json_object(s: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    match serde_json::from_str::<serde_json::Value>(s) {
        Ok(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn try_compact_json_prompt(
    text: &str,
    profile_id: Option<&str>,
    allow_extract: bool,
) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && let Some(map) =
            parse_json_object(trimmed).or_else(|| try_repair_unclosed_json_object(trimmed))
    {
        return Some(compact_canonical_json_object(map, profile_id));
    }
    if allow_extract && let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}')
            && start < end
            && let Some(map) = parse_json_object(&trimmed[start..=end])
        {
            return Some(compact_canonical_json_object(map, profile_id));
        }
        if start > 0 {
            let tail = trimmed[start..].trim_end();
            let tail = tail.strip_suffix("```").map_or(tail, str::trim_end);
            if let Some(map) = try_repair_unclosed_json_object(tail) {
                return Some(compact_canonical_json_object(map, profile_id));
            }
        }
    }
    None
}

fn profile_expects_json(profile_id: Option<&str>) -> bool {
    matches!(
        profile_id,
        Some("ideogram-4-6" | "ideogram-4-6-edit" | "fibo-2" | "fibo-2-edit")
    )
}

fn profile_is_single_block_tags(profile_id: Option<&str>) -> bool {
    matches!(
        profile_id,
        Some("dialect-pony" | "dialect-illustrious" | "dialect-noobai" | "sdxl" | "anima")
    )
}

/// Clips a single-block prompt (`NEGATIVE:` exclusions or tag-dialect / compact SDXL positive
/// lines) at the first blank line or markdown heading (`# ...`) after non-empty content,
/// stripping post-EOS chat or markdown drift while keeping the clean tag line intact.
fn clip_at_blank_or_heading(text: &str) -> String {
    let mut end = 0usize;
    let mut seen_content = false;
    let mut offset = 0usize;
    for line in text.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line_no_cr.trim();
        if trimmed.is_empty() {
            if seen_content {
                break;
            }
        } else if seen_content && trimmed.starts_with('#') {
            break;
        } else {
            seen_content = true;
            end = offset + line_no_cr.len();
        }
        offset = (offset + line.len() + 1).min(text.len());
    }
    if !seen_content {
        return String::new();
    }
    text[..end].trim().to_owned()
}

/// Strips outer matching `"` or `'` quotes only when they wrap the entire text cleanly
/// (preserving internal quoted typography such as `"OPEN" ... "CLOSED"`).
fn strip_outer_quotes(text: &str) -> &str {
    let trimmed = text.trim();
    for quote in ['"', '\''] {
        if let Some(inner) = trimmed
            .strip_prefix(quote)
            .and_then(|s| s.strip_suffix(quote))
            && !inner.contains(quote)
        {
            return inner.trim();
        }
    }
    trimmed
}

fn strip_leading_headers<'a>(mut text: &'a str, headers: &[&str]) -> &'a str {
    loop {
        let trimmed = text.trim_start();
        let (first_line, rest) = match trimmed.find('\n') {
            Some(nl) => (&trimmed[..nl], Some(&trimmed[nl + 1..])),
            None => (trimmed, None),
        };
        if let Some(rem) = match_header_prefix(first_line, headers) {
            if rem.is_empty() {
                text = rest.unwrap_or("");
                continue;
            }
            // Strip only the matched header prefix from the first line while keeping the rest.
            let offset = first_line.len() - rem.len();
            text = &trimmed[offset..];
            continue;
        }
        return trimmed;
    }
}

fn clean_section_output_with_profile(
    raw: &str,
    headers: &[&str],
    profile_id: Option<&str>,
) -> String {
    let no_think = crate::vlm::strip_think_blocks(raw);
    let allow_extract = profile_expects_json(profile_id);
    let mut current = no_think.as_str().trim();
    for _ in 0..4 {
        let unfenced = strip_surrounding_fences(current);
        if unfenced.starts_with('{') {
            return try_compact_json_prompt(unfenced, profile_id, allow_extract)
                .unwrap_or_else(|| unfenced.to_owned());
        }
        let next = strip_outer_quotes(strip_leading_headers(unfenced, headers));
        if next == current {
            break;
        }
        current = next;
    }

    if allow_extract && let Some(compact) = try_compact_json_prompt(current, profile_id, true) {
        return compact;
    }

    let cleaned = current.trim();
    if profile_is_single_block_tags(profile_id) {
        clip_at_blank_or_heading(cleaned)
    } else {
        cleaned.to_owned()
    }
}

/// Sanitizes raw VLM prompt output: strips `<think>...</think>`, surrounding code fences, outer
/// quotes, and accidental markdown/label headers (`**Prompt:**`, `**Positive Prompt:**`,
/// `**Rewritten Prompt:**`, `### Prompt`, `Prompt:`, `Positive:`), while validating and
/// canonically compacting structured JSON outputs without running prose strippers on them.
pub(crate) fn clean_prompt_output(raw: &str) -> String {
    clean_section_output_with_profile(raw, POSITIVE_HEADERS, None)
}

fn is_none_placeholder(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "none." | "n/a" | "n/a." | "(none)" | "null"
    )
}

/// Convenience test wrapper over [`parse_split_output_for_profile`] with `profile_id = None`.
#[cfg(test)]
pub(crate) fn parse_split_output(raw: &str, supports_negative: bool) -> (String, Option<String>) {
    parse_split_output_for_profile(raw, supports_negative, None)
}

/// Parses and sanitizes raw VLM rewrite output into `(positive_prompt, optional_negative_prompt)`.
///
/// When `supports_negative == true`, splits cleanly on `NEGATIVE:` (and resilient variants such as
/// `**Negative Prompt:**`, `Negative prompt:`, `### Negative`). When `profile_id` expects
/// structured JSON (`ideogram-4-6`, `ideogram-4-6-edit`, `fibo-2`, `fibo-2-edit`), also rescues
/// JSON payloads wrapped in accidental conversational preambles or trailing commentary.
pub(crate) fn parse_split_output_for_profile(
    raw: &str,
    supports_negative: bool,
    profile_id: Option<&str>,
) -> (String, Option<String>) {
    if !supports_negative {
        return (
            clean_section_output_with_profile(raw, POSITIVE_HEADERS, profile_id),
            None,
        );
    }
    let no_think = crate::vlm::strip_think_blocks(raw);
    let trimmed = no_think.trim();
    // Only strip an outer fence around the whole response when the whole response ends with ```,
    // so a fence wrapping only the positive section stays balanced for section cleaning.
    let stripped = if trimmed.ends_with("```") {
        strip_surrounding_fences(trimmed)
    } else {
        trimmed
    };

    let mut pos_end = None;
    let mut neg_parts: Option<(String, &str)> = None;
    let mut offset = 0usize;
    for line in stripped.split('\n') {
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        let next_offset = (offset + line.len() + 1).min(stripped.len());
        if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
            pos_end = Some(offset);
            let tail = if next_offset < stripped.len() {
                &stripped[next_offset..]
            } else {
                ""
            };
            neg_parts = Some((rem.to_owned(), tail));
            break;
        }
        offset = next_offset;
    }

    let Some(split_at) = pos_end else {
        return (
            clean_section_output_with_profile(stripped, POSITIVE_HEADERS, profile_id),
            None,
        );
    };
    let pos =
        clean_section_output_with_profile(&stripped[..split_at], POSITIVE_HEADERS, profile_id);
    let neg_raw = match neg_parts {
        Some((head, tail)) if head.is_empty() => tail.to_owned(),
        Some((head, tail)) if tail.is_empty() => head,
        Some((head, tail)) => format!("{head}\n{tail}"),
        None => String::new(),
    };
    let neg_clean = clip_at_blank_or_heading(&clean_section_output_with_profile(
        &neg_raw,
        NEGATIVE_HEADERS,
        None,
    ));
    let neg = (!is_none_placeholder(&neg_clean)).then_some(neg_clean);
    (pos, neg)
}

/// One incremental chunk emitted by [`SplitStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StreamChunk {
    Positive(String),
    Negative(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPhase {
    LeadingHeader,
    Positive,
    Negative,
}

/// Streaming parser for `POST /v1/projects/{id}/rewrite` that strips leading `POSITIVE:` /
/// `**Prompt:**` / `### Prompt` headers live and splits positive vs. negative chunks on
/// `NEGATIVE:` / `**Negative Prompt:**` line boundaries when `supports_negative` is true.
#[derive(Clone, Debug)]
pub(crate) struct SplitStreamParser {
    supports_negative: bool,
    phase: SplitPhase,
    pending: String,
    at_line_start: bool,
    emitted_positive: bool,
    emitted_negative: bool,
    held_newlines: String,
}

impl SplitStreamParser {
    pub(crate) fn new(supports_negative: bool) -> Self {
        Self {
            supports_negative,
            phase: SplitPhase::LeadingHeader,
            pending: String::new(),
            at_line_start: true,
            emitted_positive: false,
            emitted_negative: false,
            held_newlines: String::new(),
        }
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<StreamChunk> {
        let mut out = Vec::new();
        if delta.is_empty() {
            return out;
        }
        let mut input = delta.to_owned();
        loop {
            if input.is_empty() {
                break;
            }
            match self.phase {
                SplitPhase::LeadingHeader => {
                    self.pending.push_str(&input);
                    input.clear();
                    loop {
                        if let Some(nl) = self.pending.find('\n') {
                            let line = self.pending[..nl].trim_end_matches('\r').to_owned();
                            let rest = self.pending[nl + 1..].to_owned();
                            let trimmed = line.trim();
                            if trimmed.is_empty() || trimmed.starts_with("```") {
                                self.pending = rest;
                                continue;
                            }
                            if let Some(rem) = match_header_prefix(&line, POSITIVE_HEADERS) {
                                let rem = rem.to_owned();
                                self.pending.clear();
                                if rem.is_empty() && trimmed.starts_with('#') {
                                    self.pending = rest;
                                    continue;
                                }
                                self.phase = SplitPhase::Positive;
                                self.at_line_start = true;
                                input = if rem.is_empty() {
                                    rest
                                } else {
                                    format!("{rem}\n{rest}")
                                };
                                break;
                            }
                            self.pending.clear();
                            self.phase = SplitPhase::Positive;
                            self.at_line_start = true;
                            input = format!("{line}\n{rest}");
                            break;
                        }

                        // No newline yet: check for complete inline header (e.g. `POSITIVE:` or `**Prompt:** `)
                        let trimmed = self.pending.trim_start();
                        if let Some(rem) = match_header_prefix(trimmed, POSITIVE_HEADERS) {
                            let trimmed_end = trimmed.trim_end();
                            let complete_inline = !rem.is_empty()
                                || trimmed_end.ends_with(':')
                                || trimmed_end.ends_with(":**")
                                || trimmed_end.ends_with("**:");
                            if complete_inline {
                                let rem = rem.to_owned();
                                self.pending.clear();
                                self.phase = SplitPhase::Positive;
                                self.at_line_start = rem.is_empty();
                                input = rem;
                                break;
                            }
                        }

                        if !could_be_header_prefix(&self.pending, POSITIVE_HEADERS, true) {
                            let flushed = std::mem::take(&mut self.pending);
                            self.phase = SplitPhase::Positive;
                            self.at_line_start = true;
                            input = flushed;
                            break;
                        }
                        break;
                    }
                }
                SplitPhase::Positive => {
                    if !self.supports_negative {
                        self.emit_positive(&input, &mut out);
                        break;
                    }
                    let slice = std::mem::take(&mut input);
                    let mut rest = slice.as_str();
                    while !rest.is_empty() {
                        if !self.at_line_start {
                            if let Some(nl) = rest.find('\n') {
                                self.emit_positive(&rest[..nl], &mut out);
                                if self.emitted_positive {
                                    self.held_newlines.push('\n');
                                }
                                self.at_line_start = true;
                                rest = &rest[nl + 1..];
                                continue;
                            }
                            self.emit_positive(rest, &mut out);
                            break;
                        }

                        // At the start of a line: buffer until newline or header resolution.
                        if let Some(nl) = rest.find('\n') {
                            self.pending.push_str(&rest[..nl]);
                            rest = &rest[nl + 1..];
                            let line = std::mem::take(&mut self.pending);
                            let line_no_cr = line.trim_end_matches('\r');
                            if line_no_cr.trim().is_empty() {
                                if self.emitted_positive {
                                    self.held_newlines.push_str(&line);
                                    self.held_newlines.push('\n');
                                }
                                continue;
                            }
                            if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
                                self.held_newlines.clear();
                                self.phase = SplitPhase::Negative;
                                input = if rem.is_empty() {
                                    rest.to_owned()
                                } else if rest.is_empty() {
                                    rem.to_owned()
                                } else {
                                    format!("{rem}\n{rest}")
                                };
                                break;
                            }
                            let held = std::mem::take(&mut self.held_newlines);
                            if !held.is_empty() {
                                self.emit_positive(&held, &mut out);
                            }
                            self.emit_positive(&line, &mut out);
                            if self.emitted_positive {
                                self.held_newlines.push('\n');
                            }
                            // Stay at_line_start for next line.
                        } else {
                            self.pending.push_str(rest);
                            let trimmed = self.pending.trim_start();
                            if let Some(rem) = match_header_prefix(trimmed, NEGATIVE_HEADERS) {
                                let trimmed_end = trimmed.trim_end();
                                let complete_inline = !rem.is_empty()
                                    || trimmed_end.ends_with(':')
                                    || trimmed_end.ends_with(":**")
                                    || trimmed_end.ends_with("**:");
                                if complete_inline {
                                    let rem = rem.to_owned();
                                    self.pending.clear();
                                    self.held_newlines.clear();
                                    self.phase = SplitPhase::Negative;
                                    input = rem;
                                    break;
                                }
                            }
                            if !could_be_header_prefix(&self.pending, NEGATIVE_HEADERS, false) {
                                let held = std::mem::take(&mut self.held_newlines);
                                let flushed = std::mem::take(&mut self.pending);
                                if !held.is_empty() {
                                    self.emit_positive(&held, &mut out);
                                }
                                self.emit_positive(&flushed, &mut out);
                                self.at_line_start = false;
                            }
                            break;
                        }
                    }
                }
                SplitPhase::Negative => {
                    self.emit_negative(&input, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<StreamChunk> {
        let mut out = Vec::new();
        match self.phase {
            SplitPhase::LeadingHeader => {
                let pending = std::mem::take(&mut self.pending);
                let trimmed = pending.trim();
                if trimmed.is_empty() || trimmed.starts_with("```") {
                    return out;
                }
                if let Some(rem) = match_header_prefix(trimmed, POSITIVE_HEADERS) {
                    self.emit_positive(rem, &mut out);
                } else {
                    self.emit_positive(&pending, &mut out);
                }
            }
            SplitPhase::Positive => {
                let pending = std::mem::take(&mut self.pending);
                if self.supports_negative && self.at_line_start {
                    let line_no_cr = pending.trim_end_matches('\r');
                    if let Some(rem) = match_header_prefix(line_no_cr, NEGATIVE_HEADERS) {
                        self.held_newlines.clear();
                        self.phase = SplitPhase::Negative;
                        self.emit_negative(rem, &mut out);
                        return out;
                    }
                }
                if !pending.trim().is_empty() {
                    let held = std::mem::take(&mut self.held_newlines);
                    if !held.is_empty() {
                        self.emit_positive(&held, &mut out);
                    }
                    self.emit_positive(&pending, &mut out);
                }
            }
            SplitPhase::Negative => {}
        }
        out
    }

    fn emit_positive(&mut self, text: &str, out: &mut Vec<StreamChunk>) {
        let piece = if self.emitted_positive {
            text
        } else {
            text.trim_start()
        };
        if !piece.is_empty() {
            self.emitted_positive = true;
            out.push(StreamChunk::Positive(piece.to_owned()));
        }
    }

    fn emit_negative(&mut self, text: &str, out: &mut Vec<StreamChunk>) {
        let piece = if self.emitted_negative {
            text
        } else {
            text.trim_start()
        };
        if !piece.is_empty() {
            self.emitted_negative = true;
            out.push(StreamChunk::Negative(piece.to_owned()));
        }
    }
}

/// Builds `(system_prompt, user_prompt)` for per-asset VLM auto-captioning (`#4408` Phase 3, `se-066` style).
pub(crate) fn caption_prompts(name: &str, asset_type: Option<&str>) -> (String, String) {
    let focus = match asset_type
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("character") => {
            "Focus on the character's physical appearance, hair, face, build, clothing, colors, accessories, and distinctive visual traits. Ignore any plain or studio background."
        }
        Some("prop") => {
            "Focus on the object's shape, materials, colors, surface wear/finish, markings, and distinctive physical details. Ignore any plain or studio background."
        }
        Some("environment") => {
            "Focus on the setting, architecture or landscape, lighting, atmosphere, color palette, and key spatial landmarks."
        }
        _ => {
            "Focus on the main visual subject's appearance, clothing or materials, colors, and distinctive visual traits."
        }
    };
    let system = format!(
        "You write concise, factual visual reference descriptions for generative AI asset libraries.\n\
         Write 1 to 2 concise sentences (under 45 words) describing the visual subject clearly and objectively.\n\
         {focus}\n\
         Do not start with 'This image shows' or 'The image depicts'. Output ONLY the plain description text with no quotes, no bullet points, and no markdown."
    );
    let user = format!("Describe the visual asset `{name}` concisely in 1-2 sentences.");
    (system, user)
}

/// Cleans a raw VLM caption into a single tidy description string suitable for asset storage.
pub(crate) fn clean_caption(raw: &str) -> String {
    let stripped = crate::vlm::strip_think_blocks(raw);
    let trimmed = stripped
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_selection_covers_all_sdxl_dialects_and_base() {
        // Pony via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect:pony".into()], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("pony-diffusion-v6-xl"), &[], false).id,
            "dialect-pony"
        );

        // Illustrious via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-illustrious".into()], false).id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("waiNSFWIllustrious_v140"), &[], false).id,
            "dialect-illustrious"
        );

        // NoobAI via tag and via model name
        assert_eq!(
            profile_for("sdxl/image", None, &["dialect-noobai".into()], false).id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("noobai-xl-vpred-1.0"), &[], false).id,
            "dialect-noobai"
        );

        // Photoreal / base SDXL default
        assert_eq!(
            profile_for("sdxl/image", Some("juggernaut-xl-v9"), &[], false).id,
            "sdxl"
        );
    }

    #[test]
    fn profile_selection_covers_all_11_production_tensorhub_sdxl_checkpoints() {
        let cases: &[(&str, &[&str], &str)] = &[
            // Pony dialect (2)
            (
                "purplesmartai/pony-diffusion-v6-xl",
                &[
                    "anime",
                    "base-model",
                    "dialect-pony",
                    "my-little-pony",
                    "nsfw",
                    "pony",
                    "sdxl",
                    "western-art",
                ],
                "dialect-pony",
            ),
            (
                "cyberdelia/cyberrealistic-pony",
                &[
                    "base-model",
                    "cute",
                    "dialect-pony",
                    "man",
                    "nsfw",
                    "photoreal",
                    "pony",
                    "pony-xl",
                    "realism",
                    "realistic",
                    "sdxl",
                    "women",
                ],
                "dialect-pony",
            ),
            // Illustrious dialect (4)
            (
                "wai0731/wai-illustrious-sdxl",
                &[
                    "anime",
                    "base-model",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "ikena/hassaku-xl-illustrious",
                &[
                    "anime",
                    "base-model",
                    "characters",
                    "dialect-illustrious",
                    "illustrious",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            (
                "stable-yogi/realism-illustrious",
                &[
                    "anime",
                    "base-model",
                    "girls",
                    "illustrious",
                    "illustriousxl",
                    "male",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "dialect-illustrious",
            ),
            (
                "crody/nova-anime-xl",
                &[
                    "2d",
                    "anime",
                    "base-model",
                    "colorful",
                    "dialect-illustrious",
                    "digital-art",
                    "fantasy",
                    "illustration",
                    "illustrious",
                    "landscape",
                    "model",
                    "nsfw",
                    "sdxl",
                ],
                "dialect-illustrious",
            ),
            // NoobAI dialect (1)
            (
                "l-a-x/noobai-xl",
                &[
                    "anime",
                    "base-model",
                    "based",
                    "noobai",
                    "nsfw",
                    "sdxl",
                    "styles",
                ],
                "dialect-noobai",
            ),
            // Photoreal / general SDXL (4)
            (
                "kandooai/juggernaut-xl",
                &[
                    "base-model",
                    "characters",
                    "cinematic",
                    "nsfw",
                    "photo",
                    "photoreal",
                    "photorealistic",
                    "sdxl",
                ],
                "sdxl",
            ),
            (
                "sg-161222/realvisxl",
                &[
                    "base-model",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "semi-realistic",
                    "sfw",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "epinikion/epicrealism-xl",
                &[
                    "base-model",
                    "nsfw",
                    "photo",
                    "photography",
                    "photoreal",
                    "photorealism",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
            (
                "cyberdelia/cyberrealistic-xl",
                &[
                    "base-model",
                    "girls",
                    "lora",
                    "man",
                    "nsfw",
                    "photoreal",
                    "photorealisic",
                    "photorealistic",
                    "realism",
                    "realistic",
                    "sdxl",
                    "woman",
                ],
                "sdxl",
            ),
        ];

        assert_eq!(cases.len(), 11);
        for &(slug, raw_tags, expected) in cases {
            let tags: Vec<String> = raw_tags.iter().map(|t| (*t).to_owned()).collect();
            let pinned = format!("{slug}@0.1.0");

            // 1. Bare slug with empty tags (cold cache / offline fallback)
            assert_eq!(
                profile_for("sdxl/image", Some(slug), &[], false).id,
                expected,
                "bare slug mismatch for {slug}"
            );
            // 2. Release-pinned slug with empty tags (as stored on box `models`)
            assert_eq!(
                profile_for("sdxl/image", Some(&pinned), &[], false).id,
                expected,
                "pinned slug mismatch for {pinned}"
            );
            // 3. Production TensorHub tags alone (even without slug)
            assert_eq!(
                profile_for("sdxl/image", None, &tags, false).id,
                expected,
                "TensorHub tags mismatch for {slug}"
            );
            // 4. Both pinned slug and production TensorHub tags together
            assert_eq!(
                profile_for("sdxl/image", Some(&pinned), &tags, false).id,
                expected,
                "combined slug+tags mismatch for {slug}"
            );
        }
    }

    #[test]
    fn profile_selection_respects_explicit_dialect_tag_precedence_and_avoids_false_positives() {
        // Explicit `dialect-*` tags override conflicting slug heuristics and general tags.
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/pony-merge-v2"),
                &["dialect-illustrious".into()],
                false
            )
            .id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("crody/nova-anime-xl"),
                &["dialect-pony".into()],
                false
            )
            .id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("stable-yogi/realism-illustrious"),
                &["illustrious".into(), "dialect-noobai".into()],
                false
            )
            .id,
            "dialect-noobai"
        );

        // Illustrious-derived NoobAI checkpoints prefer `dialect-noobai` over `dialect-illustrious`.
        assert_eq!(
            profile_for(
                "sdxl/image",
                None,
                &["illustrious".into(), "noobai".into()],
                false
            )
            .id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("org/noobai-illustrious-xl"), &[], false).id,
            "dialect-noobai"
        );
        assert_eq!(
            profile_for("sdxl/image", None, &["ponyxl".into()], false).id,
            "dialect-pony"
        );

        // Innocent words containing `pony` (e.g. `ponytail`) never false-match Pony dialect.
        assert_eq!(
            profile_for(
                "sdxl/image",
                Some("studio/ponytail-portrait-xl"),
                &["ponytail".into(), "sdxl".into()],
                false
            )
            .id,
            "sdxl"
        );
        // CamelCase Pony checkpoints still match on word boundaries.
        assert_eq!(
            profile_for("sdxl/image", Some("ponyDiffusionV6XL"), &[], false).id,
            "dialect-pony"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("cyberrealisticPony"), &[], false).id,
            "dialect-pony"
        );
    }

    #[test]
    fn profile_selection_covers_qwen_minimax_ideogram_moss_fibo_video_and_fallback() {
        // Qwen-Image 2.1 Reference vs Edit
        let qwen_ref = profile_for("qwen-image-2/image", None, &[], false);
        assert_eq!(qwen_ref.id, "qwen-image-2");
        assert!(!qwen_ref.edit_mode);
        let qwen_edit = profile_for("qwen-image-2/image", None, &[], true);
        assert_eq!(qwen_edit.id, "qwen-image-2-edit");
        assert!(qwen_edit.edit_mode);

        // MiniMax-H3 Video Generate vs Edit/Retake
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], false).id,
            "minimax-h3"
        );
        assert_eq!(
            profile_for("minimax-h3/edit", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/retake", None, &[], false).id,
            "minimax-h3-edit"
        );
        assert_eq!(
            profile_for("minimax-h3/generate", None, &[], true).id,
            "minimax-h3-edit"
        );

        // MiniMax-H3-Image T2I vs Edit
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], false).id,
            "minimax-h3-image"
        );
        assert_eq!(
            profile_for("minimax-h3-image/generate", None, &[], true).id,
            "minimax-h3-image-edit"
        );

        // P-H3-Image (P-Image-OSS) T2I vs Edit
        let ph3_t2i = profile_for("p-h3-image/generate", None, &[], false);
        assert_eq!(ph3_t2i.id, "p-h3-image");
        assert!(!ph3_t2i.edit_mode);
        assert!(ph3_t2i.rules.contains("Say what the image is"));
        assert!(ph3_t2i.rules.contains("no other text"));
        assert!(ph3_t2i.rules.contains("Leave out hype words"));
        let ph3_edit = profile_for("p-h3-image/generate", None, &[], true);
        assert_eq!(ph3_edit.id, "p-h3-image-edit");
        assert!(ph3_edit.edit_mode);
        assert!(ph3_edit.rules.contains("Edit <Picture 1>."));
        assert!(ph3_edit.rules.contains("exactly as it is."));

        // Other tool profiles
        assert_eq!(
            profile_for("_/ideogram-4-6/image@0.1.0", None, &[], false).id,
            "ideogram-4-6"
        );
        assert_eq!(
            profile_for("moss-image/image", None, &[], false).id,
            "moss-image"
        );
        assert_eq!(profile_for("fibo-2/image", None, &[], false).id, "fibo-2");
        assert_eq!(
            profile_for("hy-nomas/generate", None, &[], false).id,
            "hy-nomas"
        );
        assert_eq!(
            profile_for("ltx-2.5/generate", None, &[], false).id,
            "ltx-2.5"
        );
        assert_eq!(
            profile_for("kandinsky-6/generate", None, &[], false).id,
            "kandinsky-6"
        );
        assert_eq!(profile_for("flux-2/image", None, &[], false).id, "flux-2");
        assert_eq!(
            profile_for("unknown-tool/run", None, &[], false).id,
            "flux-2"
        );
        assert_eq!(
            profile_for("unknown-tool/run", None, &[], true).id,
            "flux-2-edit"
        );
    }

    #[test]
    fn minimax_h3_messages_switch_between_six_section_ref2va_and_t2va() {
        let ref_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "summary".into(),
            prompt: "<hero> leaps across <coast> during a storm".into(),
            mentions: vec![
                RewriteMention {
                    key: "hero".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("A red-haired ranger in a weathered leather cloak.".into()),
                },
                RewriteMention {
                    key: "coast".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Jagged black basalt cliffs pounded by gray surf.".into()),
                },
            ],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("16:9".into()),
            supports_negative: false,
        };
        let (sys_ref, _user_ref, prof_ref) = build_messages(&ref_req);
        assert_eq!(prof_ref.id, "minimax-h3");
        for section in [
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        ] {
            assert!(
                sys_ref.contains(section),
                "missing Ref2VA section `{section}` in system prompt"
            );
        }
        assert!(sys_ref.contains("A red-haired ranger in a weathered leather cloak."));
        assert!(sys_ref.contains("Jagged black basalt cliffs pounded by gray surf."));
        assert!(sys_ref.contains("<hero>"));
        assert!(sys_ref.contains("<coast>"));

        let t2va_req = RewriteRequest {
            mentions: vec![],
            prompt: "A lone lighthouse beam cuts through thick fog at midnight".into(),
            ..ref_req.clone()
        };
        let (sys_t2va, _user_t2va, _prof_t2va) = build_messages(&t2va_req);
        assert!(sys_t2va.contains("[Shot 1]"));
        assert!(sys_t2va.contains("overall_soundscape:"));
        assert!(sys_t2va.contains("non_diegetic_music:"));
        assert!(!sys_t2va.contains("retention_analysis:"));

        // `minimax-h3/edit` with no `<asset>` mentions stays in video-editing mode (never pure T2VA).
        let edit_no_refs = RewriteRequest {
            tool: "minimax-h3/edit".into(),
            mentions: vec![],
            prompt: "Replace the rainy sky with warm golden sunset clouds".into(),
            ..ref_req.clone()
        };
        let (sys_edit, _user_edit, prof_edit) = build_messages(&edit_no_refs);
        assert_eq!(prof_edit.id, "minimax-h3-edit");
        assert!(prof_edit.edit_mode);
        assert!(!sys_edit.contains("pure T2VA"));
        assert!(!sys_edit.contains("retention_analysis:"));

        // FL2VA-only `<first-frame:...>` / `<last-frame:...>` slot mentions stay on the T2VA/FL2VA template
        // (never misclassified as Ref2VA) and render with kebab-case slot prefixes in REFERENCED PROJECT ASSETS.
        let fl2va_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            prompt: "<first-frame:opening> <last-frame:ending> Camera rises above the cliffs".into(),
            mentions: vec![
                RewriteMention {
                    key: "opening".into(),
                    role: "first_frame".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Wide shot of foggy sea cliffs at dawn.".into()),
                },
                RewriteMention {
                    key: "ending".into(),
                    role: "last_frame".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Warm lantern room at the lighthouse summit.".into()),
                },
            ],
            ..ref_req.clone()
        };
        let (sys_fl2va, _user_fl2va, prof_fl2va) = build_messages(&fl2va_req);
        assert_eq!(prof_fl2va.id, "minimax-h3");
        assert!(sys_fl2va.contains("[Shot 1]"));
        assert!(!sys_fl2va.contains("retention_analysis:"));
        assert!(sys_fl2va.contains("- <first-frame:opening> (kind=image, role=first_frame"));
        assert!(sys_fl2va.contains("- <last-frame:ending> (kind=image, role=last_frame"));

        // Mixed `<first-frame:...>` + plain `<hero>` reference selects Ref2VA and preserves both token formats.
        let hero_mention = ref_req.mentions[0].clone();
        let mixed_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            prompt: "<first-frame:opening> <hero> strides along the cliff".into(),
            mentions: vec![fl2va_req.mentions[0].clone(), hero_mention],
            ..ref_req
        };
        let (sys_mixed, _user_mixed, _prof_mixed) = build_messages(&mixed_req);
        assert!(sys_mixed.contains("retention_analysis:"));
        assert!(sys_mixed.contains("- <first-frame:opening> (kind=image, role=first_frame"));
        assert!(sys_mixed.contains("- <hero> (kind=image, role=reference"));
    }

    #[test]
    fn build_messages_detects_edit_mode_and_embeds_asset_descriptions() {
        let req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "Change <edit:hero>'s jacket to crimson while holding <sword>".into(),
            mentions: vec![
                RewriteMention {
                    key: "hero".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some(
                        "Young woman with dark braided hair in a canvas jacket.".into(),
                    ),
                },
                RewriteMention {
                    key: "sword".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("prop".into()),
                    description: Some("Ornate silver broadsword with a sapphire pommel.".into()),
                },
            ],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (system, user, profile) = build_messages(&req);
        assert_eq!(profile.id, "qwen-image-2-edit");
        assert!(profile.edit_mode);
        assert!(system.contains("<edit:hero>"));
        assert!(system.contains("<sword>"));
        assert!(system.contains("Young woman with dark braided hair in a canvas jacket."));
        assert!(system.contains("Ornate silver broadsword with a sapphire pommel."));
        assert!(system.contains("ASPECT RATIO: 3:4"));
        assert!(user.contains("<edit:hero>"));
    }

    #[test]
    fn verify_preserved_mentions_catches_dropped_or_role_mutated_tokens() {
        let orig = "Repaint <edit:hero> holding <sword.2> on <coast>";

        // Exact preservation (including case-insensitive edit prefix) passes with empty missing list
        assert!(
            verify_preserved_mentions(
                orig,
                "Keep untouched regions of <EDIT:hero>, replace jacket, holding <sword.2> on <coast>."
            )
            .is_empty()
        );

        // Dropping `<sword.2>` or downgrading `<edit:hero>` to plain `<hero>` is caught!
        let missing = verify_preserved_mentions(orig, "A wide scene of <hero> on <coast>.");
        assert_eq!(
            missing,
            vec!["<edit:hero>".to_owned(), "<sword.2>".to_owned()]
        );
    }

    #[test]
    fn caption_helpers_tailor_by_asset_type_and_strip_think_and_quotes() {
        let (char_sys, char_user) = caption_prompts("mara", Some("character"));
        assert!(char_sys.contains("clothing"));
        assert!(char_user.contains("mara"));

        let (env_sys, _) = caption_prompts("harbor", Some("environment"));
        assert!(env_sys.contains("architecture or landscape"));

        assert_eq!(
            clean_caption(
                "<think>inspecting</think>\n\"  A weathered brass compass\nwith a cracked glass face. \""
            ),
            "A weathered brass compass with a cracked glass face."
        );
    }

    #[test]
    fn model_key_strips_scopes_releases_and_ignores_auxiliary_slots() {
        assert_eq!(model_key("sdxl/image", None), "sdxl/image");
        assert_eq!(model_key("_/sdxl/image@0.2.0", None), "sdxl/image");
        assert_eq!(
            model_key("local/flux.3-klein/image@1.0.0", None),
            "flux.3-klein/image"
        );
        assert_eq!(model_key("qwen-image-2/image@0.17.0", None), "qwen-image-2/image");

        let pony = serde_json::json!({
            "lora": { "ref": "author/style-lora@0.1.0" },
            "vae": { "ref": "author/sdxl-vae@0.1.0" },
            "mmproj": { "ref": "author/mmproj@0.1.0" },
            "model": { "ref": "purplesmartai/pony-diffusion-v6-xl@0.1.0" }
        });
        assert_eq!(
            model_key("_/sdxl/image@0.4.0", Some(&pony)),
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl"
        );

        let child_slot = serde_json::json!({
            "generate.models.checkpoint": { "ref": "crody/nova-anime-xl@0.2.0" }
        });
        assert_eq!(
            model_key("sdxl/image", Some(&child_slot)),
            "sdxl/image@crody/nova-anime-xl"
        );

        let aux_only = serde_json::json!({
            "vae": { "ref": "author/vae@0.1.0" },
            "lora": { "ref": "author/lora@0.1.0" },
            "controlnet": { "ref": "author/cn@0.1.0" },
            "text_encoder": { "ref": "author/te@0.1.0" },
            "clip": { "ref": "author/clip@0.1.0" },
            "mmproj": { "ref": "author/mmproj@0.1.0" }
        });
        assert_eq!(model_key("sdxl/image", Some(&aux_only)), "sdxl/image");
        assert_eq!(model_key("", Some(&pony)), "");

        // Single-slot object with extra metadata keys always prefers `ref` directly.
        let single_slot_with_extras = serde_json::json!({
            "label": "Wrong Label",
            "ref": "cyberdelia/cyberrealistic-pony@0.1.0"
        });
        assert_eq!(
            primary_model_ref(Some(&single_slot_with_extras)).as_deref(),
            Some("cyberdelia/cyberrealistic-pony@0.1.0")
        );
    }

    #[test]
    fn supports_negative_fallback_and_max_tokens_match_cfg_models() {
        assert!(supports_negative_fallback("sdxl/image"));
        assert!(supports_negative_fallback("_/sdxl/generate@0.2.0"));
        assert!(supports_negative_fallback("anima/image"));
        assert!(supports_negative_fallback("moss-image/image"));
        assert!(!supports_negative_fallback("fibo-2/generate"));
        assert!(supports_negative_fallback("flux.3-klein/generate"));
        assert!(supports_negative_fallback("flux-3-klein/generate"));
        assert!(!supports_negative_fallback("fibo-2/image"));
        assert!(!supports_negative_fallback("flux.3-klein/image"));
        assert!(!supports_negative_fallback("flux-3-klein/image"));
        assert!(!supports_negative_fallback("flux-2/image"));
        assert!(!supports_negative_fallback("qwen-image-2/image"));
        assert!(!supports_negative_fallback("ideogram-4-6/image"));
        assert!(!supports_negative_fallback("minimax-h3/generate"));

        let sdxl = profile_for("sdxl/image", None, &[], false);
        assert_eq!(max_tokens_for(sdxl, false), sdxl.max_tokens);
        assert_eq!(max_tokens_for(sdxl, true), sdxl.max_tokens + 128);
    }

    #[test]
    fn build_messages_splits_positive_and_negative_when_supported() {
        let req = RewriteRequest {
            tool: "sdxl/image".into(),
            model: Some("purplesmartai/pony-diffusion-v6-xl".into()),
            model_tags: vec!["dialect-pony".into()],
            expert: None,
            field: "instructions".into(),
            prompt: "<hero> in a neon alley, no rain, avoid blurry background".into(),
            mentions: vec![],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: true,
        };
        let (system, _user, profile) = build_messages(&req);
        assert_eq!(profile.id, "dialect-pony");
        assert!(system.contains("POSITIVE:"));
        assert!(system.contains("NEGATIVE:"));
        assert!(system.contains("score_6, score_5, score_4"));
        assert!(system.contains("NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`"));
        assert!(system.contains("Do NOT include raw Cozy box tokens (<hero>)"));

        let no_neg = RewriteRequest {
            tool: "flux-2/image".into(),
            model: None,
            model_tags: vec![],
            supports_negative: false,
            ..req
        };
        let (sys_no_neg, _, _) = build_messages(&no_neg);
        assert!(sys_no_neg.contains("NO separate negative prompt"));
        assert!(!sys_no_neg.contains("OUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT)"));
    }

    #[test]
    fn clean_prompt_output_strips_think_fences_quotes_and_markdown_headers() {
        assert_eq!(
            clean_prompt_output("<think>reasoning</think>\n**Prompt:** A red fox in snow."),
            "A red fox in snow."
        );
        assert_eq!(
            clean_prompt_output("**Positive Prompt:**\nA sunlit harbor at dawn."),
            "A sunlit harbor at dawn."
        );
        assert_eq!(
            clean_prompt_output("**Rewritten Prompt**: \"A calm coastal village\""),
            "A calm coastal village"
        );
        assert_eq!(
            clean_prompt_output("### Prompt\n```text\nPrompt: Golden hour cliffs\n```"),
            "Golden hour cliffs"
        );
        assert_eq!(
            clean_prompt_output("Positive: score_9, 1girl, night sky"),
            "score_9, 1girl, night sky"
        );
        // Normal prose starting with "Positive" or containing multiple quoted signs stays intact.
        assert_eq!(
            clean_prompt_output("Positive energy radiates across the stage."),
            "Positive energy radiates across the stage."
        );
        assert_eq!(
            clean_prompt_output("\"OPEN\" on the left neon sign and \"CAFE\" on the right"),
            "\"OPEN\" on the left neon sign and \"CAFE\" on the right"
        );
    }

    #[test]
    fn parse_split_output_handles_strict_and_resilient_headers_and_checks_positive_mentions() {
        let strict = "POSITIVE:\nscore_9, <hero>, neon alley, sharp focus\nNEGATIVE:\nscore_4, blurry, rain, watermark";
        let (pos, neg) = parse_split_output(strict, true);
        assert_eq!(pos, "score_9, <hero>, neon alley, sharp focus");
        assert_eq!(neg.as_deref(), Some("score_4, blurry, rain, watermark"));
        assert!(verify_preserved_mentions("<hero> in alley, no rain", &pos).is_empty());

        let resilient = "<think>ok</think>\n```markdown\n**Positive Prompt:**\n<edit:hero> wearing crimson coat\n\n**Negative Prompt:** blurry, deformed hands\n```";
        let (pos2, neg2) = parse_split_output(resilient, true);
        assert_eq!(pos2, "<edit:hero> wearing crimson coat");
        assert_eq!(neg2.as_deref(), Some("blurry, deformed hands"));

        // Mention placed only in NEGATIVE must be flagged missing when verifying positive only.
        let bad_split = "POSITIVE:\nA portrait in moonlight\nNEGATIVE:\n<hero>, blurry";
        let (pos3, neg3) = parse_split_output(bad_split, true);
        assert_eq!(pos3, "A portrait in moonlight");
        assert_eq!(neg3.as_deref(), Some("<hero>, blurry"));
        assert_eq!(
            verify_preserved_mentions("<hero> in moonlight", &pos3),
            vec!["<hero>".to_owned()]
        );

        // When supports_negative is false, never split on a negative header.
        let (pos_single, neg_single) = parse_split_output("**Prompt:** A lone lighthouse", false);
        assert_eq!(pos_single, "A lone lighthouse");
        assert_eq!(neg_single, None);

        // "None" negative placeholder collapses to None.
        let (pos_none, neg_none) = parse_split_output("POSITIVE:\nA crisp mountain\nNEGATIVE:\nNone", true);
        assert_eq!(pos_none, "A crisp mountain");
        assert_eq!(neg_none, None);
    }

    #[test]
    fn split_stream_parser_streams_positive_then_negative_across_arbitrary_chunk_boundaries() {
        let samples: &[(&str, bool, &str, &str)] = &[
            (
                "POSITIVE:\nscore_9, <hero>, moonlit forest\nNEGATIVE:\nscore_4, blurry, watermark",
                true,
                "score_9, <hero>, moonlit forest",
                "score_4, blurry, watermark",
            ),
            (
                "```text\n**Positive Prompt:**\nA red fox\nNight falls\n**Negative Prompt:** blurry, lowres",
                true,
                "A red fox\nNight falls",
                "blurry, lowres",
            ),
            (
                "### Prompt\n**Prompt:** Golden cliffs at dawn",
                false,
                "Golden cliffs at dawn",
                "",
            ),
            (
                "A red fox on the ridge",
                true,
                "A red fox on the ridge",
                "",
            ),
        ];

        for &(raw, supports_neg, want_pos, want_neg) in samples {
            // 1. Whole-chunk feed
            let mut whole = SplitStreamParser::new(supports_neg);
            let mut chunks = whole.push(raw);
            chunks.extend(whole.finish());
            let (mut got_pos, mut got_neg) = (String::new(), String::new());
            for chunk in chunks {
                match chunk {
                    StreamChunk::Positive(s) => got_pos.push_str(&s),
                    StreamChunk::Negative(s) => got_neg.push_str(&s),
                }
            }
            assert_eq!(got_pos, want_pos, "whole pos mismatch for {raw:?}");
            assert_eq!(got_neg, want_neg, "whole neg mismatch for {raw:?}");

            // 2. Single-character streaming feed (adversarial token boundaries)
            let mut single = SplitStreamParser::new(supports_neg);
            let (mut got_pos_c, mut got_neg_c) = (String::new(), String::new());
            for ch in raw.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                for chunk in single.push(s) {
                    match chunk {
                        StreamChunk::Positive(p) => got_pos_c.push_str(&p),
                        StreamChunk::Negative(n) => got_neg_c.push_str(&n),
                    }
                }
            }
            for chunk in single.finish() {
                match chunk {
                    StreamChunk::Positive(p) => got_pos_c.push_str(&p),
                    StreamChunk::Negative(n) => got_neg_c.push_str(&n),
                }
            }
            assert_eq!(got_pos_c, want_pos, "char-by-char pos mismatch for {raw:?}");
            assert_eq!(got_neg_c, want_neg, "char-by-char neg mismatch for {raw:?}");
        }
    }

    #[test]
    fn build_messages_prefers_tensorhub_expert_prompting_and_falls_back_cleanly() {
        let base_req = RewriteRequest {
            tool: "sdxl/image".into(),
            model: Some("studio/custom-xl".into()),
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A crimson lantern in misty bamboo, no blur".into(),
            mentions: vec![],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: true,
        };

        // Without TensorHub expert metadata, uses bundled SDXL fallback profile cleanly.
        let (sys_fallback, _, prof_fallback) = build_messages(&base_req);
        assert_eq!(prof_fallback.id, "sdxl");
        assert!(!sys_fallback.contains("CHECKPOINT NOTES (from TensorHub"));
        assert!(sys_fallback.contains("cgi, 3d render, plastic skin, airbrushed"));

        // With TensorHub expert metadata, always leads with authoritative profile rules and
        // appends TensorHub rules, dialect, default negative, and avoid list as secondary notes.
        let expert_req = RewriteRequest {
            expert: Some(::api::hub::ModelExpert {
                summary: Some("Ink-wash Illustrious fine-tune".into()),
                capabilities: vec!["t2i".into()],
                styles: vec!["anime".into()],
                prompting: Some(::api::hub::ModelExpertPrompting {
                    dialect: Some("illustrious".into()),
                    rules: Some(
                        "Start with sumi-e ink tags and explicit brushstroke lighting cues.".into(),
                    ),
                    supports_negative_prompt: Some(true),
                    default_negative_prompt: Some("3d render, plastic skin, watermark".into()),
                    avoid: vec!["8k buzzwords".into(), "long prose paragraphs".into()],
                }),
                recommended: None,
            }),
            ..base_req
        };
        let (sys_expert, _, prof_expert) = build_messages(&expert_req);
        assert_eq!(prof_expert.id, "dialect-illustrious");
        let prof_pos = sys_expert
            .find("You are an expert prompt writer for Illustrious-XL")
            .expect("authoritative profile rules must lead");
        let hub_pos = sys_expert
            .find("CHECKPOINT NOTES (from TensorHub — do not override the model's required template or reference syntax above):")
            .expect("TensorHub expert rules must be appended as secondary checkpoint notes");
        assert!(prof_pos < hub_pos);
        assert!(sys_expert.contains("Dialect: illustrious"));
        assert!(sys_expert.contains("Start with sumi-e ink tags"));
        assert!(sys_expert.contains("AVOID (anti-patterns for this model):"));
        assert!(sys_expert.contains("- 8k buzzwords"));
        assert!(sys_expert.contains("- long prose paragraphs"));
        assert!(sys_expert.contains("3d render, plastic skin, watermark"));

        // JSON profiles also lead with their required output schema before TensorHub checkpoint notes.
        let json_expert_req = RewriteRequest {
            tool: "fibo-2/image".into(),
            supports_negative: false,
            ..expert_req
        };
        let (sys_json_expert, _, prof_json_expert) = build_messages(&json_expert_req);
        assert_eq!(prof_json_expert.id, "fibo-2");
        let schema_pos = sys_json_expert
            .find("short_description")
            .expect("JSON schema must lead");
        let notes_pos = sys_json_expert
            .find("CHECKPOINT NOTES (from TensorHub")
            .expect("TensorHub checkpoint notes must follow schema");
        assert!(schema_pos < notes_pos);
    }

    #[test]
    fn sdxl_profile_caps_output_for_clip_window_and_bans_unsolicited_signage() {
        let sdxl = profile_for("sdxl/image", None, &[], false);
        assert_eq!(sdxl.id, "sdxl");
        assert_eq!(sdxl.max_tokens, 256);
        assert_eq!(max_tokens_for(sdxl, false), 256);
        assert_eq!(max_tokens_for(sdxl, true), 384);
        assert!(sdxl.rules.contains("40-55 words"));
        assert!(sdxl.rules.contains("77-token"));
        assert!(
            sdxl.rules
                .contains("never describe readable signs or menus")
        );
        assert!(sdxl.rules.contains("unsolicited signage"));
        assert!(sdxl.rules.contains("out-of-focus bokeh"));
        assert!(sdxl.rules.contains("NEVER invent extra taglines"));
    }

    #[test]
    fn t2i_profiles_forbid_clutter_and_enforce_signage_ban_and_mood_preservation() {
        for (tool, expected_id) in [
            ("qwen-image-2/image", "qwen-image-2"),
            ("ideogram-4-6/image", "ideogram-4-6"),
            ("minimax-h3-image/generate", "minimax-h3-image"),
            ("fibo-2/image", "fibo-2"),
        ] {
            let profile = profile_for(tool, None, &[], false);
            let id = profile.id;
            assert_eq!(id, expected_id);
            assert!(
                !profile.rules.contains("three explicit depth layers"),
                "{id} must not force three explicit depth layers"
            );
            assert!(
                !profile.rules.contains("tactile foreground anchor"),
                "{id} must not force tactile foreground anchor clutter"
            );
            assert!(
                profile.rules.contains("unrequested"),
                "{id} missing anti-clutter faithfulness guidance"
            );
            assert!(
                profile.rules.contains("full-bleed"),
                "{id} missing full-bleed poster/graphic guidance"
            );
            assert!(
                profile.rules.contains("unsolicited signage"),
                "{id} missing unsolicited signage ban"
            );
            assert!(
                profile.rules.contains("out-of-focus bokeh"),
                "{id} missing out-of-focus bokeh sign guidance"
            );
            assert!(
                profile.rules.contains("extra taglines"),
                "{id} missing extra tagline ban"
            );
        }

        let req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A quiet ramen counter in Tokyo at night".into(),
            mentions: vec![],
            mode: RewriteMode::Expand,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (system, _, _) = build_messages(&req);
        assert!(system.contains("time-of-day, weather, and core lighting mood"));
        assert!(system.contains("\"at night\""));
    }

    #[test]
    fn ideogram_4_6_t2i_and_edit_emit_native_json_schemas() {
        let t2i_req = RewriteRequest {
            tool: "ideogram-4-6/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A vintage mountain travel poster reading \"ALPINE EXPRESS\" at sunset".into(),
            mentions: vec![],
            mode: RewriteMode::Expand,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (sys_t2i, _, prof_t2i) = build_messages(&t2i_req);
        assert_eq!(prof_t2i.id, "ideogram-4-6");
        assert!(!prof_t2i.edit_mode);
        assert!(prof_t2i.json_output);
        assert!(
            prof_t2i.max_tokens >= 768,
            "Ideogram JSON profile needs >= 768 max_tokens to avoid truncation"
        );
        for needle in [
            "high_level_description",
            "compositional_deconstruction",
            "\"background\"",
            "\"elements\"",
            "\"type\":\"obj\"",
            "\"type\":\"text\"",
            "Single subject = single element",
            "single compact valid JSON object",
        ] {
            assert!(
                sys_t2i.contains(needle),
                "Ideogram T2I system prompt missing `{needle}`"
            );
        }

        // `<edit:name>` switches Ideogram 4.6 to official `instruction_caption` edit JSON.
        let edit_req = RewriteRequest {
            prompt: "Change <edit:poster>'s jacket color to forest green".into(),
            mentions: vec![RewriteMention {
                key: "poster".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: None,
                description: Some("Editorial portrait in a tan coat.".into()),
            }],
            mode: RewriteMode::Auto,
            ..t2i_req.clone()
        };
        let (sys_edit, _, prof_edit) = build_messages(&edit_req);
        assert_eq!(prof_edit.id, "ideogram-4-6-edit");
        assert!(prof_edit.edit_mode);
        assert!(prof_edit.json_output);
        for needle in [
            "instruction_caption",
            "high_level_instruction",
            "content_change_instructions",
            "content_that_stay_the_same",
            "style_change_instructions",
            "style_that_stay_the_same",
            "`image 1`",
            "single compact valid JSON object",
        ] {
            assert!(
                sys_edit.contains(needle),
                "Ideogram edit system prompt missing `{needle}`"
            );
        }
        assert!(!sys_edit.contains("compositional_deconstruction"));
        assert_eq!(
            profile_for("ideogram-4-6/edit", None, &[], false).id,
            "ideogram-4-6-edit"
        );

        // Plain `<character>` / image reference mentions on Ideogram 4.6 route to `ideogram-4-6-edit`
        // (`instruction_caption` JSON) using positional natural references without `<alice>` brackets.
        let ref_req = RewriteRequest {
            prompt: "Portrait of <alice> drinking espresso at a sunlit Parisian cafe".into(),
            mentions: vec![RewriteMention {
                key: "alice".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Young woman with curly auburn hair in a navy beret.".into()),
            }],
            mode: RewriteMode::Expand,
            ..t2i_req.clone()
        };
        let (sys_ref, _, prof_ref) = build_messages(&ref_req);
        assert_eq!(prof_ref.id, "ideogram-4-6-edit");
        assert!(prof_ref.edit_mode);
        assert!(prof_ref.json_output);
        assert_eq!(prof_ref.reference_style, ReferenceStyle::NaturalPositional);
        assert!(sys_ref.contains("- Image 1 (<alice>, kind=image, role=reference"));
        assert!(sys_ref.contains("Do NOT include raw Cozy box tokens (<alice>)"));
        assert!(sys_ref.contains("instruction_caption"));
        assert!(!sys_ref.contains("compositional_deconstruction"));

        // Text-box-only mentions on Ideogram 4.6 stay on native T2I JSON (`ideogram-4-6`).
        let text_only_req = RewriteRequest {
            prompt: "Design a poster using the brief in <notes>".into(),
            mentions: vec![RewriteMention {
                key: "notes".into(),
                role: "reference".into(),
                kind: "text".into(),
                asset_type: None,
                description: Some("Vintage alpine railway travel poster concept.".into()),
            }],
            ..t2i_req
        };
        let (_, _, prof_text_only) = build_messages(&text_only_req);
        assert_eq!(prof_text_only.id, "ideogram-4-6");
        assert!(prof_text_only.json_output);
    }

    #[test]
    fn reference_conventions_preserve_brackets_only_for_native_models_and_promote_edit_image_first() {
        let base_mentions = vec![
            RewriteMention {
                key: "alice".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Woman with auburn hair.".into()),
            },
            RewriteMention {
                key: "cafe".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: Some("Warm Parisian sidewalk cafe.".into()),
            },
        ];

        // 1. MiniMax-H3 (native angle-bracket template): keeps `<alice>` and `<edit:cafe>` verbatim.
        let h3_req = RewriteRequest {
            tool: "minimax-h3/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "summary".into(),
            prompt: "Place <alice> inside <edit:cafe>".into(),
            mentions: base_mentions.clone(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("16:9".into()),
            supports_negative: false,
        };
        let (sys_h3, _, prof_h3) = build_messages(&h3_req);
        assert!(prof_h3.reference_style.preserves_angle_mentions());
        assert!(profile_preserves_angle_mentions(prof_h3.id));
        assert!(sys_h3.contains("You MUST preserve EVERY one of these mention tokens verbatim"));
        assert!(sys_h3.contains("- <alice> (kind=image, role=reference"));
        assert!(sys_h3.contains("- <edit:cafe> (kind=image, role=edit"));

        // 2. Qwen-Image 2.1: multi-image promotes `<edit:cafe>` to `<image1>` and `<alice>` to `<image2>`;
        //    single-image uses natural `the input image` without `<image1>` tags.
        let qwen_req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            ..h3_req.clone()
        };
        let (sys_qwen, _, prof_qwen) = build_messages(&qwen_req);
        assert_eq!(prof_qwen.id, "qwen-image-2-edit");
        assert_eq!(prof_qwen.reference_style, ReferenceStyle::ImageNumbered);
        assert!(!profile_preserves_angle_mentions(prof_qwen.id));
        let img1_pos = sys_qwen
            .find("- <image1> (<edit:cafe>")
            .expect("edit promoted to <image1>");
        let img2_pos = sys_qwen
            .find("- <image2> (<alice>")
            .expect("ref placed at <image2>");
        assert!(img1_pos < img2_pos);
        assert!(sys_qwen.contains("Do NOT include raw Cozy box tokens"));
        assert!(sys_qwen.contains(
            "Multiple images are attached: refer to them strictly as `<image1>`, `<image2>`"
        ));

        let qwen_single_req = RewriteRequest {
            tool: "qwen-image-2/image".into(),
            prompt: "Change <edit:cafe>'s lighting to warm twilight".into(),
            mentions: vec![base_mentions[1].clone()],
            ..h3_req.clone()
        };
        let (sys_qwen_single, _, prof_qwen_single) = build_messages(&qwen_single_req);
        assert_eq!(prof_qwen_single.id, "qwen-image-2-edit");
        assert!(sys_qwen_single.contains("- the input image (<edit:cafe>"));
        assert!(sys_qwen_single.contains(
            "A single image is attached: refer to it naturally as `the image` or `the input image` with NO `<image1>` tags"
        ));

        // 3. MiniMax-H3-Image: promotes `<edit:cafe>` to `<Picture 1>` and `<alice>` to `<Picture 2>`
        //    using the official `<Picture N>` / `<Subject N>` template.
        let h3_img_req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            ..h3_req.clone()
        };
        let (sys_h3_img, _, prof_h3_img) = build_messages(&h3_img_req);
        assert_eq!(prof_h3_img.id, "minimax-h3-image-edit");
        assert_eq!(prof_h3_img.reference_style, ReferenceStyle::PictureNumbered);
        assert!(sys_h3_img.contains("- <Picture 1> (<edit:cafe>"));
        assert!(sys_h3_img.contains("- <Picture 2> (<alice>"));
        assert!(sys_h3_img.contains("`<Picture 1>`, `<Picture 2>`"));
        assert!(sys_h3_img.contains("<Subject 1>"));
        assert!(sys_h3_img.contains("The target image shows"));

        // 4. SDXL / Pony / Illustrious / Anima: visual traits directly, zero `<...>` brackets.
        let sdxl_req = RewriteRequest {
            tool: "sdxl/image".into(),
            supports_negative: true,
            ..h3_req
        };
        let (sys_sdxl, _, prof_sdxl) = build_messages(&sdxl_req);
        assert_eq!(prof_sdxl.reference_style, ReferenceStyle::VisualTraitsOnly);
        assert!(sys_sdxl.contains("Translate each referenced subject's appearance directly"));
        assert!(sys_sdxl.contains("NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`"));

        // 5. `restore_missing_mentions` restores omitted tokens cleanly for native-bracket profiles.
        let (restored, missing) =
            restore_missing_mentions("Follow <alice> inside <edit:cafe>", "Slow dolly in across the courtyard.");
        assert_eq!(missing, vec!["<alice>".to_owned(), "<edit:cafe>".to_owned()]);
        assert_eq!(
            restored,
            "Featuring <alice>, <edit:cafe>: Slow dolly in across the courtyard."
        );
        let (kept, none_missing) =
            restore_missing_mentions("Follow <alice>", "[Shot 1] <alice> walks forward.");
        assert!(none_missing.is_empty());
        assert_eq!(kept, "[Shot 1] <alice> walks forward.");

        // 6. Non-image mentions (`video`, `unknown`) never consume `Image 1` / `Picture 1` numbers,
        //    and same-asset `<alice>` + `<edit:alice>` collapses into ONE edit entry promoted to Image 1.
        let mixed_kinds_req = RewriteRequest {
            tool: "ideogram-4-6/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "Use <clip>, <uncreated>, <coast>, <alice>, and change <edit:alice>".into(),
            mentions: vec![
                RewriteMention {
                    key: "clip".into(),
                    role: "reference".into(),
                    kind: "video".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "uncreated".into(),
                    role: "reference".into(),
                    kind: "unknown".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "coast".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: Some("Basalt cliffs.".into()),
                },
                RewriteMention {
                    key: "alice".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("Woman with auburn hair.".into()),
                },
                RewriteMention {
                    key: "alice".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: Some("Woman with auburn hair.".into()),
                },
            ],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (sys_mixed_kinds, _, _) = build_messages(&mixed_kinds_req);
        assert!(sys_mixed_kinds.contains("- Image 1 (<edit:alice>, kind=image, role=edit"));
        assert!(sys_mixed_kinds.contains("- Image 2 (<coast>, kind=image, role=reference"));
        assert!(!sys_mixed_kinds.contains("Image 3"));
        assert!(!sys_mixed_kinds.contains("Image 1 (<clip>"));
        assert!(!sys_mixed_kinds.contains("Image 1 (<uncreated>"));
        assert!(sys_mixed_kinds.contains("- <clip> (kind=video, role=reference)"));
        assert!(sys_mixed_kinds.contains("- <uncreated> (kind=unknown, role=reference)"));
    }

    #[test]
    fn picture_and_image_numbered_profiles_allow_native_tags_in_positive_when_supports_negative() {
        let two_img_mentions = vec![
            RewriteMention {
                key: "alice".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Woman with auburn hair.".into()),
            },
            RewriteMention {
                key: "cafe".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: Some("Warm sunlit corner cafe.".into()),
            },
        ];

        // 1. `minimax-h3-image` with `supports_negative: true` and attached images must NOT emit
        //    the contradictory blanket `"NEVER place <...> mention tokens inside POSITIVE: or NEGATIVE:"`
        //    line, and must explicitly keep `<Picture N>` / `<Subject N>` in `POSITIVE:` only.
        let h3_img_req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "prompt".into(),
            prompt: "Put <alice> inside <edit:cafe> at sunset, no crowd".into(),
            mentions: two_img_mentions.clone(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: true,
        };
        let (sys_h3_img, _, prof_h3_img) = build_messages(&h3_img_req);
        assert_eq!(prof_h3_img.reference_style, ReferenceStyle::PictureNumbered);
        assert!(
            !sys_h3_img
                .contains("NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`"),
            "minimax-h3-image must not contradict <Picture 1>/<Subject 1> template with blanket angle-bracket ban"
        );
        assert!(sys_h3_img.contains("Keep native `<Picture 1>`, `<Picture 2>`, ..., and `<Subject 1>`, `<Subject 2>`, ... tags strictly inside the `POSITIVE:` section"));
        assert!(sys_h3_img.contains("NEVER place any `<...>` tags inside `NEGATIVE:`"));

        // 2. `p-h3-image` with `supports_negative: true` and an edit image must also allow
        //    `<Picture 1>` in `POSITIVE:` while forbidding `<...>` tags in `NEGATIVE:`.
        let ph3_img_req = RewriteRequest {
            tool: "p-h3-image/generate".into(),
            prompt: "Make <edit:cafe> rainy at dusk, no pedestrians".into(),
            mentions: vec![two_img_mentions[1].clone()],
            ..h3_img_req.clone()
        };
        let (sys_ph3_img, _, prof_ph3_img) = build_messages(&ph3_img_req);
        assert_eq!(prof_ph3_img.reference_style, ReferenceStyle::PictureNumbered);
        assert!(
            !sys_ph3_img
                .contains("NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`"),
            "p-h3-image must not contradict <Picture 1> template with blanket angle-bracket ban"
        );
        assert!(sys_ph3_img.contains("Keep native `<Picture 1>`, `<Picture 2>`, ..., and `<Subject 1>`, `<Subject 2>`, ... tags strictly inside the `POSITIVE:` section"));
        assert!(sys_ph3_img.contains("NEVER place any `<...>` tags inside `NEGATIVE:`"));

        // 3. `ImageNumbered` (`qwen-image-2`) with `supports_negative: true`:
        //    - N >= 2 images -> keep native `<image1>`, `<image2>` strictly inside `POSITIVE:`.
        //    - N == 1 image -> uses natural prose (`the input image`), so blanket `<...>` ban stays.
        let qwen_multi_req = RewriteRequest {
            tool: "qwen-image-2/generate".into(),
            ..h3_img_req.clone()
        };
        let (sys_qwen_multi, _, prof_qwen_multi) = build_messages(&qwen_multi_req);
        assert_eq!(prof_qwen_multi.reference_style, ReferenceStyle::ImageNumbered);
        assert!(
            !sys_qwen_multi
                .contains("NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`")
        );
        assert!(sys_qwen_multi.contains(
            "Keep native `<image1>`, `<image2>`, ... tags strictly inside the `POSITIVE:` section"
        ));
        assert!(sys_qwen_multi.contains("NEVER place any `<...>` tags inside `NEGATIVE:`"));

        let qwen_single_req = RewriteRequest {
            tool: "qwen-image-2/generate".into(),
            prompt: "Make <edit:cafe> rainy at dusk".into(),
            mentions: vec![two_img_mentions[1].clone()],
            ..h3_img_req
        };
        let (sys_qwen_single, _, prof_qwen_single) = build_messages(&qwen_single_req);
        assert_eq!(prof_qwen_single.reference_style, ReferenceStyle::ImageNumbered);
        assert!(sys_qwen_single.contains(
            "NEVER place `<...>` mention tokens inside `POSITIVE:` or `NEGATIVE:`"
        ));
    }

    #[test]
    fn tensorhub_expert_rules_never_overwrite_official_model_templates() {
        let stale_hub_expert = |rules: &str| {
            Some(::api::hub::ModelExpert {
                summary: Some("Hub catalog entry".into()),
                capabilities: vec!["t2i".into(), "edit".into()],
                styles: vec![],
                prompting: Some(::api::hub::ModelExpertPrompting {
                    dialect: None,
                    rules: Some(rules.to_owned()),
                    supports_negative_prompt: Some(false),
                    default_negative_prompt: None,
                    avoid: vec![],
                }),
                recommended: None,
            })
        };
        let two_refs = vec![
            RewriteMention {
                key: "ref1".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: Some("Warm corner cafe.".into()),
            },
            RewriteMention {
                key: "ref2".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Woman in crimson coat.".into()),
            },
        ];

        // 1. `minimax-h3-image/generate` with stale 1-sentence TensorHub rules and 2 image refs
        //    must STILL lead with official `<Picture 1>` / `<Subject 1>` template rules.
        let h3_req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            model: Some("minimaxai/minimax-h3-image".into()),
            model_tags: vec![],
            expert: stale_hub_expert("Write detailed cinematic prose describing the image."),
            field: "prompt".into(),
            prompt: "Place <ref2> inside <edit:ref1> at twilight".into(),
            mentions: two_refs.clone(),
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (sys_h3, _, prof_h3) = build_messages(&h3_req);
        assert_eq!(prof_h3.id, "minimax-h3-image-edit");
        assert!(sys_h3.contains("<Picture 1>"));
        assert!(sys_h3.contains("<Subject 1>"));
        assert!(sys_h3.contains("The target image shows"));
        let h3_tpl_pos = sys_h3.find("<Subject 1>").unwrap();
        let h3_notes_pos = sys_h3.find("CHECKPOINT NOTES (from TensorHub").unwrap();
        assert!(h3_tpl_pos < h3_notes_pos);
        assert!(sys_h3.contains("Write detailed cinematic prose describing the image."));
        assert!(sys_h3.contains("Do NOT include raw Cozy box tokens"));

        // 2. `p-h3-image/generate` with stale TensorHub rules and `<edit:ref1>` must STILL
        //    lead with `Edit <Picture 1>.` template rules.
        let ph3_req = RewriteRequest {
            tool: "p-h3-image/generate".into(),
            model: Some("prunaai/p-h3-image".into()),
            model_tags: vec![],
            expert: stale_hub_expert("Write clear, specific natural-language scene descriptions."),
            field: "prompt".into(),
            prompt: "Change the jacket on <edit:ref1> to emerald velvet".into(),
            mentions: vec![two_refs[0].clone()],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (sys_ph3, _, prof_ph3) = build_messages(&ph3_req);
        assert_eq!(prof_ph3.id, "p-h3-image-edit");
        assert!(sys_ph3.contains("Edit <Picture 1>."));
        let ph3_tpl_pos = sys_ph3.find("Edit <Picture 1>.").unwrap();
        let ph3_notes_pos = sys_ph3.find("CHECKPOINT NOTES (from TensorHub").unwrap();
        assert!(ph3_tpl_pos < ph3_notes_pos);
        assert!(sys_ph3.contains("Write clear, specific natural-language scene descriptions."));

        // 3. `qwen-image-2/generate` with stale TensorHub rules and 2 image refs must STILL
        //    lead with official multi-image `<image1>` / `<image2>` edit template rules.
        let qwen_req = RewriteRequest {
            tool: "qwen-image-2/generate".into(),
            model: Some("qwen/qwen-image-2.1".into()),
            model_tags: vec![],
            expert: stale_hub_expert("Write rich, concrete natural-language descriptions."),
            field: "prompt".into(),
            prompt: "Place <ref2> inside <edit:ref1> at twilight".into(),
            mentions: two_refs,
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };
        let (sys_qwen, _, prof_qwen) = build_messages(&qwen_req);
        assert_eq!(prof_qwen.id, "qwen-image-2-edit");
        assert!(sys_qwen.contains("<image1>"));
        assert!(sys_qwen.contains("<image2>"));
        let qwen_tpl_pos = sys_qwen.find("<image1>").unwrap();
        let qwen_notes_pos = sys_qwen.find("CHECKPOINT NOTES (from TensorHub").unwrap();
        assert!(qwen_tpl_pos < qwen_notes_pos);
        assert!(sys_qwen.contains("Write rich, concrete natural-language descriptions."));
    }

    #[test]
    fn fibo_2_t2i_and_edit_emit_native_json_schemas() {
        let t2i_req = RewriteRequest {
            tool: "fibo-2/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A rainy Kyoto street at midnight with warm paper lanterns".into(),
            mentions: vec![],
            mode: RewriteMode::Expand,
            aspect_ratio: Some("16:9".into()),
            supports_negative: false,
        };
        let (sys_t2i, _, prof_t2i) = build_messages(&t2i_req);
        assert_eq!(prof_t2i.id, "fibo-2");
        assert!(!prof_t2i.edit_mode);
        assert!(prof_t2i.json_output);
        assert_eq!(prof_t2i.max_tokens, 2048);
        for key in &FIBO_TOP_KEYS[..10] {
            assert!(
                sys_t2i.contains(key),
                "Fibo T2I system prompt missing native schema key `{key}`"
            );
        }
        assert!(!sys_t2i.contains("edit_instruction"));
        assert!(!sys_t2i.contains("2-4 key visual entries"));
        assert!(sys_t2i.contains("1 entry for a single-subject draft"));
        assert!(sys_t2i.contains("empty array `[]`"));
        assert!(sys_t2i.contains("single compact valid JSON object"));

        // `fibo-2/generate` skips plain-text `POSITIVE:`/`NEGATIVE:` splits even if `supports_negative: true`
        // so `fibo2_app.rs`'s structured JSON negative prompt is never clobbered by plain text.
        let gen_req = RewriteRequest {
            tool: "fibo-2/generate".into(),
            supports_negative: true,
            ..t2i_req.clone()
        };
        let (sys_gen, _, prof_gen) = build_messages(&gen_req);
        assert_eq!(prof_gen.id, "fibo-2");
        assert!(!sys_gen.contains("OUTPUT FORMAT (POSITIVE + NEGATIVE SPLIT)"));
        assert!(sys_gen.contains("Emit pure structured JSON only"));

        // `<edit:...>` and plain `<ref>` image mentions emit Fibo 2.0's 11-key JSON schema with `edit_instruction`.
        let edit_req = RewriteRequest {
            prompt: "Replace the rain in <edit:street> with gentle snowfall".into(),
            mentions: vec![RewriteMention {
                key: "street".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: None,
            }],
            ..t2i_req.clone()
        };
        let (sys_edit, _, prof_edit) = build_messages(&edit_req);
        assert_eq!(prof_edit.id, "fibo-2-edit");
        assert!(prof_edit.edit_mode);
        assert!(prof_edit.json_output);
        assert_eq!(prof_edit.max_tokens, 2048);
        assert!((prof_edit.temperature - 0.3).abs() < f32::EPSILON);
        for key in FIBO_TOP_KEYS {
            assert!(
                sys_edit.contains(key),
                "Fibo edit system prompt missing native schema key `{key}`"
            );
        }
        assert!(sys_edit.contains("single compact valid JSON object"));

        let ref_req = RewriteRequest {
            prompt: "Place <hero> on a misty harbor pier at dusk".into(),
            mentions: vec![RewriteMention {
                key: "hero".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: Some("Ranger in a dark wool coat.".into()),
            }],
            ..t2i_req.clone()
        };
        let (sys_ref, _, prof_ref) = build_messages(&ref_req);
        assert_eq!(prof_ref.id, "fibo-2-edit");
        assert!(prof_ref.json_output);
        assert!(sys_ref.contains("edit_instruction"));

        // Text-box-only (or audio-only) mentions on Fibo 2.0 stay on native T2I JSON (`fibo-2`).
        let text_only_req = RewriteRequest {
            prompt: "Design a poster using the brief in <notes>".into(),
            mentions: vec![RewriteMention {
                key: "notes".into(),
                role: "reference".into(),
                kind: "text".into(),
                asset_type: None,
                description: Some("Retro alpine railway travel poster concept.".into()),
            }],
            ..t2i_req
        };
        let (_, _, prof_text_only) = build_messages(&text_only_req);
        assert_eq!(prof_text_only.id, "fibo-2");
        assert!(prof_text_only.json_output);
    }

    #[test]
    fn json_post_processing_strips_fences_compacts_canonically_and_handles_truncation() {
        // 1. Ideogram 4.6 fenced pretty JSON: strips `<think>` + ```json fences, drops `aspect_ratio`
        //    and `bbox`, and restores canonical Ideogram key order.
        let fenced_ideogram = "<think>planning</think>\n```json\n{\n  \"aspect_ratio\": \"3:4\",\n  \"compositional_deconstruction\": {\n    \"elements\": [\n      {\"desc\": \"Bold serif headline\", \"bbox\": [0,0,1,1], \"text\": \"ALPINE\", \"type\": \"text\"},\n      {\"desc\": \"Red vintage train\", \"type\": \"obj\"}\n    ],\n    \"background\": \"Snowy alpine valley at golden sunset\"\n  },\n  \"high_level_description\": \"Vintage travel poster of a mountain train\"\n}\n```";
        let (clean_ideo, neg_ideo) =
            parse_split_output_for_profile(fenced_ideogram, false, Some("ideogram-4-6"));
        assert_eq!(neg_ideo, None);
        assert_eq!(
            clean_ideo,
            r#"{"high_level_description":"Vintage travel poster of a mountain train","compositional_deconstruction":{"background":"Snowy alpine valley at golden sunset","elements":[{"type":"text","text":"ALPINE","desc":"Bold serif headline"},{"type":"obj","desc":"Red vintage train"}]}}"#
        );

        // 2. Single-line fenced JSON & header-prefixed fenced JSON also clean and compact cleanly.
        let single_line = "```json {\"short_description\":\"A lantern\",\"text_render\":[],\"artistic_style\":\"editorial\"} ```";
        let (clean_fibo, _) = parse_split_output_for_profile(single_line, false, Some("fibo-2"));
        assert_eq!(
            clean_fibo,
            r#"{"short_description":"A lantern","text_render":[],"artistic_style":"editorial"}"#
        );

        // 3. Conversational preamble on a JSON profile is rescued into canonical compact JSON.
        let with_preamble = "Here is the Fibo JSON prompt:\n```json\n{\n  \"artistic_style\": \"cinematic\",\n  \"short_description\": \"Rainy alley at night\",\n  \"text_render\": []\n}\n```";
        let (rescued_fibo, _) =
            parse_split_output_for_profile(with_preamble, false, Some("fibo-2"));
        assert_eq!(
            rescued_fibo,
            r#"{"short_description":"Rainy alley at night","text_render":[],"artistic_style":"cinematic"}"#
        );

        // 4. `fibo-2/generate` split output compacts fenced JSON under `POSITIVE:` and preserves `NEGATIVE:`.
        let fibo_split = "POSITIVE:\n```json\n{\n  \"style_medium\": \"photograph\",\n  \"short_description\": \"Misty harbor at dawn\",\n  \"text_render\": []\n}\n```\nNEGATIVE:\nplastic skin, airbrushed, blurry";
        let (fibo_pos, fibo_neg) = parse_split_output_for_profile(fibo_split, true, Some("fibo-2"));
        assert_eq!(
            fibo_pos,
            r#"{"short_description":"Misty harbor at dawn","style_medium":"photograph","text_render":[]}"#
        );
        assert_eq!(
            fibo_neg.as_deref(),
            Some("plastic skin, airbrushed, blurry")
        );

        // 5. Fenced JSON followed directly by `NEGATIVE:` (no `POSITIVE:` header) stays balanced and clean.
        let fenced_no_pos_header = "```json\n{\n  \"style_medium\": \"photograph\",\n  \"short_description\": \"Harbor fog at dawn\",\n  \"text_render\": []\n}\n```\nNEGATIVE:\nplastic skin, blurry";
        let (fibo_pos2, fibo_neg2) =
            parse_split_output_for_profile(fenced_no_pos_header, true, Some("fibo-2"));
        assert_eq!(
            fibo_pos2,
            r#"{"short_description":"Harbor fog at dawn","style_medium":"photograph","text_render":[]}"#
        );
        assert_eq!(fibo_neg2.as_deref(), Some("plastic skin, blurry"));

        // 6. JSON object followed by trailing commentary on a JSON profile is cleanly extracted & compacted.
        let with_trailing = "{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy alley\",\"elements\":[]}}\nNote: preserved exact mood.";
        let (clean_trailing, _) =
            parse_split_output_for_profile(with_trailing, false, Some("ideogram-4-6"));
        assert_eq!(
            clean_trailing,
            r#"{"high_level_description":"A neon ramen bar","compositional_deconstruction":{"background":"Rainy alley","elements":[]}}"#
        );

        // 7. Truncated JSON falls back gracefully (fences stripped, content preserved intact).
        let truncated = "```json\n{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy";
        let (fallback, _) = parse_split_output_for_profile(truncated, false, Some("ideogram-4-6"));
        assert_eq!(
            fallback,
            "{\"high_level_description\":\"A neon ramen bar\",\"compositional_deconstruction\":{\"background\":\"Rainy"
        );
    }

    #[test]
    fn sdxl_checkpoint_lineages_tailor_positive_prefixes_and_negative_guidance() {
        let make_req = |model: Option<&str>| RewriteRequest {
            tool: "sdxl/image".into(),
            model: model.map(str::to_owned),
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A woman in a rain-soaked neon alley at night".into(),
            mentions: vec![],
            mode: RewriteMode::Expand,
            aspect_ratio: Some("3:4".into()),
            supports_negative: true,
        };

        // 1. Anime/stylized Pony V6 (`purplesmartai/pony-diffusion-v6-xl`)
        let (sys_pony, _, prof_pony) =
            build_messages(&make_req(Some("purplesmartai/pony-diffusion-v6-xl")));
        assert_eq!(prof_pony.id, "dialect-pony");
        assert!(sys_pony.contains("score_9, score_8_up, score_7_up"));
        assert!(sys_pony.contains("source_anime"));
        assert!(sys_pony.contains("Stylized / Anime Pony"));
        assert!(sys_pony.contains(
            "score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, 3d, photo, realistic"
        ));

        // 2. Photoreal Pony (`cyberdelia/cyberrealistic-pony`): omits `source_anime` & excludes anime/cartoon in negative
        let (sys_cpony, _, prof_cpony) =
            build_messages(&make_req(Some("cyberdelia/cyberrealistic-pony")));
        assert_eq!(prof_cpony.id, "dialect-pony");
        assert!(sys_cpony.contains("score_9, score_8_up, score_7_up"));
        assert!(sys_cpony.contains("Photoreal Pony"));
        assert!(sys_cpony.contains("OMIT `source_anime`"));
        assert!(sys_cpony.contains(
            "score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, anime, cartoon, 3d render, plastic skin"
        ));

        // 3. Anime Illustrious (`ikena/hassaku-xl-illustrious`, plus `hassaku` without `illustrious`)
        let (sys_hassaku, _, prof_hassaku) =
            build_messages(&make_req(Some("ikena/hassaku-xl-illustrious")));
        assert_eq!(prof_hassaku.id, "dialect-illustrious");
        assert!(sys_hassaku.contains("masterpiece, best quality, newest"));
        assert!(sys_hassaku.contains("very aesthetic"));
        assert!(sys_hassaku.contains("AVOID Pony `score_9`"));
        assert!(sys_hassaku.contains(
            "worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, signature, jpeg artifacts"
        ));
        assert!(sys_hassaku.contains("do NOT use Pony `score_6`/`score_9` tags"));
        assert_eq!(
            profile_for("sdxl/image", Some("ikena/hassaku-xl"), &[], false).id,
            "dialect-illustrious"
        );
        assert_eq!(
            profile_for("sdxl/image", Some("crody/nova-anime"), &[], false).id,
            "dialect-illustrious"
        );

        // 4. Photoreal Illustrious (`stable-yogi/realism-illustrious`): photographic cues + photoreal negative
        let (sys_real_ill, _, prof_real_ill) =
            build_messages(&make_req(Some("stable-yogi/realism-illustrious")));
        assert_eq!(prof_real_ill.id, "dialect-illustrious");
        assert!(sys_real_ill.contains("Photoreal Illustrious"));
        assert!(sys_real_ill.contains("concrete photographic lighting, natural skin texture"));
        assert!(sys_real_ill.contains("anime, cartoon, 3d render, plastic skin"));

        // 5. NoobAI (`l-a-x/noobai-xl`)
        let (sys_noob, _, prof_noob) = build_messages(&make_req(Some("l-a-x/noobai-xl")));
        assert_eq!(prof_noob.id, "dialect-noobai");
        assert!(sys_noob.contains("masterpiece, best quality, newest"));
        assert!(sys_noob.contains("AVOID Pony `score_9`"));
        assert!(sys_noob.contains("do NOT use Pony `score_6`/`score_9` tags"));

        // 6. Photoreal SDXL (`cyberdelia/cyberrealistic-xl`) & fallback base SDXL (`None`)
        for model in [Some("cyberdelia/cyberrealistic-xl"), None] {
            let (sys_sdxl, _, prof_sdxl) = build_messages(&make_req(model));
            assert_eq!(prof_sdxl.id, "sdxl");
            assert!(sys_sdxl.contains("zero booru/Danbooru or Pony `score_9` tags"));
            assert!(sys_sdxl.contains(
                "cgi, 3d render, plastic skin, airbrushed, bad anatomy, deformed hands, extra fingers, blurry, watermark, text, lowres"
            ));
        }
    }

    #[test]
    fn anima_moss_and_hidream_negative_prompt_profiles_are_tailored() {
        let anima_req = RewriteRequest {
            tool: "anima/image".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "instructions".into(),
            prompt: "A silver-haired mage casting frost spells in a gothic library".into(),
            mentions: vec![],
            mode: RewriteMode::Expand,
            aspect_ratio: Some("3:4".into()),
            supports_negative: true,
        };
        let (sys_anima, _, prof_anima) = build_messages(&anima_req);
        assert_eq!(prof_anima.id, "anima");
        assert!(sys_anima.contains("Danbooru tag dialect"));
        assert!(sys_anima.contains("masterpiece, best quality, newest"));
        assert!(sys_anima.contains("score_1, score_2, score_3"));
        assert!(sys_anima.contains("chromatic aberration"));

        let moss_req = RewriteRequest {
            tool: "moss-image/image".into(),
            ..anima_req.clone()
        };
        let (sys_moss, _, prof_moss) = build_messages(&moss_req);
        assert_eq!(prof_moss.id, "moss-image");
        assert!(sys_moss.contains("MOSS-Image negative exclusions"));
        assert!(sys_moss.contains("deformed anatomy, bad hands, extra fingers"));

        let hidream_req = RewriteRequest {
            tool: "hidream-o1/generate".into(),
            ..anima_req
        };
        let (sys_hd, _, prof_hd) = build_messages(&hidream_req);
        assert_eq!(prof_hd.id, "flux-2");
        assert!(sys_hd.contains("NEGATIVE:"));
        assert!(sys_hd.contains("bad hands, extra fingers, plastic skin"));
    }

    #[test]
    fn fibo_2_and_ideogram_4_6_json_profiles_set_concise_token_budgets_and_schemas() {
        let fibo = profile_for("fibo-2/image", None, &[], false);
        assert_eq!(fibo.id, "fibo-2");
        assert_eq!(fibo.max_tokens, 2048);
        assert_eq!(max_tokens_for(fibo, false), 2048);
        assert_eq!(max_tokens_for(fibo, true), 2048);
        assert!(!fibo.rules.contains("2-4 key visual entries"));
        assert!(fibo.rules.contains("1 entry for a single-subject draft"));

        let fibo_edit = profile_for("fibo-2/image", None, &[], true);
        assert_eq!(fibo_edit.id, "fibo-2-edit");
        assert!(fibo_edit.json_output);
        assert_eq!(fibo_edit.max_tokens, 2048);
        assert!((fibo_edit.temperature - 0.3).abs() < f32::EPSILON);

        let ideogram = profile_for("ideogram-4-6/image", None, &[], false);
        assert_eq!(ideogram.id, "ideogram-4-6");
        assert_eq!(ideogram.max_tokens, 1536);
        assert_eq!(max_tokens_for(ideogram, false), 1536);

        let ideogram_edit = profile_for("ideogram-4-6/image", None, &[], true);
        assert_eq!(ideogram_edit.id, "ideogram-4-6-edit");
        assert!(ideogram_edit.json_output);
        assert_eq!(ideogram_edit.max_tokens, 1152);
    }

    #[test]
    fn edit_json_profiles_compact_order_repair_and_fallback_cleanly() {
        // 1. `fibo-2-edit` compacts fenced JSON in canonical 11-key order with `edit_instruction` last.
        let fibo_edit_raw = "```json\n{\n  \"edit_instruction\": \"Change the coat to forest green while keeping face and pose unchanged.\",\n  \"artistic_style\": \"naturalistic\",\n  \"short_description\": \"Portrait of a woman in a forest green coat\",\n  \"text_render\": []\n}\n```";
        let (clean_fibo_edit, neg) =
            parse_split_output_for_profile(fibo_edit_raw, false, Some("fibo-2-edit"));
        assert_eq!(neg, None);
        assert_eq!(
            clean_fibo_edit,
            r#"{"short_description":"Portrait of a woman in a forest green coat","text_render":[],"artistic_style":"naturalistic","edit_instruction":"Change the coat to forest green while keeping face and pose unchanged."}"#
        );

        // 2. `fibo-2-edit` repairs EOF-missing `}` cleanly and preserves `edit_instruction`.
        let fibo_edit_unclosed = r#"{"short_description":"Snowy Kyoto street","text_render":[],"edit_instruction":"Replace rain with gentle snowfall""#;
        let (repaired_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_unclosed, false, Some("fibo-2-edit"));
        assert_eq!(
            repaired_fibo_edit,
            r#"{"short_description":"Snowy Kyoto street","text_render":[],"edit_instruction":"Replace rain with gentle snowfall"}"#
        );

        // 3. `fibo-2-edit` missing `edit_instruction` synthesizes it from `short_description` so
        //    `fibo2_app.rs` never rejects a valid JSON edit prompt.
        let fibo_edit_missing_inst =
            r#"{"short_description":"Portrait in a crimson wool coat","text_render":[]}"#;
        let (safe_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_missing_inst, false, Some("fibo-2-edit"));
        assert_eq!(
            safe_fibo_edit,
            r#"{"short_description":"Portrait in a crimson wool coat","text_render":[],"edit_instruction":"Portrait in a crimson wool coat"}"#
        );

        // 3b. `fibo-2-edit` valid JSON with no usable instruction text (`{"objects":[]}` / `{}`)
        //     never returns a JSON object lacking `edit_instruction` (which `fibo2_app.rs` rejects).
        for empty_json in [
            r#"{"objects":[]}"#,
            r#"{}"#,
            r#"{"edit_instruction":"   "}"#,
        ] {
            let (out, _) = parse_split_output_for_profile(empty_json, false, Some("fibo-2-edit"));
            assert!(
                serde_json::from_str::<serde_json::Value>(&out).is_err(),
                "fibo-2-edit must not emit JSON without edit_instruction for {empty_json}: {out}"
            );
        }

        // 4. `fibo-2` T2I drops accidental `edit_instruction`.
        let fibo_t2i_extra = r#"{"short_description":"A copper kettle","text_render":[],"edit_instruction":"should drop"}"#;
        let (clean_fibo_t2i, _) =
            parse_split_output_for_profile(fibo_t2i_extra, false, Some("fibo-2"));
        assert_eq!(
            clean_fibo_t2i,
            r#"{"short_description":"A copper kettle","text_render":[]}"#
        );

        // 5. `fibo-2-edit` truncated JSON falls back cleanly to non-JSON text (accepted by `fibo2_app.rs`).
        let fibo_edit_truncated = "```json\n{\"short_description\":\"Snowy Kyoto street\",\"edit_instruction\":\"Replace rain";
        let (fallback_fibo_edit, _) =
            parse_split_output_for_profile(fibo_edit_truncated, false, Some("fibo-2-edit"));
        assert!(serde_json::from_str::<serde_json::Value>(&fallback_fibo_edit).is_err());

        // 6. `ideogram-4-6-edit` drops `target_canvas` & `bbox`, orders `instruction_caption` canonically.
        let ideo_edit_raw = "```json\n{\n  \"target_canvas\": \"3:4\",\n  \"instruction_caption\": {\n    \"style_that_stay_the_same\": [{\"desc\": \"Editorial film look\", \"type\": \"style\"}],\n    \"content_change_instructions\": [{\"bbox\": [0,0,1,1], \"desc\": \"Change jacket in image 1 to forest green\", \"type\": \"clothing\"}],\n    \"high_level_instruction\": \"Recolor jacket to forest green\",\n    \"content_that_stay_the_same\": [{\"desc\": \"Subject face and background\", \"type\": \"subject\"}],\n    \"style_change_instructions\": []\n  }\n}\n```";
        let (clean_ideo_edit, neg_ideo_edit) =
            parse_split_output_for_profile(ideo_edit_raw, false, Some("ideogram-4-6-edit"));
        assert_eq!(neg_ideo_edit, None);
        assert_eq!(
            clean_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Recolor jacket to forest green","content_change_instructions":[{"type":"clothing","desc":"Change jacket in image 1 to forest green"}],"content_that_stay_the_same":[{"type":"subject","desc":"Subject face and background"}],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"style","desc":"Editorial film look"}]}}"#
        );

        // 7. `ideogram-4-6-edit` repairs EOF-missing `}` and wraps bare `high_level_instruction`.
        let ideo_edit_unclosed = r#"{"instruction_caption":{"high_level_instruction":"Add warm sunset light","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[{"type":"lighting","desc":"Golden sunset"}],"style_that_stay_the_same":[]}"#;
        let (repaired_ideo_edit, _) =
            parse_split_output_for_profile(ideo_edit_unclosed, false, Some("ideogram-4-6-edit"));
        assert_eq!(
            repaired_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Add warm sunset light","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[{"type":"lighting","desc":"Golden sunset"}],"style_that_stay_the_same":[]}}"#
        );

        let ideo_edit_bare = r#"{"target_canvas":"3:4","aspect_ratio":"3:4","high_level_instruction":"Replace hat with beret","content_change_instructions":[{"type":"accessory","desc":"Navy beret"}]}"#;
        let (wrapped_ideo_edit, _) =
            parse_split_output_for_profile(ideo_edit_bare, false, Some("ideogram-4-6-edit"));
        assert_eq!(
            wrapped_ideo_edit,
            r#"{"instruction_caption":{"high_level_instruction":"Replace hat with beret","content_change_instructions":[{"type":"accessory","desc":"Navy beret"}]}}"#
        );
        assert!(!wrapped_ideo_edit.contains("target_canvas"));
        assert!(!wrapped_ideo_edit.contains("aspect_ratio"));
    }

    #[test]
    fn json_post_processing_repairs_eof_missing_closing_delimiters_without_corrupting_broken_json()
    {
        // Exact live H100 `ideogram-4-6::poster` output missing 1 trailing `}` (`"}]}` -> `"}]}}`).
        let live_ideogram_poster = r#"{"high_level_description":"A vintage travel poster featuring a steaming pour-over kettle, rendered in a warm, nostalgic color palette with rich earthy tones and soft golden light, evoking the artisanal ritual of morning coffee in a mid-century Japanese aesthetic.","compositional_deconstruction":{"background":"Full-bleed richly illustrated poster ground in a warm gradient of burnt sienna, muted gold, and deep forest green, evoking a soft dawn sky over the misty hills of Kyoto. Three depth layers: a concrete tactile foreground anchor of a weathered wooden café counter with visible grain and patina; an active midground featuring the pour-over kettle and brewing apparatus as the focal subject; atmospheric background storytelling with soft silhouettes of traditional Kyoto temple rooftops and bamboo groves shrouded in golden morning haze, all rendered in a flat lithographic print style with subtle halftone texture and slight paper grain.","elements":[{"type":"obj","desc":"An elegant vintage gooseneck pour-over kettle, rendered in warm copper and brass tones with a dark wooden handle, positioned slightly off-center in the midground. A graceful ribbon of steam rises from the spout in soft curling wisps, rendered in translucent white and pale gold, catching the warm directional light from the upper left. The kettle sits on a simple ceramic dripper atop a glass carafe, all resting on the textured wooden counter surface. The illustration style mimics 1960s Japanese travel poster lithography with clean linework, limited flat color fields, and subtle screen-print texture."},{"type":"text","text":"MORNING ROAST","desc":"Large bold serif lettering in a warm cream-white color with slight letterpress texture, placed prominently in the upper third of the poster. The font evokes mid-century typographic style with generous spacing and a subtle drop shadow in deep brown, creating a sense of depth against the warm background."},{"type":"text","text":"KYOTO 1968","desc":"Smaller complementary text in a clean geometric sans-serif typeface, rendered in muted gold, placed below the main title or in the lower portion of the poster as a secondary line. The text is well-spaced with a vintage travel-poster feel, maintaining visual harmony with the overall composition."}]}"#;
        let (repaired, neg) =
            parse_split_output_for_profile(live_ideogram_poster, false, Some("ideogram-4-6"));
        assert_eq!(neg, None);
        assert!(
            repaired.ends_with(r#""}]}}"#),
            "expected repaired JSON to close root object cleanly: {repaired}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&repaired).expect("repaired Ideogram JSON must parse validly");
        assert!(parsed.is_object());
        let elements = parsed["compositional_deconstruction"]["elements"]
            .as_array()
            .expect("elements array preserved");
        assert_eq!(elements.len(), 3);
        assert_eq!(elements[1]["text"], "MORNING ROAST");
        assert_eq!(elements[2]["text"], "KYOTO 1968");

        // Depth-2 LIFO closing (`]` then `}`) also repairs cleanly when ending on a clean token.
        let missing_two =
            r#"{"short_description":"Steaming kettle","objects":[{"description":"Copper kettle"}"#;
        let (repaired_two, _) = parse_split_output_for_profile(missing_two, false, Some("fibo-2"));
        assert_eq!(
            repaired_two,
            r#"{"short_description":"Steaming kettle","objects":[{"description":"Copper kettle"}]}"#
        );

        // Mid-string truncation, trailing `{`/`,`, depth > 2, and mismatched delimiters must NOT be
        // repaired — even when an earlier nested object (e.g. `lighting`) already closed cleanly.
        for (profile_id, broken) in [
            (
                "ideogram-4-6",
                r#"{"high_level_description":"Poster","compositional_deconstruction":{"background":"Rainy"#,
            ),
            (
                "ideogram-4-6",
                r#"{"high_level_description":"Poster","compositional_deconstruction":{"#,
            ),
            ("ideogram-4-6", r#"{"a":{"b":{"c":"x""#),
            ("ideogram-4-6", r#"{"a":[1,2}}"#),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"aesthetics":{"color_scheme":"amber"#,
            ),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"aesthetics":{"#,
            ),
            (
                "fibo-2",
                r#"{"short_description":"Ramen alley","lighting":{"conditions":"rainy night"},"#,
            ),
        ] {
            let (out, _) = parse_split_output_for_profile(broken, false, Some(profile_id));
            assert_eq!(
                out, broken,
                "broken JSON must pass through untouched without amputation: {broken}"
            );
        }

        // Preamble + fenced EOF-unclosed Fibo-2 JSON ending in string/array fields repairs the root
        // object without amputating trailing fields back to an earlier closed nested object.
        let preamble_unclosed_fibo = "Here is the Fibo JSON:\n```json\n{\"short_description\":\"Ramen alley\",\"lighting\":{\"conditions\":\"warm lanterns\"},\"style_medium\":\"photograph\",\"text_render\":[],\"context\":\"night street scene\",\"artistic_style\":\"cinematic\"\n```";
        let (repaired_preamble, _) =
            parse_split_output_for_profile(preamble_unclosed_fibo, false, Some("fibo-2"));
        let parsed_fibo: serde_json::Value = serde_json::from_str(&repaired_preamble)
            .expect("preamble EOF-unclosed Fibo JSON must parse validly");
        assert_eq!(parsed_fibo["lighting"]["conditions"], "warm lanterns");
        assert_eq!(parsed_fibo["style_medium"], "photograph");
        assert_eq!(parsed_fibo["text_render"], serde_json::json!([]));
        assert_eq!(parsed_fibo["context"], "night street scene");
        assert_eq!(parsed_fibo["artistic_style"], "cinematic");
    }

    #[test]
    fn parse_split_output_clips_negative_and_tag_dialect_post_eos_markdown_drift() {
        // Exact live H100 `sdxl-pony-v6::pinup_anime` negative-prompt runaway after `\n\n# Top 10...`.
        let want_pos = "score_9, score_8_up, score_7_up, source_anime, 1girl, tasteful anime swimsuit, sundress cover-up, sheer fabric, ocean breeze, coastal terrace, turquoise sea, ocean view, golden sunset light, warm lighting, clean cel shading, pin-up illustration, detailed background, upper body, looking at viewer, gentle smile, detailed eyes, beautiful detailed face, flowing hair, wind-blown hair, summer atmosphere, scenic vista, depth of field";
        let want_neg = "score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, blurry, watermark, signature, jpeg artifacts, text, speech bubble, ugly face, deformed, mutation, missing fingers, extra fingers, fused fingers, poorly drawn face, poorly drawn hands, missing arms, missing legs, extra limbs, floating limbs, disconnected limbs, long neck, malformed limbs, heavy shading, airbrushed, gradient shading, 3d render, photorealistic";
        let live_pony_pinup = format!(
            "POSITIVE:\n{want_pos}\nNEGATIVE:\n{want_neg}\n\n# Top 10 Most Popular AI Anime Models (2025)\n\nThe anime AI art scene has exploded, and choosing the right model can make or break your results.\n\n## 1. Pony Diffusion V6 XL\n\nPony Diffusion V6 XL remains the undisputed king of anime AI generation."
        );
        let (pos, neg) =
            parse_split_output_for_profile(&live_pony_pinup, true, Some("dialect-pony"));
        assert_eq!(pos, want_pos);
        assert_eq!(neg.as_deref(), Some(want_neg));

        // Single-newline `\n#` heading commentary on both positive and negative tag lines is clipped.
        for profile_id in ["dialect-pony", "dialect-illustrious", "sdxl"] {
            let raw = "POSITIVE:\nmasterpiece, best quality, 1girl, rooftop sunset\n# Commentary\nKept within CLIP budget.\nNEGATIVE:\nworst quality, low quality, blurry\n# Model Notes\nAvoid flat shading.";
            let (p, n) = parse_split_output_for_profile(raw, true, Some(profile_id));
            assert_eq!(
                p, "masterpiece, best quality, 1girl, rooftop sunset",
                "positive heading drift not stripped for {profile_id}"
            );
            assert_eq!(
                n.as_deref(),
                Some("worst quality, low quality, blurry"),
                "negative heading drift not stripped for {profile_id}"
            );
        }

        // Multi-paragraph prose profiles (e.g. `qwen-image-2`) preserve paragraph breaks intact.
        let prose = "A neon-lit ramen alley in steady rain.\n\nIn the foreground, wet cobblestones mirror amber lantern glow.";
        let (clean_prose, neg_prose) =
            parse_split_output_for_profile(prose, false, Some("qwen-image-2"));
        assert_eq!(clean_prose, prose);
        assert_eq!(neg_prose, None);
    }

    #[test]
    fn qwen_subject_ref_forbids_copying_reference_scene_and_flux_2_edit_is_concise() {
        // 1. `qwen-image-2` Subject-Ref (non-edit) routes to `qwen-image-2-edit` and forbids
        //    transcribing reference background/room/props/pose.
        let qwen_ref_req = RewriteRequest {
            tool: "qwen-image-2/generate".into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "prompt".into(),
            prompt: "<ref1_deadbeef> crouches in a mist-laced forest examining a bioluminescent plant"
                .into(),
            mentions: vec![RewriteMention {
                key: "ref1_deadbeef".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            }],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("1:1".into()),
            supports_negative: false,
        };
        let (sys_qwen_ref, _, prof_qwen_ref) = build_messages(&qwen_ref_req);
        assert_eq!(prof_qwen_ref.id, "qwen-image-2-edit");
        assert!(prof_qwen_ref.edit_mode);
        assert!(sys_qwen_ref.contains("preserve the subject's identity/appearance ONLY"));
        assert!(sys_qwen_ref.contains("NEVER transcribe or carry over the reference image's original background, room, props, or pose"));
        assert!(sys_qwen_ref.contains("- the input image (<ref1_deadbeef>, kind=image, role=reference"));
        assert!(sys_qwen_ref.contains("Do NOT include raw Cozy box tokens (<ref1_deadbeef>)"));

        // 2. `qwen-image-2-edit` with multi-ref scoped names (`<edit:ref1_deadbeef>`, `<ref2_deadbeef>`)
        //    maps cleanly to `<image1>` / `<image2>` and also forbids reference scene transcription.
        let qwen_edit_req = RewriteRequest {
            prompt: "Place <ref2_deadbeef> beside <edit:ref1_deadbeef> on a rainy pier".into(),
            mentions: vec![
                RewriteMention {
                    key: "ref2_deadbeef".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: Some("character".into()),
                    description: None,
                },
                RewriteMention {
                    key: "ref1_deadbeef".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: Some("environment".into()),
                    description: None,
                },
            ],
            ..qwen_ref_req.clone()
        };
        let (sys_qwen_edit, _, prof_qwen_edit) = build_messages(&qwen_edit_req);
        assert_eq!(prof_qwen_edit.id, "qwen-image-2-edit");
        assert!(sys_qwen_edit.contains("NEVER transcribe or carry over the reference image's original background, room, props, or pose"));
        let img1 = sys_qwen_edit
            .find("- <image1> (<edit:ref1_deadbeef>")
            .expect("scoped edit promoted to <image1>");
        let img2 = sys_qwen_edit
            .find("- <image2> (<ref2_deadbeef>")
            .expect("scoped ref mapped to <image2>");
        assert!(img1 < img2);
        assert!(sys_qwen_edit.contains("Do NOT include raw Cozy box tokens"));

        // 3. `minimax-h3-image` maps scoped `<edit:ref1_deadbeef>` / `<ref2_deadbeef>` to `<Picture 1>` / `<Picture 2>`.
        let h3_scoped_req = RewriteRequest {
            tool: "minimax-h3-image/generate".into(),
            ..qwen_edit_req
        };
        let (sys_h3_scoped, _, prof_h3_scoped) = build_messages(&h3_scoped_req);
        assert_eq!(prof_h3_scoped.id, "minimax-h3-image-edit");
        let pic1 = sys_h3_scoped
            .find("- <Picture 1> (<edit:ref1_deadbeef>")
            .expect("scoped edit mapped to <Picture 1>");
        let pic2 = sys_h3_scoped
            .find("- <Picture 2> (<ref2_deadbeef>")
            .expect("scoped ref mapped to <Picture 2>");
        assert!(pic1 < pic2);

        // 4. `flux-2` switches to `flux-2-edit` on `<edit:...>` with concise edit guidance & tighter budget,
        //    while non-edit stays on `flux-2`.
        let flux_t2i = profile_for("flux-2/generate", None, &[], false);
        assert_eq!(flux_t2i.id, "flux-2");
        assert!(!flux_t2i.edit_mode);

        let flux_edit_req = RewriteRequest {
            tool: "flux-2/generate".into(),
            model: Some("black-forest-labs/flux-2-klein-9b@0.1.0".into()),
            model_tags: vec![],
            expert: None,
            field: "prompt".into(),
            prompt: "Change the jacket in <edit:ref1_deadbeef> to dark emerald velvet".into(),
            mentions: vec![RewriteMention {
                key: "ref1_deadbeef".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: None,
                description: None,
            }],
            mode: RewriteMode::Auto,
            aspect_ratio: Some("1:1".into()),
            supports_negative: false,
        };
        let (sys_flux_edit, _, prof_flux_edit) = build_messages(&flux_edit_req);
        assert_eq!(prof_flux_edit.id, "flux-2-edit");
        assert!(prof_flux_edit.edit_mode);
        assert_eq!(prof_flux_edit.max_tokens, 384);
        assert!((prof_flux_edit.temperature - 0.35).abs() < f32::EPSILON);
        assert!(sys_flux_edit.contains("crisp, direct, concise single-paragraph editing instruction"));
        assert!(sys_flux_edit.contains("NEVER invent extraneous scene clutter"));
        assert!(sys_flux_edit.contains("- Image 1 (<edit:ref1_deadbeef>, kind=image, role=edit)"));
        assert!(sys_flux_edit.contains("Do NOT include raw Cozy box tokens (<edit:ref1_deadbeef>)"));
    }

    #[test]
    fn ref_routing_and_profile_quality_rules_match_model_contracts() {
        let img_ref = vec![RewriteMention {
            key: "alice".into(),
            role: "reference".into(),
            kind: "image".into(),
            asset_type: Some("character".into()),
            description: Some("Woman with curly auburn hair.".into()),
        }];
        let text_ref = vec![RewriteMention {
            key: "brief".into(),
            role: "reference".into(),
            kind: "text".into(),
            asset_type: None,
            description: Some("Travel poster copy notes.".into()),
        }];

        // 1. Plain image reference mentions on `minimax-h3-image` and `qwen-image-2` route to
        //    their `-edit` profiles, while text-only mentions stay on T2I profiles.
        for (tool, t2i_id, edit_id) in [
            (
                "minimax-h3-image/generate",
                "minimax-h3-image",
                "minimax-h3-image-edit",
            ),
            ("qwen-image-2/generate", "qwen-image-2", "qwen-image-2-edit"),
        ] {
            let ref_req = RewriteRequest {
                tool: tool.into(),
                model: None,
                model_tags: vec![],
                expert: None,
                field: "prompt".into(),
                prompt: "<alice> walking through a sunlit botanical garden".into(),
                mentions: img_ref.clone(),
                mode: RewriteMode::Auto,
                aspect_ratio: Some("1:1".into()),
                supports_negative: false,
            };
            let (_, _, prof_ref) = build_messages(&ref_req);
            assert_eq!(
                prof_ref.id, edit_id,
                "{tool} image ref must route to {edit_id}"
            );
            assert!(prof_ref.edit_mode);

            let text_only_req = RewriteRequest {
                prompt: "Design a poster based on <brief>".into(),
                mentions: text_ref.clone(),
                ..ref_req
            };
            let (_, _, prof_text) = build_messages(&text_only_req);
            assert_eq!(
                prof_text.id, t2i_id,
                "{tool} text-only ref must stay on {t2i_id}"
            );
            assert!(!prof_text.edit_mode);
        }

        // 2. `minimax-h3-image` T2I drops the blanket `"no text, letters or numbers"` rule and
        //    no longer duplicates the `<Picture 1>` / `<Subject 1>` ref template.
        let h3_t2i = profile_for("minimax-h3-image/generate", None, &[], false);
        assert!(!h3_t2i.rules.contains("no text, letters or numbers"));
        assert!(!h3_t2i.rules.contains("<Picture 1>"));
        assert!(h3_t2i.rules.contains("grounded, rich photorealism"));

        let h3_edit = profile_for("minimax-h3-image/generate", None, &[], true);
        assert!(h3_edit.rules.contains("is fully preserved."));
        assert!(h3_edit.rules.contains("is partially preserved;"));
        assert!(
            h3_edit
                .rules
                .contains("NEVER carry over the reference's original background")
        );

        // 3. `qwen-image-2` T2I gets 1024 max_tokens, photorealism default, and no duplicated Ref block.
        let qwen_t2i = profile_for("qwen-image-2/generate", None, &[], false);
        assert_eq!(qwen_t2i.max_tokens, 1024);
        assert!(!qwen_t2i.rules.contains("<image1>"));
        assert!(qwen_t2i.rules.contains("grounded photorealism"));

        let qwen_edit = profile_for("qwen-image-2/generate", None, &[], true);
        assert!(qwen_edit.rules.contains(
            "Keep the appearance of [subject] in <imageN>/the input image completely unchanged."
        ));
        assert!(
            qwen_edit
                .rules
                .contains("NEVER list the edited attribute itself as preserved")
        );

        // 4. `ideogram-4-6-edit` specifies exact trained `type` vocabulary and bans collage/global-lock drift.
        let ideo_t2i = profile_for("ideogram-4-6/image", None, &[], false);
        assert!(
            ideo_t2i
                .rules
                .contains("natural, realistic photographic lighting and color fidelity")
        );

        let ideo_edit = profile_for("ideogram-4-6/image", None, &[], true);
        for trained_type in [
            "character_reference:character_modify",
            "character_reference:character_move",
            "object_reference:object_modify",
            "object_reference:object_move",
            "background_variation",
            "object_add",
            "object_remove",
            "character_add",
            "character_remove",
            "text_reference:text_modify",
            "style_reference",
            "color_palette",
            "character_reference:character_same",
            "object_reference:object_same",
            "background_reference",
            "layout_reference",
            "text_reference:text_same",
        ] {
            assert!(
                ideo_edit.rules.contains(trained_type),
                "ideogram-4-6-edit missing trained type `{trained_type}`"
            );
        }
        assert!(ideo_edit.rules.contains("NEVER use collage phrasing"));
        assert!(
            ideo_edit
                .rules
                .contains("NEVER place globally modified attributes")
        );

        // 5. Exhaustive per-model `(T2I, Edit, 1-Ref, Multi-Ref)` routing & contract table.
        let one_edit = vec![RewriteMention {
            key: "scene".into(),
            role: "edit".into(),
            kind: "image".into(),
            asset_type: Some("environment".into()),
            description: None,
        }];
        let two_refs = vec![
            RewriteMention {
                key: "alice".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            },
            RewriteMention {
                key: "cafe".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("environment".into()),
                description: None,
            },
        ];

        struct Row {
            tool: &'static str,
            t2i_id: &'static str,
            edit_id: &'static str,
            ref_id: &'static str,
            ref_style: ReferenceStyle,
            json_output: bool,
            supports_neg_fallback: bool,
        }
        let rows = [
            Row {
                tool: "qwen-image-2/generate",
                t2i_id: "qwen-image-2",
                edit_id: "qwen-image-2-edit",
                ref_id: "qwen-image-2-edit",
                ref_style: ReferenceStyle::ImageNumbered,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "minimax-h3-image/generate",
                t2i_id: "minimax-h3-image",
                edit_id: "minimax-h3-image-edit",
                ref_id: "minimax-h3-image-edit",
                ref_style: ReferenceStyle::PictureNumbered,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "ideogram-4-6/image",
                t2i_id: "ideogram-4-6",
                edit_id: "ideogram-4-6-edit",
                ref_id: "ideogram-4-6-edit",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: true,
                supports_neg_fallback: false,
            },
            Row {
                tool: "fibo-2/generate",
                t2i_id: "fibo-2",
                edit_id: "fibo-2-edit",
                ref_id: "fibo-2-edit",
                ref_style: ReferenceStyle::ImageUnderscoreNumbered,
                json_output: true,
                supports_neg_fallback: false,
            },
            Row {
                tool: "p-h3-image/generate",
                t2i_id: "p-h3-image",
                edit_id: "p-h3-image-edit",
                ref_id: "p-h3-image",
                ref_style: ReferenceStyle::PictureNumbered,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "moss-image/generate",
                t2i_id: "moss-image",
                edit_id: "moss-image-edit",
                ref_id: "moss-image",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "flux-2/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "flux-3-klein/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "flux.3-klein/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "krea-2/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "hidream-o1/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "hunyuan-image-3/generate",
                t2i_id: "flux-2",
                edit_id: "flux-2-edit",
                ref_id: "flux-2",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "sdxl/image",
                t2i_id: "sdxl",
                edit_id: "sdxl",
                ref_id: "sdxl",
                ref_style: ReferenceStyle::VisualTraitsOnly,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "anima/image",
                t2i_id: "anima",
                edit_id: "anima",
                ref_id: "anima",
                ref_style: ReferenceStyle::VisualTraitsOnly,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "minimax-h3/generate",
                t2i_id: "minimax-h3",
                edit_id: "minimax-h3-edit",
                ref_id: "minimax-h3",
                ref_style: ReferenceStyle::CozyMentions,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "kandinsky-6/generate",
                t2i_id: "kandinsky-6",
                edit_id: "kandinsky-6",
                ref_id: "kandinsky-6",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: true,
            },
            Row {
                tool: "ltx-2.5/generate",
                t2i_id: "ltx-2.5",
                edit_id: "ltx-2.5",
                ref_id: "ltx-2.5",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: false,
            },
            Row {
                tool: "hy-nomas/generate",
                t2i_id: "hy-nomas",
                edit_id: "hy-nomas",
                ref_id: "hy-nomas",
                ref_style: ReferenceStyle::NaturalPositional,
                json_output: false,
                supports_neg_fallback: false,
            },
        ];

        for r in &rows {
            assert_eq!(
                supports_negative_fallback(r.tool),
                r.supports_neg_fallback,
                "supports_negative_fallback mismatch for {}",
                r.tool
            );
            let run = |prompt: &str, mentions: Vec<RewriteMention>| {
                let req = RewriteRequest {
                    tool: r.tool.into(),
                    model: None,
                    model_tags: vec![],
                    expert: None,
                    field: "prompt".into(),
                    prompt: prompt.into(),
                    mentions,
                    mode: RewriteMode::Auto,
                    aspect_ratio: Some("16:9".into()),
                    supports_negative: r.supports_neg_fallback,
                };
                build_messages(&req)
            };

            let (sys_t2i, _, prof_t2i) = run("A quiet lantern on a wooden pier", vec![]);
            assert_eq!(prof_t2i.id, r.t2i_id, "T2I id mismatch for {}", r.tool);
            assert_eq!(prof_t2i.reference_style, r.ref_style);
            assert_eq!(prof_t2i.json_output, r.json_output);
            if r.t2i_id == "kandinsky-6" {
                assert!(sys_t2i.contains("<S>spoken words<E>"));
            }
            if r.t2i_id == "ltx-2.5" {
                assert!(sys_t2i.contains("at most 200 words"));
                assert!(sys_t2i.contains("NO shot lists"));
            }

            let (_, _, prof_edit) = run("Make <edit:scene> snowy at dusk", one_edit.clone());
            assert_eq!(prof_edit.id, r.edit_id, "Edit id mismatch for {}", r.tool);
            assert_eq!(prof_edit.json_output, r.json_output);

            let (sys_1ref, _, prof_1ref) =
                run("<alice> standing by a rain-wet window", img_ref.clone());
            assert_eq!(prof_1ref.id, r.ref_id, "1-Ref id mismatch for {}", r.tool);
            if matches!(
                r.ref_style,
                ReferenceStyle::NaturalPositional | ReferenceStyle::VisualTraitsOnly
            ) && r.t2i_id != "kandinsky-6"
            {
                assert!(
                    sys_1ref.contains("Do NOT emit `<image1>`, `<Picture 1>`"),
                    "{} must forbid foreign angle tags on 1-Ref",
                    r.tool
                );
            }

            let (sys_mref, _, prof_mref) = run("Place <alice> inside <cafe>", two_refs.clone());
            assert_eq!(
                prof_mref.id, r.ref_id,
                "Multi-Ref id mismatch for {}",
                r.tool
            );
            if r.ref_style == ReferenceStyle::ImageUnderscoreNumbered {
                assert!(sys_mref.contains("- <image_1> (<alice>"));
                assert!(sys_mref.contains("- <image_2> (<cafe>"));
            }
        }
    }

    #[test]
    fn multi_photo_same_subject_character_sheet_regression_across_edit_profiles() {
        // Exact real-world failing prompt (2026-12-16): 3 photos of the SAME woman ("this woman")
        // used to generate a character sheet with front/back standing views and 3 expressions.
        let same_woman_prompt = "<ash3> <ashlyn_2> <ashlyn_1> character a character sheet of this woman. Have her standing, neutral pose, front view and back view, then have 3 facial expressions for her. Angry, Neutral (serious), and smirk / smile. Empty background. Realistic.";
        let three_same_woman_refs = vec![
            RewriteMention {
                key: "ash3".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            },
            RewriteMention {
                key: "ashlyn_2".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            },
            RewriteMention {
                key: "ashlyn_1".into(),
                role: "reference".into(),
                kind: "image".into(),
                asset_type: Some("character".into()),
                description: None,
            },
        ];

        let make_req = |tool: &str, prompt: &str, mentions: Vec<RewriteMention>| RewriteRequest {
            tool: tool.into(),
            model: None,
            model_tags: vec![],
            expert: None,
            field: "prompt".into(),
            prompt: prompt.into(),
            mentions,
            mode: RewriteMode::Auto,
            aspect_ratio: Some("3:4".into()),
            supports_negative: false,
        };

        // 1. `minimax-h3-image-edit`: must bind all 3 photos to ONE `<Subject 1>`, drop the old
        //    forced 1-to-1 `<Picture 2> -> <Subject 2>` rule, forbid unbound `<Subject N>` /
        //    bogus attribute transfers, and enforce reference faithfulness without unsolicited labels.
        let (sys_h3, _, prof_h3) = build_messages(&make_req(
            "minimax-h3-image/generate",
            same_woman_prompt,
            three_same_woman_refs.clone(),
        ));
        assert_eq!(prof_h3.id, "minimax-h3-image-edit");
        assert!(!sys_h3.contains("`<Picture 2>` -> `<Subject 2>`"));
        assert!(sys_h3.contains("- <Picture 1> (<ash3>"));
        assert!(sys_h3.contains("- <Picture 2> (<ashlyn_2>"));
        assert!(sys_h3.contains("- <Picture 3> (<ashlyn_1>"));
        assert!(sys_h3.contains("all 3 attached pictures were supplied by the user"));
        assert!(sys_h3.contains(
            "The woman with [shared visible features] shown across <Picture 1>, <Picture 2>, and <Picture 3> is <Subject 1>."
        ));
        assert!(sys_h3.contains(
            "NEVER use `is fully preserved.` for a person/character in a new scene, pose, expression, lighting, framing, or character sheet"
        ));
        assert!(sys_h3.contains(
            "her/his/its exact facial identity, features, hair, and build remain"
        ));
        assert!(sys_h3.contains("never make Stage 3 skeletal merely to satisfy a delta format"));
        assert!(sys_h3.contains("natural skin and material textures"));
        assert!(sys_h3.contains("NEVER split one subject into `<Subject 2>`, `<Subject 3>`"));
        assert!(sys_h3.contains("NEVER emit an unbound `<Subject N>`"));
        assert!(sys_h3.contains("NEVER drop `<Picture 2>`, `<Picture 3>`"));
        assert!(sys_h3.contains("conflicting incidental clothing"));
        assert!(sys_h3.contains("Reference faithfulness (mandatory)"));
        assert!(sys_h3.contains("labeled as \"Angry\""));

        // 2. `qwen-image-2-edit`: must cite ALL 3 images (`<image1>`, `<image2>`, `<image3>`)
        //    as one subject (never dropping `<image2>`/`<image3>`), keep clothing faithful, and
        //    forbid unsolicited text labels.
        let (sys_qwen, _, prof_qwen) = build_messages(&make_req(
            "qwen-image-2/generate",
            same_woman_prompt,
            three_same_woman_refs.clone(),
        ));
        assert_eq!(prof_qwen.id, "qwen-image-2-edit");
        assert!(sys_qwen.contains("- <image1> (<ash3>"));
        assert!(sys_qwen.contains("- <image2> (<ashlyn_2>"));
        assert!(sys_qwen.contains("- <image3> (<ashlyn_1>"));
        assert!(sys_qwen.contains("all 3 attached images were supplied by the user"));
        assert!(sys_qwen.contains("Place the woman from <image1>, <image2>, and <image3> into..."));
        assert!(sys_qwen.contains("NEVER drop `<image2>`, `<image3>`"));
        assert!(sys_qwen.contains(
            "Keep the appearance of [subject] in <image1>, <image2>, and <image3> completely unchanged."
        ));
        assert!(sys_qwen.contains("Reference faithfulness (mandatory)"));

        // 3. `ideogram-4-6-edit`: must cite ALL 3 images naturally (`images 1, 2, and 3`) and
        //    never drop `image 2`/`image 3` or fabricate garments/labels.
        let (sys_ideo, _, prof_ideo) = build_messages(&make_req(
            "ideogram-4-6/image",
            same_woman_prompt,
            three_same_woman_refs.clone(),
        ));
        assert_eq!(prof_ideo.id, "ideogram-4-6-edit");
        assert!(sys_ideo.contains("- Image 1 (<ash3>"));
        assert!(sys_ideo.contains("- Image 2 (<ashlyn_2>"));
        assert!(sys_ideo.contains("- Image 3 (<ashlyn_1>"));
        assert!(sys_ideo.contains("all 3 attached images were supplied by the user"));
        assert!(sys_ideo.contains("the woman shown across images 1, 2, and 3"));
        assert!(sys_ideo.contains("NEVER drop `image 2`, `image 3`"));
        assert!(sys_ideo.contains("Reference faithfulness (mandatory)"));

        // 4. All remaining multi-reference profiles receive the centralized multi-photo rule in
        //    their own native reference syntax plus reference faithfulness.
        let other_cases: &[(&str, &str, &str)] = &[
            (
                "fibo-2/generate",
                "fibo-2-edit",
                "the woman shown across <image_1>, <image_2>, and <image_3>",
            ),
            (
                "moss-image/edit",
                "moss-image-edit",
                "the woman shown across images 1, 2, and 3",
            ),
            (
                "flux-2/edit",
                "flux-2-edit",
                "the woman shown across images 1, 2, and 3",
            ),
            (
                "p-h3-image/generate",
                "p-h3-image",
                "the woman shown across <Picture 1>, <Picture 2>, and <Picture 3>",
            ),
            (
                "p-h3-image/edit",
                "p-h3-image-edit",
                "the woman shown across <Picture 1>, <Picture 2>, and <Picture 3>",
            ),
            (
                "minimax-h3/generate",
                "minimax-h3",
                "group ALL of those tokens together as ONE single subject",
            ),
            (
                "minimax-h3/edit",
                "minimax-h3-edit",
                "group ALL of those tokens together as ONE single subject",
            ),
            (
                "sdxl/image",
                "sdxl",
                "synthesize their shared facial identity, hair, and body proportions into ONE single subject",
            ),
        ];
        for &(tool, expected_id, expected_phrase) in other_cases {
            let (sys, _, prof) = build_messages(&make_req(
                tool,
                same_woman_prompt,
                three_same_woman_refs.clone(),
            ));
            assert_eq!(prof.id, expected_id, "profile mismatch for {tool}");
            assert!(
                sys.contains("Multi-photo same-subject check (mandatory)"),
                "{tool} missing shared multi-photo same-subject check"
            );
            assert!(
                sys.contains(expected_phrase),
                "{tool} missing native-syntax same-subject guidance `{expected_phrase}`"
            );
            assert!(
                sys.contains("Reference faithfulness (mandatory)"),
                "{tool} missing reference faithfulness rule"
            );
        }

        // 5. Single-image edit skips the multi-photo check while keeping reference faithfulness,
        //    and pure T2I emits the creative-faithfulness rule allowing open-ended design.
        let (sys_single, _, _) = build_messages(&make_req(
            "minimax-h3-image/generate",
            "<ash3> standing on a rooftop at sunset",
            vec![three_same_woman_refs[0].clone()],
        ));
        assert!(!sys_single.contains("Multi-photo same-subject check (mandatory)"));
        assert!(sys_single.contains("Reference faithfulness (mandatory)"));
        assert!(!sys_single.contains("Creative faithfulness:"));

        let (sys_t2i, _, prof_t2i) = build_messages(&make_req(
            "minimax-h3-image/generate",
            "have 3 people standing next to each other in a fanciful mystical world in the background; give them each a unique design",
            vec![],
        ));
        assert_eq!(prof_t2i.id, "minimax-h3-image");
        assert!(!sys_t2i.contains("Multi-photo same-subject check (mandatory)"));
        assert!(!sys_t2i.contains("Reference faithfulness (mandatory)"));
        assert!(sys_t2i.contains("Creative faithfulness:"));
        assert!(sys_t2i.contains("give them each a unique design"));
    }
}
