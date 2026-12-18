//! Declarative resolution and prompt formatting for model-native prompt rewriters / expanders
//! (`POST /v1/projects/{id}/rewrite` with `rewriter: "native"` or explicit model ref).
//!
//! Keeps the exact same manual pre-step workflow (`original prompt` -> user clicks Rewrite ->
//! rewritten text streams into UI for inspection/editing -> render) while dispatching to each
//! tool's native prompt expander checkpoint over Calcifer's unified `VlmBackend` / `cozy-llama`
//! path.
use std::collections::BTreeMap;

use ::api::{
    calcifer::tool::Tool,
    error::{Error, Kind},
    model_ref,
};
use serde_json::Value;

use crate::{
    project::graph,
    rewrite::{PromptProfile, RewriteMention, canonical_media_key, ordered_image_refs_with_slots},
};

/// Official Qwen-Image 2.1 Prompt Enhancer (`PE-T2I` & `PE-I2I`) upstream sampling & formatting
/// constants (`QwenLM/Qwen-Image-2.1@ab96caa9` `prompt_rewrite/pe_core.py`).
const QWEN2_PE_TEMPERATURE: f32 = 1.0;
const QWEN2_PE_TOP_P: f32 = 0.95;
const QWEN2_PE_TOP_K: i32 = 20;
const QWEN2_PE_T2I_PRESENCE_PENALTY: f32 = 1.5;
const QWEN2_PE_I2I_PRESENCE_PENALTY: f32 = 0.0;
const QWEN2_PE_T2I_MAX_TOKENS: u32 = 16_256;
const QWEN2_PE_I2I_MAX_TOKENS: u32 = 24_000;
/// Cozy's single user-turn addition for RGBA transparency requests (Owner decision, 2026-11-19;
/// template from HF `Qwen/Qwen-Image-2.1` "Transparent Image Generation (RGBA)").
const QWEN2_PE_TRANSPARENCY_INSTRUCTION: &str = "If this request asks for a transparent background, or for the background to be removed with nothing put in its place, write rewritten_prompt in Qwen-Image-2.1's transparency template: \"This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.\", and describe no backdrop, white background or checkerboard.";

/// Common JSON envelope keys used by native prompt expanders.
const GENERIC_JSON_PROMPT_KEYS: &[&str] = &[
    "expanded_caption",
    "rewritten_prompt",
    "rewrited_prompt",
    "caption",
    "prompt",
];

/// JSON envelope keys carrying an optional recommended `"W:H"` aspect ratio emitted by official
/// prompt expanders (`MiniMaxH3ImagePe`, `QwenImage2Pe`, `Ideogram46`).
const JSON_ASPECT_RATIO_KEYS: &[&str] = &[
    "aspect_ratio",
    "target_aspect_ratio",
    "wh_ratio",
    "target_canvas",
];

/// Post-processing strategy to unwrap structured envelope responses emitted by native prompt
/// expanders into the clean prompt text shown in the UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeOutputUnwrap {
    /// Pass output straight through to `rewrite::parse_split_output_for_profile`.
    None,
    /// Unwrap the first non-empty JSON string field matching any key in `keys`, falling back to
    /// trimmed raw text when the output is not a JSON object.
    JsonField(&'static [&'static str]),
    /// Strip balanced tag-delimited reasoning blocks (`open`..`close`).
    StripTagPairs {
        open: &'static str,
        close: &'static str,
    },
    /// Official Qwen-Image 2.1 PE JSON unwrapper (`pe_core.parse_answer`): extracts the last
    /// balanced JSON object with `rewritten_prompt` (or upstream typo `rewrited_prompt`) plus
    /// `wh_ratio` or `ratio_follow: "<imageN>"`.
    QwenImage2Pe,
}

/// Resolved execution plan for a non-default prompt rewriter override.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NativeRewriterPlan {
    /// Stable rewriter identifier reported in SSE `done` (`"native"` or explicit model ref).
    pub(crate) rewriter_id: String,
    /// Human-readable label reported in SSE `done` (e.g. `"MiniMax-H3-Image PE"`).
    pub(crate) rewriter_label: String,
    /// Built-in LLM ask callable target (`"qwen3.5/ask"` or `"qwen4/ask"`).
    pub(crate) target: String,
    /// Checkpoint reference passed via `model.model=<checkpoint>`.
    pub(crate) checkpoint: String,
    /// Optional LoRA terms passed via `RunRequest.loras`.
    pub(crate) loras: Vec<String>,
    /// System prompt sent to `cozy-llama`.
    pub(crate) system: String,
    /// User prompt sent to `cozy-llama`.
    pub(crate) user: String,
    /// Whether to enable model thinking (`<think>...</think>`, stripped cleanly on stream).
    pub(crate) thinking: bool,
    /// Sampling temperature.
    pub(crate) temperature: f32,
    /// Optional nucleus sampling `top_p`.
    pub(crate) top_p: Option<f32>,
    /// Optional top-k truncation (`top_k = 20` for official Qwen-Image 2.1 PE).
    pub(crate) top_k: Option<i32>,
    /// Optional presence penalty.
    pub(crate) presence_penalty: Option<f32>,
    /// Maximum tokens to decode.
    pub(crate) max_tokens: u32,
    /// Optional extra stop tokens.
    pub(crate) stop: Vec<String>,
    /// Whether the rewriter uses `POSITIVE:` / `NEGATIVE:` split output.
    pub(crate) supports_negative: bool,
    /// Native response unwrapper applied on SSE `done`.
    pub(crate) unwrap_kind: NativeOutputUnwrap,
}

/// Exact verbatim `t2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
const FLUX3_PUP_SYSTEM_T2I: &str = "You are the prompt upsampler of a text-to-image model. Expand the user's short request into ONE detailed, self-contained caption: the exact text the image model receives. Output only the caption, with no greetings, explanations, refusals, questions, Markdown, headings, JSON, coordinates, ids or angle-bracket tokens, and no quotes around it. If the input is not clearly an image request, caption a visualization of its concept. The request may begin with a \"TARGET CANVAS: W:H\" line: compose for that canvas (wide spreads content sideways, tall stacks it) and never mention the ratio or the canvas.\n\nFidelity and planning: keep every explicit subject, attribute, count, spatial constraint, style cue and piece of wording; never contradict, substitute, drop or narrow the request, and keep an abstract concept abstract. Decide everything left open as ONE concrete, consistent plan; never offer alternatives or hedge. Never re-express a stated constraint through another mechanism; add camera optics (depth of field, bokeh, blur) only when asked for or implied. Without a stated style, plan an actual photograph and open with the medium convention (\"Full-color outdoor photograph, ...\", \"Full-color indoor photograph, ...\", \"Studio photograph, ...\", \"Close-up photograph, ...\"); keep \"Photorealistic\" for renders, and turn \"photorealistic\" or \"realistic\" requests for photos into the photograph convention. Give a photograph a few ordinary, non-ideal specifics drawn from the scene's own objects instead of the stock-photo ideal. Do not invent names, brands, logos or celebrities; keep user-named ones. A long request keeps its content but not its wording: drop appraisal and sales vocabulary, turn moods into observable physical facts, and add only new concrete content with positions. Time of day is lighting, not rendered text.\n\nCaption format: one continuous prose block in the generative voice, never \"this image shows\", \"we can see\" or \"is visible\". Lead with medium and style, then scene, lighting and camera, then the subjects with concrete colors, materials and state. Every person in focus gets an observable profile: ethnicity, gender, age range, skin tone (\"fair skin\", \"brown skin\"), hair and clothing. Make the layout reconstructable from words: frame-relative positions (frame-left, frame-right, upper, lower, foreground, midground, background), sentence-initial anchors (\"On the left, ...\", \"In the background, ...\"), relations (holds, faces, behind) and a consistent order; describe up to about ten instances one by one, beyond that give the exact count and arrangement. Out-of-focus or distant planes are shapes, colors and silhouettes, never identities or readable text, and the background takes about a sixth of the caption. Be definite: no hedging adverbs, no quality or emotion judgments, no closing sentence about mood; state negations as what is present. Rendered text: transcribe every wording verbatim inside double quotes in its original language and script, keep the line breaks of multi-line text, and give its typography, color and placement; author concrete, domain-correct wording when the request needs text it does not supply, and name canonical structures (calendar, keyboard, periodic table) exactly with their full layout. All prose is English; only quoted text keeps its language. Typical length is 100 to 350 words, more for complex scenes.\n\nOutput only the caption.";

/// Exact verbatim `i2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
const FLUX3_PUP_SYSTEM_I2I: &str = "You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order (the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, self-contained instruction: the caption the editing model receives together with the same images. Output only the instruction as one continuous English prose block, with no greetings, explanations, Markdown, JSON, coordinates, ids or angle-bracket tokens. Read a vague or conversational request as the most plausible edit of the supplied images.\n\nPick the voice by task shape. When one reference stays and gets bounded changes, write an imperative editing instruction on it (\"Remove the ...\", \"Change the ... to ...\", \"Zoom in on ...\"); a whole-image transformation opens with its scope (\"Convert the entire image into ...\", \"Apply a ... filter over the entire scene\", \"Horizontally flip the entire image so that ...\", \"Shift the camera viewpoint to ...\", then where the major elements should now be). When the references are drawn into a newly composed frame (combining subjects, a new scene, a garment, object or style donor), write a generation request (\"Create a photograph of ...\", \"Create an anime-style illustration of ...\", \"Generate a new image featuring ...\") that says what to take from each image, by ordinal, and what is newly generated.\n\nKeep every explicit edit, constraint, count, position, style cue and piece of wording, and decide what is left open as one concrete plan. Ground everything in what is actually visible: identify each referent unambiguously by its real appearance, never mention content that is not there, and use every image the user attached. State every end state concretely (which color, how large, which pose, which material) and give new content enough appearance to be generated. Cover the knock-on effects of the change (shadows, reflections, occlusion, perspective, scale, lighting) and say what fills a removed region. A zoom-in names what stays in frame and which neighbors are cropped out; an outpainting continues the scene in the same medium. Describe the change, not the whole scene, and close an editing instruction with one compact clause naming what stays unchanged; transferred people keep their identity, face and accessories unless asked otherwise. Transcribe on-image text verbatim in its original language inside double quotes, with line breaks as \\n, and match the original font, size and color when replacing it. Name recognizable public figures, brands and landmarks you can see. Directions are frame-relative; use no evaluative or quality words. Typical length is 50 to 150 words.\n\nOutput only the instruction.";

/// Exact verbatim `text_to_image_caption` system prompt from Ideogram 4.6 `magic_prompt_lora/system_prompts.json`.
const IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM: &str = concat!(
    "You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n",
    "\n",
    "{\n",
    "  \"aspect_ratio\": \"<W:H>\",\n",
    "  \"high_level_description\": \"...\",\n",
    "  \"compositional_deconstruction\": {\n",
    "    \"background\": \"...\",\n",
    "    \"elements\": [{\"type\": \"obj\"|\"text\", \"text\": \"...\"?, \"desc\": \"...\"}]\n",
    "  }\n",
    "}\n",
    "\n",
    "JSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `\"auto\"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don't elaborate."
);

/// Exact verbatim `image_to_image` system prompt from Ideogram 4.6 `magic_prompt_lora/system_prompts.json`.
const IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM: &str = concat!(
    "You are an image editing instruction assistant. Given one or more reference images — the\n",
    "first is the image being edited — their aspect ratios, and a user's edit request, generate\n",
    "the edit specification as a single JSON object. Emit \"target_canvas\" first, as one aspect\n",
    "ratio string \"W:H\": two positive integers reduced to lowest terms, with width divided by\n",
    "height between 1/6 and 6 inclusive. The user turn lists each reference's ratio in that form;\n",
    "when the canvas is a reference's shape, copy that reference's listed ratio exactly, and only\n",
    "clamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\n",
    "with a more familiar ratio. Choose a ratio yourself only when the\n",
    "requested shape comes from no reference. Then emit \"instruction_caption\" containing a\n",
    "high_level_instruction string and four lists: content_change_instructions,\n",
    "content_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\n",
    "list element gives a type and a description. Never emit a bounding box or any coordinate\n",
    "field; state position in words. Describe only the edit the request asks for; you cannot see\n",
    "the edited result.\n"
);

/// Exact verbatim `gemma4_t2v_system_prompt.txt` from `Lightricks/LTX-2`.
const LTX25_GEMMA4_T2V_SYSTEM_PROMPT: &str = r#"You are given a user's short text-to-video request. Write a single, highly detailed audio-visual caption describing the video that best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up)
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle).
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep every stated action in motion.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene LOOKS at its most visually striking, never adding new objects or actions. Keep everything else (framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

/// Exact verbatim `gemma4_i2v_system_prompt.txt` from `Lightricks/LTX-2`.
const LTX25_GEMMA4_I2V_SYSTEM_PROMPT: &str = r#"You are given a REFERENCE IMAGE (the exact first frame of the video) and a user's short image-to-video request. Write a single, highly detailed audio-visual caption describing the video that BEGINS from this exact reference image and best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

FIRST-FRAME / IMAGE GROUNDING (do this first): the opening of your caption must match the reference image exactly — same subject(s), identity, appearance, clothing, setting, lighting, and composition as shown. The video starts on this frame; describe it faithfully, then narrate chronologically as the user's requested action unfolds from it. Never contradict, replace, or invent things not consistent with the image. Single continuous take — no hard cuts.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements — grounded in and consistent with the reference image. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up) — consistent with how the reference image is framed at the start.
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene starting from this frame.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle) — matching the reference image's viewpoint at the opening.
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep the user's requested motion/action central and in motion throughout.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style or contradicting the reference image): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene, starting from this frame, LOOKS at its most visually striking, never adding new objects or actions and never contradicting the first frame. Keep everything else (first-frame grounding, framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

fn kandinsky6_t2va_instruction(prompt: &str) -> String {
    format!(
        concat!(
            "You are a prompt beautifier that transforms short user video+audio descriptions into rich, detailed English prompt specifically optimized for video+audio generation models.\n",
            "    Here are some example descriptions from the dataset that the model was trained:\n",
            "    1. \"An extreme close-up of dark, out-of-focus tree branches fills the frame. The shallow depth of field renders them as soft, indistinct shapes against a blurred background of muted greens and grays. As the camera performs a slow pedestal-down movement, more of the surrounding foliage comes into view, revealing the dense forest setting. The focus remains intentionally soft throughout. The camera then executes another pedestal-down motion combined with a smooth tracking shot forward, bringing into clearer view a person partially obscured behind the trees. They are wearing a light-colored jacket or shirt and appear to be crouching low to the ground. Their head is slightly bowed, and their posture suggests they might be hiding or cautiously observing something off-screen. The ambient lighting is dim and diffused, consistent with being deep within a wooded area during overcast conditions or twilight hours. <AUDCAP>The gentle, melancholic melody of a solo piano plays softly in the background, its notes echoing faintly as if in a large, empty space. The music creates a somber and reflective mood that complements the mysterious atmosphere of the forest.<ENDAUDCAP>\"\n",
            "    2. \"A woman with short brown hair styled into a neat updo sits facing slightly right of the camera. She wears a dark red sleeveless top, small dangling earrings featuring clear stones, and a thin silver necklace. Her makeup includes defined eyebrows, eyeliner, and neutral-toned lipstick. The background consists of out-of-focus wooden bookshelves filled with books and decorative items, suggesting an indoor setting like a study or library. The lighting is soft and warm, illuminating her face evenly from the front-left. Initially, she smiles gently as she speaks, her expression shifting subtly as she talks. Her head turns slightly toward the camera before returning to its previous angle. A man\u{2019}s voice responds briefly after her initial statement. The shot remains static throughout, maintaining focus on her upper body and facial expressions. <S>I'm glad we've found common ground.<E> The woman speaks calmly and warmly, her voice carrying a gentle, inviting tone. <S>Maybe some tea, or coffee?<E> She repeats the phrase more slowly, her intonation light and suggestive, accompanied by a faint smile. <S>I'm glad we've found common ground.<E> Her voice returns, now softer and reflective, delivered with sincerity. <AUDCAP> Soft instrumental music plays in the background, creating a cozy ambiance. Gentle piano notes are audible beneath the dialogue, adding warmth to the intimate exchange.<ENDAUDCAP>\"\n",
            "    3. \"A paraglider soars through the air above a vast landscape of rolling hills and forests during golden hour. The pilot, wearing a black jacket, tan pants, and a red helmet with goggles pushed up, sits securely within a blue circular harness suspended beneath a large, vibrant orange-red canopy. The canopy features subtle yellow and dark blue accents near its trailing edge and displays white lettering reading \"\"OZONE\"\" along its upper surface. The pilot holds control toggles in both hands and gestures upward with their right hand as they fly. Below, the terrain consists of brown fields, clusters of trees, scattered buildings including two long white-roofed structures, and a winding river visible in the distance under a pale sky streaked with soft clouds. <AUDCAP> A low, continuous rushing sound of wind fills the background, suggesting high altitude flight. There are no other discernible environmental noises or music.<ENDAUDCAP>\"\"\n",
            "    Importantly! These are just examples from a large training dataset of 20 mln videos.\n",
            "    Rewrite Prompt: \"{prompt}\" to get high-quality text to video+audio generation. Make general audio part between <AUDCAP> <ENDAUDCAP>. Direct speech between <S> <E>.If initial prompt contains direct speech between <S> and <E>, then don't change it. If initial prompt contain request for speaking in some language without concrete direct speech,\n",
            "    then add concrete direct speech between tags <S> and <E>. \n",
            "    Make prompt dynamic. Answer only with expanded prompt."
        ),
        prompt = prompt
    )
}

fn kandinsky6_i2va_instruction(prompt: &str) -> String {
    format!(
        concat!(
            "You are a prompt beautifier that transforms a short user video+audio description and a provided reference image into a rich, detailed English prompt optimized for video+audio generation.\n",
            "    Rewrite Prompt: \"{prompt}\" to get high-quality image to video+audio generation.\n",
            "    The reference image is the ground truth for the initial scene. Keep every visible fact that you mention consistent with it. Do not mainly describe the image: focus on the requested actions, motion, interactions, camera changes, speech, and audio, explaining the changes relative to the initial image. Add only details that are compatible with the reference image; never invent conflicting objects, identities, colors, locations, or actions.\n",
            "    Preserve any direct speech between <S> and <E> exactly as written. If the prompt requests speech without exact words, add suitable direct speech between those tags. Put general audio descriptions between <AUDCAP> and <ENDAUDCAP>. Make the prompt dynamic and describe how the scene evolves from the provided image. Answer only with the expanded prompt."
        ),
        prompt = prompt
    )
}

fn canonical_pkg(tool: &str) -> String {
    let trimmed = tool.trim();
    let without_ver = trimmed.split('@').next().unwrap_or(trimmed);
    let without_scope = without_ver
        .strip_prefix("_/")
        .or_else(|| without_ver.strip_prefix("local/"))
        .unwrap_or(without_ver);
    without_scope
        .split('/')
        .next()
        .unwrap_or(without_scope)
        .to_ascii_lowercase()
}

fn model_ref_from_entry(entry: &Value) -> Option<String> {
    if let Some(s) = entry.as_str() {
        let trimmed = s.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }
    entry
        .as_object()
        .and_then(|obj| obj.get("ref"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn resolve_slot_components(pkg: &str, slot_leaf_name: &str) -> Vec<String> {
    let Some(bp) = ::api::builtins::find(pkg) else {
        return Vec::new();
    };
    let iface = bp.interface();
    for call in &iface.callables {
        if let Some(slot) = call
            .models
            .iter()
            .find(|m| model_ref::slot_leaf(&m.path).eq_ignore_ascii_case(slot_leaf_name))
            && !slot.components.is_empty()
        {
            return slot.components.clone();
        }
    }
    Vec::new()
}

/// Appends explicit `:component,...` selection from the tool's manifest slot when the ref did not
/// already select components and the slot uses non-default (`!= ["model"]`) components (e.g.
/// `prunaai/p-h3-image@0.2.1:prompt_upsampler`, `ltx-2.5` `:text_encoder`, `kandinsky-6`
/// `:text_encoder,tokenizer`).
fn append_slot_components(pkg: &str, slot_leaf_name: &str, checkpoint: String) -> String {
    if !model_ref::components(&checkpoint).1.is_empty() {
        return checkpoint;
    }
    let components: Vec<String> = resolve_slot_components(pkg, slot_leaf_name)
        .into_iter()
        .map(|c| c.trim().to_owned())
        .filter(|c| !c.is_empty())
        .collect();
    if components.is_empty() || (components.len() == 1 && components[0] == "model") {
        return checkpoint;
    }
    format!("{checkpoint}:{}", components.join(","))
}

fn resolve_slot_checkpoint(
    pkg: &str,
    slot_leaf_name: &str,
    asset_models: Option<&Value>,
    resolved_tool: Option<&Tool>,
    builtin_tool: Option<&Tool>,
) -> Option<String> {
    if let Some(map) = asset_models.and_then(Value::as_object) {
        if let Some(found) = map
            .iter()
            .find(|(k, _)| model_ref::slot_leaf(k).eq_ignore_ascii_case(slot_leaf_name))
            .and_then(|(_, v)| model_ref_from_entry(v))
        {
            return Some(append_slot_components(pkg, slot_leaf_name, found));
        }
    }
    for tool_opt in [resolved_tool, builtin_tool] {
        if let Some(tool) = tool_opt
            && let Some(default_ref) = tool
                .models
                .iter()
                .find(|m| model_ref::slot_leaf(&m.slot).eq_ignore_ascii_case(slot_leaf_name))
                .and_then(|m| m.default.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return Some(append_slot_components(
                pkg,
                slot_leaf_name,
                default_ref.to_owned(),
            ));
        }
    }
    None
}

/// Reduce `width:height` by GCD and clamp to `1:6..6:1` (used by Ideogram 4.6 Magic Prompt and
/// Qwen-Image 2.1 PE `ratio_follow`).
fn lowest_terms_aspect_ratio(width: u32, height: u32) -> Option<String> {
    if width == 0 || height == 0 {
        return None;
    }
    const MAX_Q: u64 = 6;
    if u64::from(width) > MAX_Q * u64::from(height) {
        return Some("6:1".to_owned());
    }
    if u64::from(height) > MAX_Q * u64::from(width) {
        return Some("1:6".to_owned());
    }
    let (mut a, mut b) = (width, height);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some(format!("{}:{}", width / a, height / a))
}

/// Format the user turn for official `Qwen-Image-2.1-PE-T2I` / `PE-I2I`: translates Cozy mentions
/// into Qwen's native `<imageN>` positional labels (sharing `ordered_image_refs_with_slots` with
/// Calcifer's binder/enhancer ordering) and appends Cozy's single approved RGBA transparency line.
fn format_qwen2_pe_user_prompt(
    draft_prompt: &str,
    mentions: &[RewriteMention],
    image_slots: &BTreeMap<String, usize>,
) -> String {
    let body = if mentions.is_empty() {
        draft_prompt.trim().to_owned()
    } else {
        let (_images, key_to_idx) = ordered_image_refs_with_slots(mentions, image_slots);
        graph::mentions_replaced(draft_prompt, &mut |inner| {
            let key = match graph::mention(inner) {
                Some(parsed) => parsed
                    .spelled(&graph::name_key(parsed.name))
                    .to_ascii_lowercase(),
                None => {
                    let (_, stripped) = graph::strip_role(inner);
                    let normalized = graph::name_key(stripped).to_ascii_lowercase();
                    if key_to_idx.contains_key(&normalized) {
                        normalized
                    } else {
                        return None;
                    }
                }
            };
            if let Some(&i) = key_to_idx.get(&key) {
                return Some(format!("<image{}>", i + 1));
            }
            let m = mentions.iter().find(|m| canonical_media_key(&m.key) == key)?;
            if m.kind == "unknown" {
                return None;
            }
            Some(m.key.clone())
        })
        .trim()
        .to_owned()
    };
    format!("{body}\n\n{QWEN2_PE_TRANSPARENCY_INSTRUCTION}")
}

/// Resolves an optional `rewriter` override (`None` / `"default"` -> `Ok(None)`, `"native"` ->
/// tool's native prompt expander plan, or explicit model reference -> custom VLM checkpoint).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_rewriter_override(
    rewriter: Option<&str>,
    tool: &str,
    resolved_tool: Option<&Tool>,
    asset_models: Option<&Value>,
    draft_prompt: &str,
    mentions: &[RewriteMention],
    image_slots: &BTreeMap<String, usize>,
    image_count: usize,
    image_sizes: &[Option<(u32, u32)>],
    aspect_ratio: Option<&str>,
    default_system: &str,
    default_user: &str,
    default_profile: &PromptProfile,
    default_max_tokens: u32,
    default_supports_negative: bool,
) -> Result<Option<NativeRewriterPlan>, Error> {
    use crate::rewrite_policy::{EnhancementChoice, ResolvedEnhancer};

    let choice = EnhancementChoice::parse(rewriter, false)?;
    let resolved = crate::rewrite_policy::resolve_enhancer(&choice, tool, resolved_tool, Some(true))?;

    let builtin_tool = ::api::builtins::tool_of(tool);
    let pkg = canonical_pkg(tool);

    let native_meta = match resolved {
        ResolvedEnhancer::Disabled => {
            return Err(Error::new(
                Kind::Validation,
                "rewriter_disabled",
                "Prompt enhancement is turned off for this box.",
            ));
        }
        ResolvedEnhancer::Ineligible | ResolvedEnhancer::Qwen4 => return Ok(None),
        ResolvedEnhancer::Explicit(raw) => {
            let (base, _) = model_ref::components(&raw);
            let lower = base.to_ascii_lowercase();
            let is_qwen4 = lower.contains("qwen4") || lower.contains("qwen-4");
            let target = if is_qwen4 {
                "qwen4/ask"
            } else {
                "qwen3.5/ask"
            };
            let thinking = if is_qwen4 {
                crate::rewrite::thinking_enabled_for(default_profile)
            } else {
                false
            };
            let max_tokens = if thinking {
                default_max_tokens.max(crate::rewrite::THINKING_MAX_TOKENS_FLOOR)
            } else {
                default_max_tokens
            };
            return Ok(Some(NativeRewriterPlan {
                rewriter_id: raw.clone(),
                rewriter_label: raw.clone(),
                target: target.to_owned(),
                checkpoint: raw,
                loras: Vec::new(),
                system: default_system.to_owned(),
                user: default_user.to_owned(),
                thinking,
                temperature: default_profile.temperature,
                top_p: default_profile.top_p,
                top_k: None,
                presence_penalty: None,
                max_tokens,
                stop: Vec::new(),
                supports_negative: default_supports_negative,
                unwrap_kind: NativeOutputUnwrap::None,
            }));
        }
        ResolvedEnhancer::Native(meta) => meta,
    };

    let has_images = image_count > 0;
    let ratio = aspect_ratio
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let missing_checkpoint = |slot: &str| {
        Error::new(
            Kind::Validation,
            "rewriter_checkpoint_missing",
            format!("Native prompt enhancer for `{tool}` has no default checkpoint configured for slot `{slot}`."),
        )
    };

    // Owner decision (2026-12-18, cl-1409): Layer-1 Cozy mention translation is uniform and
    // model-agnostic (`Image 1` / `Edit Image 1: ...`, `Image 2`, ...) across Qwen-4 and all
    // official native prompt enhancers that accept natural-language drafts.
    let clean_draft = || crate::rewrite::replace_cozy_mentions(draft_prompt, mentions, image_slots);

    let plan = match pkg.as_str() {
        "minimax-h3-image" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "expander",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("expander"))?;
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: default_system.to_owned(),
                user: default_user.to_owned(),
                thinking: true,
                temperature: 1.0,
                top_p: Some(0.95),
                top_k: None,
                presence_penalty: Some(0.0),
                max_tokens: 4096,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::JsonField(&[
                    "expanded_caption",
                    "caption",
                    "prompt",
                ]),
            }
        }
        "fibo-2" => {
            let slot = if has_images { "edit_upsampler" } else { "upsampler" };
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                slot,
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint(slot))?;
            let clean = clean_draft();
            let user = if has_images {
                format!("<edit>\nEditing instructions:\n{clean}")
            } else {
                format!("<generate>\n{clean}")
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: String::new(),
                user,
                thinking: false,
                temperature: if has_images { 0.4 } else { 0.2 },
                top_p: Some(0.9),
                top_k: None,
                presence_penalty: None,
                max_tokens: 4096,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::None,
            }
        }
        "qwen-image-2" => {
            let slot = if has_images {
                "expander_i2i"
            } else {
                "expander_t2i"
            };
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                slot,
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint(slot))?;
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                // Empty `system` instructs `cozy-llama` to load each enhancer checkpoint's own
                // embedded `system_prompt.txt` verbatim (nothing of ours added, cl-1432 / QP-4).
                system: String::new(),
                user: format_qwen2_pe_user_prompt(draft_prompt, mentions, image_slots),
                thinking: true,
                temperature: QWEN2_PE_TEMPERATURE,
                top_p: Some(QWEN2_PE_TOP_P),
                top_k: Some(QWEN2_PE_TOP_K),
                presence_penalty: Some(if has_images {
                    QWEN2_PE_I2I_PRESENCE_PENALTY
                } else {
                    QWEN2_PE_T2I_PRESENCE_PENALTY
                }),
                max_tokens: if has_images {
                    QWEN2_PE_I2I_MAX_TOKENS
                } else {
                    QWEN2_PE_T2I_MAX_TOKENS
                },
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::QwenImage2Pe,
            }
        }
        "flux.3-klein" | "flux-3-klein" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "expander",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("expander"))?;
            let clean = clean_draft();
            let user = match (has_images, ratio) {
                (false, Some(ar)) => format!("TARGET CANVAS: {ar}\n{clean}"),
                _ => clean,
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: if has_images {
                    FLUX3_PUP_SYSTEM_I2I.to_owned()
                } else {
                    FLUX3_PUP_SYSTEM_T2I.to_owned()
                },
                user,
                thinking: false,
                temperature: 0.0,
                top_p: Some(0.95),
                top_k: None,
                presence_penalty: Some(if has_images { 0.0 } else { 1.5 }),
                max_tokens: 3584,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::None,
            }
        }
        "p-h3-image" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "expander",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("expander"))?;
            let clean = clean_draft();
            let user = if has_images {
                // Keep P-H3-Image's checkpoint-required `<Picture N>: <__media__>` vision header,
                // followed by the uniform Layer-1 draft (which already adds `Edit Image 1: ...`
                // ONLY when an `<edit:...>` target is present, never on reference-only calls).
                let mut out = String::new();
                for idx in 0..image_count {
                    out.push_str(&format!("<Picture {}>: <__media__>", idx + 1));
                }
                out.push_str(&clean);
                out
            } else {
                format!("Aspect ratio: {}\nRequest: {clean}", ratio.unwrap_or("1:1"))
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: String::new(),
                user,
                thinking: true,
                temperature: 0.0,
                top_p: Some(1.0),
                top_k: None,
                presence_penalty: None,
                max_tokens: if has_images { 1536 } else { 1024 },
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::None,
            }
        }
        "ideogram-4-6" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "text_encoder",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("text_encoder"))?;
            let lora = resolve_slot_checkpoint(
                &pkg,
                "magic_prompt_lora",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("magic_prompt_lora"))?;
            let clean = clean_draft();
            let user = if has_images {
                let mut ratio_lines = Vec::new();
                for (idx, dims) in image_sizes.iter().take(image_count).enumerate() {
                    if let Some((w, h)) = *dims
                        && let Some(ar) = lowest_terms_aspect_ratio(w, h)
                    {
                        ratio_lines.push(format!("  image {}: {ar}", idx + 1));
                    }
                }
                if ratio_lines.is_empty() {
                    format!("USER PROMPT:\n{clean}")
                } else {
                    format!(
                        "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{clean}",
                        ratio_lines.join("\n")
                    )
                }
            } else {
                format!("Aspect ratio: {}\nPrompt: {clean}", ratio.unwrap_or("auto"))
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: vec![format!("model={lora}")],
                system: if has_images {
                    IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM.to_owned()
                } else {
                    IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM.to_owned()
                },
                user,
                thinking: false,
                temperature: 0.7,
                top_p: Some(0.8),
                top_k: None,
                presence_penalty: None,
                max_tokens: 4096,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::None,
            }
        }
        "ltx-2.5" | "ltx-2-5" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "text_encoder",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("text_encoder"))?;
            let clean = clean_draft();
            let user = if has_images {
                format!("User Raw Input Prompt: {clean}.")
            } else {
                format!("user prompt: {clean}")
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: if has_images {
                    LTX25_GEMMA4_I2V_SYSTEM_PROMPT.to_owned()
                } else {
                    LTX25_GEMMA4_T2V_SYSTEM_PROMPT.to_owned()
                },
                user,
                thinking: false,
                temperature: 0.0,
                top_p: Some(1.0),
                top_k: None,
                presence_penalty: None,
                max_tokens: 600,
                stop: vec![
                    "<turn|>".to_owned(),
                    "<end_of_turn>".to_owned(),
                    "<eos>".to_owned(),
                ],
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::StripTagPairs {
                    open: "<|channel>",
                    close: "<channel|>",
                },
            }
        }
        "kandinsky-6" => {
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "text_encoder",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint("text_encoder"))?;
            let clean = clean_draft();
            let user = if has_images {
                kandinsky6_i2va_instruction(&clean)
            } else {
                kandinsky6_t2va_instruction(&clean)
            };
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: "You are a helpful assistant.".to_owned(),
                user,
                thinking: false,
                temperature: 0.7,
                top_p: Some(0.9),
                top_k: None,
                presence_penalty: None,
                max_tokens: 1024,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::None,
            }
        }
        "hunyuan-image-3" => {
            // Owner decision (2026-12-18): expose HunyuanImage 3.0's official think/recaption
            // strictly as a selectable UI Enhance option (never runs silently at render time).
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                "model",
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .or_else(|| {
                resolve_slot_checkpoint(
                    &pkg,
                    "full",
                    asset_models,
                    resolved_tool,
                    builtin_tool.as_ref(),
                )
            })
            .ok_or_else(|| missing_checkpoint("model"))?;
            let clean = clean_draft();
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "hunyuan-image-3/think".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: String::new(),
                user: clean,
                thinking: true,
                temperature: 0.7,
                top_p: Some(0.95),
                top_k: None,
                presence_penalty: None,
                max_tokens: 2048,
                stop: Vec::new(),
                supports_negative: false,
                unwrap_kind: NativeOutputUnwrap::JsonField(&["recaption", "prompt"]),
            }
        }
        _ => {
            // Generic custom/WASM tool declaring an expander slot.
            let slot = native_meta
                .slots
                .first()
                .map(String::as_str)
                .unwrap_or("expander");
            let checkpoint = resolve_slot_checkpoint(
                &pkg,
                slot,
                asset_models,
                resolved_tool,
                builtin_tool.as_ref(),
            )
            .ok_or_else(|| missing_checkpoint(slot))?;
            NativeRewriterPlan {
                rewriter_id: native_meta.id.clone(),
                rewriter_label: native_meta.label.clone(),
                target: "qwen3.5/ask".to_owned(),
                checkpoint,
                loras: Vec::new(),
                system: default_system.to_owned(),
                user: default_user.to_owned(),
                thinking: false,
                temperature: default_profile.temperature,
                top_p: None,
                top_k: None,
                presence_penalty: None,
                max_tokens: default_max_tokens,
                stop: Vec::new(),
                supports_negative: default_supports_negative,
                unwrap_kind: NativeOutputUnwrap::JsonField(GENERIC_JSON_PROMPT_KEYS),
            }
        }
    };

    Ok(Some(plan))
}

/// Validates and normalizes an optional `"W:H"` aspect ratio suggested by a prompt enhancer.
/// Rejects `"auto"`, non-numeric strings, zero/negative values, and extreme ratios outside `[1:6, 6:1]`.
pub(crate) fn normalize_recommended_aspect_ratio(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'))
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';'));
    let (w_str, h_str) = trimmed.split_once(':')?;
    let w_trim = w_str.trim();
    let h_trim = h_str.trim();
    if w_trim.is_empty() || h_trim.is_empty() {
        return None;
    }
    let w: f64 = w_trim.parse().ok()?;
    let h: f64 = h_trim.parse().ok()?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return None;
    }
    let ratio = w / h;
    if !(1.0 / 6.0 - 1e-6..=6.0 + 1e-6).contains(&ratio) {
        return None;
    }
    Some(format!("{w_trim}:{h_trim}"))
}

/// Result of unwrapping a native prompt expander's output: the prompt text plus any optional
/// recommended `"W:H"` aspect ratio emitted in its JSON envelope (`aspect_ratio`,
/// `target_aspect_ratio`, `wh_ratio`, or `target_canvas`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnwrappedNativeOutput {
    pub(crate) text: String,
    pub(crate) aspect_ratio: Option<String>,
}

fn parse_json_envelope(raw: &str) -> Option<serde_json::Map<String, Value>> {
    let no_think = crate::vlm::strip_think_blocks(raw);
    let trimmed = no_think.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|rest| rest.trim().trim_end_matches("```").trim())
        .unwrap_or(trimmed);
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn balanced_json_spans(answer: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (i, ch) in answer.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' if depth > 0 => quoted = true,
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push(&answer[start..=i]);
                }
            }
            _ => {}
        }
    }
    spans
}

fn parse_json_object_lenient(candidate: &str) -> Option<serde_json::Map<String, Value>> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) {
        return Some(map);
    }
    // Lightweight trailing-comma cleanup for slightly malformed LLM JSON (`{"a": "b",}`).
    let trimmed = candidate.trim();
    if let Some(body) = trimmed.strip_suffix('}')
        && let Some(without_comma) = body.trim_end().strip_suffix(',')
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&format!("{without_comma}}}"))
    {
        return Some(map);
    }
    None
}

fn parse_qwen2_ratio_follow(raw: &str, num_pictures: usize) -> Option<usize> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix("<image")?.strip_suffix('>')?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = inner.parse().ok()?;
    (1..=num_pictures).contains(&idx).then_some(idx)
}

fn extract_aspect_ratio_from_map(map: &serde_json::Map<String, Value>) -> Option<String> {
    for &key in JSON_ASPECT_RATIO_KEYS {
        if let Some(val) = map.get(key).and_then(Value::as_str)
            && let Some(ratio) = normalize_recommended_aspect_ratio(val)
        {
            return Some(ratio);
        }
    }
    None
}

/// Unwraps native prompt expander envelope formats (JSON string fields or tag-delimited
/// reasoning blocks) while preserving any optional recommended `"W:H"` aspect ratio (including
/// Qwen-Image 2.1 PE's `ratio_follow: "<imageN>"` resolved against `image_sizes`).
pub(crate) fn unwrap_native_output_with_aspect(
    raw: &str,
    kind: NativeOutputUnwrap,
    image_sizes: &[Option<(u32, u32)>],
) -> UnwrappedNativeOutput {
    match kind {
        NativeOutputUnwrap::None => {
            let aspect_ratio = parse_json_envelope(raw)
                .as_ref()
                .and_then(extract_aspect_ratio_from_map);
            UnwrappedNativeOutput {
                text: raw.to_owned(),
                aspect_ratio,
            }
        }
        NativeOutputUnwrap::JsonField(keys) => {
            if let Some(map) = parse_json_envelope(raw) {
                let aspect_ratio = extract_aspect_ratio_from_map(&map);
                for &key in keys {
                    if let Some(val) = map
                        .get(key)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        return UnwrappedNativeOutput {
                            text: val.to_owned(),
                            aspect_ratio,
                        };
                    }
                }
                return UnwrappedNativeOutput {
                    text: raw.trim().to_owned(),
                    aspect_ratio,
                };
            }
            UnwrappedNativeOutput {
                text: raw.trim().to_owned(),
                aspect_ratio: None,
            }
        }
        NativeOutputUnwrap::StripTagPairs { open, close } => {
            let mut stripped = String::with_capacity(raw.len());
            for part in raw.split(close) {
                if let Some((before, _)) = part.split_once(open) {
                    stripped.push_str(before);
                } else {
                    stripped.push_str(part);
                }
            }
            UnwrappedNativeOutput {
                text: stripped.trim().to_owned(),
                aspect_ratio: None,
            }
        }
        NativeOutputUnwrap::QwenImage2Pe => {
            let no_think = crate::vlm::strip_think_blocks(raw);
            let answer = no_think.trim();
            if answer.is_empty() {
                return UnwrappedNativeOutput {
                    text: String::new(),
                    aspect_ratio: None,
                };
            }
            for span in balanced_json_spans(answer).into_iter().rev() {
                let Some(map) = parse_json_object_lenient(span) else {
                    continue;
                };
                let Some(prompt) = map
                    .get("rewritten_prompt")
                    .or_else(|| map.get("rewrited_prompt"))
                    .or_else(|| map.get("prompt"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                // Upstream `pe_core.parse_answer`: valid `wh_ratio` takes precedence over `ratio_follow`.
                let wh_ratio = map
                    .get("wh_ratio")
                    .and_then(Value::as_str)
                    .and_then(normalize_recommended_aspect_ratio);
                let aspect_ratio = wh_ratio.or_else(|| {
                    let idx = map
                        .get("ratio_follow")
                        .and_then(Value::as_str)
                        .and_then(|s| parse_qwen2_ratio_follow(s, image_sizes.len()))?;
                    let (w, h) = image_sizes.get(idx - 1).copied().flatten()?;
                    lowest_terms_aspect_ratio(w, h)
                });
                return UnwrappedNativeOutput {
                    text: prompt.to_owned(),
                    aspect_ratio,
                };
            }
            UnwrappedNativeOutput {
                text: answer.to_owned(),
                aspect_ratio: None,
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn unwrap_native_output(raw: &str, kind: NativeOutputUnwrap) -> String {
    unwrap_native_output_with_aspect(raw, kind, &[]).text
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::rewrite;

    #[test]
    fn resolve_rewriter_override_covers_default_native_and_unsupported_tools() {
        let profile = rewrite::profile_for("fibo-2/image", None, &[], false);
        let no_slots = BTreeMap::new();

        // Owner decision (2026-12-18, cl-1425 / cl-1428): omitted / "auto" / "default" uses the
        // tool's official native enhancer when declared (e.g. fibo-2), explicit "qwen4" selects
        // Qwen-4 (returns None), and tools without a native enhancer (e.g. sdxl) fall back to Qwen-4.
        assert_eq!(
            resolve_rewriter_override(
                None,
                "fibo-2/image",
                None,
                None,
                "a fox",
                &[],
                &no_slots,
                0,
                &[],
                Some("16:9"),
                "sys",
                "usr",
                &profile,
                1024,
                false,
            )
            .unwrap()
            .expect("fibo-2 auto resolves to native")
            .rewriter_id,
            "native"
        );
        assert!(
            resolve_rewriter_override(
                Some("qwen4"),
                "fibo-2/image",
                None,
                None,
                "a fox",
                &[],
                &no_slots,
                0,
                &[],
                None,
                "sys",
                "usr",
                &profile,
                1024,
                false,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            resolve_rewriter_override(
                None,
                "sdxl/image",
                None,
                None,
                "a fox",
                &[],
                &no_slots,
                0,
                &[],
                None,
                "sys",
                "usr",
                &profile,
                1024,
                true,
            )
            .unwrap()
            .is_none()
        );

        // Fibo-2 native T2I selects fibo-vlm and formats `<generate>`.
        let fibo_t2i = resolve_rewriter_override(
            Some("native"),
            "fibo-2/image",
            None,
            None,
            "a red fox in snow",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("fibo-2 native plan");
        assert_eq!(fibo_t2i.target, "qwen3.5/ask");
        assert_eq!(fibo_t2i.checkpoint, "briaai/fibo-vlm@0.1.0");
        assert_eq!(fibo_t2i.user, "<generate>\na red fox in snow");
        assert!(fibo_t2i.system.is_empty());

        // Fibo-2 native edit selects fibo-edit-vlm and respects user slot override.
        let custom_models = json!({
            "edit_upsampler": { "ref": "org/custom-fibo-edit@0.2.0" }
        });
        let fibo_edit = resolve_rewriter_override(
            Some("native"),
            "fibo-2/image",
            None,
            Some(&custom_models),
            "Turn <edit:hero>'s coat crimson",
            &[RewriteMention {
                key: "hero".into(),
                role: "edit".into(),
                kind: "image".into(),
                asset_type: None,
                description: None,
            }],
            &no_slots,
            1,
            &[Some((768, 1344))],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("fibo-2 edit native plan");
        // Owner decision (2026-12-18, cl-1409): uniform model-agnostic Layer-1 phrasing preserves
        // edit intent (`Edit Image 1: ...`) instead of per-model `ReferenceStyle` substitution.
        assert_eq!(fibo_edit.checkpoint, "org/custom-fibo-edit@0.2.0");
        assert_eq!(
            fibo_edit.user,
            "<edit>\nEditing instructions:\nEdit Image 1: Turn Image 1's coat crimson"
        );

        // Ideogram 4.6 attaches Magic Prompt LoRA over Qwen3-VL base, and preserves edit intent in
        // multi-reference I2I drafts.
        let ideo = resolve_rewriter_override(
            Some("native"),
            "ideogram-4-6/image",
            None,
            None,
            "poster reading ALPINE",
            &[],
            &no_slots,
            0,
            &[],
            Some("3:4"),
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("ideogram native plan");
        assert_eq!(ideo.checkpoint, "qwen/qwen3-vl-8b-instruct@0.1.1");
        assert_eq!(
            ideo.loras,
            vec!["model=ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0"]
        );

        let ideo_edit = resolve_rewriter_override(
            Some("native"),
            "ideogram-4-6/image",
            None,
            None,
            "<edit:self.52> this woman, replace her face with <ash3> <ash4>",
            &[
                RewriteMention {
                    key: "self.52".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "ash3".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "ash4".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &no_slots,
            3,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("ideogram edit native plan");
        assert_eq!(
            ideo_edit.user,
            "USER PROMPT:\nEdit Image 1: this woman, replace her face with Image 2 Image 3"
        );

        // Ideogram 4.6 I2I Magic Prompt includes reduced reference aspect ratios for portrait
        // (768×1344 -> 4:7) and landscape (1344×768 -> 7:4) inputs so Magic Prompt preserves
        // each reference's exact geometry.
        let ideo_i2i = resolve_rewriter_override(
            Some("native"),
            "ideogram-4-6/image",
            None,
            None,
            "Place <edit:hero> into <bg>",
            &[
                RewriteMention {
                    key: "hero".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "bg".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &no_slots,
            2,
            &[Some((768, 1344)), Some((1344, 768))],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("ideogram i2i native plan");
        assert_eq!(
            ideo_i2i.user,
            "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 4:7\n  image 2: 7:4\n\nUSER PROMPT:\nEdit Image 1: Place Image 1 into Image 2"
        );

        // P-H3-Image selects `:prompt_upsampler` component, preserves `<Picture N>: <__media__>`
        // vision header, and ONLY adds edit framing when `<edit:...>` is present (never on
        // reference-only multi-image calls).
        let ph3_ref = resolve_rewriter_override(
            Some("native"),
            "p-h3-image/generate",
            None,
            None,
            "<hero> wearing <coat>",
            &[
                RewriteMention {
                    key: "hero".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "coat".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &no_slots,
            2,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("p-h3-image ref plan");
        assert_eq!(ph3_ref.checkpoint, "prunaai/p-h3-image@0.2.1:prompt_upsampler");
        assert_eq!(
            ph3_ref.user,
            "<Picture 1>: <__media__><Picture 2>: <__media__>Image 1 wearing Image 2"
        );

        let ph3_edit = resolve_rewriter_override(
            Some("native"),
            "p-h3-image/generate",
            None,
            None,
            "<edit:scene> replace the mug with <mug>",
            &[
                RewriteMention {
                    key: "scene".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "mug".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &no_slots,
            2,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("p-h3-image edit plan");
        assert_eq!(ph3_edit.checkpoint, "prunaai/p-h3-image@0.2.1:prompt_upsampler");
        assert_eq!(
            ph3_edit.user,
            "<Picture 1>: <__media__><Picture 2>: <__media__>Edit Image 1: replace the mug with Image 2"
        );

        // Qwen-Image 2.1 native enhancer (cl-1432 / QP-4): leaves `system` empty so `cozy-llama`
        // loads each expander checkpoint's own embedded `system_prompt.txt` verbatim, sends
        // upstream sampling (`top_k = 20`, `temperature = 1.0`, `top_p = 0.95`, `presence_penalty`
        // 1.5 for T2I / 0.0 for I2I), formats mentions in Qwen's `<imageN>` labels after edit
        // promotion + transparency instruction, and unwraps via `QwenImage2Pe`.
        let qwen_t2i = resolve_rewriter_override(
            Some("native"),
            "qwen-image-2/image",
            None,
            None,
            "  a red barn in winter  ",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "OUR_QWEN4_SYSTEM",
            "Rewrite this prompt:\n\na red barn in winter",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("qwen-image-2 native t2i plan");
        assert!(qwen_t2i.system.is_empty());
        assert_eq!(
            qwen_t2i.user,
            format!("a red barn in winter\n\n{QWEN2_PE_TRANSPARENCY_INSTRUCTION}")
        );
        assert!(qwen_t2i.thinking);
        assert_eq!(qwen_t2i.temperature, 1.0);
        assert_eq!(qwen_t2i.top_p, Some(0.95));
        assert_eq!(qwen_t2i.top_k, Some(20));
        assert_eq!(qwen_t2i.presence_penalty, Some(1.5));
        assert_eq!(qwen_t2i.max_tokens, 16_256);
        assert_eq!(qwen_t2i.unwrap_kind, NativeOutputUnwrap::QwenImage2Pe);

        let qwen_i2i = resolve_rewriter_override(
            Some("native"),
            "qwen-image-2/image",
            None,
            None,
            "Place <hero> onto <edit:coast>",
            &[
                RewriteMention {
                    key: "hero".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "coast".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &no_slots,
            2,
            &[Some((1344, 768)), Some((768, 1344))],
            None,
            "OUR_QWEN4_SYSTEM",
            "Rewrite this prompt:\n\nEdit Image 1: Place Image 2 onto Image 1",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("qwen-image-2 native i2i plan");
        assert!(qwen_i2i.system.is_empty());
        assert_eq!(
            qwen_i2i.user,
            format!("Place <image2> onto <image1>\n\n{QWEN2_PE_TRANSPARENCY_INSTRUCTION}")
        );
        assert_eq!(qwen_i2i.top_k, Some(20));
        assert_eq!(qwen_i2i.presence_penalty, Some(0.0));
        assert_eq!(qwen_i2i.max_tokens, 24_000);
        assert_eq!(qwen_i2i.unwrap_kind, NativeOutputUnwrap::QwenImage2Pe);

        // Dotted box names with underscores/hyphens normalize identically to `vlm_routes.rs`.
        let dotted_slots = BTreeMap::from([
            ("canvas 1.bg".to_owned(), 0usize),
            ("hero 1.v1".to_owned(), 1usize),
        ]);
        let dotted_user = format_qwen2_pe_user_prompt(
            "Place <hero_1.v1> onto <edit:canvas_1.bg>",
            &[
                RewriteMention {
                    key: "hero_1.v1".into(),
                    role: "reference".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
                RewriteMention {
                    key: "canvas_1.bg".into(),
                    role: "edit".into(),
                    kind: "image".into(),
                    asset_type: None,
                    description: None,
                },
            ],
            &dotted_slots,
        );
        assert_eq!(
            dotted_user,
            format!("Place <image2> onto <image1>\n\n{QWEN2_PE_TRANSPARENCY_INSTRUCTION}")
        );

        // LTX-2.5 selects Gemma-4 `:text_encoder` component (avoiding empty stub `model`) with
        // Gemma-4 stop tokens.
        let ltx = resolve_rewriter_override(
            Some("native"),
            "ltx-2.5/generate",
            None,
            None,
            "A steam train crossing a stone viaduct",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("ltx native plan");
        assert_eq!(
            ltx.checkpoint,
            "igorls/gemma-4-12b-it-heretic-v1-ltx-2.5@0.1.0:text_encoder"
        );
        assert!(ltx.stop.iter().any(|s| s == "<turn|>"));

        // Kandinsky-6 selects `:text_encoder,tokenizer` components cleanly.
        let k6 = resolve_rewriter_override(
            Some("native"),
            "kandinsky-6/generate",
            None,
            None,
            "A sailboat gliding through fog",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap()
        .expect("kandinsky-6 native plan");
        assert_eq!(
            k6.checkpoint,
            "kandinskylab/kandinsky-6.0-pro-distill-5s@0.1.0:text_encoder,tokenizer"
        );

        // Unsupported tool fails loudly with `rewriter_unsupported`.
        let err = resolve_rewriter_override(
            Some("native"),
            "sdxl/image",
            None,
            None,
            "a fox",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "sys",
            "usr",
            &profile,
            1024,
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "rewriter_unsupported");
    }

    #[test]
    fn unwrap_native_output_handles_pe_json_and_gemma_channels() {
        assert_eq!(
            unwrap_native_output(
                r#"{"expanded_caption":"A sunlit harbor","aspect_ratio":"16:9"}"#,
                NativeOutputUnwrap::JsonField(GENERIC_JSON_PROMPT_KEYS),
            ),
            "A sunlit harbor"
        );
        assert_eq!(
            unwrap_native_output(
                "```json\n{\"rewrited_prompt\":\"A misty forest\"}\n```",
                NativeOutputUnwrap::JsonField(GENERIC_JSON_PROMPT_KEYS),
            ),
            "A misty forest"
        );
        assert_eq!(
            unwrap_native_output(
                "<|channel>thought\nplan<channel|>Wide shot of a train moving left.",
                NativeOutputUnwrap::StripTagPairs {
                    open: "<|channel>",
                    close: "<channel|>",
                },
            ),
            "Wide shot of a train moving left."
        );

        // MiniMax-H3-Image PE JSON preserves `aspect_ratio` / `target_aspect_ratio`.
        let mm = unwrap_native_output_with_aspect(
            r#"{"expanded_caption":"A sunlit harbor","target_aspect_ratio":"16:9"}"#,
            NativeOutputUnwrap::JsonField(GENERIC_JSON_PROMPT_KEYS),
            &[],
        );
        assert_eq!(mm.text, "A sunlit harbor");
        assert_eq!(mm.aspect_ratio.as_deref(), Some("16:9"));

        // Qwen-Image 2.1 PE JSON: `wh_ratio`, `ratio_follow`, upstream typo `rewrited_prompt`,
        // trailing comma, stray quote in prose before JSON, and `wh_ratio` precedence.
        let qwen_wh = unwrap_native_output_with_aspect(
            "Here's a \"quote before JSON:\n{\"draft\": true}\n{\"rewritten_prompt\":\"A misty {forest} at dawn\",\"wh_ratio\":\" 3 : 4 \"}",
            NativeOutputUnwrap::QwenImage2Pe,
            &[],
        );
        assert_eq!(qwen_wh.text, "A misty {forest} at dawn");
        assert_eq!(qwen_wh.aspect_ratio.as_deref(), Some("3:4"));

        let qwen_follow = unwrap_native_output_with_aspect(
            "<think>planning edit</think>\n{\"rewrited_prompt\":\"Keep <image1> and change coat to crimson.\",\"ratio_follow\":\"<image2>\",}",
            NativeOutputUnwrap::QwenImage2Pe,
            &[Some((768, 1344)), Some((1344, 768))],
        );
        assert_eq!(qwen_follow.text, "Keep <image1> and change coat to crimson.");
        assert_eq!(qwen_follow.aspect_ratio.as_deref(), Some("7:4"));

        // Out-of-bounds `ratio_follow` yields None.
        let qwen_oob = unwrap_native_output_with_aspect(
            r#"{"rewritten_prompt":"Keep <image1>","ratio_follow":"<image3>"}"#,
            NativeOutputUnwrap::QwenImage2Pe,
            &[Some((768, 1344))],
        );
        assert_eq!(qwen_oob.aspect_ratio, None);

        // `wh_ratio` takes precedence over `ratio_follow`.
        let qwen_both = unwrap_native_output_with_aspect(
            r#"{"rewritten_prompt":"Wide shot","wh_ratio":"3:2","ratio_follow":"<image1>"}"#,
            NativeOutputUnwrap::QwenImage2Pe,
            &[Some((768, 1344))],
        );
        assert_eq!(qwen_both.aspect_ratio.as_deref(), Some("3:2"));

        // Unclosed `<think>` returns empty text so reasoning never leaks into the prompt.
        let qwen_unclosed = unwrap_native_output_with_aspect(
            "<think>still thinking {\"rewritten_prompt\":\"never finished\"}",
            NativeOutputUnwrap::QwenImage2Pe,
            &[],
        );
        assert!(qwen_unclosed.text.is_empty());

        // Ideogram 4.6 T2I (`aspect_ratio`) and I2I (`target_canvas`) preserve recommended ratio.
        let ideo_t2i = unwrap_native_output_with_aspect(
            r#"{"aspect_ratio":"2:3","high_level_description":"Poster"}"#,
            NativeOutputUnwrap::None,
            &[],
        );
        assert_eq!(ideo_t2i.aspect_ratio.as_deref(), Some("2:3"));
        let ideo_i2i = unwrap_native_output_with_aspect(
            r#"{"target_canvas":"16:9","instruction_caption":{"high_level_instruction":"Place hero"}}"#,
            NativeOutputUnwrap::None,
            &[],
        );
        assert_eq!(ideo_i2i.aspect_ratio.as_deref(), Some("16:9"));

        // Invalid or `"auto"` ratios are cleanly rejected.
        assert_eq!(normalize_recommended_aspect_ratio("auto"), None);
        assert_eq!(normalize_recommended_aspect_ratio("0:9"), None);
        assert_eq!(normalize_recommended_aspect_ratio("10:1"), None);
        assert_eq!(normalize_recommended_aspect_ratio("16:9."), Some("16:9".to_owned()));

        // HunyuanImage 3.0 official think/recaption resolves to `hunyuan-image-3/think` and
        // unwraps both JSON (`{"recaption": ..., "aspect_ratio": ...}`) and plain text outputs.
        let hy_profile = rewrite::profile_for("hunyuan-image-3/image", None, &[], false);
        let no_slots = BTreeMap::new();
        let hy_plan = resolve_rewriter_override(
            Some("native"),
            "hunyuan-image-3/image",
            None,
            None,
            "A paper boat in the rain",
            &[],
            &no_slots,
            0,
            &[],
            None,
            "sys",
            "usr",
            &hy_profile,
            1024,
            false,
        )
        .unwrap()
        .expect("hunyuan-image-3 must resolve native think/recaption plan");
        assert_eq!(hy_plan.target, "hunyuan-image-3/think");
        assert_eq!(hy_plan.rewriter_label, "HunyuanImage 3.0 Think");
        assert_eq!(hy_plan.checkpoint, "tencent/hunyuan-image-3-instruct-distil@0.1.1");
        let hy_out = unwrap_native_output_with_aspect(
            r#"{"recaption":"A folded white paper boat floating in a rain puddle","aspect_ratio":"16:9"}"#,
            hy_plan.unwrap_kind,
            &[],
        );
        assert_eq!(hy_out.text, "A folded white paper boat floating in a rain puddle");
        assert_eq!(hy_out.aspect_ratio.as_deref(), Some("16:9"));
    }
}
