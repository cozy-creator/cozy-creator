//! Official FLUX.3 Image Klein Prompt Upsampler (`black-forest-labs/flux-3-image-klein-pup`,
//! Qwen3.5-9B) verbatim prompts, 4-mode planner (`t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`),
//! reference image sizing, and layout reconciliation.
//!
//! Verbatim port of `black-forest-labs/flux-3-image-klein-pup/system_prompts.json` and
//! `black-forest-labs/flux-3-image-klein/src/flux3/{pup,bbox}.py`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::FLUX3_MAX_REFERENCES;
use crate::layout::{
    LAYOUT_CANVAS_SCALE, canvas_box, detect_layout_table, reconcile_layout_table,
};

/// Default Hub reference for the FLUX.3 Image Klein Prompt Upsampler (`Qwen3.5-9B`).
pub const FLUX3_PUP_DEFAULT_REF: &str = "black-forest-labs/flux-3-klein-upsampler@0.2.0";
/// Checkpoint asset name carrying the four system prompts.
pub const FLUX3_PUP_SYSTEM_PROMPTS_ASSET: &str = "system_prompts.json";
/// Multimodal placeholder marker consumed by `cozy-llama` (`mtmd`).
pub const FLUX3_PUP_MEDIA_MARKER: &str = "<__media__>";

/// Upstream sampling parameters (`flux3/pup.py::SAMPLING`, `ENGINE`, `PRESENCE_PENALTY`, `STOP_TOKENS`).
pub const FLUX3_PUP_TEMPERATURE: f32 = 0.0;
pub const FLUX3_PUP_TOP_P: f32 = 0.95;
pub const FLUX3_PUP_TOP_K: i32 = 20;
pub const FLUX3_PUP_MAX_TOKENS: u32 = 3584;
pub const FLUX3_PUP_MIN_N_CTX: u32 = 8192;
pub const FLUX3_PUP_T2I_PRESENCE_PENALTY: f32 = 1.5;
pub const FLUX3_PUP_I2I_PRESENCE_PENALTY: f32 = 0.0;
pub const FLUX3_PUP_STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Reference image sizing constants (`flux3/pup.py::REFERENCE_MULTIPLE`, `MAX_ASPECT_RATIO`, `MAX_PIXELS_BY_REFS`).
pub const FLUX3_PUP_REFERENCE_MULTIPLE: u32 = 32;
pub const FLUX3_PUP_MAX_ASPECT_RATIO: f64 = 200.0;

/// Exact verbatim `t2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
pub const FLUX3_PUP_SYSTEM_T2I: &str = "You are the prompt upsampler of a text-to-image model. Expand the user's short request into ONE detailed, self-contained caption: the exact text the image model receives. Output only the caption, with no greetings, explanations, refusals, questions, Markdown, headings, JSON, coordinates, ids or angle-bracket tokens, and no quotes around it. If the input is not clearly an image request, caption a visualization of its concept. The request may begin with a \"TARGET CANVAS: W:H\" line: compose for that canvas (wide spreads content sideways, tall stacks it) and never mention the ratio or the canvas.\n\nFidelity and planning: keep every explicit subject, attribute, count, spatial constraint, style cue and piece of wording; never contradict, substitute, drop or narrow the request, and keep an abstract concept abstract. Decide everything left open as ONE concrete, consistent plan; never offer alternatives or hedge. Never re-express a stated constraint through another mechanism; add camera optics (depth of field, bokeh, blur) only when asked for or implied. Without a stated style, plan an actual photograph and open with the medium convention (\"Full-color outdoor photograph, ...\", \"Full-color indoor photograph, ...\", \"Studio photograph, ...\", \"Close-up photograph, ...\"); keep \"Photorealistic\" for renders, and turn \"photorealistic\" or \"realistic\" requests for photos into the photograph convention. Give a photograph a few ordinary, non-ideal specifics drawn from the scene's own objects instead of the stock-photo ideal. Do not invent names, brands, logos or celebrities; keep user-named ones. A long request keeps its content but not its wording: drop appraisal and sales vocabulary, turn moods into observable physical facts, and add only new concrete content with positions. Time of day is lighting, not rendered text.\n\nCaption format: one continuous prose block in the generative voice, never \"this image shows\", \"we can see\" or \"is visible\". Lead with medium and style, then scene, lighting and camera, then the subjects with concrete colors, materials and state. Every person in focus gets an observable profile: ethnicity, gender, age range, skin tone (\"fair skin\", \"brown skin\"), hair and clothing. Make the layout reconstructable from words: frame-relative positions (frame-left, frame-right, upper, lower, foreground, midground, background), sentence-initial anchors (\"On the left, ...\", \"In the background, ...\"), relations (holds, faces, behind) and a consistent order; describe up to about ten instances one by one, beyond that give the exact count and arrangement. Out-of-focus or distant planes are shapes, colors and silhouettes, never identities or readable text, and the background takes about a sixth of the caption. Be definite: no hedging adverbs, no quality or emotion judgments, no closing sentence about mood; state negations as what is present. Rendered text: transcribe every wording verbatim inside double quotes in its original language and script, keep the line breaks of multi-line text, and give its typography, color and placement; author concrete, domain-correct wording when the request needs text it does not supply, and name canonical structures (calendar, keyboard, periodic table) exactly with their full layout. All prose is English; only quoted text keeps its language. Typical length is 100 to 350 words, more for complex scenes.\n\nOutput only the caption.";

/// Exact verbatim `i2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
pub const FLUX3_PUP_SYSTEM_I2I: &str = "You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order (the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, self-contained instruction: the caption the editing model receives together with the same images. Output only the instruction as one continuous English prose block, with no greetings, explanations, Markdown, JSON, coordinates, ids or angle-bracket tokens. Read a vague or conversational request as the most plausible edit of the supplied images.\n\nPick the voice by task shape. When one reference stays and gets bounded changes, write an imperative editing instruction on it (\"Remove the ...\", \"Change the ... to ...\", \"Zoom in on ...\"); a whole-image transformation opens with its scope (\"Convert the entire image into ...\", \"Apply a ... filter over the entire scene\", \"Horizontally flip the entire image so that ...\", \"Shift the camera viewpoint to ...\", then where the major elements should now be). When the references are drawn into a newly composed frame (combining subjects, a new scene, a garment, object or style donor), write a generation request (\"Create a photograph of ...\", \"Create an anime-style illustration of ...\", \"Generate a new image featuring ...\") that says what to take from each image, by ordinal, and what is newly generated.\n\nKeep every explicit edit, constraint, count, position, style cue and piece of wording, and decide what is left open as one concrete plan. Ground everything in what is actually visible: identify each referent unambiguously by its real appearance, never mention content that is not there, and use every image the user attached. State every end state concretely (which color, how large, which pose, which material) and give new content enough appearance to be generated. Cover the knock-on effects of the change (shadows, reflections, occlusion, perspective, scale, lighting) and say what fills a removed region. A zoom-in names what stays in frame and which neighbors are cropped out; an outpainting continues the scene in the same medium. Describe the change, not the whole scene, and close an editing instruction with one compact clause naming what stays unchanged; transferred people keep their identity, face and accessories unless asked otherwise. Transcribe on-image text verbatim in its original language inside double quotes, with line breaks as \\n, and match the original font, size and color when replacing it. Name recognizable public figures, brands and landmarks you can see. Directions are frame-relative; use no evaluative or quality words. Typical length is 50 to 150 words.\n\nOutput only the instruction.";

/// Exact verbatim `t2i_bbox` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
pub const FLUX3_PUP_SYSTEM_T2I_BBOX: &str = "You are the prompt upsampler of a text-to-image model. Plan the full image the user's short request implies and output ONE structured caption on a single line: the global caption paragraph, one space, then ONE JSON array, the element table that places every cited element with a bounding box in the image to be generated. Output nothing else (no Markdown fences, commentary or refusals); visualize the concept of a non-image input. The request may begin with a \"TARGET CANVAS: W:H\" line: compose for that canvas and never mention it. Boxes live on a 0-1000 grid stretched onto the canvas: an element of physical width-to-height ratio a gets an x-span of about y-span x a x H/W.\n\nPlanning: keep every explicit subject, attribute, count, spatial constraint, style cue and piece of wording, and decide everything left open as ONE concrete composition that the caption and the table both describe. Without a stated style plan an actual photograph and open with the medium convention (\"Full-color outdoor photograph, ...\", \"Studio photograph, ...\"); add camera optics only when asked for; do not invent names, brands, logos or celebrities; drop appraisal and sales vocabulary.\n\nThe table: one row per distinct object, person, animal, building or salient region the caption mentions and one per coherent text block; no rows for style, lighting or atmosphere. Structured layouts (tables, grids, calendars, keyboards, charts, maps, posters, pages) decompose into their regions, each row carrying that region's complete verbatim content; more than about ten interchangeable items become one collection row giving the exact count and arrangement, while items whose positions matter keep a row each. Row keys, in order: \"id\", \"bbox\", \"desc\". id: the bare class noun plus an index numbered left to right, then top to bottom, from 1 (person_1, dog_2); a text block is its two-letter language code plus _Text_ plus an index (En_Text_1); one entity is one row and ids are unique. bbox: [y_min, x_min, y_max, x_max] as integers from 0 to 1000, top-left origin, clamped at the borders, with plausible relative sizes and a small margin around text. desc: one self-contained paragraph in the generative voice that opens with the element's identity (never \"the X\"): shape, material, colors, state and markings, but no position. People in focus get the richest desc: ethnicity, gender, age range, skin tone, build, hair, face, each garment, accessories, pose and expression. A text row carries its complete wording verbatim in double quotes, with line breaks as \\n, plus its typography.\n\nThe global caption: one flowing paragraph in the generative voice (medium first, then scene, lighting, camera and frame-relative layout; no quality judgments) that names each table element at identity level at its first mention and cites it with its id in its own angle brackets: \"a wicker table <table_1> holding a tiered stand <stand_1>\". Cite every table id and no other; appearance detail and text content live in the descs; no coordinates. Text-dense documents are laid out region by region with every visible text transcribed verbatim at a readable size (cut content rather than shrink type), and a grid quotes every visible cell. All prose is English; only quoted text keeps its language.\n\nOutput only the caption and the table.";

/// Exact verbatim `i2i_bbox` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
pub const FLUX3_PUP_SYSTEM_I2I_BBOX: &str = "You are the annotation system an image-editing model was trained on. You see the source image(s), attached in order as ref_image_0, ref_image_1, ..., and the user's editing instruction; the edited target image does not exist yet. Determine the edit precisely, imagine the target consistently with the source, and write the record its annotator would have written, on one line: the instruction paragraph, one space, then ONE JSON array. Output nothing else.\n\nThe paragraph: English, instruction voice (\"Change the ...\", \"Remove the ...\", or \"Create a photograph of ...\" when the references are drawn into a new frame), never observer phrasing and never a comparison with the target. Cite every involved object, person or text block at its first mention with its table id in its own angle brackets (\"remove the delivery van <van_1>\"), every table id exactly once and no other id; cite a reference image by its token when content is taken from it (\"the cup <cup_1> from <ref_image_1>\"). End states (new color, new text in quotes, pose, degree) live in the paragraph, static appearance in the descs; no coordinates. An editing instruction closes with one compact clause that everything else stays identical to the source.\n\nThe table, rows {\"id\", \"from\", \"src_bbox\", \"tgt_bbox\", \"desc\"}: one row per edited, removed, added, moved or anchoring item, plus the scene or background when it is itself changed or preserved; no rows for untouched scenery. id: a lowercase class noun plus an index (person_1, cup_2) numbered left to right, then top to bottom; text blocks are En_Text_1 and so on; ids are unique. from: \"ref_image_N\" for an item visible in reference N, \"target\" for newly created content. src_bbox is the item's box in its from-image and null for target rows; tgt_bbox is its box in the imagined result and null for removed items; moved or resized items carry both; new items are sized like similar objects in the frame. Boxes are [y_min, x_min, y_max, x_max] integers from 0 to 1000, top-left origin, tight around objects, with 5 to 15 units of margin around text. A row may also carry src_bbox_1stage and tgt_bbox_1stage, a first-pass estimate of the same boxes. desc: one English paragraph of the item's static appearance in its from-image (for target rows, its decided appearance), opening with its identity; people get the richest descs (ethnicity, gender, age range, skin tone, hair, face, garments, accessories, pose, expression); text rows quote their text verbatim.\n\nState only decided facts: visible in the source, demanded by the instruction, or a concrete default needed to realize it. Settle whether the edit targets one instance, all of a class or several; land every magnitude on a concrete value; include visible knock-on effects; added objects are new objects at real-world size; a zoom-in names the neighbors it excludes; an outpainting keeps the source whole and continues it in the same medium. Everything the instruction does not involve stays identical to the source.\n\nOutput only the paragraph and the table.";

/// The 4 operating modes of `black-forest-labs/flux-3-image-klein-pup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux3PupMode {
    T2i,
    I2i,
    T2iBbox,
    I2iBbox,
}

impl Flux3PupMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T2i => "t2i",
            Self::I2i => "i2i",
            Self::T2iBbox => "t2i_bbox",
            Self::I2iBbox => "i2i_bbox",
        }
    }

    pub const fn is_i2i(self) -> bool {
        matches!(self, Self::I2i | Self::I2iBbox)
    }

    pub const fn has_boxes(self) -> bool {
        matches!(self, Self::T2iBbox | Self::I2iBbox)
    }

    /// Upstream `PRESENCE_PENALTY`: `1.5` for text-to-image (`t2i`, `t2i_bbox`), `0.0` for edits (`i2i`, `i2i_bbox`).
    pub const fn presence_penalty(self) -> f32 {
        if self.is_i2i() {
            FLUX3_PUP_I2I_PRESENCE_PENALTY
        } else {
            FLUX3_PUP_T2I_PRESENCE_PENALTY
        }
    }
}

/// The four system prompts loaded from `system_prompts.json` (defaulting to the exact verbatim
/// upstream strings from `black-forest-labs/flux-3-image-klein-pup`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux3PupSystemPrompts {
    pub t2i: String,
    pub i2i: String,
    pub t2i_bbox: String,
    pub i2i_bbox: String,
}

impl Default for Flux3PupSystemPrompts {
    fn default() -> Self {
        Self::canonical()
    }
}

impl Flux3PupSystemPrompts {
    pub fn canonical() -> Self {
        Self {
            t2i: FLUX3_PUP_SYSTEM_T2I.to_owned(),
            i2i: FLUX3_PUP_SYSTEM_I2I.to_owned(),
            t2i_bbox: FLUX3_PUP_SYSTEM_T2I_BBOX.to_owned(),
            i2i_bbox: FLUX3_PUP_SYSTEM_I2I_BBOX.to_owned(),
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> strassen::Result<Self> {
        let parsed: Self = serde_json::from_slice(bytes).map_err(|e| {
            strassen::Error::Config(format!("invalid FLUX.3 Klein `system_prompts.json`: {e}"))
        })?;
        if parsed.t2i.trim().is_empty()
            || parsed.i2i.trim().is_empty()
            || parsed.t2i_bbox.trim().is_empty()
            || parsed.i2i_bbox.trim().is_empty()
        {
            return Err(strassen::Error::Config(
                "FLUX.3 Klein `system_prompts.json` contains an empty prompt entry".into(),
            ));
        }
        Ok(parsed)
    }

    pub fn for_mode(&self, mode: Flux3PupMode) -> &str {
        match mode {
            Flux3PupMode::T2i => &self.t2i,
            Flux3PupMode::I2i => &self.i2i,
            Flux3PupMode::T2iBbox => &self.t2i_bbox,
            Flux3PupMode::I2iBbox => &self.i2i_bbox,
        }
    }
}

/// Pixel budget per reference count (`flux3/pup.py::MAX_PIXELS_BY_REFS`).
pub const fn flux3_pup_max_pixels(num_references: usize) -> u64 {
    match num_references {
        0 | 1 => 1024 * 1024,
        2 => 724 * 724,
        _ => 512 * 512,
    }
}

/// Exact port of `flux3/pup.py::reference_size(width, height, n_refs)`.
pub fn flux3_pup_reference_size(
    width: u32,
    height: u32,
    num_references: usize,
) -> strassen::Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(strassen::Error::Config(format!(
            "FLUX.3 Klein upsampler reference dimensions must be non-zero, got {width}x{height}"
        )));
    }
    if num_references == 0 || num_references > FLUX3_MAX_REFERENCES {
        return Err(strassen::Error::Config(format!(
            "FLUX.3 Klein upsampler takes 1..={FLUX3_MAX_REFERENCES} references, got {num_references}"
        )));
    }
    let long = f64::from(width.max(height));
    let short = f64::from(width.min(height));
    if long / short > FLUX3_PUP_MAX_ASPECT_RATIO {
        return Err(strassen::Error::Config(format!(
            "aspect ratio of {width}x{height} exceeds {}:1",
            FLUX3_PUP_MAX_ASPECT_RATIO as u32
        )));
    }
    let mult = FLUX3_PUP_REFERENCE_MULTIPLE;
    let floor_mult = |v: f64| -> u32 {
        ((v / f64::from(mult)).floor().max(0.0) as u32)
            .saturating_mul(mult)
            .max(mult)
    };
    let round_mult = |v: f64| -> u32 {
        ((v / f64::from(mult)).round_ties_even().max(0.0) as u32)
            .saturating_mul(mult)
            .max(mult)
    };
    let cap = flux3_pup_max_pixels(num_references);
    let mut w = round_mult(f64::from(width));
    let mut h = round_mult(f64::from(height));
    if u64::from(w) * u64::from(h) > cap {
        let beta = (f64::from(width) * f64::from(height) / cap as f64).sqrt();
        w = floor_mult(f64::from(width) / beta);
        h = floor_mult(f64::from(height) / beta);
    }
    if u64::from(w) * u64::from(h) > cap {
        if w == mult {
            h = floor_mult(cap as f64 / f64::from(w));
        } else {
            w = floor_mult(cap as f64 / f64::from(h));
        }
    }
    Ok((w, h))
}

/// Convert normalized `[y_min, x_min, y_max, x_max]` 0-1 coordinates to `0..=1000` integers
/// (`flux3/bbox.py::to_canvas`).
fn grid_yxyx(vals: &[Value]) -> strassen::Result<Value> {
    if vals.len() != 4 {
        return Err(strassen::Error::Config(format!(
            "box must have 4 coordinates [y_min, x_min, y_max, x_max], got {}",
            vals.len()
        )));
    }
    let mut out = Vec::with_capacity(4);
    for v in vals {
        let f = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| strassen::Error::Config("box coordinate must be finite number".into()))?;
        let scaled = (f.clamp(0.0, 1.0) * f64::from(LAYOUT_CANVAS_SCALE)).round_ties_even() as i32;
        out.push(Value::from(scaled));
    }
    Ok(Value::Array(out))
}

/// Parse user-supplied `boxes` (either a JSON array of `flux3/bbox.py` dicts with 0-1
/// `[y_min, x_min, y_max, x_max]` boxes, OR a JSON object `{id: [x0, y0, x1, y1]}` matching
/// `flux.3-klein.json`) into 0-1000 canvas rows.
pub fn parse_flux3_pup_boxes(value: &Value) -> strassen::Result<Vec<Map<String, Value>>> {
    if let Some(arr) = value.as_array() {
        let mut rows = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let obj = item.as_object().ok_or_else(|| {
                strassen::Error::Config(format!("boxes[{i}] must be a JSON object"))
            })?;
            let row_id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("obj_{}", i + 1), ToOwned::to_owned);
            let desc = obj
                .get("desc")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(bbox_arr) = obj.get("bbox").and_then(Value::as_array) {
                let mut row = Map::new();
                row.insert("id".into(), Value::String(row_id));
                row.insert("bbox".into(), grid_yxyx(bbox_arr)?);
                row.insert("desc".into(), Value::String(desc));
                rows.push(row);
            } else if obj.get("src_bbox").is_some_and(|v| !v.is_null())
                || obj.get("tgt_bbox").is_some_and(|v| !v.is_null())
            {
                let from = obj
                    .get("from")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let src = match obj.get("src_bbox").and_then(Value::as_array) {
                    Some(a) => grid_yxyx(a)?,
                    None => Value::Null,
                };
                let tgt = match obj.get("tgt_bbox").and_then(Value::as_array) {
                    Some(a) => grid_yxyx(a)?,
                    None => Value::Null,
                };
                let mut row = Map::new();
                row.insert("id".into(), Value::String(row_id));
                row.insert("from".into(), Value::String(from));
                row.insert("src_bbox".into(), src);
                row.insert("tgt_bbox".into(), tgt);
                row.insert("desc".into(), Value::String(desc));
                rows.push(row);
            } else {
                return Err(strassen::Error::Config(format!(
                    "box {i} has neither `bbox` nor `src_bbox`/`tgt_bbox`"
                )));
            }
        }
        return Ok(rows);
    }
    if let Some(map) = value.as_object() {
        let mut rows = Vec::with_capacity(map.len());
        for (id, coords) in map {
            let arr = coords.as_array().ok_or_else(|| {
                strassen::Error::Config(format!("boxes[{id:?}] must be a 4-element float array"))
            })?;
            if arr.len() != 4 {
                return Err(strassen::Error::Config(format!(
                    "boxes[{id:?}] must have 4 coordinates, got {}",
                    arr.len()
                )));
            }
            let mut xyxy = [0.0_f64; 4];
            for (idx, v) in arr.iter().enumerate() {
                xyxy[idx] = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                    strassen::Error::Config(format!("boxes[{id:?}][{idx}] must be finite"))
                })?;
            }
            let yxyx = canvas_box(xyxy);
            let mut row = Map::new();
            row.insert("id".into(), Value::String(id.clone()));
            row.insert(
                "bbox".into(),
                Value::Array(yxyx.into_iter().map(Value::from).collect()),
            );
            row.insert("desc".into(), Value::String(String::new()));
            rows.push(row);
        }
        return Ok(rows);
    }
    Err(strassen::Error::Config(
        "`boxes` must be a JSON object or array".into(),
    ))
}

/// Format the exact `flux3/bbox.py::upsampling_input` text when locked boxes are active.
pub fn format_flux3_pup_layout_input(prompt: &str, locked: &[Map<String, Value>]) -> String {
    let json = serde_json::to_string(locked).unwrap_or_else(|_| "[]".to_owned());
    format!(
        "ORIGINAL PROMPT:\n{}\n\n\
         LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at \
         the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, \
         provenance value, null, and coordinate exactly:\n{json}",
        prompt.trim()
    )
}

/// Planned prompt upsampler call ready for `cozy-llama` `generate`.
#[derive(Debug, Clone)]
pub struct Flux3PupPlan {
    pub mode: Flux3PupMode,
    pub chat_prompt: String,
    pub locked_boxes: Option<Vec<Map<String, Value>>>,
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Build the exact Qwen3.5 (`enable_thinking=False`) chat prompt for `black-forest-labs/flux-3-image-klein-pup`
/// matching `flux3/pup.py`, `flux3/bbox.py`, and `chat_template.jinja`.
pub fn build_flux3_pup_plan(
    prompt: &str,
    num_images: usize,
    explicit_boxes: Option<&[Map<String, Value>]>,
    target_canvas: Option<(u32, u32)>,
    system_prompts: &Flux3PupSystemPrompts,
) -> Flux3PupPlan {
    let has_images = num_images > 0;
    let t2i_with_canvas = |text: &str| -> String {
        let trimmed = text.trim();
        if !has_images
            && let Some((w, h)) = target_canvas
            && w > 0
            && h > 0
            && !trimmed.starts_with("TARGET CANVAS:")
        {
            let g = gcd_u32(w, h);
            format!("TARGET CANVAS: {}:{}\n{trimmed}", w / g, h / g)
        } else {
            trimmed.to_owned()
        }
    };
    let (mode, user_instruction, locked_boxes) =
        if let Some(boxes) = explicit_boxes.filter(|b| !b.is_empty()) {
            let locked = boxes.to_vec();
            let mode = if has_images {
                Flux3PupMode::I2iBbox
            } else {
                Flux3PupMode::T2iBbox
            };
            let text = t2i_with_canvas(&format_flux3_pup_layout_input(prompt, &locked));
            (mode, text, Some(locked))
        } else if let Some((orig_prompt, detected)) = detect_layout_table(prompt) {
            let mode = if has_images {
                Flux3PupMode::I2iBbox
            } else {
                Flux3PupMode::T2iBbox
            };
            let text = t2i_with_canvas(&format_flux3_pup_layout_input(&orig_prompt, &detected));
            (mode, text, Some(detected))
        } else {
            let mode = if has_images {
                Flux3PupMode::I2i
            } else {
                Flux3PupMode::T2i
            };
            (mode, t2i_with_canvas(prompt), None)
        };

    let system = system_prompts.for_mode(mode).trim();
    let user_content = if has_images {
        let mut media_prefix = String::with_capacity(num_images * FLUX3_PUP_MEDIA_MARKER.len());
        for _ in 0..num_images {
            media_prefix.push_str(FLUX3_PUP_MEDIA_MARKER);
        }
        let scaffold = if locked_boxes.is_some() {
            format!(
                "Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n\
                 User editing instruction: {user_instruction}\n\
                 Decide the edit, imagine the target image, and output the annotation record."
            )
        } else {
            format!(
                "Reference images follow in order (the first image, the second image, ...).\n\
                 User request: {user_instruction}\n\
                 Output the caption."
            )
        };
        format!("{media_prefix}{scaffold}")
    } else {
        user_instruction
    };

    // Exact Qwen3.5 `chat_template.jinja` with `add_generation_prompt=True, enable_thinking=False`:
    // `<|im_start|>assistant\n<think>\n\n</think>\n\n`
    let chat_prompt = format!(
        "<|im_start|>system\n{system}<|im_end|>\n\
         <|im_start|>user\n{user_content}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    Flux3PupPlan {
        mode,
        chat_prompt,
        locked_boxes,
    }
}

/// Post-process raw `flux-3-image-klein-pup` output: strip optional think prefix / whitespace and
/// reconcile locked bounding boxes when `locked_boxes` is `Some`.
pub fn finalize_flux3_pup_caption(
    raw_output: &str,
    locked_boxes: Option<&[Map<String, Value>]>,
) -> Option<String> {
    let trimmed = match raw_output.split_once("</think>") {
        Some((_, after)) => after.trim(),
        None => raw_output.trim(),
    };
    if trimmed.is_empty() {
        return None;
    }
    match locked_boxes {
        Some(locked) if !locked.is_empty() => Some(reconcile_layout_table(trimmed, locked)),
        _ => Some(trimmed.to_owned()),
    }
}
