use std::collections::BTreeMap;

use super::{CROP, CropInput, CropRect, ask, invalid, refused};
use cozy_plugin_spec::StagedMedia;
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::prelude::*;

pub(super) struct Views {
    pub words: Words,
    pub head: Image,
    pub wide: String,
    pub neutral: Option<Image>,
    pub smile: Option<Image>,
}

const ONE_PERSON: &str = "Use photos of the same person with one clear foreground subject in each. Crop group photos before adding them.";
const SELECT: &str = r#"Check every photo. Each must show one clear foreground person and all must show the same person. Ignore indistinct distant bystanders. If two people compete in a photo or identity is uncertain, set ambiguous to true. Otherwise choose the best clear face, the widest useful view for clothing and the clearest relaxed and smiling faces. Number photos from 1. Use 0 for missing expressions.
An artist then draws this person anew for a character sheet. Decide what on their head and face belongs to them. What they are known by or always wear stays, such as a covering worn for faith or everyday glasses. What is optional comes off, such as sunglasses, a cap, headphones or a mask. If you aren't sure, it stays.
taken_off: what comes off, in a few words, or empty. unseen: what it hides in every photo, such as "the hair" or "the eyes", or empty.
person: one or two sentences for the artist. The length, color and shape of the hair as far as a photo shows it, and what stays on the head and face. Name nothing else that is worn, and nothing that isn't there.
clothes: empty, unless the user asks for other clothes, another build, or to use only the face from the photo (ignoring its outfit); then one sentence describing the requested clothes and build, or simple neutral everyday clothes if none were specified."#;
const LOCATE: &str = r#"Count prominent foreground people. If there is one, give a tight rectangle around the head including hair and chin but not shoulders. Otherwise use [0,0,0,0] and other. Use coordinates from 0 to 1000 relative to image width and height. Report the visible expression as neutral, smile or other. Only JSON {"people":1,"head":[xmin,ymin,xmax,ymax],"expression":"smile"}."#;

/// What the drawings are told of the person, so that both sheets show the same: decided once from the photos and what somebody asked for (`cl-1811`).
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub(super) struct Words {
    pub(super) person: String,
    pub(super) clothes: String,
    pub(super) taken_off: String,
    pub(super) unseen: String,
}

impl Words {
    /// For a drawing from a photo. One from a drawing gets only `person`: what comes off is off there already, and named it could come back.
    pub(super) fn from_a_photo(&self) -> String {
        match self.taken_off.as_str() {
            "" => self.person.clone(),
            off => format!("{} Take off what is worn in the photo: {off}. Show the head and the whole face without it.", self.person),
        }
    }

    /// Only what somebody may want otherwise: that something came off, and what had to be guessed.
    pub(super) fn said(&self) -> Option<String> {
        let guess = if self.unseen.is_empty() { String::new() } else { format!(" No photo shows {}, so that's a guess.", self.unseen) };
        (!self.taken_off.is_empty()).then(|| format!("Taken off: {}.{guess}", self.taken_off))
    }
}

#[derive(Debug, Default, Clone, Deserialize)]
pub(super) struct Selection {
    pub(super) ambiguous: bool,
    pub(super) face: usize,
    pub(super) body: usize,
    pub(super) neutral: usize,
    pub(super) smile: usize,
    #[serde(flatten)]
    pub(super) words: Words,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct Head {
    pub(super) people: usize,
    pub(super) head: [f64; 4],
    pub(super) expression: String,
}

// The vision model also knows a generic bbox_2d dialect. Constrain decoding
// to the fields the caller consumes, including count and expression.
fn head_schema() -> Value {
    json!({
        "type":"object",
        "properties":{
            "people":{"type":"integer","minimum":0},
            "head":{"type":"array","items":{"type":"integer","minimum":0,"maximum":1000},"minItems":4,"maxItems":4},
            "expression":{"type":"string","enum":["neutral","smile","other"]}
        },
        "required":["people","head","expression"],"additionalProperties":false
    })
}

fn selection_schema(count: usize) -> Value {
    let index = json!({"type":"integer","minimum":0,"maximum":count});
    let words = json!({"type":"string"});
    json!({
        "type":"object",
        "properties":{
            "ambiguous":{"type":"boolean"},
            "face":index,"body":index,"neutral":index,"smile":index,
            "taken_off":words,"unseen":words,"person":words,"clothes":words
        },
        "required":["ambiguous","face","body","neutral","smile","taken_off","unseen","person","clothes"],"additionalProperties":false
    })
}

fn parse<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    serde_json::from_str(text)
        .map_err(|_| invalid("The vision model returned an incomplete photo analysis. Try again."))
}

/// Padding around the detected head bounding box as a fraction of its max side (`0.20` keeps
/// full hair silhouettes and ears unclipped for downstream facial-expression sheets, `cr-677`).
pub(super) const HEAD_CROP_PAD_RATIO: f64 = 0.20;
/// Hard minimum detected head width/height in pixels (`24 px` allows valid low-res full-body
/// reference photos while rejecting unreadable thumbnails, `cr-712`).
pub(super) const HEAD_CROP_MIN_PX: f64 = 24.0;
/// Soft warning threshold in pixels below which we advise adding a closer portrait (`cr-712`).
pub(super) const HEAD_CROP_WARN_PX: f64 = 48.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HeadCropSpec {
    pub(super) rect: CropRect,
    pub(super) low_res: bool,
}

pub(super) fn crop_spec_for_head(
    width: u32,
    height: u32,
    bounds: [f64; 4],
) -> Result<HeadCropSpec> {
    if width == 0 || height == 0 || !bounds.iter().all(|v| (0.0..=1000.0).contains(v)) {
        return Err(refused(ONE_PERSON));
    }
    let w = f64::from(width);
    let h = f64::from(height);
    let [left, top, right, bottom] = bounds;
    let (left, top, right, bottom) = (
        left * w / 1000.,
        top * h / 1000.,
        right * w / 1000.,
        bottom * h / 1000.,
    );
    let head_w = right - left;
    let head_h = bottom - top;
    if head_w < HEAD_CROP_MIN_PX || head_h < HEAD_CROP_MIN_PX {
        return Err(refused("No usable face crop. Add a closer portrait."));
    }
    let low_res = head_w < HEAD_CROP_WARN_PX || head_h < HEAD_CROP_WARN_PX;
    let pad = (head_w.max(head_h) * HEAD_CROP_PAD_RATIO).round();
    let mut x0 = (left.floor() - pad).max(0.0);
    let mut y0 = (top.floor() - pad).max(0.0);
    let mut x1 = (right.ceil() + pad).min(w);
    let mut y1 = (bottom.ceil() + pad).min(h);

    // Expand rectangular head boxes toward a centered 1:1 square within image bounds so
    // `expressions::portrait` receives square framing instead of stretched 2:3/3:4 crops (`cr-712`).
    let cur_w = x1 - x0;
    let cur_h = y1 - y0;
    let side = cur_w.max(cur_h);
    if cur_w < side {
        let target_w = side.min(w);
        let cx = (x0 + x1) * 0.5;
        let nx0 = (cx - target_w * 0.5).floor().clamp(0.0, w - target_w);
        x0 = nx0;
        x1 = nx0 + target_w;
    } else if cur_h < side {
        let target_h = side.min(h);
        let cy = (y0 + y1) * 0.5;
        let ny0 = (cy - target_h * 0.5).floor().clamp(0.0, h - target_h);
        y0 = ny0;
        y1 = ny0 + target_h;
    }

    let x = x0 as u32;
    let y = y0 as u32;
    Ok(HeadCropSpec {
        rect: CropRect {
            x,
            y,
            width: (x1 as u32).saturating_sub(x).max(1),
            height: (y1 as u32).saturating_sub(y).max(1),
        },
        low_res,
    })
}

#[cfg(test)]
pub(super) fn crop_rect_for_head(
    width: u32,
    height: u32,
    bounds: [f64; 4],
) -> Result<CropRect> {
    crop_spec_for_head(width, height, bounds).map(|spec| spec.rect)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SelectedViews<C> {
    pub(super) words: Words,
    pub(super) head: C,
    pub(super) body_index: usize,
    pub(super) neutral: Option<C>,
    pub(super) smile: Option<C>,
}

pub(super) trait PhotoSelectOps {
    type Crop: Clone;

    fn check_cancelled(&self) -> Result<()>;
    fn stage(&mut self, msg: &str);
    fn warn(&mut self, tag: &str, msg: String);
    fn photo_dims(&self, index: usize) -> (u32, u32);
    async fn choose(&mut self) -> Result<Selection>;
    async fn locate(&mut self, index: usize) -> Result<Head>;
    async fn crop(&mut self, index: usize, rect: CropRect) -> Result<Self::Crop>;
}

pub(super) async fn select_with<O: PhotoSelectOps>(
    ops: &mut O,
    count: usize,
) -> Result<SelectedViews<O::Crop>> {
    if count == 0 {
        return Err(refused(ONE_PERSON));
    }
    ops.stage("Checking the reference photos");
    let mut chosen = ops.choose().await?;
    if count == 1 {
        // Whether it shows one person is asked with the place of the head.
        chosen = Selection { ambiguous: false, face: 1, body: 1, neutral: 0, smile: 0, ..chosen };
    }
    if chosen.ambiguous
        || chosen.face == 0
        || chosen.body == 0
        || [chosen.body, chosen.face, chosen.neutral, chosen.smile]
            .iter()
            .any(|n| *n > count)
    {
        return Err(refused(ONE_PERSON));
    }

    let mut located_people: BTreeMap<usize, usize> = BTreeMap::new();
    let mut neutral: Option<O::Crop> = None;
    let mut smile: Option<O::Crop> = None;

    // 1. Mandatory primary face photo (`chosen.face`): locate + crop failures are fatal.
    ops.stage("Locating the face");
    let face_found = ops.locate(chosen.face).await?;
    located_people.insert(chosen.face, face_found.people);
    if face_found.people != 1 {
        return Err(refused(ONE_PERSON));
    }
    let (face_w, face_h) = ops.photo_dims(chosen.face);
    let face_spec = crop_spec_for_head(face_w, face_h, face_found.head)?;
    if face_spec.low_res {
        ops.warn(
            "low_res_face",
            "Detected face is small (< 48 px). Adding a closer portrait will improve likeness."
                .to_owned(),
        );
    }
    let head = ops.crop(chosen.face, face_spec.rect).await?;
    match face_found.expression.trim().to_ascii_lowercase().as_str() {
        "neutral" => neutral = Some(head.clone()),
        "smile" => smile = Some(head.clone()),
        _ => {}
    }

    // 2. Optional expression picks (`chosen.neutral`, `chosen.smile`): degrade gracefully with a
    //    warning instead of aborting the whole workflow (`cr-712`).
    let mut seen_expr: Vec<usize> = vec![chosen.face];
    for (face, index) in [("neutral", chosen.neutral), ("smiling", chosen.smile)] {
        if index == 0 || seen_expr.contains(&index) {
            continue;
        }
        seen_expr.push(index);
        let unused = format!("Photo {index} couldn't be used for the {face} face, so the main photo of the face was.");
        ops.stage("Locating the face");
        let found = match ops.locate(index).await {
            Ok(h) => h,
            Err(_) => {
                ops.check_cancelled()?;
                ops.warn("expression_photo", unused);
                continue;
            }
        };
        located_people.insert(index, found.people);
        if found.people != 1 {
            ops.warn(
                "expression_photo",
                format!("Photo {index} wasn't used for the {face} face, as it shows {} people.", found.people),
            );
            continue;
        }
        let (pw, ph) = ops.photo_dims(index);
        let spec = match crop_spec_for_head(pw, ph, found.head) {
            Ok(s) => s,
            Err(_) => {
                ops.warn("expression_photo", unused);
                continue;
            }
        };
        let crop = match ops.crop(index, spec.rect).await {
            Ok(c) => c,
            Err(_) => {
                ops.check_cancelled()?;
                ops.warn("expression_photo", unused);
                continue;
            }
        };
        // The sharpest head may show a different smile from the selected expression.
        // Prefer a confirmed expression pick over an incidental match.
        match found.expression.trim().to_ascii_lowercase().as_str() {
            "neutral" if index == chosen.neutral || neutral.is_none() => {
                neutral = Some(crop.clone())
            }
            "smile" if index == chosen.smile || smile.is_none() => smile = Some(crop.clone()),
            _ => {}
        }
    }

    // 3. Verify `chosen.body` contains a single foreground person when distinct from `chosen.face`,
    //    preventing group shots from entering `FRONT_VIEW` (`cr-712`). Wide clothing shots do not
    //    require a close-up head crop, only `people == 1`.
    if chosen.body != chosen.face {
        let body_people = match located_people.get(&chosen.body).copied() {
            Some(n) => n,
            None => {
                ops.stage("Checking the body reference photo");
                ops.locate(chosen.body).await?.people
            }
        };
        if body_people != 1 {
            return Err(refused(ONE_PERSON));
        }
    }

    Ok(SelectedViews {
        words: chosen.words,
        head,
        body_index: chosen.body,
        neutral,
        smile,
    })
}

struct RequestPhotoOps<'a, 'r> {
    req: &'a mut Request<'r>,
    sources: &'a [Image],
    instruction: &'a str,
}

impl PhotoSelectOps for RequestPhotoOps<'_, '_> {
    type Crop = Image;

    fn check_cancelled(&self) -> Result<()> {
        self.req.check_cancelled()
    }

    fn stage(&mut self, msg: &str) {
        self.req.stage(msg);
    }

    fn warn(&mut self, tag: &str, msg: String) {
        self.req.warn(tag, msg);
    }

    fn photo_dims(&self, index: usize) -> (u32, u32) {
        let photo = &self.sources[index - 1];
        (photo.width(), photo.height())
    }

    async fn choose(&mut self) -> Result<Selection> {
        let ids = self
            .sources
            .iter()
            .map(Image::staged_ref)
            .collect::<Vec<_>>();
        let question = match self.instruction {
            "" => SELECT.to_owned(),
            asked => format!(
                "{SELECT}\nThe user asks for this. It goes before all of the above, also for which photo to choose (set neutral or smile to 0 if a photo's eyewear, headwear or appearance conflicts with what the user asks), and what is to be seen of it belongs into person or clothes: {}",
                json!(asked)
            ),
        };
        let mut chosen: Selection = parse(&ask(self.req, &ids, &question, Some(selection_schema(ids.len()))).await?)?;
        for part in [&mut chosen.words.person, &mut chosen.words.clothes] {
            *part = part.trim().to_owned();
        }
        for part in [&mut chosen.words.taken_off, &mut chosen.words.unseen] {
            *part = part.trim().trim_end_matches('.').trim().to_owned();
        }
        if self.instruction.is_empty() {
            chosen.words.clothes.clear();
        }
        Ok(chosen)
    }

    async fn locate(&mut self, index: usize) -> Result<Head> {
        let photo = &self.sources[index - 1];
        parse(
            &ask(
                self.req,
                &[photo.staged_ref()],
                LOCATE,
                Some(head_schema()),
            )
            .await?,
        )
    }

    async fn crop(&mut self, index: usize, rect: CropRect) -> Result<Self::Crop> {
        let photo = &self.sources[index - 1];
        let region = CropInput {
            image: StagedMedia::new(photo.staged_ref()).map_err(invalid)?,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            side: None,
        };
        self.req.spawn(CROP, region).await
    }
}

pub(super) async fn select(req: &mut Request<'_>, count: usize, instruction: &str) -> Result<Views> {
    if count == 0 {
        return Err(refused(ONE_PERSON));
    }
    let sources = (0..count)
        .map(|i| req.staged_image(&format!("source-{i}")))
        .collect::<Result<Vec<_>>>()?;
    let mut ops = RequestPhotoOps {
        req,
        sources: &sources,
        instruction,
    };
    let selected = select_with(&mut ops, count).await?;
    Ok(Views {
        words: selected.words,
        head: selected.head,
        wide: sources[selected.body_index - 1].staged_ref(),
        neutral: selected.neutral,
        smile: selected.smile,
    })
}
