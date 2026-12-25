use super::{CROP, CropInput, ask, invalid};
use cozy_plugin_spec::StagedMedia;
use serde::Deserialize;
use strassen::prelude::*;

pub(super) struct Views {
    pub head: Image,
    pub wide: String,
    pub neutral: Option<Image>,
    pub smile: Option<Image>,
}

const ONE_PERSON: &str = "Use photos of the same person with one clear foreground subject in each. Crop group photos before adding them.";
const SELECT: &str = r#"Check every photo. Each must show one clear foreground person and all must show the same person. Ignore indistinct distant bystanders. If two people compete in a photo or identity is uncertain, set ambiguous to true. Otherwise choose the best clear face, the widest useful view for clothing and the clearest relaxed and smiling faces. Number photos from 1. Use 0 for missing expressions. Only JSON {"ambiguous":false,"face":1,"body":1,"neutral":0,"smile":1}."#;
const LOCATE: &str = r#"Count prominent foreground people. Only if there is one give a tight rectangle around the head including hair and chin but not shoulders. Use coordinates from 0 to 1000 relative to image width and height. Report the visible expression as neutral, smile or other. Only JSON {"people":1,"head":[xmin,ymin,xmax,ymax],"expression":"smile"}."#;

#[derive(Deserialize)]
struct Selection {
    ambiguous: bool,
    face: usize,
    body: usize,
    neutral: usize,
    smile: usize,
}

#[derive(Deserialize)]
struct Head {
    people: usize,
    head: Option<[f64; 4]>,
    expression: String,
}

// Some local vision models wrap a JSON response in a fence or one-element array.
fn parse<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    let text = text.trim();
    let json = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .unwrap_or(text);
    let mut reply =
        serde_json::from_str::<serde_json::Value>(json).map_err(|_| invalid(ONE_PERSON))?;
    if let Some(items) = reply.as_array_mut() {
        if items.len() != 1 {
            return Err(invalid(ONE_PERSON));
        }
        reply = items.remove(0);
    }
    serde_json::from_value(reply).map_err(|_| invalid(ONE_PERSON))
}

fn crop_box(source: &Image, bounds: [f64; 4]) -> Result<CropInput> {
    if !bounds.iter().all(|v| (0.0..=1000.0).contains(v)) {
        return Err(invalid(ONE_PERSON));
    }
    let w = f64::from(source.width());
    let h = f64::from(source.height());
    let [left, top, right, bottom] = bounds;
    let (left, top, right, bottom) = (
        left * w / 1000.,
        top * h / 1000.,
        right * w / 1000.,
        bottom * h / 1000.,
    );
    if right - left < 48. || bottom - top < 48. {
        return Err(invalid("No usable face crop. Add a closer portrait."));
    }
    let pad = ((right - left).max(bottom - top) * 0.12).round();
    let x = (left.floor() - pad).max(0.) as u32;
    let y = (top.floor() - pad).max(0.) as u32;
    Ok(CropInput {
        image: StagedMedia::new(source.staged_ref()).map_err(invalid)?,
        x,
        y,
        width: (right.ceil() + pad).min(w) as u32 - x,
        height: (bottom.ceil() + pad).min(h) as u32 - y,
    })
}

pub(super) async fn select(req: &mut Request<'_>, count: usize) -> Result<Views> {
    if count == 0 {
        return Err(invalid(ONE_PERSON));
    }
    let sources = (0..count)
        .map(|i| req.staged_image(&format!("source-{i}")))
        .collect::<Result<Vec<_>>>()?;
    let chosen = if count == 1 {
        Selection {
            ambiguous: false,
            face: 1,
            body: 1,
            neutral: 0,
            smile: 0,
        }
    } else {
        req.stage("Checking the reference photos");
        let ids = sources.iter().map(Image::staged_ref).collect::<Vec<_>>();
        parse(&ask(req, &ids, SELECT).await?)?
    };
    if chosen.ambiguous
        || chosen.face == 0
        || chosen.body == 0
        || [chosen.body, chosen.face, chosen.neutral, chosen.smile]
            .iter()
            .any(|n| *n > count)
    {
        return Err(invalid(ONE_PERSON));
    }
    let mut crops = vec![];
    let mut neutral = None;
    let mut smile = None;
    for index in [chosen.face, chosen.neutral, chosen.smile] {
        if index == 0 || crops.iter().any(|(seen, _)| *seen == index) {
            continue;
        }
        let photo = &sources[index - 1];
        req.stage("Locating the face");
        let found: Head = parse(&ask(req, &[photo.staged_ref()], LOCATE).await?)?;
        if found.people != 1 {
            return Err(invalid(ONE_PERSON));
        }
        let region = crop_box(photo, found.head.ok_or_else(|| invalid(ONE_PERSON))?)?;
        let crop = req.spawn(CROP, region).await?;
        // The sharpest head may show a different smile from the selected expression.
        // Prefer a confirmed expression pick over an incidental match.
        match found.expression.trim().to_ascii_lowercase().as_str() {
            "neutral" if index == chosen.neutral || neutral.is_none() => {
                neutral = Some(crop.clone())
            }
            "smile" if index == chosen.smile || smile.is_none() => smile = Some(crop.clone()),
            _ => {}
        }
        crops.push((index, crop));
    }
    Ok(Views {
        head: crops.remove(0).1,
        wide: sources[chosen.body - 1].staged_ref(),
        neutral,
        smile,
    })
}
