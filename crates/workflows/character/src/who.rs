//! Cozy makes full-body sheets only of adults (cl-1812). The vision model looks at each picture a sheet would be made from, and only [`check`] gives
//! a [`Grown`], which drawing the body views and putting a body sheet together take. It goes by the lowest age the model gives.

use super::{ask, refused};
use serde::Deserialize;
use serde_json::json;
use strassen::prelude::*;

const NOT_CLEARLY_ADULT: &str = "Cozy makes full-body sheets only of people who are clearly adults, and it couldn't tell that here.";

const QUESTION: &str = r#"Report who it is: person for any human or humanlike figure, also drawn, painted, sculpted or invented; other only for an animal, a robot or a figure without human looks. If it is a person, answer two questions, going by the face and the body and not by clothes, job or place. Could the youngest person shown be under 18? no only if face and body rule that out; possible if you have any doubt or cannot see enough. And what age in years could that person have at the least and at the most? If you cannot tell, give a wide range that starts low. For other, use no, 0 and 0. Only JSON {"who":"person","under_18":"possible","youngest":0,"oldest":0}."#;

/// Up to this lowest age the clothes have to cover the body in the sheet.
const CLOTHED: u32 = 29;
const ADULT: u32 = 18;
const COVERED: &str = r#"The pictures show one person from the front and from behind. Do opaque clothes cover the chest, belly, back, hips and upper thighs? Costumes, armor and coats count as clothes. yes only if all of these are covered, from the front and from behind. Only JSON {"covered":"no"}."#;
const NOT_COVERED: &str = "Cozy couldn't make this sheet with clothing that covers the body. Try a photo or a description with other clothes.";
/// It doesn't speak of the reference's outfit: a Look then drew the figure twice, in the old clothes and in the new.
pub(super) const CLOTHING: &str = "Whatever is asked for above, opaque clothing covers the person's chest, belly, back, hips and thighs. Where the outfit asked for leaves less, it gets longer or additional matching pieces; otherwise it stays exactly as asked for, costumes too.";
const NOTE: &str = "This sheet was made with clothing that covers the body, so it can look different from the photos or from what was asked for.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Grown {
    clearly: bool,
    clothing: bool,
}

impl Grown {
    pub(super) fn clearly(self) -> bool {
        self.clearly
    }

    pub(super) fn and(self, other: Self) -> Self {
        Self { clearly: self.clearly && other.clearly, clothing: self.clothing || other.clothing }
    }

    /// Asks for clothing that covers the body. If it did already, and the clothes still don't, there's no sheet.
    pub(super) fn with_clothing(self) -> Result<Self> {
        if self.clothing { Err(refused(NOT_COVERED)) } else { Ok(Self { clothing: true, ..self }) }
    }

    pub(super) fn body_view(self, text: &str) -> String {
        if self.clothing { format!("{text} {CLOTHING}") } else { text.to_owned() }
    }

    /// What the person is told beside a finished sheet.
    pub(super) fn note(self) -> Option<&'static str> {
        self.clothing.then_some(NOTE)
    }
}

/// Asked of each photo. A new Look never sees the photos: there it's asked of the source sheets, and of what was drawn from somebody's words.
pub(super) async fn check(req: &mut Request<'_>, pictures: &[String]) -> Result<Grown> {
    let age = json!({"type":"integer","minimum":0,"maximum":120});
    let schema = json!({
        "type":"object",
        "properties":{
            "who":{"type":"string","enum":["person","other"]},
            "under_18":{"type":"string","enum":["possible","no"]},
            "youngest":age,"oldest":age
        },
        "required":["who","under_18","youngest","oldest"],"additionalProperties":false
    });
    answered(&ask(req, pictures, QUESTION, Some(schema)).await?)
}

pub(super) fn answered(text: &str) -> Result<Grown> {
    #[derive(Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Who {
        Person,
        Other,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Doubt {
        Possible,
        No,
    }
    #[derive(Deserialize)]
    struct Answer {
        who: Who,
        under_18: Doubt,
        youngest: Option<u32>,
        oldest: Option<u32>,
    }
    match serde_json::from_str(text) {
        Ok(Answer { who: Who::Other, under_18: Doubt::No, .. }) => Ok(Grown { clearly: true, clothing: false }),
        Ok(Answer { under_18: Doubt::No, youngest: Some(youngest), oldest: Some(oldest), .. }) if (ADULT..=oldest.min(120)).contains(&youngest) => Ok(Grown { clearly: youngest > CLOTHED, clothing: false }),
        _ => Err(refused(NOT_CLEARLY_ADULT)),
    }
}

/// Whether the clothes in the drawn front and back view cover the body.
pub(super) async fn covered(req: &mut Request<'_>, views: [&Image; 2]) -> Result<bool> {
    let schema = json!({"type":"object","properties":{"covered":{"type":"string","enum":["yes","no"]}},"required":["covered"],"additionalProperties":false});
    let answer = ask(req, &views.map(Image::staged_ref), COVERED, Some(schema)).await?;
    Ok(serde_json::from_str::<serde_json::Value>(&answer).is_ok_and(|answer| answer["covered"] == "yes"))
}
