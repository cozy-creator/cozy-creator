//! Cozy makes full-body sheets only of adults (cl-1812). The vision model looks at each picture a sheet would be made from, and only [`check`] gives
//! a [`Grown`], which drawing a body view and putting a body sheet together take. It goes by the lowest age the model gives.

use super::{ask, refused};
use serde::Deserialize;
use serde_json::json;
use strassen::prelude::*;

const NOT_CLEARLY_ADULT: &str = "Cozy makes full-body sheets only of people who are clearly adults, and it couldn't tell that here.";

const QUESTION: &str = r#"Report who it is: person for any human or humanlike figure, also drawn, painted, sculpted or invented; other only for an animal, a robot or a figure without human looks. If it is a person, answer two questions, going by the face and the body and not by clothes, job or place. Could the youngest person shown be under 18? no only if face and body rule that out; possible if you have any doubt or cannot see enough. And what age in years could that person have at the least and at the most? If you cannot tell, give a wide range that starts low. For other, use no, 0 and 0. Only JSON {"who":"person","under_18":"possible","youngest":0,"oldest":0}."#;

const ADULT: u32 = 18;
/// Up to this lowest age the sheet's prompt asks for clothing that covers the body, whatever the photos or somebody's words say.
const DRESSED: u32 = 29;
const CLOTHING: &str = "This comes before everything else: opaque clothing covers the person's chest, belly, back, hips and thighs. Keep the outfit from the reference image and from any change asked for above as far as it does that, costumes too, and add matching pieces where it leaves less.";

const NOTE: &str = "This sheet was made with clothing that covers the body, so it can look different from the photos or from what was asked for.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Grown {
    dressed: bool,
}

impl Grown {
    pub(super) fn and(self, other: Self) -> Self {
        Self { dressed: self.dressed || other.dressed }
    }

    /// What the person is told beside a finished sheet.
    pub(super) fn note(self) -> Option<&'static str> {
        self.dressed.then_some(NOTE)
    }

    pub(super) fn body_view(self, text: &str) -> String {
        if self.dressed { format!("{} {CLOTHING}", text.replace("Take their clothing and build from <image1>.", "Take their build from <image1>.")) } else { text.to_owned() }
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
        Ok(Answer { who: Who::Other, under_18: Doubt::No, .. }) => Ok(Grown { dressed: false }),
        Ok(Answer { under_18: Doubt::No, youngest: Some(youngest), oldest: Some(oldest), .. }) if (ADULT..=oldest.min(120)).contains(&youngest) => Ok(Grown { dressed: youngest <= DRESSED }),
        _ => Err(refused(NOT_CLEARLY_ADULT)),
    }
}
