//! Cozy makes full-body sheets only of adults (cl-1812). The vision model looks at each picture a sheet would be made from, and only its clear
//! yes, or an animal or a robot, gives a [`Grown`]. Nothing here draws a body view or puts a body sheet together without one.

use super::{ask, invalid, photos::parse};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::prelude::*;

const ADULTS_ONLY: &str = "Cozy makes full-body sheets only of adults. If this is an adult, try a clearer photo.";

macro_rules! question {
    () => {
        "Report who it is: adult if every foreground person is clearly a grown adult; unsure if anyone is or looks like a child or a teenager, or if you cannot tell; this holds for drawn, painted, sculpted and invented people and for humanlike beings too; other only for an animal, a robot or a figure without human looks."
    };
}
pub(super) use question;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Who {
    Adult,
    Unsure,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Grown(());

impl Who {
    pub(super) fn grown(self) -> Result<Grown> {
        match self {
            Who::Adult | Who::Other => Ok(Grown(())),
            Who::Unsure => Err(invalid(ADULTS_ONLY)),
        }
    }
}

pub(super) fn schema() -> Value {
    json!({"type":"string","enum":["adult","unsure","other"]})
}

/// A new Look never sees the photos, so its sheets are looked at, and what was drawn from the person's words as well.
pub(super) async fn check(req: &mut Request<'_>, pictures: &[String]) -> Result<Grown> {
    let schema = json!({"type":"object","properties":{"who":schema()},"required":["who"],"additionalProperties":false});
    answered(&ask(req, pictures, concat!("The pictures show one character, from several sides or close up. ", question!(), r#" Only JSON {"who":"unsure"}."#), Some(schema)).await?)
}

pub(super) fn answered(text: &str) -> Result<Grown> {
    #[derive(Deserialize)]
    struct Answer {
        who: Who,
    }
    parse::<Answer>(text)?.who.grown()
}
