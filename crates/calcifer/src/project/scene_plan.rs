//! What a box of kind `scene` holds (cl-1955): a crude plan that shots are filmed from, said by how things stand to each other. Places, people, things
//! and shots are maps by name, so two people's changes to different ones merge. Nothing here is a number of a drawing: those are worked out from it.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::graph::name_key;

pub(super) const FIELD: &str = "scene";
/// Seconds: the shortest and the longest shot, and the longest film.
const SHOT_S: (u32, u32) = (1, 15);
const FILM_S: u32 = 600;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Plan {
    /// How long the film is to be, as it was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<u32>,
    pub places: BTreeMap<String, Place>,
    pub people: BTreeMap<String, Spot>,
    pub things: BTreeMap<String, Thing>,
    pub shots: BTreeMap<String, Shot>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Place {
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub light: String,
}

/// Where somebody or something is, by what it stands to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
    #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Thing {
    pub kind: String,
    pub place: String,
    #[serde(rename = "where")]
    pub at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Shot {
    /// Shots follow each other by this, and by their names where it's the same: a map has no order of its own.
    pub nth: f64,
    pub place: String,
    pub seconds: u32,
    /// The camera runs on from the shot before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub goes_on: bool,
    pub view: View,
    /// Who and what is elsewhere as it begins than the shot before left them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub begins: BTreeMap<String, Spot>,
    /// What happens, one after the other.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub does: Vec<Does>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct View {
    /// The most important first.
    pub shows: Vec<String>,
    pub size: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Does {
    Go { who: String, to: Spot, #[serde(default, skip_serializing_if = "Option::is_none")] from: Option<String>, story: String },
    Change { who: String, to: Spot, story: String },
    Take { who: String, thing: String, story: String },
    Lay { who: String, thing: String, to: Spot, story: String },
    Leave { who: String, #[serde(default, skip_serializing_if = "Option::is_none")] by: Option<String>, story: String },
    Camera { view: View },
}

impl Plan {
    /// Its shots in the order they follow each other.
    pub(super) fn in_order(&self) -> Vec<(&String, &Shot)> {
        let mut shots: Vec<_> = self.shots.iter().collect();
        shots.sort_by(|a, b| a.1.nth.total_cmp(&b.1.nth));
        shots
    }

    /// What's wrong with it, each with where. Names it speaks of have to be there; whether somebody can do a thing is seen when it's worked out.
    fn wrong(&self) -> Vec<(String, String)> {
        let mut said = vec![];
        let mut names: BTreeMap<String, &str> = BTreeMap::new();
        for (name, what) in self.people.keys().map(|name| (name, "person")).chain(self.things.keys().map(|name| (name, "thing"))) {
            if name.trim().is_empty() {
                said.push((String::new(), format!("A {what} has no name.")));
            } else if let Some(other) = names.insert(name_key(name), what) {
                said.push((format!("{what}s.{name}").replace("persons", "people"), format!("There's a {other} called {name} already. Each needs a name of its own.")));
            }
        }
        let place = |at: String, name: &str, said: &mut Vec<_>| if !self.places.contains_key(name) { said.push((at, format!("There's no place called {name}."))) };
        let there = |at: String, name: &str, said: &mut Vec<_>| if !names.contains_key(&name_key(name)) { said.push((at, format!("There's nobody and nothing called {name}."))) };
        let person = |at: String, name: &str, said: &mut Vec<_>| if names.get(&name_key(name)) != Some(&"person") { said.push((at, format!("There's nobody called {name}."))) };
        let thing = |at: String, name: &str, said: &mut Vec<_>| if names.get(&name_key(name)) != Some(&"thing") { said.push((at, format!("There's no thing called {name}."))) };
        let spot = |at: &str, spot: &Spot, said: &mut Vec<_>| {
            if let Some(name) = &spot.place { place(format!("{at}.place"), name, said) }
            if let Some(name) = &spot.of { there(format!("{at}.of"), name, said) }
            if let Some(name) = spot.facing.as_ref().filter(|name| *name != "us") { there(format!("{at}.facing"), name, said) }
        };
        let view = |at: &str, view: &View, said: &mut Vec<_>| {
            if view.shows.is_empty() { said.push((format!("{at}.shows"), "Say whom or what the picture shows.".to_owned())) }
            for name in &view.shows { there(format!("{at}.shows"), name, said) }
            if let Some(name) = &view.over { person(format!("{at}.over"), name, said) }
        };
        if let Some(seconds) = self.seconds.filter(|seconds| !(1..=FILM_S).contains(seconds)) {
            said.push(("seconds".into(), format!("A film lasts 1 to {FILM_S} seconds, not {seconds}.")));
        }
        for (name, held) in &self.people { spot(&format!("people.{name}"), held, &mut said) }
        for (name, held) in &self.things {
            place(format!("things.{name}.place"), &held.place, &mut said);
            if let Some(of) = &held.of { there(format!("things.{name}.of"), of, &mut said) }
        }
        for (name, shot) in &self.shots {
            let at = format!("shots.{name}");
            place(format!("{at}.place"), &shot.place, &mut said);
            if !(SHOT_S.0..=SHOT_S.1).contains(&shot.seconds) {
                said.push((format!("{at}.seconds"), format!("A shot lasts {} to {} seconds, not {}.", SHOT_S.0, SHOT_S.1, shot.seconds)));
            }
            view(&format!("{at}.view"), &shot.view, &mut said);
            for (who, held) in &shot.begins {
                there(format!("{at}.begins.{who}"), who, &mut said);
                spot(&format!("{at}.begins.{who}"), held, &mut said);
            }
            for (nth, does) in shot.does.iter().enumerate() {
                let at = format!("{at}.does.{nth}");
                match does {
                    Does::Go { who, to, from, .. } => {
                        person(format!("{at}.who"), who, &mut said);
                        spot(&format!("{at}.to"), to, &mut said);
                        if let Some(from) = from { there(format!("{at}.from"), from, &mut said) }
                    }
                    Does::Change { who, to, .. } => {
                        person(format!("{at}.who"), who, &mut said);
                        spot(&format!("{at}.to"), to, &mut said);
                    }
                    Does::Take { who, thing: what, .. } => {
                        person(format!("{at}.who"), who, &mut said);
                        thing(format!("{at}.thing"), what, &mut said);
                    }
                    Does::Lay { who, thing: what, to, .. } => {
                        person(format!("{at}.who"), who, &mut said);
                        thing(format!("{at}.thing"), what, &mut said);
                        spot(&format!("{at}.to"), to, &mut said);
                    }
                    Does::Leave { who, by, .. } => {
                        person(format!("{at}.who"), who, &mut said);
                        if let Some(by) = by { there(format!("{at}.by"), by, &mut said) }
                    }
                    Does::Camera { view: next } => view(&at, next, &mut said),
                }
            }
        }
        said
    }
}

/// The plan in `value`, or all that's wrong with it, each with where in it.
pub(super) fn read(value: &Value) -> Result<Plan, Vec<(String, String)>> {
    let plan = Plan::deserialize(value).map_err(|why| vec![(String::new(), format!("This is no Scene: {why}."))])?;
    let wrong = plan.wrong();
    if wrong.is_empty() { Ok(plan) } else { Err(wrong) }
}

#[cfg(test)]
#[path = "scene_plan_tests.rs"]
pub(super) mod tests;
