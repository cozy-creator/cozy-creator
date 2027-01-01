//! A Scene, worked out into numbers, and drawn on the processor: no page, no graphics card.
//!
//! Metres, degrees, seconds. A place on the floor is `[right, away]` as seen from the front, the middle of the room is `[0, 0]`. Turned by 0,
//! somebody looks to the front, by 90 to the right, by 180 away. One clock runs through all places, however often the picture cuts.
//! Places, people and things are named by their number in the Scene's lists.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod check;
mod clip;
mod draw;
mod figures;
mod glance;
mod now;
mod plan;
mod seen;
mod vector;

pub use check::Checked;
pub use clip::FPS;
pub use glance::Glance;
pub use now::Places;
pub use seen::{Seen, What};
pub use strassen_media::RgbImage;

pub type Rgb = [u8; 3];

/// [`Scene::checked`] makes of it what can be drawn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
    pub rooms: Vec<Room>,
    pub people: Vec<Person>,
    pub things: Vec<Thing>,
    pub shots: Vec<Shot>,
}

/// One place. Without a height it has no walls: outdoors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    pub width: f64,
    pub depth: f64,
    pub height: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    pub name: String,
    pub height: f64,
    /// The whole figure's, but for the head's.
    pub colour: Rgb,
    pub head: Rgb,
    /// In the order of time. Before the first one they're nowhere.
    pub steps: Vec<Step>,
}

/// From `t` on somebody goes to `to`, straight or by some points, and stays there. On the same spot they only turn or change their pose.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub t: f64,
    /// With 0 they're there at once.
    pub takes: f64,
    /// Points passed on the way. Who comes from nowhere or from another place begins at the first one.
    pub by: Vec<[f64; 2]>,
    /// `None`: they're gone.
    pub to: Option<Stance>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stance {
    pub room: usize,
    pub at: [f64; 2],
    /// Of the ground under them, or of the seat.
    pub z: f64,
    pub turn: f64,
    pub pose: Pose,
    /// Whom or what they look at from then on, wherever that goes, in place of `turn`. Not as they walk or lie.
    pub look: Option<Look>,
    /// Who sits on a wide seat turns no further than 35 degrees from this, its front, whomever they look at.
    pub front: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    Person(usize),
    Thing(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    Stands,
    Sits,
    /// With the head away from where they're turned.
    Lies,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    /// On the plan from above; empty for what needs no name there.
    pub name: String,
    pub shape: Shape,
    /// Width, depth, height.
    pub size: [f64; 3],
    pub colour: Rgb,
    /// The wall it hangs on or stands at: it's left out with that wall.
    pub wall: Option<Side>,
    /// From which second on it's where, in the order of time.
    pub steps: Vec<(f64, Rests)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Box,
    Round,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Back,
    Front,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rests {
    /// `z` is its underside's.
    At { room: usize, at: [f64; 2], z: f64, turn: f64 },
    /// In this person's right hand, and wherever they go: one that's longer than a metre upright at their side.
    HeldBy(usize),
    Gone,
}

/// A camera's stretch of the Scene's time. Two shots may show the same seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub name: String,
    pub room: usize,
    pub from: f64,
    pub to: f64,
    /// The camera at some seconds after `from`, in their order and at least one; it travels between them.
    pub camera: Vec<(f64, Camera)>,
    /// It travels at one speed, instead of setting off and arriving gently at each of them.
    pub even: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub pos: [f64; 3],
    pub aim: [f64; 3],
    /// Millimetres, for a picture 20.25 mm high: at 16:9 that is 36 mm wide.
    pub lens: f64,
}
