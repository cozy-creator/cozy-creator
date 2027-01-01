use std::ops::Deref;

use crate::{Look, Rests, Scene};

/// The longest shot, in seconds: as long as a Scene is planned.
const LONGEST: f64 = 120.;
/// No number of a Scene is larger, in metres, seconds, degrees or millimetres, and no size smaller.
const MOST: f64 = 10_000.;
const LEAST: f64 = 0.001;

/// A Scene that is whole, so that it can be drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked(Scene);

impl Deref for Checked {
    type Target = Scene;

    fn deref(&self) -> &Scene {
        &self.0
    }
}

impl Scene {
    /// What can be drawn, or a plain sentence on the first thing that's wrong: every room, person and camera that is spoken of is there, times are
    /// in order, and no number is out of all proportion.
    pub fn checked(self) -> Result<Checked, String> {
        let rooms = self.rooms.len();
        if rooms == 0 {
            return Err("The Scene has no room.".into());
        }
        for (i, r) in self.rooms.iter().enumerate() {
            numbers(&format!("Room {i}"), &[r.width, r.depth, r.height])?;
            if r.width < LEAST || r.depth < LEAST || r.height < 0. {
                return Err(format!("Room {i} is {} by {} m and {} m high.", r.width, r.depth, r.height));
            }
        }
        let room = |who: &str, t: f64, room: usize| if room < rooms { Ok(()) } else { Err(format!("{who} is in room {room} at second {t}, but there are only {rooms}, counted from 0.")) };
        for (i, person) in self.people.iter().enumerate() {
            let who = named(&person.name, "Person", i);
            numbers(&who, &[person.height])?;
            if person.height < LEAST {
                return Err(format!("{who} is {} m tall.", person.height));
            }
            in_order(&who, person.steps.iter().map(|step| step.t))?;
            for step in &person.steps {
                numbers(&who, &[step.takes])?;
                if step.takes < 0. {
                    return Err(format!("{who} takes {} seconds for a step at second {}.", step.takes, step.t));
                }
                numbers(&who, step.by.as_flattened())?;
                if let Some(to) = step.to {
                    numbers(&who, &[to.at[0], to.at[1], to.z, to.turn])?;
                    room(&who, step.t, to.room)?;
                    let (at, all, what) = match to.look {
                        Some(Look::Person(at)) => (at, self.people.len(), "person"),
                        Some(Look::Thing(at)) => (at, self.things.len(), "thing"),
                        None => continue,
                    };
                    if at >= all {
                        return Err(format!("{who} looks at {what} {at} at second {}, but there are only {all}, counted from 0.", step.t));
                    }
                }
            }
        }
        for (i, thing) in self.things.iter().enumerate() {
            let who = named(&thing.name, "Thing", i);
            numbers(&who, &thing.size)?;
            if thing.size.iter().any(|v| *v < LEAST) {
                return Err(format!("{who} has the size {:?}.", thing.size));
            }
            in_order(&who, thing.steps.iter().map(|(t, _)| *t))?;
            for (t, rests) in &thing.steps {
                match *rests {
                    Rests::At { room: there, at, z, turn } => {
                        numbers(&who, &[at[0], at[1], z, turn])?;
                        room(&who, *t, there)?;
                    }
                    Rests::HeldBy(person) if person >= self.people.len() => {
                        return Err(format!("{who} is held by person {person} at second {t}, but there are only {}, counted from 0.", self.people.len()));
                    }
                    Rests::HeldBy(_) | Rests::Gone => {}
                }
            }
        }
        for (i, shot) in self.shots.iter().enumerate() {
            let who = named(&shot.name, "Shot", i);
            numbers(&who, &[shot.from, shot.to])?;
            if shot.to <= shot.from {
                return Err(format!("{who} begins at second {} and ends at second {}.", shot.from, shot.to));
            }
            if shot.to - shot.from > LONGEST {
                return Err(format!("{who} is {} seconds long, and {LONGEST} is the most.", shot.to - shot.from));
            }
            room(&who, shot.from, shot.room)?;
            if shot.camera.is_empty() {
                return Err(format!("{who} has no camera."));
            }
            in_order(&who, shot.camera.iter().map(|(t, _)| *t))?;
            for (_, camera) in &shot.camera {
                numbers(&who, camera.pos.iter().chain(&camera.aim).chain([&camera.lens]).copied().collect::<Vec<_>>().as_slice())?;
                if camera.lens < LEAST {
                    return Err(format!("{who} has a lens of {} mm.", camera.lens));
                }
                if camera.pos == camera.aim {
                    return Err(format!("{who} has a camera that looks at where it stands."));
                }
            }
        }
        Ok(Checked(self))
    }
}

fn named(name: &str, kind: &str, i: usize) -> String {
    if name.is_empty() { format!("{kind} {i}") } else { name.into() }
}

fn numbers(who: &str, numbers: &[f64]) -> Result<(), String> {
    match numbers.iter().find(|v| !(v.abs() <= MOST)) {
        None => Ok(()),
        Some(v) if v.is_finite() => Err(format!("{who} has the number {v}, and {MOST} is the most.")),
        Some(_) => Err(format!("{who} has a number that isn't one.")),
    }
}

fn in_order(who: &str, times: impl Iterator<Item = f64> + Clone) -> Result<(), String> {
    for (a, b) in times.clone().zip(times.clone().skip(1)) {
        if a > b {
            return Err(format!("{who} has second {b} behind second {a}."));
        }
    }
    for t in times {
        numbers(who, &[t])?;
    }
    Ok(())
}
