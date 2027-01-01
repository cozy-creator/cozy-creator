//! SAM 3.1 by Meta: finds everything in a picture that a short name fits, with its outline (cr-580).

#![forbid(unsafe_code)]

mod config;
pub mod model;
mod package;
pub mod places;
mod segment;
#[cfg(test)]
mod tests;

pub use config::Sam3Config;
pub use package::package;
pub use segment::{Found, SEGMENT};
