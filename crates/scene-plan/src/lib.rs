//! A Scene told in words, "behind the counter, looks at Orla", worked out into the numbers that `scene` draws. Metres, degrees, seconds, as there.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod camera;
pub mod film;
pub mod kinds;
pub mod plan;
pub mod solve;
pub mod tell;

/// `#rrggbb` as red, green and blue.
pub fn colour(hex: &str) -> Option<scene::Rgb> {
    let hex = hex.strip_prefix('#').filter(|hex| hex.len() == 6 && hex.is_ascii())?;
    let part = |at: usize| u8::from_str_radix(&hex[at..at + 2], 16).ok();
    Some([part(0)?, part(2)?, part(4)?])
}
