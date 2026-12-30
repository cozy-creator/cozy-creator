//! The commit and the version of this build (`build.rs`), which a program hands to the crates below it as it starts. So a new commit alone
//! compiles this crate and the programs anew, and none of the rest: no library may depend on it.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub const COMMIT: &str = env!("COZY_COMMIT");
pub const VERSION: &str = env!("COZY_VERSION");

/// The first thing in a program's `main`: [`api::version`] and [`api::commit`] say this from here on.
pub fn hand_down() {
    api::built_as(COMMIT, VERSION);
}

#[cfg(test)]
mod tests {
    use super::{COMMIT, VERSION};

    #[test]
    fn every_crate_says_the_version_that_was_handed_down() {
        super::hand_down();
        assert_eq!((api::commit(), api::version()), (COMMIT, VERSION));
        assert!(COMMIT.len() >= 8 && COMMIT.bytes().all(|b| b.is_ascii_hexdigit()), "a checkout's commit: {COMMIT:?}");
        let (release, commit) = VERSION.split_once('+').unwrap_or((VERSION, ""));
        assert_eq!(api::release(), release);
        assert!(!release.contains('-') || commit == format!("g{}", &COMMIT[..8]), "{VERSION} says its commit");
    }
}
