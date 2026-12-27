//! What a person reads when a disk has no room for models (cl-1762): the same words from the machine that refuses them, its quote and the
//! box that waits.

/// Bytes of a disk in a sentence, decimal as disks are sold: `37 GB`, `3.2 GB`.
pub fn bytes(n: u64) -> String {
    let (mut value, mut unit) = (n as f64, "B");
    for next in ["KB", "MB", "GB", "TB"] {
        if value < 1000.0 {
            break;
        }
        (value, unit) = (value / 1000.0, next);
    }
    let tenths = format!("{value:.1}");
    match value < 10.0 && unit != "B" {
        true => format!("{} {unit}", tenths.trim_end_matches(".0")),
        false => format!("{value:.0} {unit}"),
    }
}

/// A run's models of `n` bytes, as `lacks` and `never` begin.
pub fn models(n: u64) -> String {
    format!("This needs {} of models", bytes(n))
}

/// `rewriter`, which rewrites a prompt, of `n` bytes, the same.
pub fn rewriter(rewriter: &str, n: u64) -> String {
    format!("{rewriter}, which rewrites the prompt, needs {}", bytes(n))
}

/// The same for a shot made in several goes, whose words `divider` divides over them first: `n` with it.
pub fn divided(divider: &str, n: u64) -> String {
    format!("This needs {} of models, {divider} among them", bytes(n))
}

/// Why such a shot isn't made without `divider`.
pub fn undivided(divider: &str) -> String {
    format!("{divider} divides a shot this long over its segments: without that, all you describe would happen again in each of them.")
}

/// A disk as a render that needs models finds it: what is `free`, what Cozy `clears` for it by itself, what other downloads under way still
/// `take` of it, and what Cozy `leaves` free there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Disk {
    pub free: u64,
    pub clears: u64,
    pub taken: u64,
    pub leaves: u64,
}

impl Disk {
    /// What is needed (`models`) and the room for it on the computer `here`; and why there's no more.
    pub fn lacks(&self, needed: &str, here: &str) -> (String, String) {
        let room = match (self.free + self.clears).saturating_sub(self.leaves + self.taken) {
            0 => "no more room".to_owned(),
            room => format!("room for {}", bytes(room)),
        };
        (format!("{needed}, and {here} has {room}."), self.left())
    }

    /// The same where it would fit but for those downloads.
    pub fn waits(&self, needed: &str) -> (String, String) {
        (format!("{needed}, and other downloads are taking the space."), Disk { taken: 0, ..*self }.left())
    }

    /// Why there's no more room.
    pub fn left(&self) -> String {
        // Said once it explains the sum: a tenth of a gigabyte doesn't.
        let more = |n: u64, says: String| if n < 1_000_000_000 { String::new() } else { says };
        let clears = more(self.clears, format!(", old models give {} more", bytes(self.clears)));
        let taken = more(self.taken, format!(", other downloads take {}", bytes(self.taken)));
        format!("{} is free{clears}{taken}, and Cozy leaves {} free.", bytes(self.free), bytes(self.leaves))
    }
}

/// The same for a disk of `total` bytes that couldn't hold it even when empty.
pub fn never(needed: &str, here: &str, total: u64, leaves: u64) -> (String, String) {
    (format!("{needed}, too much for the disk of {here}."), format!("It has {} in all, and Cozy leaves {} of it free.", bytes(total), bytes(leaves)))
}
