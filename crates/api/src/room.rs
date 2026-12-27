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

/// What is needed (`models`) and the room for it on the computer `here`; and why there's no more: what is `free`, and what Cozy `leaves`.
pub fn lacks(needed: &str, here: &str, free: u64, leaves: u64) -> (String, String) {
    let room = match free.saturating_sub(leaves) {
        0 => "no more room".to_owned(),
        room => format!("room for {}", bytes(room)),
    };
    (format!("{needed}, and {here} has {room}."), left(free, leaves))
}

/// The same where it's others' downloads that take the room.
pub fn waits(needed: &str, free: u64, leaves: u64) -> (String, String) {
    (format!("{needed}, and other downloads are taking the space."), left(free, leaves))
}

/// Why there's no more room.
pub fn left(free: u64, leaves: u64) -> String {
    format!("{} is free, and Cozy leaves {} free.", bytes(free), bytes(leaves))
}

/// The same for a disk of `total` bytes that couldn't hold it even when empty.
pub fn never(needed: &str, here: &str, total: u64, leaves: u64) -> (String, String) {
    (format!("{needed}, too much for the disk of {here}."), format!("It has {} in all, and Cozy leaves {} of it free.", bytes(total), bytes(leaves)))
}
