//! What a person reads when a disk has no room for models (cl-1762): the same words from the machine that refuses them, its quote and the
//! box that waits; and before Cozy's models come to a person's own computer at all.
use crate::calcifer::project::{Asks, Budget};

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

/// What models leave free on a person's own computer (Paul, 2026-12-26: "we should avoid downloading or installing anything if the user
/// has less than, say, 50GBs of free disc space on their hard drive"). A rental keeps only its small reserve.
pub const KEPT_FREE: u64 = 50_000_000_000;

/// What Cozy's models should have on a person's own computer (Paul, 2026-12-28: "we pretty much need at least 100GBs to run locally"): what
/// it offers, and with less it asks before each download.
pub const ENOUGH: u64 = 100_000_000_000;

/// A download from this size on is one a person is told of before it begins.
pub const LARGE: u64 = 1_000_000_000;

/// The budget offered so that Cozy's models may take `wants` in all on a disk with `free` bytes, where they `take` some already: a round
/// figure, at least `least`, and no more than the disk allows.
pub fn budget(wants: u64, least: u64, free: u64, take: u64) -> Budget {
    const TEN: u64 = 10_000_000_000;
    let most = (free + take).saturating_sub(KEPT_FREE);
    let offered = (wants.div_ceil(TEN) * TEN).max(least).min(most);
    // As round as it can be and still be enough.
    let round = [1_000_000_000, 100_000_000, 1_000_000].map(|step| offered / step * step).into_iter().find(|round| *round >= wants.min(most));
    Budget { offered_bytes: round.unwrap_or(offered), most_bytes: most, enough_bytes: ENOUGH }
}

/// The figure of a budget as it's written down, to the byte: `100`, `50.7`.
fn gigabytes(n: u64) -> String {
    let exact = format!("{}.{:09}", n / 1_000_000_000, n % 1_000_000_000);
    exact.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// What a person reads before `size` of `models` come to their own computer, where Cozy's models `take` some already, `free` bytes are free
/// and Cozy `clears` some more by itself: once, with the budget to agree to; or, as they allowed them only `within`, before each download.
/// If the disk has no room for it at all, that, and nothing to agree to.
pub fn asks(size: u64, models: &[String], take: u64, free: u64, clears: u64, within: Option<u64>) -> Asks {
    let named = match models {
        [] => String::new(),
        [first, second, third, more @ ..] if !more.is_empty() => format!(" ({first}, {second}, {third} and {} more)", more.len()),
        all => format!(" ({})", all.join(", ")),
    };
    let first = format!("This downloads {} first{named}.", bytes(size));
    let short_bytes = (size + KEPT_FREE).saturating_sub(free + clears);
    let (line, detail, budget) = match within {
        _ if short_bytes > 0 => {
            let (line, detail) = Disk { free, clears, taken: 0, leaves: KEPT_FREE }.lacks(first.trim_end_matches('.'), "this computer");
            (line, detail, None)
        }
        Some(within) => (first, format!("Cozy's models take {} of the {} they may use here.", bytes(take), bytes(within)), None),
        None => {
            let budget = budget(take + size, ENOUGH, free, take);
            let taken = if take < LARGE { String::new() } else { format!("They take {} of that now. ", bytes(take)) };
            let line = format!("Cozy keeps its models on this computer, up to {} GB.", gigabytes(budget.offered_bytes));
            (line, format!("{taken}{} is free, and {} of that always stays free. {first}", bytes(free), bytes(KEPT_FREE)), Some(budget))
        }
    };
    Asks { line, detail, size: bytes(size), bytes: size, models: models.to_vec(), short_bytes, budget, missed: None }
}

/// What can be done about `asks` where nothing can be pressed.
pub fn ways(asks: &Asks) -> String {
    match &asks.budget {
        Some(budget) => format!("To agree: `{}`.", sets(budget)),
        None if asks.short_bytes > 0 => format!("Free {} more, or use a rental: `cozy machine rent`.", bytes(asks.short_bytes)),
        None => "Agree to it on its box.".to_owned(),
    }
}

/// What sets `budget` in a terminal.
pub fn sets(budget: &Budget) -> String {
    format!("cozy config set machine.models_budget {}GB", gigabytes(budget.offered_bytes))
}

/// Why `what`, which `needs` so much, has no room in the models' `budget`, which is `short` of it with all that can go gone; and what they
/// `take` and what is `free`.
pub fn over_budget(what: &str, needs: u64, short: u64, budget: u64, take: u64, free: u64) -> (String, String) {
    let why = match needs > budget && bytes(needs) != bytes(budget) {
        true => format!("{what} needs {}, and Cozy's models may use {} here.", bytes(needs), bytes(budget)),
        // It would fit alone: what stays there takes the rest.
        false => format!("{what} needs {} more than the {} that Cozy's models may use here.", bytes(short), bytes(budget)),
    };
    (why, format!("They take {} now. {} is free.", bytes(take), bytes(free)))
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
        let clears = more(self.clears, format!(", {} more can be cleared", bytes(self.clears)));
        let taken = more(self.taken, format!(", other downloads take {}", bytes(self.taken)));
        format!("{} is free{clears}{taken}, and Cozy leaves {} free.", bytes(self.free), bytes(self.leaves))
    }
}

/// The same for a disk of `total` bytes that couldn't hold it even when empty.
pub fn never(needed: &str, here: &str, total: u64, leaves: u64) -> (String, String) {
    (format!("{needed}, too much for the disk of {here}."), format!("It has {} in all, and Cozy leaves {} of it free.", bytes(total), bytes(leaves)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    /// The budget offered lets this render go at once, is round, and never more than the disk allows.
    #[test]
    fn a_budget_is_offered_that_the_disk_allows() {
        let offered = |size: u64, take: u64, free: u64| asks(size * GB, &["FLUX.3 Klein".into()], take * GB, free * GB, 0, None).budget.map(|budget| (budget.offered_bytes / GB, budget.most_bytes / GB));
        assert_eq!(offered(19, 0, 300), Some((100, 250)));
        assert_eq!(offered(43, 80, 300), Some((130, 330)));
        assert_eq!(offered(19, 45, 90), Some((85, 85)), "less than is enough, as the disk has no more");
        // The sentence and the command name the same figure.
        let odd = asks(3 * GB, &[], 0, 103_700_000_000, 0, None);
        assert_eq!((&*odd.line, sets(&odd.budget.unwrap())), ("Cozy keeps its models on this computer, up to 53 GB.", "cozy config set machine.models_budget 53GB".into()));
        // On a disk that's nearly full whole gigabytes could be too few: what's offered is always enough, and the command sets just that.
        for (size, free) in [(50_500_000_000, 100_700_000_000), (50_650_000_000, 100_683_000_000), (50_683_123_456, 100_683_123_456)] {
            let tight = asks(size, &[], 0, free, 0, None).budget.unwrap();
            let set = crate::config::parse_size(sets(&tight).rsplit(' ').next().unwrap()).unwrap();
            assert!(set == tight.offered_bytes && (size..=tight.most_bytes).contains(&set), "{size} of {free}: {tight:?}, {}", sets(&tight));
        }
        assert_eq!(sets(&asks(50_500_000_000, &[], 0, 100_700_000_000, 0, None).budget.unwrap()), "cozy config set machine.models_budget 50.7GB");
        assert_eq!(asks(19 * GB, &["FLUX.3 Klein".into()], 0, 300 * GB, 0, None).detail, "300 GB is free, and 50 GB of that always stays free. This downloads 19 GB first (FLUX.3 Klein).");
        assert_eq!(over_budget("This", 43 * GB, 28 * GB, 60 * GB, 45 * GB, 240 * GB), ("This needs 28 GB more than the 60 GB that Cozy's models may use here.".into(), "They take 45 GB now. 240 GB is free.".into()));
        assert_eq!(over_budget("This", 11 * GB, GB, 10 * GB, 31 * GB, 269 * GB).0, "This needs 11 GB, and Cozy's models may use 10 GB here.");
    }

    /// A budget that couldn't be enough isn't offered, nor is a yes that would change nothing: the disk has no room for it.
    #[test]
    fn nothing_is_offered_that_the_disk_has_no_room_for() {
        for within in [None, Some(60 * GB)] {
            let asks = asks(100 * GB, &["Qwen4".into(), "MiniMax H3".into()], 0, 104 * GB, 0, within);
            assert_eq!((asks.budget, asks.short_bytes), (None, 46 * GB));
            assert_eq!(format!("{} {} {}", asks.line, asks.detail, ways(&asks)), "This downloads 100 GB first (Qwen4, MiniMax H3), and this computer has room for 54 GB. \
                 104 GB is free, and Cozy leaves 50 GB free. Free 46 GB more, or use a rental: `cozy machine rent`.");
        }
        // What Cozy clears by itself is room too.
        assert_eq!(asks(100 * GB, &[], 60 * GB, 104 * GB, 46 * GB, None).short_bytes, 0);
    }
}
