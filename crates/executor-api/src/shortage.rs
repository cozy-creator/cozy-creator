use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Memory {
    Gpu,
    Ram,
}

/// What a run was doing when it lacked memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortAt {
    /// The check of what it takes at least, before it starts.
    Admission,
    /// The memory of a step's plan, before the step.
    Prepare,
    Step,
    /// A new tensor in RAM, as the GPU has no room for it.
    GpuFull,
    /// A tensor that leaves the GPU for RAM.
    HostRamTier,
    /// A mixture's experts in RAM.
    Experts,
    /// A video's frames in RAM.
    Frames,
    Lora,
    TextEncoder,
    /// On another GPU of the same run.
    OtherGpu,
    #[default]
    #[serde(other)]
    Other,
}

impl fmt::Display for ShortAt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.serialize(f)
    }
}

/// Which memory a run lacked, and its bytes as far as they are known. It holds fixed words and numbers alone, so that a log
/// may have it of any project's run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shortage {
    pub memory: Memory,
    #[serde(default)]
    pub at: ShortAt,
    /// The number of the GPU, if the run uses several. The engine knows it, a worker doesn't.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<u32>,
    /// Other programs hold what the GPU lacked. A worker only says that the GPU had less free than Cozy's limit leaves: the engine
    /// knows who holds the rest (`tell_others`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub others: bool,
    /// A shorter video, or a shorter clip to go by, needs less.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_length: bool,
    /// The GPU could give the run what it needs now, if it weren't for the limit on it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub by_limit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free: Option<u64>,
    /// What Cozy held of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserved: Option<u64>,
    /// The most that Cozy may hold of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    /// Instead of `limit`, if this run may hold less of the RAM than Cozy may. The engine knows it, a worker doesn't.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<u64>,
    /// What the GPU had free when RAM was short.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_free: Option<u64>,
    /// What models' weights still held of the GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<u64>,
}

impl Shortage {
    pub const fn of(memory: Memory, at: ShortAt) -> Self {
        Self { memory, at, gpu: None, others: false, by_length: false, by_limit: false, asked: None, free: None, reserved: None, limit: None, share: None, gpu_free: None, weights: None }
    }

    /// The code of a run that ended for it.
    pub const fn code(&self) -> &'static str {
        match self.memory {
            Memory::Gpu => "device_out_of_memory",
            Memory::Ram => "host_out_of_memory",
        }
    }

    /// The engine let the run hold `credit` of the `most` RAM that Cozy has for it. A lower limit is the machine's.
    pub fn tell_share(&mut self, credit: u64, most: u64) {
        if self.memory == Memory::Ram && self.limit == Some(credit) && credit < most {
            self.share = self.limit.take();
        }
    }

    /// Other programs hold `held` of the GPU. Closing them helps if that covers what was missing. None: the driver doesn't say.
    pub fn tell_others(&mut self, held: Option<u64>) {
        let missing = self.asked.unwrap_or(0).saturating_sub(self.free.unwrap_or(0));
        self.others &= held.is_some_and(|held| held >= missing.max(1));
    }

    /// Whether more room on the GPU would have spared it: some of what the GPU has no room for goes to RAM.
    pub const fn spared_by_gpu_memory(&self) -> bool {
        matches!(self.memory, Memory::Gpu) || matches!(self.at, ShortAt::GpuFull | ShortAt::HostRamTier | ShortAt::Experts)
    }

    /// For the person whose run it was: which memory, its numbers, and what helps. The page shows no more than 180 letters.
    pub fn in_words(&self) -> String {
        let (ram, lora) = (self.memory == Memory::Ram, self.at == ShortAt::Lora);
        let machine = ram && self.share.is_none() && self.limit.is_none();
        // Before a run begins, nothing has run out yet.
        let needs = self.asked.filter(|_| !ram && self.at == ShortAt::Admission).map(size);
        let who = match self.gpu {
            Some(gpu) if let Some(needs) = &needs => format!("This run needs {needs} of memory on GPU {gpu}"),
            None if let Some(needs) = &needs => format!("This run needs {needs} of GPU memory"),
            _ if machine => "The machine ran out of RAM".to_owned(),
            _ if ram => "The run ran out of RAM".to_owned(),
            Some(gpu) => format!("GPU {gpu} ran out of memory"),
            None => "The GPU ran out of memory".to_owned(),
        };
        // Measured after the refusal, when what the step held may have left: free then says nothing of why.
        // It's rounded down, as what was asked for is rounded up.
        let free = self.free.filter(|&free| self.asked.is_none_or(|asked| free < asked)).map(|free| free / MIB * MIB);
        let limit = match self.gpu {
            _ if !ram => "is Cozy's limit",
            Some(_) => "is Cozy's limit for each GPU",
            None => "is Cozy's limit on this machine",
        };
        let numbers = [
            (self.asked.filter(|_| needs.is_none()), "asked for"),
            (free, "free"),
            (self.share, "is its share of the machine's"),
            (self.limit.filter(|_| !self.others), limit),
        ];
        let numbers: Vec<_> = numbers.iter().filter_map(|(bytes, what)| Some(format!("{} {what}", size((*bytes)?)))).collect();
        let numbers = if numbers.is_empty() { String::new() } else { format!(" ({})", numbers.join(", ")) };
        let others = if self.others { ", as other programs hold some of it" } else { "" };

        let raise = self.by_limit && !self.others;
        let larger = if needs.is_some() && !self.others && !raise { "a larger GPU, such as a rental" } else { "a larger GPU" };
        let other = [
            (!(ram && lora)).then_some("a smaller size"),
            (needs.is_some() && self.by_length).then_some("a shorter video or clip"),
            self.spared_by_gpu_memory().then_some(larger),
            (ram && self.share.is_none()).then_some("a machine with more RAM"),
        ];
        let other = one_of(&other.into_iter().flatten().collect::<Vec<_>>(), if needs.is_some() { ", or " } else { " or " });
        let other = (!other.is_empty()).then(|| format!("use {other}"));
        let helps = [self.others.then_some("close them"), raise.then_some("raise the limit"), machine.then_some("close other programs"), lora.then_some("leave out the LoRA"), other.as_deref()];
        let helps = one_of(&helps.into_iter().flatten().collect::<Vec<_>>(), ", or ");
        format!("{who}{numbers}{others}: {helps}.")
    }
}

/// For logs, in whole MiB.
impl fmt::Display for Shortage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let memory = match self.memory {
            Memory::Gpu => "GPU",
            Memory::Ram => "RAM",
        };
        write!(f, "{memory} out of memory at {}", self.at)?;
        if self.others {
            f.write_str(", held by other programs")?;
        }
        let numbers = [
            (self.asked.map(whole_mib), "asked"),
            (self.free, "free"),
            (self.reserved, "reserved"),
            (self.limit, "limit"),
            (self.share, "share"),
            (self.gpu_free, "free on the GPU"),
            (self.weights, "weights on the GPU"),
        ];
        for (bytes, what) in numbers {
            if let Some(bytes) = bytes {
                write!(f, ", {what} {} MiB", bytes / MIB)?;
            }
        }
        Ok(())
    }
}

const MIB: u64 = 1 << 20;

/// What is needed is told in whole MiB: `bytes`, rounded up.
pub fn whole_mib(bytes: u64) -> u64 {
    bytes.checked_next_multiple_of(MIB).unwrap_or(u64::MAX)
}

fn size(bytes: u64) -> String {
    match bytes as f64 / f64::from(1 << 30) {
        gib if gib >= 1.0 => format!("{gib:.2} GiB"),
        _ => format!("{} MiB", bytes.div_ceil(MIB)),
    }
}

fn one_of(items: &[&str], or: &str) -> String {
    match items.split_last() {
        Some((last, rest @ [_, ..])) => format!("{}{or}{last}", rest.join(", ")),
        _ => items.concat(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::Frame;

    #[test]
    fn what_a_worker_sends_of_a_shortage_is_fixed_words_and_numbers() {
        let read = |short| serde_json::from_value::<Frame>(json!({ "reply": "invoke", "ok": true, "short": short })).unwrap().short;
        let sent = Shortage {
            asked: Some((3 << 30) - 5),
            free: Some(MIB + 5),
            reserved: Some(6 * MIB),
            share: Some(7 * MIB),
            gpu_free: Some(8 * MIB),
            weights: Some(9 * MIB),
            ..Shortage::of(Memory::Ram, ShortAt::GpuFull)
        };
        assert_eq!(read(serde_json::to_value(sent).unwrap()), Some(sent));
        assert_eq!(
            sent.to_string(),
            "RAM out of memory at gpu_full, asked 3072 MiB, free 1 MiB, reserved 6 MiB, share 7 MiB, free on the GPU 8 MiB, weights on the GPU 9 MiB"
        );

        // Text where a name or a number belongs isn't read, whoever wrote the worker.
        let told = read(json!({ "memory": "gpu", "at": "/home/ann/secret", "asked": 1, "others": true, "why": "a red fox" })).unwrap();
        assert_eq!(told.to_string(), "GPU out of memory at other, held by other programs, asked 1 MiB");
        assert_eq!(read(json!({ "memory": "/home/ann/secret" })), None);
        assert_eq!(read(json!({ "memory": "gpu", "asked": "a red fox" })), None);
    }

    #[test]
    fn a_person_reads_which_memory_was_short_and_what_helps() {
        let gpu = Shortage { asked: Some(12 << 30), free: Some(300 << 20), ..Shortage::of(Memory::Gpu, ShortAt::Step) };
        assert_eq!(gpu.in_words(), "The GPU ran out of memory (12.00 GiB asked for, 300 MiB free): use a smaller size or a larger GPU.");
        // 5 s with a clip as long, by MiniMax H3 at a limit of 8 GiB (cr-619).
        let refused = Shortage { at: ShortAt::Admission, by_length: true, asked: Some(7664 << 20), free: Some(7496 << 20), limit: Some(8 << 30), ..gpu };
        assert_eq!(
            refused.in_words(),
            "This run needs 7.48 GiB of GPU memory (7.32 GiB free, 8.00 GiB is Cozy's limit): use a smaller size, a shorter video or clip, or a larger GPU, such as a rental."
        );
        assert!(Shortage { by_length: false, ..refused }.in_words().ends_with(": use a smaller size, or a larger GPU, such as a rental."));
        assert!(Shortage { by_limit: true, ..refused }.in_words().ends_with("limit): raise the limit, or use a smaller size, a shorter video or clip, or a larger GPU."));
        let on_one = Shortage { gpu: Some(7), limit: Some(22 << 30), ..refused };
        for longest in [Shortage { others: true, by_limit: true, free: Some(21 << 30), ..refused }, on_one, Shortage { by_limit: true, ..on_one }] {
            let said = Shortage { asked: Some(23 << 30), ..longest }.in_words();
            assert!(said.len() <= 180, "{}: {said}", said.len());
        }
        assert!(!Shortage { asked: Some(1), ..gpu }.in_words().contains("free"));
        assert!(Shortage { asked: Some(MIB - 1), free: Some(MIB - 2), ..gpu }.in_words().contains("(1 MiB asked for, 0 MiB free)"));
        assert!(Shortage { gpu: Some(1), ..gpu }.in_words().starts_with("GPU 1 ran out of memory (12.00 GiB"));
        assert_eq!(
            Shortage { others: true, at: ShortAt::Lora, ..gpu }.in_words(),
            "The GPU ran out of memory (12.00 GiB asked for, 300 MiB free), as other programs hold some of it: close them, leave out the LoRA, or use a smaller size or a larger GPU."
        );

        // The GPU had 200 MiB too little. Without a word of the driver, or with less than that held by others, closing them isn't named.
        for (held, named) in [(None, false), (Some(0), false), (Some(100 << 20), false), (Some(200 << 20), true)] {
            let mut short = Shortage { others: true, asked: Some(800 << 20), free: Some(600 << 20), limit: Some(8 << 30), ..gpu };
            short.tell_others(held);
            assert_eq!([short.in_words(), short.to_string()].map(|said| said.contains("other programs")), [named; 2], "{held:?}");
            assert_eq!(short.in_words().contains("8.00 GiB is Cozy's limit"), !named);
        }

        // Closing programs only helps where the machine itself had no more, and more RAM not where a run has a share of it.
        let ram = Shortage { asked: Some(3 << 30), ..Shortage::of(Memory::Ram, ShortAt::GpuFull) };
        let limited = |bytes, credit, most| {
            let mut short = Shortage { limit: Some(bytes), ..ram };
            short.tell_share(credit, most);
            short
        };
        assert_eq!(
            limited(25 << 29, 25 << 29, 44 << 30).in_words(),
            "The run ran out of RAM (3.00 GiB asked for, 12.50 GiB is its share of the machine's): use a smaller size or a larger GPU."
        );
        assert_eq!(
            limited(44 << 30, 44 << 30, 44 << 30).in_words(),
            "The run ran out of RAM (3.00 GiB asked for, 44.00 GiB is Cozy's limit on this machine): use a smaller size, a larger GPU or a machine with more RAM."
        );
        assert_eq!(limited(1 << 30, 25 << 29, 44 << 30).share, None, "the machine has less by now than the run was given");
        assert!(Shortage { gpu: Some(1), limit: Some(1), ..ram }.in_words().contains("is Cozy's limit for each GPU): "));
        assert_eq!(
            Shortage { free: Some(2 << 30), at: ShortAt::Frames, ..ram }.in_words(),
            "The machine ran out of RAM (3.00 GiB asked for, 2.00 GiB free): close other programs, or use a smaller size or a machine with more RAM."
        );
        assert!(Shortage { share: Some(1), at: ShortAt::Lora, ..ram }.in_words().ends_with("the machine's): leave out the LoRA."));
        assert_ne!(gpu.code(), ram.code());
    }
}
