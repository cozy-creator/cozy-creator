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
}

impl Shortage {
    pub const fn of(memory: Memory, at: ShortAt) -> Self {
        Self { memory, at, asked: None, free: None, reserved: None, limit: None }
    }

    /// The code of a run that ended for it.
    pub const fn code(&self) -> &'static str {
        match self.memory {
            Memory::Gpu => "device_out_of_memory",
            Memory::Ram => "host_out_of_memory",
        }
    }

    /// For the person whose run it was: which memory, its numbers, and what helps.
    pub fn in_words(&self) -> String {
        // Measured after the refusal, when what the step held may have left: free then says nothing of why.
        let free = self.free.filter(|&free| self.asked.is_none_or(|asked| free < asked));
        let numbers = [(self.asked, "asked for"), (free, "free"), (self.limit, "is Cozy's limit")];
        let numbers: Vec<_> = numbers.iter().filter_map(|(bytes, what)| Some(format!("{} {what}", size((*bytes)?)))).collect();
        let numbers = if numbers.is_empty() { String::new() } else { format!(" ({})", numbers.join(", ")) };
        match (self.memory, self.at) {
            (Memory::Gpu, ShortAt::Lora) => {
                format!("The GPU ran out of memory{numbers}: use a smaller size, leave out the LoRA, or use a larger GPU.")
            }
            (Memory::Gpu, _) => format!("The GPU ran out of memory{numbers}: use a smaller size or a larger GPU."),
            (Memory::Ram, _) => {
                format!("The machine ran out of RAM{numbers}: use a smaller size, close other programs, or use a machine with more RAM.")
            }
        }
    }
}

/// For logs.
impl fmt::Display for Shortage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let memory = match self.memory {
            Memory::Gpu => "GPU",
            Memory::Ram => "RAM",
        };
        write!(f, "{memory} out of memory at {}", self.at)?;
        let numbers = [(self.asked, "asked"), (self.free, "free"), (self.reserved, "reserved"), (self.limit, "limit")];
        for (bytes, what) in numbers {
            if let Some(bytes) = bytes {
                write!(f, ", {what} {bytes} B")?;
            }
        }
        Ok(())
    }
}

fn size(bytes: u64) -> String {
    match bytes as f64 / f64::from(1 << 30) {
        gib if gib >= 1.0 => format!("{gib:.2} GiB"),
        _ => format!("{} MiB", bytes.div_ceil(1 << 20)),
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
        let sent = Shortage { asked: Some(3 << 30), free: Some(5), reserved: Some(6), limit: Some(7), ..Shortage::of(Memory::Ram, ShortAt::HostRamTier) };
        assert_eq!(read(serde_json::to_value(sent).unwrap()), Some(sent));
        assert_eq!(sent.to_string(), "RAM out of memory at host_ram_tier, asked 3221225472 B, free 5 B, reserved 6 B, limit 7 B");

        // Text where a name or a number belongs isn't read, whoever wrote the worker.
        let told = read(json!({ "memory": "gpu", "at": "/home/ann/secret", "asked": 1, "why": "a red fox" })).unwrap();
        assert_eq!(told.to_string(), "GPU out of memory at other, asked 1 B");
        assert_eq!(read(json!({ "memory": "/home/ann/secret" })), None);
        assert_eq!(read(json!({ "memory": "gpu", "asked": "a red fox" })), None);
    }

    #[test]
    fn a_person_reads_which_memory_was_short_and_what_helps() {
        let gpu = Shortage { asked: Some(12 << 30), free: Some(300 << 20), ..Shortage::of(Memory::Gpu, ShortAt::Step) };
        assert_eq!(gpu.in_words(), "The GPU ran out of memory (12.00 GiB asked for, 300 MiB free): use a smaller size or a larger GPU.");
        assert!(!Shortage { asked: Some(1), ..gpu }.in_words().contains("free"));
        let ram = Shortage { limit: Some(8 << 30), ..Shortage::of(Memory::Ram, ShortAt::HostRamTier) };
        assert_eq!(ram.in_words(), "The machine ran out of RAM (8.00 GiB is Cozy's limit): use a smaller size, close other programs, or use a machine with more RAM.");
        assert_ne!(gpu.code(), ram.code());
    }
}
