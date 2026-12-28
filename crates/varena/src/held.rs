//! What allocations hold on a card, for a plan that counts it before it allocates.

/// Standard 2 MiB VMM physical slab granularity used everywhere in `varena`.
pub const SLAB_GRANULARITY: usize = 2 * 1024 * 1024;

const PAGE: u64 = SLAB_GRANULARITY as u64;

/// Size classes for small allocations (`4 KiB .. 1 MiB`), all carved from 2 MiB VMM slabs.
pub const SIZE_CLASSES: [usize; 9] = [
    4 * 1024,
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
];

#[inline]
pub(crate) fn size_class_index(bytes: usize) -> Option<usize> {
    SIZE_CLASSES.iter().position(|&c| bytes <= c)
}

/// What an allocation of `bytes` holds: a slot of a slab that others share, or whole pages of its own.
pub fn held_bytes(bytes: u64) -> u64 {
    match size_class_index(bytes as usize) {
        _ if bytes == 0 => 0,
        Some(class) => SIZE_CLASSES[class] as u64,
        None => bytes.next_multiple_of(PAGE),
    }
}

/// What allocations hold together: whole pages, and slabs filled by the small ones of each size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Held {
    pages: u64,
    slots: [u64; SIZE_CLASSES.len()],
}

impl Held {
    /// With one more allocation, of `bytes`.
    pub fn and(mut self, bytes: u64) -> Self {
        let held = match size_class_index(bytes as usize) {
            Some(class) => &mut self.slots[class],
            None => &mut self.pages,
        };
        *held += held_bytes(bytes);
        self
    }

    pub fn bytes(&self) -> u64 {
        self.pages + self.slots.iter().map(|slots| slots.next_multiple_of(PAGE)).sum::<u64>()
    }
}
