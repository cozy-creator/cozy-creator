//! Which experts stay on the card and in RAM, and how many of the rest are read ahead.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Card,
    Ram,
    Disk,
}

pub(crate) struct Placement {
    pub places: Vec<Place>,
    /// Slabs in RAM at a time of those that come from the disk. They take their share of the room in RAM.
    pub rooms: usize,
}

/// Places slabs of `bytes` each, which a step needs in this order and which make up `layers` layers alike.
///
/// What stays is spread evenly over the step, so every layer leaves the disk the same to do while its attention computes. The
/// rooms hold what a layer has on disk, but at most half of the room in RAM; two are the least that lets reading go on.
pub(crate) fn place(bytes: &[u64], layers: usize, card: u64, ram: u64) -> Placement {
    let all: u64 = bytes.iter().sum();
    let largest = bytes.iter().copied().max().unwrap_or(0);
    let (rooms, ram) = if all <= card.saturating_add(ram) {
        (0, ram)
    } else {
        let a_layer = (all - card - ram) / layers.max(1) as u64;
        let rooms = a_layer.min(ram / 2).div_ceil(largest).max(2);
        (rooms as usize, ram.saturating_sub(rooms * largest))
    };
    let stay = card.saturating_add(ram).min(all);
    let (mut seen, mut card_left, mut ram_left, mut kept) = (0u64, card, ram, 0u64);
    let places = bytes.iter().map(|&slab| {
        seen += slab;
        let due = (u128::from(stay) * u128::from(seen) / u128::from(all.max(1))) as u64;
        if kept + slab > due {
            return Place::Disk;
        }
        for (left, place) in [(&mut card_left, Place::Card), (&mut ram_left, Place::Ram)] {
            if slab <= *left {
                *left -= slab;
                kept += slab;
                return place;
            }
        }
        Place::Disk
    });
    Placement { places: places.collect(), rooms }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const SLAB: u64 = 57 << 20;

    /// The Flagship's experts in 4 bits: 36 layers of 128 slabs, about 257 GiB.
    fn placed(card: u64, ram: u64) -> (Placement, Vec<u64>) {
        let bytes = vec![SLAB; 36 * 128];
        let placed = place(&bytes, 36, card, ram);
        let from_disk = placed.places.chunks(128).map(|layer| layer.iter().filter(|&&p| p == Place::Disk).count() as u64 * SLAB);
        let from_disk = from_disk.collect();
        (placed, from_disk)
    }

    fn held(placed: &Placement, place: Place) -> u64 {
        placed.places.iter().filter(|&&p| p == place).count() as u64 * SLAB
    }

    #[test]
    fn no_more_is_held_than_there_is_room_for() {
        for (card, ram) in [(0, 0), (0, 10), (1, 50), (4, 140), (20, 230), (0, 300)] {
            let (placed, _) = placed(card * GIB, ram * GIB);
            let rooms = placed.rooms as u64 * SLAB;
            assert!(held(&placed, Place::Card) <= card * GIB, "card {card}");
            // Two rooms are needed in any case.
            assert!(held(&placed, Place::Ram) + rooms <= (ram * GIB).max(2 * SLAB), "RAM {ram}");
        }
    }

    #[test]
    fn every_layer_has_as_much_on_disk() {
        let (placed, from_disk) = placed(GIB, 50 * GIB);
        let (least, most) = (from_disk.iter().min().unwrap(), from_disk.iter().max().unwrap());
        assert!(most - least <= 2 * SLAB, "{least} to {most}");
        // What a layer has there is read while the one before computes.
        let rooms = placed.rooms as u64 * SLAB;
        assert!(rooms <= *most + SLAB && rooms + 2 * GIB > *least, "{rooms} for {most}");
        assert!(held(&placed, Place::Ram) + held(&placed, Place::Card) > 40 * GIB);
    }

    #[test]
    fn all_stays_if_there_is_room() {
        let (placed, _) = placed(20 * GIB, 240 * GIB);
        assert_eq!((placed.rooms, held(&placed, Place::Disk)), (0, 0));
    }
}
