//! The words that Qwen4 has for things, rooms and where something stands, each with what it's worth.

/// Width, depth and height in metres of each kind of thing.
pub const THINGS: [(&str, [f64; 3]); 56] = [
    ("table", [1.4, 0.9, 0.75]), ("round_table", [1.2, 1.2, 0.75]), ("small_table", [0.7, 0.7, 0.72]), ("desk", [1.6, 0.8, 0.75]), ("counter", [2.4, 0.7, 1.05]),
    ("bench", [1.6, 0.45, 0.45]), ("chair", [0.45, 0.45, 0.45]), ("stool", [0.38, 0.38, 0.48]), ("armchair", [0.8, 0.75, 0.45]), ("sofa", [2., 0.85, 0.45]),
    ("bed", [1.5, 2.1, 0.55]), ("shelf", [1.6, 0.4, 2.1]), ("cupboard", [1.2, 0.6, 2.1]), ("stove", [0.8, 0.6, 0.9]), ("door", [1., 0.1, 2.1]),
    ("window", [1.3, 0.1, 1.2]), ("screen", [1., 0.15, 0.7]), ("pedestal", [0.5, 0.5, 1.1]), ("pillar", [0.6, 0.6, 3.]), ("tree", [0.6, 0.6, 4.]),
    ("car", [4.4, 1.8, 1.5]), ("bicycle", [1.7, 0.5, 1.1]), ("fire", [0.7, 0.7, 0.3]), ("bag", [0.34, 0.16, 0.28]), ("suitcase", [0.6, 0.25, 0.5]),
    ("basket", [0.45, 0.35, 0.3]), ("small_box", [0.3, 0.22, 0.18]), ("parcel", [0.4, 0.3, 0.3]), ("book", [0.24, 0.17, 0.04]), ("folder", [0.32, 0.24, 0.03]),
    ("key", [0.08, 0.04, 0.02]), ("phone", [0.16, 0.08, 0.02]), ("card", [0.09, 0.06, 0.01]), ("glass", [0.08, 0.08, 0.14]), ("plate", [0.26, 0.26, 0.03]),
    ("pot", [0.3, 0.3, 0.22]), ("knife", [0.25, 0.04, 0.03]), ("coat", [0.5, 0.4, 0.12]), ("cloth", [0.6, 0.45, 0.08]), ("umbrella", [0.1, 0.1, 0.85]), ("picture", [0.6, 0.06, 0.5]),
    ("lamp", [0.25, 0.25, 0.45]), ("ladder", [0.45, 0.1, 2.]), ("rod", [0.04, 0.04, 1.8]), ("tool", [0.3, 0.07, 0.05]), ("lift", [1.1, 0.1, 2.1]),
    ("boat", [4., 1.5, 0.8]), ("tray", [0.45, 0.32, 0.05]), ("cup", [0.09, 0.09, 0.12]), ("bottle", [0.09, 0.09, 0.3]), ("letter", [0.22, 0.15, 0.02]),
    ("flowers", [0.25, 0.25, 0.45]), ("statue", [0.25, 0.25, 0.5]), ("something_for_the_hand", [0.12, 0.12, 0.12]), ("case", [0.7, 0.26, 0.14]), ("something_like_a_crate", [0.6, 0.45, 0.4]),
];

/// The size of each kind of place. None: outdoors.
pub const PLACES: [(&str, Option<[f64; 3]>); 5] = [("small_room", Some([4., 3.5, 2.6])), ("room", Some([5.5, 5., 2.7])), ("large_room", Some([8., 7., 3.2])), ("hall", Some([12., 10., 5.])), ("outdoors", None)];

/// How something stands to something.
pub const WHERE: [&str; 15] = ["at", "on", "in", "in front of", "behind", "left of", "right of", "at the back wall", "at the left wall", "at the right wall", "in the middle", "on the left side", "on the right side", "at the front", "held by"];

const CARRIED: [&str; 28] = ["bag", "suitcase", "basket", "small_box", "parcel", "book", "folder", "key", "phone", "card", "glass", "plate", "pot", "knife", "coat", "cloth", "case", "umbrella", "ladder", "rod", "tool", "tray", "cup", "bottle", "letter", "flowers", "statue", "something_for_the_hand"];

pub(crate) fn size(kind: &str) -> Option<[f64; 3]> {
    THINGS.iter().find(|held| held.0 == kind).map(|held| held.1)
}

pub(crate) fn carried(kind: &str) -> bool {
    CARRIED.contains(&kind)
}

pub(crate) fn seat(kind: &str) -> bool {
    ["bench", "chair", "stool", "armchair", "sofa", "bed"].contains(&kind)
}

/// What somebody can lie on.
pub(crate) fn bed(kind: &str) -> bool {
    ["bed", "sofa", "bench"].contains(&kind)
}

/// What one sits down to, with something to eat or to write on.
pub(crate) fn by_table(kind: &str) -> bool {
    ["chair", "stool", "bench"].contains(&kind)
}

/// What somebody stands behind.
pub(crate) fn board(kind: &str) -> bool {
    ["counter", "desk", "table", "small_table"].contains(&kind)
}

/// What people come in and leave by.
pub(crate) fn door(kind: &str) -> bool {
    ["door", "lift"].contains(&kind)
}

pub(crate) fn round(kind: &str) -> bool {
    ["round_table", "cup", "bottle", "pillar", "fire", "tree", "stool"].contains(&kind)
}
