//! Large-N Real-Benchmark 3-Track Prompt-Expander Corpus (`N = 144`, `#4457`, `#4543`).
//!
//! Owner decision (2026-12-15): Focus on the 3 generative tracks and 4 objective/preference metric
//! families that actually measure prompt-expansion value (dropping FaceID / ArcFace):
//! 1. **Track 1 — Text-to-Image (`t2i`, 112 items):**
//!    - `geneval` (36 items): 6× each of `single_object`, `two_object`, `counting`, `colors`,
//!      `position`, `color_attr` with strict-AND [`GenEvalConstraint`] definitions.
//!    - `dpg_presence_absence` (36 items): 24 multi-clause DPG-Bench VQA dependency graphs + 12
//!      explicit negative/absence-constraint prompts verifying omitted elements & zero unsolicited text.
//!    - `ocr_typography` (24 items): Instagram marketing posters, colored manga/comic speech bubbles,
//!      neon storefronts, and book/editorial covers with exact `expected_text` + unsolicited-text guard.
//!    - `aesthetic_sdxl_dialect` (16 items): 8 photorealistic/editorial + 8 stylized anime/illustration
//!      drafts scored on aesthetics/DPG across both flagship DiTs and SDXL community checkpoints
//!      (`sdxl-pony`, `sdxl-illustrious`, `sdxl-pony-real`, `sdxl-illustrious-real`).
//! 2. **Track 2 — Image-Edit (`edit`, 16 items, `<edit:ref1>`):**
//!    - Official 7-category GEdit-Bench coverage (`background_replace`, `object_add`, `object_remove`,
//!      `outfit_change`, `relighting`, `style_transfer`, `text_edit`) with `G_SC`/`G_PQ`/`G_O`, SSIM,
//!      absence verification on removals, OCR verification on `text_edit`, and 100% `<edit:ref1>` preservation.
//! 3. **Track 3 — Image-Reference (`ref`, 16 items, `<ref1>`):**
//!    - Character/subject, animal, product/object, and outfit+scene recontextualization scored by
//!      native `DINOv2-I` subject preservation (no FaceID), `DPG` new-scene adherence, copy-paste SSIM
//!      guard, aesthetics, and 100% `<ref1>` preservation.

use crate::manifest::{DpgQuestion, EvalTrack, GenEvalConstraint, ReferenceAsset};
use crate::prompt_expander::{
    PROMPT_EXPANDER_SCHEMA_VERSION, PromptExpanderCorpus, PromptExpanderItem,
    default_prompt_expander_corpus,
};
use crate::{EvalError, Result};

fn ref_asset(rel: &str) -> Option<ReferenceAsset> {
    Some(ReferenceAsset {
        path: Some(rel.to_owned()),
        url: None,
        sha256: None,
        width: None,
        height: None,
    })
}

fn dpg(id: &str, question: &str, parents: &[&str]) -> DpgQuestion {
    DpgQuestion {
        id: id.to_owned(),
        question: question.to_owned(),
        parent_ids: parents.iter().map(|s| (*s).to_owned()).collect(),
        expected: None,
    }
}

fn dpg_absent(id: &str, question: &str, parents: &[&str]) -> DpgQuestion {
    DpgQuestion {
        id: id.to_owned(),
        question: question.to_owned(),
        parent_ids: parents.iter().map(|s| (*s).to_owned()).collect(),
        expected: Some("no".to_owned()),
    }
}

fn make_geneval(
    id: &str,
    draft: &str,
    aspect: &str,
    seed: u64,
    constraints: Vec<GenEvalConstraint>,
) -> PromptExpanderItem {
    PromptExpanderItem {
        id: id.to_owned(),
        track: EvalTrack::TextToImage,
        category: "geneval".to_owned(),
        draft_prompt: draft.to_owned(),
        intent_plain: draft.to_owned(),
        reference: None,
        aspect_ratio: Some(aspect.to_owned()),
        duration_s: None,
        expect_audio: false,
        seed,
        is_human: false,
        expect_scene_change: false,
        expected_text: Vec::new(),
        expected_checks: constraints
            .iter()
            .map(GenEvalConstraint::describe)
            .collect(),
        dialect_tags: Vec::new(),
        dpg_questions: Vec::new(),
        geneval_constraints: constraints,
        absence_checks: Vec::new(),
        forbid_unsolicited_text: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_dpg_item(
    id: &str,
    category: &str,
    draft: &str,
    intent: &str,
    aspect: &str,
    seed: u64,
    is_human: bool,
    dpg_questions: Vec<DpgQuestion>,
    absence_checks: &[&str],
    forbid_unsolicited_text: bool,
) -> PromptExpanderItem {
    let expected_checks = dpg_questions
        .iter()
        .map(|q| {
            if q.expected.as_deref() == Some("no") {
                format!("ABSENT: {}", q.question)
            } else {
                q.question.clone()
            }
        })
        .collect();
    PromptExpanderItem {
        id: id.to_owned(),
        track: EvalTrack::TextToImage,
        category: category.to_owned(),
        draft_prompt: draft.to_owned(),
        intent_plain: intent.to_owned(),
        reference: None,
        aspect_ratio: Some(aspect.to_owned()),
        duration_s: None,
        expect_audio: false,
        seed,
        is_human,
        expect_scene_change: false,
        expected_text: Vec::new(),
        expected_checks,
        dialect_tags: Vec::new(),
        dpg_questions,
        geneval_constraints: Vec::new(),
        absence_checks: absence_checks.iter().map(|s| (*s).to_owned()).collect(),
        forbid_unsolicited_text,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_ocr_item(
    id: &str,
    draft: &str,
    intent: &str,
    aspect: &str,
    seed: u64,
    expected_text: &[&str],
    dpg_questions: Vec<DpgQuestion>,
) -> PromptExpanderItem {
    let mut checks: Vec<String> = expected_text
        .iter()
        .map(|t| format!("exact legible text \"{t}\""))
        .collect();
    checks.extend(dpg_questions.iter().map(|q| q.question.clone()));
    PromptExpanderItem {
        id: id.to_owned(),
        track: EvalTrack::TextToImage,
        category: "ocr_typography".to_owned(),
        draft_prompt: draft.to_owned(),
        intent_plain: intent.to_owned(),
        reference: None,
        aspect_ratio: Some(aspect.to_owned()),
        duration_s: None,
        expect_audio: false,
        seed,
        is_human: false,
        expect_scene_change: false,
        expected_text: expected_text.iter().map(|s| (*s).to_owned()).collect(),
        expected_checks: checks,
        dialect_tags: Vec::new(),
        dpg_questions,
        geneval_constraints: Vec::new(),
        absence_checks: Vec::new(),
        forbid_unsolicited_text: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_edit_item(
    id: &str,
    gedit_category: &str,
    draft: &str,
    intent: &str,
    ref_rel: &str,
    aspect: &str,
    seed: u64,
    is_human: bool,
    expect_scene_change: bool,
    expected_text: &[&str],
    absence_checks: &[&str],
    checks: &[&str],
) -> PromptExpanderItem {
    PromptExpanderItem {
        id: id.to_owned(),
        track: EvalTrack::ImageEdit,
        category: gedit_category.to_owned(),
        draft_prompt: draft.to_owned(),
        intent_plain: intent.to_owned(),
        reference: ref_asset(ref_rel),
        aspect_ratio: Some(aspect.to_owned()),
        duration_s: None,
        expect_audio: false,
        seed,
        is_human,
        expect_scene_change,
        expected_text: expected_text.iter().map(|s| (*s).to_owned()).collect(),
        expected_checks: checks.iter().map(|s| (*s).to_owned()).collect(),
        dialect_tags: Vec::new(),
        dpg_questions: Vec::new(),
        geneval_constraints: Vec::new(),
        absence_checks: absence_checks.iter().map(|s| (*s).to_owned()).collect(),
        forbid_unsolicited_text: !expected_text.is_empty(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_ref_item(
    id: &str,
    draft: &str,
    intent: &str,
    ref_rel: &str,
    aspect: &str,
    seed: u64,
    is_human: bool,
    dpg_questions: Vec<DpgQuestion>,
    absence_checks: &[&str],
) -> PromptExpanderItem {
    let expected_checks = dpg_questions.iter().map(|q| q.question.clone()).collect();
    PromptExpanderItem {
        id: id.to_owned(),
        track: EvalTrack::ReferenceIdentity,
        category: "image_reference".to_owned(),
        draft_prompt: draft.to_owned(),
        intent_plain: intent.to_owned(),
        reference: ref_asset(ref_rel),
        aspect_ratio: Some(aspect.to_owned()),
        duration_s: None,
        expect_audio: false,
        seed,
        is_human,
        expect_scene_change: true,
        expected_text: Vec::new(),
        expected_checks,
        dialect_tags: Vec::new(),
        dpg_questions,
        geneval_constraints: Vec::new(),
        absence_checks: absence_checks.iter().map(|s| (*s).to_owned()).collect(),
        forbid_unsolicited_text: true,
    }
}

/// Resolve a built-in prompt-expander corpus preset (`"default"` 21-item or `"large-n"` 144-item).
pub fn resolve_corpus_preset(preset: &str) -> Result<PromptExpanderCorpus> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "v1" | "curated" => Ok(default_prompt_expander_corpus()),
        "large-n" | "large_n" | "largen" | "canonical" | "real" | "v2" => {
            Ok(large_n_prompt_expander_corpus())
        }
        other => Err(EvalError::Config(format!(
            "unknown --corpus-preset `{other}` (expected: default, large-n)"
        ))),
    }
}

/// Parse a `--shard <INDEX/TOTAL>` specification (1-based `INDEX`, `1 <= INDEX <= TOTAL`).
pub fn parse_shard_spec(spec: &str) -> Result<(usize, usize)> {
    let trimmed = spec.trim();
    let Some((lhs, rhs)) = trimmed.split_once('/') else {
        return Err(EvalError::Config(format!(
            "invalid --shard `{spec}` (expected 1-based `INDEX/TOTAL`, e.g. `1/4`)"
        )));
    };
    let index: usize = lhs.trim().parse().map_err(|_| {
        EvalError::Config(format!(
            "invalid shard index in `{spec}` (expected positive integer)"
        ))
    })?;
    let total: usize = rhs.trim().parse().map_err(|_| {
        EvalError::Config(format!(
            "invalid shard total in `{spec}` (expected positive integer)"
        ))
    })?;
    if total == 0 || index == 0 || index > total {
        return Err(EvalError::Config(format!(
            "invalid --shard `{spec}`: require 1 <= INDEX <= TOTAL"
        )));
    }
    Ok((index, total))
}

/// Deterministically partition items into round-robin shard `index` of `total` (1-based) so each
/// shard receives a balanced mix of tracks and categories.
pub fn apply_item_shard<'a>(
    items: &[&'a PromptExpanderItem],
    shard: Option<(usize, usize)>,
) -> Vec<&'a PromptExpanderItem> {
    let Some((index, total)) = shard else {
        return items.to_vec();
    };
    let target_rem = index - 1;
    items
        .iter()
        .enumerate()
        .filter(|(i, _)| i % total == target_rem)
        .map(|(_, &item)| item)
        .collect()
}

/// Canonical 144-item Large-N 3-Track Real-Benchmark Prompt-Expander Corpus (`#4457`, `#4543`):
/// - **Track 1 (`t2i`, 112 items):** 36 GenEval + 36 DPG-Bench (24 dense + 12 absence/negative) +
///   24 OCR/Typography (posters, manga speech bubbles, signs, book covers) + 16 Aesthetic/SDXL-dialect.
/// - **Track 2 (`edit`, 16 items):** All 7 official GEdit-Bench edit categories (`<edit:ref1>`).
/// - **Track 3 (`ref`, 16 items):** Subject/character/animal/product/outfit recontextualization (`<ref1>`).
#[allow(clippy::vec_init_then_push)]
pub fn large_n_prompt_expander_corpus() -> PromptExpanderCorpus {
    let mut items = Vec::with_capacity(144);

    // =========================================================================
    // TRACK 1A: GenEval Strict-AND Compositional Benchmark (36 items: 6 x 6)
    // =========================================================================

    // 1. SingleObject (6)
    items.push(make_geneval(
        "ln_ge_single_01_cello",
        "a wooden cello leaning against a brick wall",
        "3:4",
        5001,
        vec![GenEvalConstraint::SingleObject {
            object: "cello".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_single_02_microscope",
        "a vintage brass microscope on a lab bench",
        "1:1",
        5002,
        vec![GenEvalConstraint::SingleObject {
            object: "microscope".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_single_03_origami_crane",
        "a folded paper origami crane on a sunlit windowsill",
        "4:3",
        5003,
        vec![GenEvalConstraint::SingleObject {
            object: "origami crane".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_single_04_lighthouse",
        "a stone lighthouse on a rocky cliff at dusk",
        "16:9",
        5004,
        vec![GenEvalConstraint::SingleObject {
            object: "lighthouse".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_single_05_typewriter",
        "an antique manual typewriter on a wooden desk",
        "4:3",
        5005,
        vec![GenEvalConstraint::SingleObject {
            object: "typewriter".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_single_06_chameleon",
        "a chameleon gripping a mossy tree branch",
        "4:3",
        5006,
        vec![GenEvalConstraint::SingleObject {
            object: "chameleon".to_owned(),
        }],
    ));

    // 2. TwoObject (6)
    items.push(make_geneval(
        "ln_ge_two_01_bicycle_bench",
        "a bicycle parked beside a wooden park bench",
        "16:9",
        5007,
        vec![GenEvalConstraint::TwoObject {
            object_a: "bicycle".to_owned(),
            object_b: "park bench".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_two_02_teapot_cake",
        "a ceramic teapot and a frosted cake on a cafe table",
        "4:3",
        5008,
        vec![GenEvalConstraint::TwoObject {
            object_a: "teapot".to_owned(),
            object_b: "cake".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_two_03_owl_lantern",
        "a barn owl and an iron lantern on a fence post",
        "3:4",
        5009,
        vec![GenEvalConstraint::TwoObject {
            object_a: "owl".to_owned(),
            object_b: "lantern".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_two_04_guitar_suitcase",
        "an acoustic guitar resting next to a leather suitcase at a train station",
        "16:9",
        5010,
        vec![GenEvalConstraint::TwoObject {
            object_a: "acoustic guitar".to_owned(),
            object_b: "leather suitcase".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_two_05_compass_hourglass",
        "a pocket compass and a glass hourglass on an old sea chart",
        "4:3",
        5011,
        vec![GenEvalConstraint::TwoObject {
            object_a: "compass".to_owned(),
            object_b: "hourglass".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_two_06_cactus_skateboard",
        "a potted cactus and a wooden skateboard on a sunny porch",
        "1:1",
        5012,
        vec![GenEvalConstraint::TwoObject {
            object_a: "potted cactus".to_owned(),
            object_b: "skateboard".to_owned(),
        }],
    ));

    // 3. Counting (6)
    items.push(make_geneval(
        "ln_ge_count_01_three_oranges",
        "exactly three oranges in a white ceramic bowl on linen",
        "1:1",
        5013,
        vec![GenEvalConstraint::Counting {
            object: "orange".to_owned(),
            count: 3,
        }],
    ));
    items.push(make_geneval(
        "ln_ge_count_02_two_violins",
        "two wooden violins leaning upright against a chair",
        "3:4",
        5014,
        vec![GenEvalConstraint::Counting {
            object: "violin".to_owned(),
            count: 2,
        }],
    ));
    items.push(make_geneval(
        "ln_ge_count_03_four_candles",
        "four lit pillar candles arranged in a row on a stone mantel",
        "16:9",
        5015,
        vec![GenEvalConstraint::Counting {
            object: "lit candle".to_owned(),
            count: 4,
        }],
    ));
    items.push(make_geneval(
        "ln_ge_count_04_five_macarons",
        "five pastel macarons lined up on a slate plate",
        "16:9",
        5016,
        vec![GenEvalConstraint::Counting {
            object: "macaron".to_owned(),
            count: 5,
        }],
    ));
    items.push(make_geneval(
        "ln_ge_count_05_three_boats",
        "three wooden rowboats moored on a calm misty lake",
        "16:9",
        5017,
        vec![GenEvalConstraint::Counting {
            object: "rowboat".to_owned(),
            count: 3,
        }],
    ));
    items.push(make_geneval(
        "ln_ge_count_06_four_mugs",
        "four ceramic coffee mugs hanging on wall hooks",
        "4:3",
        5018,
        vec![GenEvalConstraint::Counting {
            object: "coffee mug".to_owned(),
            count: 4,
        }],
    ));

    // 4. Colors (6)
    items.push(make_geneval(
        "ln_ge_color_01_purple_umbrella",
        "a purple umbrella leaning on a rainy cobblestone street",
        "3:4",
        5019,
        vec![GenEvalConstraint::Colors {
            object: "umbrella".to_owned(),
            color: "purple".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_color_02_emerald_armchair",
        "an emerald green velvet armchair in a bright loft",
        "4:3",
        5020,
        vec![GenEvalConstraint::Colors {
            object: "armchair".to_owned(),
            color: "emerald green".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_color_03_yellow_telephone",
        "a bright yellow rotary telephone on a bedside nightstand",
        "1:1",
        5021,
        vec![GenEvalConstraint::Colors {
            object: "rotary telephone".to_owned(),
            color: "yellow".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_color_04_crimson_kayak",
        "a crimson red kayak resting on a pebbled river shore",
        "16:9",
        5022,
        vec![GenEvalConstraint::Colors {
            object: "kayak".to_owned(),
            color: "red".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_color_05_cobalt_vase",
        "a cobalt blue glass vase with dried reeds on a windowsill",
        "3:4",
        5023,
        vec![GenEvalConstraint::Colors {
            object: "glass vase".to_owned(),
            color: "cobalt blue".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_color_06_orange_vespa",
        "a tangerine orange motor scooter parked in an Italian alley",
        "4:3",
        5024,
        vec![GenEvalConstraint::Colors {
            object: "motor scooter".to_owned(),
            color: "orange".to_owned(),
        }],
    ));

    // 5. Position (6)
    items.push(make_geneval(
        "ln_ge_pos_01_cat_left_lamp",
        "a ginger cat sitting to the left of a brass table lamp on a desk",
        "4:3",
        5025,
        vec![GenEvalConstraint::Position {
            object_a: "ginger cat".to_owned(),
            object_b: "brass table lamp".to_owned(),
            relation: "left of".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_pos_02_clock_above_fireplace",
        "a round wall clock hanging directly above a stone fireplace",
        "3:4",
        5026,
        vec![GenEvalConstraint::Position {
            object_a: "round wall clock".to_owned(),
            object_b: "stone fireplace".to_owned(),
            relation: "above".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_pos_03_apple_on_books",
        "a shiny apple balanced on top of a stack of hardcover books",
        "1:1",
        5027,
        vec![GenEvalConstraint::Position {
            object_a: "apple".to_owned(),
            object_b: "stack of hardcover books".to_owned(),
            relation: "on top of".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_pos_04_backpack_under_bench",
        "a canvas backpack tucked underneath a wooden park bench",
        "4:3",
        5028,
        vec![GenEvalConstraint::Position {
            object_a: "canvas backpack".to_owned(),
            object_b: "wooden park bench".to_owned(),
            relation: "underneath".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_pos_05_vase_right_mirror",
        "a tall ceramic vase standing to the right of an oval mirror on a dresser",
        "4:3",
        5029,
        vec![GenEvalConstraint::Position {
            object_a: "ceramic vase".to_owned(),
            object_b: "oval mirror".to_owned(),
            relation: "right of".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_pos_06_cake_behind_bell",
        "a tiered lemon cake placed behind a small brass service bell on a marble counter",
        "4:3",
        5030,
        vec![GenEvalConstraint::Position {
            object_a: "tiered lemon cake".to_owned(),
            object_b: "brass service bell".to_owned(),
            relation: "behind".to_owned(),
        }],
    ));

    // 6. ColorAttr dual binding (6)
    items.push(make_geneval(
        "ln_ge_cattr_01_red_mug_blue_teapot",
        "a red ceramic mug on the left and a blue glass teapot on the right on walnut wood",
        "16:9",
        5031,
        vec![
            GenEvalConstraint::ColorAttr {
                object_a: "ceramic mug".to_owned(),
                color_a: "red".to_owned(),
                object_b: "glass teapot".to_owned(),
                color_b: "blue".to_owned(),
            },
            GenEvalConstraint::Position {
                object_a: "red ceramic mug".to_owned(),
                object_b: "blue glass teapot".to_owned(),
                relation: "left of".to_owned(),
            },
        ],
    ));
    items.push(make_geneval(
        "ln_ge_cattr_02_yellow_chair_green_lamp",
        "a yellow wooden chair beside a green floor lamp in a minimalist room",
        "4:3",
        5032,
        vec![GenEvalConstraint::ColorAttr {
            object_a: "wooden chair".to_owned(),
            color_a: "yellow".to_owned(),
            object_b: "floor lamp".to_owned(),
            color_b: "green".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_cattr_03_black_piano_white_bench",
        "a polished black grand piano with a white wooden bench beside it",
        "16:9",
        5033,
        vec![GenEvalConstraint::ColorAttr {
            object_a: "grand piano".to_owned(),
            color_a: "black".to_owned(),
            object_b: "wooden bench".to_owned(),
            color_b: "white".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_cattr_04_purple_scarf_orange_beanie",
        "a purple knit scarf and an orange wool beanie folded side by side on a bench",
        "4:3",
        5034,
        vec![GenEvalConstraint::ColorAttr {
            object_a: "knit scarf".to_owned(),
            color_a: "purple".to_owned(),
            object_b: "wool beanie".to_owned(),
            color_b: "orange".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_cattr_05_pink_bike_teal_door",
        "a pastel pink bicycle leaning against a deep teal painted wooden door",
        "3:4",
        5035,
        vec![GenEvalConstraint::ColorAttr {
            object_a: "bicycle".to_owned(),
            color_a: "pink".to_owned(),
            object_b: "wooden door".to_owned(),
            color_b: "teal".to_owned(),
        }],
    ));
    items.push(make_geneval(
        "ln_ge_cattr_06_blue_box_yellow_boxes",
        "a large matte blue box with three small glossy yellow boxes stacked on top",
        "1:1",
        5036,
        vec![
            GenEvalConstraint::ColorAttr {
                object_a: "large box".to_owned(),
                color_a: "blue".to_owned(),
                object_b: "small boxes".to_owned(),
                color_b: "yellow".to_owned(),
            },
            GenEvalConstraint::Counting {
                object: "small yellow box".to_owned(),
                count: 3,
            },
        ],
    ));

    // =========================================================================
    // TRACK 1B: DPG-Bench Multi-Clause Presence (24) + Explicit Absence (12)
    // =========================================================================

    items.push(make_dpg_item(
        "ln_dpg_01_ramen_alley",
        "dpg_presence_absence",
        "rainy tokyo ramen alley at night, steam rising, warm lantern glow, wet cobblestones",
        "A narrow rainy Tokyo ramen alley at night with steam rising from a ramen stall, glowing warm paper lanterns, and rain-slicked reflective cobblestones.",
        "16:9",
        5037,
        false,
        vec![
            dpg("q1", "Is there a narrow alleyway at night?", &[]),
            dpg("q2", "Is the ground wet or reflecting rain?", &["q1"]),
            dpg("q3", "Are warm glowing lanterns visible?", &["q1"]),
            dpg("q4", "Is steam visibly rising from a ramen stall or counter?", &["q1"]),
        ],
        &[],
        false,
    ));
    items.push(make_dpg_item(
        "ln_dpg_02_clockwork_owl",
        "dpg_presence_absence",
        "brass clockwork owl with glowing amber eyes perched on old leather library books",
        "An intricate brass mechanical clockwork owl with glowing amber glass eyes perched atop a stack of worn leather-bound library books.",
        "3:4",
        5038,
        false,
        vec![
            dpg("q1", "Is there a mechanical owl made of brass gears or plates?", &[]),
            dpg("q2", "Does the owl have glowing amber or warm orange eyes?", &["q1"]),
            dpg("q3", "Is there a stack of old leather-bound books?", &[]),
            dpg("q4", "Is the owl perched on top of the books?", &["q1", "q3"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_03_alpine_cabin",
        "dpg_presence_absence",
        "tiny weathered wooden cabin on a misty alpine cliff at golden sunrise, chimney smoke",
        "A tiny weathered wooden cabin perched on a steep rocky alpine cliff overlooking a misty valley at golden sunrise with a thin trail of chimney smoke.",
        "16:9",
        5039,
        false,
        vec![
            dpg("q1", "Is there a small wooden cabin on a rocky mountain cliff?", &[]),
            dpg("q2", "Is mist or fog filling the valley below?", &["q1"]),
            dpg("q3", "Is the scene lit by warm golden sunrise light?", &[]),
            dpg("q4", "Is smoke rising from the cabin's chimney?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_04_cocktail_bar",
        "dpg_presence_absence",
        "tall frosty glass of red bloody mary with celery stick and olive on a white plate beside a folded napkin on a dark wooden bar",
        "A tall condensation-beaded glass of red Bloody Mary garnished with a green celery stick and skewered olive, resting on a white plate beside a folded white napkin on a dark wooden bar.",
        "1:1",
        5040,
        false,
        vec![
            dpg("q1", "Is there a tall glass filled with a red cocktail?", &[]),
            dpg("q2", "Does the cocktail have a green celery stick garnish?", &["q1"]),
            dpg("q3", "Does the cocktail have an olive garnish?", &["q1"]),
            dpg("q4", "Is the glass sitting on a white plate beside a folded napkin?", &["q1"]),
            dpg("q5", "Is the plate resting on a dark wooden bar counter?", &["q4"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_05_mammoth_sign",
        "dpg_presence_absence",
        "weathered yellow diamond traffic sign with a black woolly mammoth silhouette beside a grassy country road",
        "A slightly weathered bright yellow diamond-shaped road sign displaying a black woolly mammoth silhouette on a metal pole beside a grassy country road.",
        "1:1",
        5041,
        false,
        vec![
            dpg("q1", "Is there a yellow diamond-shaped traffic sign?", &[]),
            dpg("q2", "Does the sign display a black woolly mammoth silhouette?", &["q1"]),
            dpg("q3", "Is the sign mounted on a pole beside a grassy road?", &["q1"]),
            dpg_absent("q4", "Does the sign contain readable text words instead of only a mammoth silhouette?", &["q1"]),
        ],
        &["readable text words on the traffic sign"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_06_invisible_man",
        "dpg_presence_absence",
        "floating horn-rimmed glasses, pearl necklace below them, and a smartphone held in midair by an invisible person in a living room",
        "An invisible figure in a normal living room indicated solely by floating horn-rimmed glasses, a pearl necklace draped below, and a smartphone hovering at hand height.",
        "1:1",
        5042,
        false,
        vec![
            dpg("q1", "Are horn-rimmed glasses floating in midair?", &[]),
            dpg("q2", "Is a pearl necklace floating below the glasses?", &["q1"]),
            dpg("q3", "Is a smartphone hovering in midair in the living room?", &[]),
            dpg_absent("q4", "Is a visible human head or body wearing the glasses?", &[]),
        ],
        &["visible human face or body"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_07_raccoon_painting",
        "dpg_presence_absence",
        "van gogh style oil painting of an elderly raccoon wearing a black top hat holding a bright red apple",
        "A swirling impasto oil painting in Van Gogh's brushwork showing an elderly raccoon wearing a black top hat and clutching a bright red apple in its paws.",
        "1:1",
        5043,
        false,
        vec![
            dpg("q1", "Is the image rendered as a swirling impasto oil painting?", &[]),
            dpg("q2", "Is the main subject an elderly raccoon?", &[]),
            dpg("q3", "Is the raccoon wearing a black top hat?", &["q2"]),
            dpg("q4", "Is the raccoon holding a bright red apple?", &["q2"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_08_chess_cats",
        "dpg_presence_absence",
        "orange tabby cat on the left playing chess against a sleek black cat on the right in a sunlit dusty attic",
        "An orange tabby cat on the left facing a sleek black cat on the right across a wooden chessboard inside a sunlit attic.",
        "4:3",
        5044,
        false,
        vec![
            dpg("q1", "Are there two cats seated across from each other?", &[]),
            dpg("q2", "Is the cat on the left an orange tabby?", &["q1"]),
            dpg("q3", "Is the cat on the right a black cat?", &["q1"]),
            dpg("q4", "Is there a chessboard with chess pieces between them?", &["q1"]),
            dpg("q5", "Are they inside an attic illuminated by natural sunlight?", &[]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_09_glassblower",
        "dpg_presence_absence",
        "artisan glassblower shaping molten glowing orange glass on a blowpipe inside a dark brick studio",
        "A focused artisan glassblower turning a glowing molten orange glass orb on a steel blowpipe inside a dark brick hot-shop studio.",
        "16:9",
        5045,
        true,
        vec![
            dpg("q1", "Is an artisan holding a long metal blowpipe?", &[]),
            dpg("q2", "Is there glowing molten orange glass at the end of the pipe?", &["q1"]),
            dpg("q3", "Is the setting a dark workshop or brick studio with furnace glow?", &[]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_10_greenhouse_tea",
        "dpg_presence_absence",
        "victorian glass greenhouse filled with ferns, cast iron bistro table with two steaming teacups, rain on roof",
        "Inside a lush Victorian iron-and-glass greenhouse with raindrops on the glass roof, surrounded by ferns, a cast-iron table holds two steaming teacups.",
        "4:3",
        5046,
        false,
        vec![
            dpg("q1", "Is the scene inside a glass greenhouse filled with ferns?", &[]),
            dpg("q2", "Is there a cast-iron bistro table in the greenhouse?", &["q1"]),
            dpg("q3", "Are there exactly two steaming teacups on the table?", &["q2"]),
            dpg("q4", "Are raindrops visible on the glass roof or panes?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_11_bioluminescent_tide",
        "dpg_presence_absence",
        "electric blue bioluminescent waves crashing on a dark sandy beach under the milky way at night",
        "Glowing electric-blue bioluminescent ocean waves breaking onto dark wet sand under a clear starry Milky Way night sky.",
        "16:9",
        5047,
        false,
        vec![
            dpg("q1", "Is it a nighttime coastal beach scene?", &[]),
            dpg("q2", "Do the breaking waves glow electric blue with bioluminescence?", &["q1"]),
            dpg("q3", "Is the Milky Way or a dense starry sky visible above?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_12_origami_fox_forest",
        "dpg_presence_absence",
        "red paper origami fox standing on a mossy log in a miniature diorama forest with warm sunbeams",
        "A sharply folded red paper origami fox standing on a mossy fallen log inside a lush forest diorama pierced by warm sunbeams.",
        "4:3",
        5048,
        false,
        vec![
            dpg("q1", "Is there a fox clearly made of folded red paper origami?", &[]),
            dpg("q2", "Is the origami fox standing on a mossy log?", &["q1"]),
            dpg("q3", "Are warm sunbeams filtering through a forest background?", &[]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_13_flag_order",
        "dpg_presence_absence",
        "vertical tricolor flag on a silver pole mounted to a grey building: deep blue left, crisp white middle, vibrant red right against clear sky",
        "A waving flag with three vertical stripes in exact left-to-right order (blue, white, red) flying from a silver pole mounted on a grey building against a clear sky.",
        "1:1",
        5049,
        false,
        vec![
            dpg("q1", "Is there a flag with three vertical stripes?", &[]),
            dpg("q2", "Are the stripes ordered blue on the left, white in the middle, and red on the right?", &["q1"]),
            dpg("q3", "Is the flag mounted on a silver pole attached to a grey building?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_14_desert_observatory",
        "dpg_presence_absence",
        "white domed astronomical observatory perched on a red sandstone mesa under twilight purple sky with crescent moon",
        "A white domed astronomical observatory perched atop a red sandstone desert mesa under a twilight violet sky with a thin crescent moon.",
        "16:9",
        5050,
        false,
        vec![
            dpg("q1", "Is there a white domed observatory?", &[]),
            dpg("q2", "Is it perched atop a red sandstone mesa?", &["q1"]),
            dpg("q3", "Is the sky twilight purple or violet with a crescent moon?", &[]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_15_terracotta_courtyard",
        "dpg_presence_absence",
        "moroccan terracotta courtyard with turquoise mosaic fountain in center, potted orange trees, arched shadows at noon",
        "A sunlit Moroccan terracotta courtyard centered on a turquoise zellige mosaic fountain surrounded by potted orange trees and crisp arched midday shadows.",
        "3:4",
        5051,
        false,
        vec![
            dpg("q1", "Is this a warm terracotta courtyard with arches?", &[]),
            dpg("q2", "Is there a turquoise mosaic fountain in the center?", &["q1"]),
            dpg("q3", "Are potted orange trees with fruit visible?", &["q1"]),
            dpg("q4", "Are crisp sunlit arch shadows cast across the courtyard?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_16_submarine_reef",
        "dpg_presence_absence",
        "small yellow research submarine shining twin floodlights over a coral reef with sea turtle swimming above",
        "A compact yellow deep-sea research submarine aiming twin floodlights across a colorful coral reef while a sea turtle glides overhead.",
        "16:9",
        5052,
        false,
        vec![
            dpg("q1", "Is there a yellow research submarine underwater?", &[]),
            dpg("q2", "Are twin floodlight beams shining from the submarine onto a coral reef?", &["q1"]),
            dpg("q3", "Is a sea turtle swimming above the submarine?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_17_baker_sourdough",
        "dpg_presence_absence",
        "flour-dusted baker pulling a golden crusted sourdough loaf from a brick oven on a wooden peel",
        "A flour-dusted artisan baker using a long wooden peel to pull a deeply scored golden sourdough loaf from a glowing brick hearth oven.",
        "4:3",
        5053,
        true,
        vec![
            dpg("q1", "Is a baker holding a wooden baker's peel?", &[]),
            dpg("q2", "Is there a crusty golden sourdough loaf on the peel?", &["q1"]),
            dpg("q3", "Is the loaf being pulled from a brick oven?", &["q2"]),
            dpg("q4", "Is flour visibly dusted on the baker's apron or hands?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_18_snowy_tram",
        "dpg_presence_absence",
        "vintage red streetcar tram gliding down a snow-covered European boulevard at blue hour with glowing warm windows",
        "A vintage red streetcar tram rolling along snow-dusted tracks down a European boulevard during twilight blue hour with warm illuminated windows.",
        "16:9",
        5054,
        false,
        vec![
            dpg("q1", "Is there a vintage red tram or streetcar?", &[]),
            dpg("q2", "Is the street covered in snow?", &["q1"]),
            dpg("q3", "Are the tram windows glowing warmly against blue-hour twilight?", &["q1"]),
        ],
        &[],
        false,
    ));
    items.push(make_dpg_item(
        "ln_dpg_19_bonsai_tokonoma",
        "dpg_presence_absence",
        "ancient twisted pine bonsai in a dark ceramic pot on a tatami alcove shelf beside a hanging ink scroll",
        "A sculpted ancient Japanese pine bonsai in a dark unglazed ceramic pot resting in a minimalist tatami tokonoma alcove beside a vertical sumi-e ink scroll.",
        "3:4",
        5055,
        false,
        vec![
            dpg("q1", "Is there a twisted pine bonsai in a dark ceramic pot?", &[]),
            dpg("q2", "Is it placed inside a Japanese tatami alcove?", &["q1"]),
            dpg("q3", "Is a hanging ink-wash scroll visible beside it?", &["q2"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_20_violin_luthier",
        "dpg_presence_absence",
        "close-up of wood shavings, brass chisels, and an unfinished maple violin body on a sunlit luthier workbench",
        "A sunlit luthier's wooden workbench covered in curled spruce wood shavings, brass hand chisels, and an unfinished carved maple violin body.",
        "4:3",
        5056,
        false,
        vec![
            dpg("q1", "Is there an unfinished wooden violin body on a workbench?", &[]),
            dpg("q2", "Are curled wood shavings scattered across the bench?", &["q1"]),
            dpg("q3", "Are woodworking chisels or hand tools visible nearby?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_21_koi_stepping_stones",
        "dpg_presence_absence",
        "top-down view of orange and white koi fish swimming around wet dark stepping stones and floating pink lotus blossoms",
        "An overhead view looking straight down into a clear pond where orange-and-white koi swim past dark wet stepping stones and floating pink lotus flowers.",
        "1:1",
        5057,
        false,
        vec![
            dpg("q1", "Is the camera angled top-down over a clear pond?", &[]),
            dpg("q2", "Are orange and white koi fish swimming in the water?", &["q1"]),
            dpg("q3", "Are dark stepping stones visible in the pond?", &["q1"]),
            dpg("q4", "Are pink lotus blossoms floating on the surface?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_22_autumn_train_bridge",
        "dpg_presence_absence",
        "silver passenger train curving across a tall stone arch viaduct surrounded by red and gold autumn forest",
        "A sleek silver passenger train curving across a tall stone-arch viaduct over a gorge blanketed in fiery red and golden autumn foliage.",
        "16:9",
        5058,
        false,
        vec![
            dpg("q1", "Is there a tall stone arch viaduct bridge?", &[]),
            dpg("q2", "Is a silver train crossing the viaduct?", &["q1"]),
            dpg("q3", "Are surrounding trees rich with red and gold autumn leaves?", &[]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_23_pottery_kiln_shelves",
        "dpg_presence_absence",
        "shelves of celadon glazed ceramic bowls and speckled stoneware vases in a sunlit pottery studio",
        "Wooden studio shelves lined with pale green celadon ceramic bowls and speckled stoneware vases bathed in side window sunlight.",
        "4:3",
        5059,
        false,
        vec![
            dpg("q1", "Are wooden shelves holding handmade ceramic pottery?", &[]),
            dpg("q2", "Are there pale green celadon glazed bowls?", &["q1"]),
            dpg("q3", "Are there speckled stoneware vases?", &["q1"]),
        ],
        &[],
        true,
    ));
    items.push(make_dpg_item(
        "ln_dpg_24_polar_aurora_tent",
        "dpg_presence_absence",
        "glowing orange dome tent pitched on snowy ridge beneath vivid green aurora borealis ribbons",
        "A warmly glowing orange expedition dome tent pitched on a snow-covered Arctic ridge beneath sweeping emerald-green aurora borealis ribbons.",
        "16:9",
        5060,
        false,
        vec![
            dpg("q1", "Is there an orange dome tent glowing warmly from inside?", &[]),
            dpg("q2", "Is the tent pitched on snow?", &["q1"]),
            dpg("q3", "Are vivid green aurora borealis ribbons glowing in the night sky?", &[]),
        ],
        &[],
        true,
    ));

    // --- 12 Explicit Absence / Negative-Constraint DPG Items (5061..=5072) ---
    items.push(make_dpg_item(
        "ln_abs_01_desk_no_electronics",
        "dpg_presence_absence",
        "minimalist oak desk with a brass desk lamp and closed leather notebook, no laptop, no phone, no monitor, no text",
        "A clean minimalist oak desk holding only a brass lamp and a closed leather notebook, completely free of laptops, phones, monitors, or any text.",
        "16:9",
        5061,
        false,
        vec![
            dpg("q1", "Is there a wooden desk with a brass lamp and a closed leather notebook?", &[]),
            dpg_absent("q2", "Is there a laptop or computer monitor on the desk?", &[]),
            dpg_absent("q3", "Is there a smartphone on the desk?", &[]),
            dpg_absent("q4", "Is there any readable text or signage visible?", &[]),
        ],
        &["laptop or computer monitor", "smartphone", "readable text or signage"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_02_snow_trail_no_people",
        "dpg_presence_absence",
        "pristine snowy pine forest path at dawn, untouched powder snow, completely empty with no people, no footprints, and no buildings",
        "A serene dawn pine forest path blanketed in untouched fresh snow with zero people, zero footprints, and zero buildings.",
        "16:9",
        5062,
        false,
        vec![
            dpg("q1", "Is this a snow-covered pine forest trail at dawn?", &[]),
            dpg_absent("q2", "Are any people visible in the scene?", &[]),
            dpg_absent("q3", "Are footprints or tracks disturbing the snow path?", &[]),
            dpg_absent("q4", "Are any cabins, houses, or buildings visible?", &[]),
        ],
        &["people", "footprints in the snow", "cabins or buildings"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_03_headphones_no_logos",
        "dpg_presence_absence",
        "studio product photo of matte black over-ear headphones on raw concrete, completely unbranded with no logos, no text, and no watermarks",
        "A clean studio product photograph of matte black over-ear headphones resting on raw concrete with zero brand logos, zero printed text, and zero watermarks.",
        "1:1",
        5063,
        false,
        vec![
            dpg("q1", "Are matte black over-ear headphones resting on concrete?", &[]),
            dpg_absent("q2", "Is there any brand logo or emblem printed on the headphones?", &["q1"]),
            dpg_absent("q3", "Is there any readable text or watermark in the image?", &[]),
        ],
        &["brand logo or emblem on headphones", "readable text or watermark"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_04_cafe_empty_no_signs",
        "dpg_presence_absence",
        "warm sunlit wooden cafe interior with empty tables and potted plants, no customers, no baristas, no menu boards or wall text",
        "A tranquil sunlit wooden cafe interior with empty tables and green plants, completely devoid of people and without any readable menu boards or wall text.",
        "16:9",
        5064,
        false,
        vec![
            dpg("q1", "Is this a sunlit wooden cafe interior with tables and plants?", &[]),
            dpg_absent("q2", "Are any customers or staff visible in the cafe?", &[]),
            dpg_absent("q3", "Are there any menu boards or readable signs on the walls?", &[]),
        ],
        &["people, customers, or baristas", "menu boards or readable signs"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_05_portrait_no_glasses_no_hat",
        "dpg_presence_absence",
        "natural window-light portrait of a smiling woman in an olive wool sweater, no glasses, no hat, no jewelry",
        "A warm natural window-light portrait of a smiling woman wearing an olive wool sweater, without glasses, without a hat, and without visible jewelry.",
        "3:4",
        5065,
        true,
        vec![
            dpg("q1", "Is there a natural-light portrait of a smiling woman in an olive sweater?", &[]),
            dpg_absent("q2", "Is the woman wearing eyeglasses or sunglasses?", &["q1"]),
            dpg_absent("q3", "Is the woman wearing a hat or headwear?", &["q1"]),
            dpg_absent("q4", "Is the woman wearing noticeable necklaces or earrings?", &["q1"]),
        ],
        &["glasses or sunglasses", "hat or headwear", "necklaces or earrings"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_06_beach_no_umbrellas",
        "dpg_presence_absence",
        "turquoise tropical cove with white sand and palm trees at morning, untouched nature with no boats, no beach umbrellas, and no tourists",
        "An untouched turquoise tropical cove with white sand and leaning palm trees in morning light, with zero boats, zero beach umbrellas, and zero tourists.",
        "16:9",
        5066,
        false,
        vec![
            dpg("q1", "Is there a turquoise tropical cove with white sand and palm trees?", &[]),
            dpg_absent("q2", "Are there any boats or ships on the water?", &[]),
            dpg_absent("q3", "Are there any beach umbrellas or lounge chairs?", &[]),
            dpg_absent("q4", "Are any people or tourists on the beach?", &[]),
        ],
        &["boats or ships", "beach umbrellas or lounge chairs", "people or tourists"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_07_kitchen_clean_no_appliances",
        "dpg_presence_absence",
        "warm rustic stone kitchen counter with ceramic pitcher and fresh figs, no modern appliances, no microwave, no clutter",
        "A rustic stone kitchen counter holding a handmade ceramic pitcher and fresh figs, free of any modern electrical appliances or counter clutter.",
        "4:3",
        5067,
        false,
        vec![
            dpg("q1", "Is there a rustic stone counter with a ceramic pitcher and fresh figs?", &[]),
            dpg_absent("q2", "Are any modern electrical appliances like a microwave, toaster, or blender visible?", &[]),
            dpg_absent("q3", "Is there any printed text or packaging label visible?", &[]),
        ],
        &["modern electrical appliances (microwave, toaster, blender)", "packaged goods or printed text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_08_street_night_no_cars",
        "dpg_presence_absence",
        "foggy cobbled Edinburgh alleyway at midnight lit by warm streetlamps, completely deserted with no cars, no pedestrians, and no neon signs",
        "A misty cobbled historic alleyway at midnight illuminated solely by warm antique streetlamps, with no cars, no pedestrians, and no neon signage.",
        "3:4",
        5068,
        false,
        vec![
            dpg("q1", "Is it a foggy cobbled historic alleyway at night with warm streetlamps?", &[]),
            dpg_absent("q2", "Are any cars or motor vehicles visible?", &[]),
            dpg_absent("q3", "Are any pedestrians visible?", &[]),
            dpg_absent("q4", "Are there any glowing neon signs?", &[]),
        ],
        &["cars or motor vehicles", "pedestrians", "neon signs"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_09_salad_no_tomatoes",
        "dpg_presence_absence",
        "overhead food photo of a green avocado cucumber and feta salad in a matte ceramic bowl, no tomatoes, no meat, no cutlery",
        "An overhead culinary photo of a fresh avocado, cucumber, and feta green salad in a ceramic bowl with no tomatoes, no meat, and no forks or knives.",
        "1:1",
        5069,
        false,
        vec![
            dpg("q1", "Is there a green salad with avocado, cucumber, and white feta in a ceramic bowl?", &[]),
            dpg_absent("q2", "Are there any red tomatoes or cherry tomatoes in the salad?", &["q1"]),
            dpg_absent("q3", "Is there any meat in the salad?", &["q1"]),
            dpg_absent("q4", "Are any forks, knives, or spoons visible?", &[]),
        ],
        &["red tomatoes or cherry tomatoes", "meat", "forks, knives, or spoons"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_10_sky_meadow_no_clouds",
        "dpg_presence_absence",
        "rolling sunlit wildflower meadow beneath a deep solid clear blue sky, no clouds, no power lines, no fences",
        "A sweeping sunlit wildflower meadow under a completely cloudless deep blue sky, with no clouds, no power lines, and no fences.",
        "16:9",
        5070,
        false,
        vec![
            dpg("q1", "Is there a sunlit wildflower meadow under a blue sky?", &[]),
            dpg_absent("q2", "Are there clouds in the sky?", &[]),
            dpg_absent("q3", "Are there power lines or utility poles?", &[]),
            dpg_absent("q4", "Are there fences visible in the meadow?", &[]),
        ],
        &["clouds in the sky", "power lines or utility poles", "fences"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_11_botanical_jar_no_label",
        "dpg_presence_absence",
        "clear apothecary glass jar filled with dried lavender sprigs on linen, plain glass with no paper label and no text",
        "A clear glass apothecary jar filled with dried purple lavender sprigs resting on natural linen, completely plain with no paper label or lettering.",
        "3:4",
        5071,
        false,
        vec![
            dpg("q1", "Is there a clear glass jar filled with dried lavender sprigs?", &[]),
            dpg_absent("q2", "Is there a paper sticker or printed label attached to the jar?", &["q1"]),
            dpg_absent("q3", "Is there any readable text anywhere in the image?", &[]),
        ],
        &["paper label or sticker on the jar", "any readable text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_abs_12_zen_rock_garden_no_water",
        "dpg_presence_absence",
        "minimalist raked white gravel zen rock garden with three dark moss-covered boulders, completely dry with no water pond and no people",
        "A serene Japanese karesansui dry rock garden of raked white gravel and three dark mossy boulders, completely dry with no water pond and no people.",
        "16:9",
        5072,
        false,
        vec![
            dpg("q1", "Is there a raked white gravel zen garden with dark mossy boulders?", &[]),
            dpg_absent("q2", "Is there a water pond, stream, or waterfall visible?", &[]),
            dpg_absent("q3", "Are any people visible?", &[]),
        ],
        &["water pond, stream, or waterfall", "people"],
        true,
    ));

    // =========================================================================
    // TRACK 1C: OCR / Typography + Unsolicited-Text Guard (24 items: 5073..=5096)
    // =========================================================================

    // --- 8 Instagram / Marketing Posters ---
    items.push(make_ocr_item(
        "ln_ocr_01_ig_coffee_poster",
        "vintage travel poster saying \"MORNING ROAST\" and \"KYOTO 1968\" with a steaming pour-over kettle, no other text",
        "A full-bleed vintage travel poster reading \"MORNING ROAST\" and \"KYOTO 1968\" featuring a steaming pour-over kettle and zero extra taglines.",
        "3:4",
        5073,
        &["MORNING ROAST", "KYOTO 1968"],
        vec![
            dpg("q1", "Is it designed as a full-bleed vintage graphic poster?", &[]),
            dpg("q2", "Does the poster depict a steaming pour-over coffee kettle?", &["q1"]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_02_ig_matcha_drop",
        "clean Instagram marketing poster for a matcha cafe saying \"FIRST HARVEST\" and \"UJI MATCHA\" with a whisked ceramic bowl on sage green",
        "A polished Instagram square promotional poster on rich sage green displaying a whisked matcha bowl and exact text \"FIRST HARVEST\" and \"UJI MATCHA\" with no extra slogans.",
        "1:1",
        5074,
        &["FIRST HARVEST", "UJI MATCHA"],
        vec![
            dpg("q1", "Is there a bowl of frothy green matcha in a modern marketing layout?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_03_ig_jazz_night",
        "mid-century Swiss graphic concert poster reading \"MIDNIGHT JAZZ\" and \"BLUE NOTE\" with a golden saxophone silhouette on cobalt blue",
        "A bold mid-century graphic jazz poster on deep cobalt blue with a golden saxophone motif and exact text \"MIDNIGHT JAZZ\" and \"BLUE NOTE\".",
        "3:4",
        5075,
        &["MIDNIGHT JAZZ", "BLUE NOTE"],
        vec![
            dpg("q1", "Does the poster feature a golden saxophone graphic on a cobalt blue ground?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_04_ig_bakery_promo",
        "Instagram bakery promo graphic saying \"WARM CROISSANTS\" and \"OPEN 7AM\" with flaky golden croissants on warm cream",
        "An appetizing Instagram bakery poster featuring flaky golden croissants and exact text \"WARM CROISSANTS\" and \"OPEN 7AM\".",
        "4:5",
        5076,
        &["WARM CROISSANTS", "OPEN 7AM"],
        vec![
            dpg("q1", "Are freshly baked flaky golden croissants prominently depicted?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_05_ig_botanical_exhibit",
        "museum exhibition poster reading \"GLASS GARDENS\" and \"SPRING SHOW\" with lush illustrated tropical monstera leaves",
        "A full-bleed museum exhibition poster illustrated with lush tropical monstera foliage reading \"GLASS GARDENS\" and \"SPRING SHOW\".",
        "3:4",
        5077,
        &["GLASS GARDENS", "SPRING SHOW"],
        vec![
            dpg("q1", "Does the poster feature illustrated tropical monstera or botanical leaves?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_06_ig_running_club",
        "bold athletic Instagram ad poster saying \"RUN AT DAWN\" and \"CITY 5K\" with a silhouetted runner against sunrise gradient",
        "A crisp athletic Instagram poster with a runner silhouette against a warm sunrise gradient reading \"RUN AT DAWN\" and \"CITY 5K\".",
        "4:5",
        5078,
        &["RUN AT DAWN", "CITY 5K"],
        vec![
            dpg("q1", "Is a runner silhouette set against a sunrise backdrop?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_07_ig_ceramic_market",
        "editorial Instagram flyer saying \"CLAY MARKET\" and \"SUNDAY ONLY\" featuring hand-thrown stoneware vessels on terracotta background",
        "An editorial Instagram flyer on a rich terracotta ground displaying hand-thrown stoneware pottery and exact text \"CLAY MARKET\" and \"SUNDAY ONLY\".",
        "1:1",
        5079,
        &["CLAY MARKET", "SUNDAY ONLY"],
        vec![
            dpg("q1", "Are handmade stoneware ceramic vessels shown on a terracotta background?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_08_ig_film_festival",
        "indie cinema poster reading \"ANALOG NIGHTS\" and \"35MM ARCHIVE\" with a vintage film projector beam",
        "An indie cinema festival poster featuring a glowing vintage film projector beam and exact text \"ANALOG NIGHTS\" and \"35MM ARCHIVE\".",
        "3:4",
        5080,
        &["ANALOG NIGHTS", "35MM ARCHIVE"],
        vec![
            dpg("q1", "Does the poster feature a vintage film projector or glowing projector beam?", &[]),
        ],
    ));

    // --- 6 Colored Manga / Comic Speech-Bubble Panels ---
    items.push(make_ocr_item(
        "ln_ocr_09_manga_rooftop",
        "full-color anime manga panel of a windblown swordsman on a rainy rooftop with a clean white speech bubble saying \"WE MOVE AT DAWN!\"",
        "A vibrant full-color manga comic panel showing a swordsman on a rainy rooftop with a crisp white speech bubble reading \"WE MOVE AT DAWN!\".",
        "3:4",
        5081,
        &["WE MOVE AT DAWN!"],
        vec![
            dpg("q1", "Is it a colored manga/comic panel of a swordsman on a rainy rooftop?", &[]),
            dpg("q2", "Is the text placed cleanly inside a comic speech bubble?", &["q1"]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_10_manga_cafe_chat",
        "warm colored slice-of-life manga panel of two friends at a cafe table with two speech bubbles: \"STILL RAINING?\" and \"ORDER HOT TEA!\"",
        "A colored slice-of-life manga panel showing two friends at a cafe with two clean speech bubbles reading \"STILL RAINING?\" and \"ORDER HOT TEA!\".",
        "3:4",
        5082,
        &["STILL RAINING?", "ORDER HOT TEA!"],
        vec![
            dpg("q1", "Are two anime/manga characters sitting at a cafe table?", &[]),
            dpg("q2", "Are there two speech bubbles in the panel?", &["q1"]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_11_manga_mecha_launch",
        "dynamic colored manga comic panel of a mecha pilot inside a glowing cockpit with speech bubble reading \"SYSTEMS ONLINE!\"",
        "A dynamic full-color manga panel of a pilot inside a glowing mecha cockpit with a crisp speech bubble saying \"SYSTEMS ONLINE!\".",
        "4:3",
        5083,
        &["SYSTEMS ONLINE!"],
        vec![
            dpg("q1", "Is a manga character depicted inside a glowing mecha cockpit?", &[]),
            dpg("q2", "Is there a comic speech bubble?", &["q1"]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_12_manga_witch_potion",
        "colorful fantasy manga panel of a surprised young witch beside a bubbling purple cauldron with speech bubble saying \"TOO MUCH SPARK!\"",
        "A vibrant fantasy colored manga panel showing a surprised young witch next to a bubbling purple cauldron with a white speech bubble saying \"TOO MUCH SPARK!\".",
        "3:4",
        5084,
        &["TOO MUCH SPARK!"],
        vec![
            dpg("q1", "Is a young witch shown beside a bubbling purple cauldron in colored manga style?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_13_manga_cat_detective",
        "noir colored comic book panel of a tuxedo cat wearing a trench coat under a streetlamp with speech bubble \"FOLLOW THAT CLUE!\"",
        "A stylized colored comic panel showing a tuxedo cat detective in a trench coat under a streetlamp with a speech bubble reading \"FOLLOW THAT CLUE!\".",
        "3:4",
        5085,
        &["FOLLOW THAT CLUE!"],
        vec![
            dpg("q1", "Is a tuxedo cat wearing a trench coat under a streetlamp in comic art style?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_14_manga_train_farewell",
        "golden-hour colored manga panel of a girl waving from a departing train window with speech bubble saying \"SEE YOU SOON!\"",
        "A warm sunset colored manga panel showing a girl waving from a train window with a clean speech bubble saying \"SEE YOU SOON!\".",
        "4:3",
        5086,
        &["SEE YOU SOON!"],
        vec![
            dpg("q1", "Is an anime/manga girl waving from a train window at golden hour?", &[]),
        ],
    ));

    // --- 5 Storefronts / Neon Signage ---
    items.push(make_ocr_item(
        "ln_ocr_15_neon_arcade",
        "rainy cyberpunk storefront at night with glowing neon sign reading \"PIXEL PALACE\" above the door",
        "A rainy nighttime storefront with a bright glowing neon sign spelling \"PIXEL PALACE\" mounted above the entrance.",
        "16:9",
        5087,
        &["PIXEL PALACE"],
        vec![
            dpg("q1", "Is it a rainy nighttime storefront with wet reflections?", &[]),
            dpg("q2", "Is the text rendered as a glowing neon sign above the door?", &["q1"]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_16_diner_sign",
        "retro 1950s roadside diner at twilight with glowing red neon sign reading \"STARLIGHT DINER\"",
        "A classic 1950s chrome roadside diner at twilight topped by a glowing red neon sign reading \"STARLIGHT DINER\".",
        "16:9",
        5088,
        &["STARLIGHT DINER"],
        vec![
            dpg("q1", "Is it a retro roadside diner at twilight?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_17_bookshop_awning",
        "cozy London corner bookshop exterior with dark green painted fascia reading \"OWL & QUILL BOOKS\"",
        "A charming historic corner bookshop with a dark green wooden signboard reading \"OWL & QUILL BOOKS\" above warm display windows.",
        "4:3",
        5089,
        &["OWL & QUILL BOOKS"],
        vec![
            dpg("q1", "Is it a cozy corner bookshop exterior with a dark green signboard?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_18_chalkboard_flowers",
        "sidewalk wooden A-frame chalkboard outside a flower stall with neat white chalk lettering \"FRESH PEONIES\"",
        "A rustic wooden A-frame chalkboard beside buckets of blossoms reading \"FRESH PEONIES\" in clean white chalk lettering.",
        "3:4",
        5090,
        &["FRESH PEONIES"],
        vec![
            dpg("q1", "Is there a sidewalk chalkboard beside fresh flowers?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_19_theater_marquee",
        "classic art-deco cinema marquee at dusk glowing with black marquee letters \"NOW SHOWING: SOLARIS\"",
        "An illuminated art-deco cinema theater marquee at dusk displaying \"NOW SHOWING: SOLARIS\".",
        "16:9",
        5091,
        &["NOW SHOWING: SOLARIS"],
        vec![
            dpg("q1", "Is it an illuminated classic cinema marquee at dusk?", &[]),
        ],
    ));

    // --- 5 Book Covers / Vinyl Sleeves / Editorial Covers ---
    items.push(make_ocr_item(
        "ln_ocr_20_book_salt_atlas",
        "minimalist hardcover book cover titled \"THE SALT ATLAS\" by \"MARA VANCE\" with an embossed brass compass on navy cloth",
        "A minimalist navy-cloth hardcover book cover with an embossed brass compass reading \"THE SALT ATLAS\" and \"MARA VANCE\".",
        "3:4",
        5092,
        &["THE SALT ATLAS", "MARA VANCE"],
        vec![
            dpg("q1", "Is it a navy hardcover book cover featuring a brass compass?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_21_book_winter_botany",
        "illustrated botanical field guide book cover reading \"ALPINE FLORA\" and \"FIELD EDITION\" with pressed snowdrop flowers",
        "A linen botanical field guide cover illustrated with snowdrop flowers reading \"ALPINE FLORA\" and \"FIELD EDITION\".",
        "3:4",
        5093,
        &["ALPINE FLORA", "FIELD EDITION"],
        vec![
            dpg("q1", "Does the book cover feature botanical snowdrop flower illustrations?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_22_vinyl_sleeve",
        "minimalist 12-inch vinyl record album cover reading \"VELVET ECHO\" and \"SIDE A\" with abstract geometric sunset arcs",
        "A square vinyl record jacket featuring abstract geometric sunset arcs and crisp typography \"VELVET ECHO\" and \"SIDE A\".",
        "1:1",
        5094,
        &["VELVET ECHO", "SIDE A"],
        vec![
            dpg("q1", "Is it a square vinyl album cover with geometric sunset shapes?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_23_magazine_architecture",
        "minimalist architecture magazine cover titled \"MONOLITH\" and \"ISSUE 14\" featuring a sunlit concrete spiral staircase",
        "A high-fashion architecture magazine cover showcasing a sunlit concrete spiral staircase with masthead \"MONOLITH\" and \"ISSUE 14\".",
        "3:4",
        5095,
        &["MONOLITH", "ISSUE 14"],
        vec![
            dpg("q1", "Does the cover photograph depict a sunlit concrete spiral staircase?", &[]),
        ],
    ));
    items.push(make_ocr_item(
        "ln_ocr_24_tea_tin_packaging",
        "artisan matte forest-green cylindrical tea tin centered on wood with gold foil lettering \"SILVER NEEDLE\" and \"WHITE TEA\"",
        "A studio photo of a matte forest-green cylindrical tea tin bearing crisp gold foil typography \"SILVER NEEDLE\" and \"WHITE TEA\".",
        "3:4",
        5096,
        &["SILVER NEEDLE", "WHITE TEA"],
        vec![
            dpg("q1", "Is there a matte forest-green cylindrical tea tin with gold lettering?", &[]),
        ],
    ));

    // =========================================================================
    // TRACK 1D: Aesthetic Craft & SDXL Community-Checkpoint Dialect (16 items)
    // =========================================================================

    // --- 8 Photorealistic / Editorial Craft Drafts ---
    items.push(make_dpg_item(
        "ln_aes_01_elderly_potter",
        "aesthetic_sdxl_dialect",
        "elderly ceramic artist in sunlit workshop, clay on hands, candid natural portrait",
        "A candid natural-light portrait of an elderly ceramic artist with clay-dusted hands inside a sunlit pottery studio.",
        "3:4",
        5097,
        true,
        vec![
            dpg("q1", "Is there an elderly ceramic artist inside a sunlit pottery workshop?", &[]),
            dpg("q2", "Is wet or dry clay visible on their hands?", &["q1"]),
        ],
        &["watermarks or text overlays"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_02_bamboo_walker",
        "aesthetic_sdxl_dialect",
        "young man in linen robe walking down a misty emerald bamboo forest path at sunrise",
        "A photorealistic portrait of a young man in a textured linen robe walking through a misty sunlit bamboo forest.",
        "3:4",
        5098,
        true,
        vec![
            dpg("q1", "Is a young man wearing a linen robe in a lush bamboo forest?", &[]),
            dpg("q2", "Does soft morning mist or sunlight filter through the bamboo?", &["q1"]),
        ],
        &["text or watermarks"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_03_espresso_crema",
        "aesthetic_sdxl_dialect",
        "macro shot of golden espresso crema pouring into a heated glass demitasse cup, moody cafe light",
        "A tactile close-up macro photograph of rich tiger-striped espresso pouring into a clear glass demitasse cup in moody warm cafe lighting.",
        "4:5",
        5099,
        false,
        vec![
            dpg("q1", "Is espresso pouring into a small glass cup?", &[]),
            dpg("q2", "Is thick golden crema visible on top of the coffee?", &["q1"]),
        ],
        &["logos or text on the cup"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_04_nordic_sauna_lake",
        "aesthetic_sdxl_dialect",
        "modern charred cedar sauna cabin cantilevered over a glassy Norwegian fjord at golden hour",
        "An architectural photograph of a modern dark charred-cedar sauna cabin overhanging a calm reflective fjord at golden hour.",
        "16:9",
        5100,
        false,
        vec![
            dpg("q1", "Is there a modern dark wood sauna cabin overlooking a calm fjord?", &[]),
            dpg("q2", "Is golden-hour light reflecting on the water?", &["q1"]),
        ],
        &["text or watermarks"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_05_rainy_violinist",
        "aesthetic_sdxl_dialect",
        "street musician playing violin under a stone archway during evening rain, warm shop light bokeh",
        "A cinematic candid photograph of a street violinist playing beneath a dry stone archway while rain falls outside against warm evening bokeh.",
        "3:4",
        5101,
        true,
        vec![
            dpg("q1", "Is a musician playing a violin under a stone archway?", &[]),
            dpg("q2", "Is evening rain visible with warm bokeh lights in the background?", &["q1"]),
        ],
        &["readable signs or watermarks"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_06_macro_dew_fern",
        "aesthetic_sdxl_dialect",
        "macro nature photo of morning dewdrops clinging to an unfurling spiral green fern frond, soft bokeh",
        "A crisp macro photograph of crystal-clear morning dewdrops sparkling along an unfurling spiral green fern fiddlehead against creamy forest bokeh.",
        "4:3",
        5102,
        false,
        vec![
            dpg("q1", "Is there a close-up spiral green fern frond?", &[]),
            dpg("q2", "Are sparkling water dewdrops visible on the fern?", &["q1"]),
        ],
        &["text or watermarks"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_07_editorial_trench",
        "aesthetic_sdxl_dialect",
        "editorial fashion photo of a woman in a tailored camel trench coat crossing a misty Paris bridge at dawn",
        "A high-craft editorial fashion photograph of a woman in a tailored camel wool trench coat walking across a misty Parisian stone bridge at dawn.",
        "3:4",
        5103,
        true,
        vec![
            dpg("q1", "Is a woman wearing a camel trench coat on a stone bridge?", &[]),
            dpg("q2", "Is the lighting soft misty dawn light?", &["q1"]),
        ],
        &["magazine text or watermarks"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_08_desert_dune_waves",
        "aesthetic_sdxl_dialect",
        "minimalist fine-art landscape of sweeping S-curve red sand dunes with razor-sharp sunset shadow ridge",
        "A minimalist fine-art landscape photograph of sweeping red desert sand dunes divided cleanly into sunlit orange and deep indigo shadow.",
        "16:9",
        5104,
        false,
        vec![
            dpg("q1", "Are sweeping sand dunes shown with dramatic shadow contrast?", &[]),
            dpg_absent("q2", "Are there footprints, vehicles, or people on the dunes?", &[]),
        ],
        &["footprints, vehicles, or people"],
        true,
    ));

    // --- 8 Stylized Anime / Illustration Drafts (Pony V6 + Illustrious + DiTs) ---
    items.push(make_dpg_item(
        "ln_aes_09_anime_cyber_samurai",
        "aesthetic_sdxl_dialect",
        "cyberpunk fox spirit samurai on a neon rooftop in the rain, anime style",
        "A crisp anime illustration of a fox-eared cyberpunk samurai standing on a rain-slicked neon city rooftop at night.",
        "3:4",
        5105,
        true,
        vec![
            dpg("q1", "Is it an anime-style illustration of a fox-eared cyberpunk samurai?", &[]),
            dpg("q2", "Are they standing on a rainy neon rooftop at night?", &["q1"]),
        ],
        &["artist signature or watermark"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_10_anime_starlight_witch",
        "aesthetic_sdxl_dialect",
        "silver-haired celestial witch casting glowing blue runes inside a crystal observatory, detailed anime illustration",
        "A detailed anime illustration of a silver-haired witch casting luminous blue starlight runes inside a domed crystal observatory.",
        "3:4",
        5106,
        true,
        vec![
            dpg("q1", "Is there a silver-haired anime witch casting glowing blue runes?", &[]),
            dpg("q2", "Is the background a starry crystal observatory?", &["q1"]),
        ],
        &["watermark or signature"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_11_anime_mecha_hangar",
        "aesthetic_sdxl_dialect",
        "female pilot in white flight suit standing beside a giant weathered white mecha inside a sunlit hangar, anime key visual",
        "A crisp anime key visual showing a female pilot in a flight suit standing beside a towering weathered white mecha inside a sunlit industrial hangar.",
        "16:9",
        5107,
        true,
        vec![
            dpg("q1", "Is a female anime pilot standing beside a giant weathered white mecha?", &[]),
            dpg("q2", "Are they inside a sunlit hangar?", &["q1"]),
        ],
        &["watermark or text overlay"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_12_anime_shrine_autumn",
        "aesthetic_sdxl_dialect",
        "shrine maiden sweeping red maple leaves on mossy stone steps beneath vermilion torii gates, studio anime background art",
        "A luminous anime illustration of a shrine maiden sweeping fallen red maple leaves along mossy stone steps beneath vermilion torii gates.",
        "3:4",
        5108,
        true,
        vec![
            dpg("q1", "Is an anime shrine maiden holding a broom on mossy stone steps?", &[]),
            dpg("q2", "Are vermilion torii gates and red maple leaves visible?", &["q1"]),
        ],
        &["watermark or text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_13_anime_blue_veil",
        "aesthetic_sdxl_dialect",
        "anime girl with long blue hair and closed eyes wearing a white dress and flowing blue-and-white veil with outstretched arms",
        "An anime illustration of a long-blue-haired girl with closed eyes and outstretched arms wearing a white dress and flowing blue-and-white veil.",
        "1:1",
        5109,
        true,
        vec![
            dpg("q1", "Is it an anime illustration of a girl with long blue hair?", &[]),
            dpg("q2", "Are her eyes closed with arms outstretched?", &["q1"]),
            dpg("q3", "Is she wearing a white dress and flowing blue-and-white veil?", &["q1"]),
        ],
        &["watermark or text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_14_anime_alchemist_shop",
        "aesthetic_sdxl_dialect",
        "cozy fantasy anime apothecary girl holding a glowing emerald flask among wooden shelves of potion bottles",
        "A warm detailed anime illustration of an apothecary girl holding a glowing emerald glass flask surrounded by wooden shelves of colorful potion bottles.",
        "3:4",
        5110,
        true,
        vec![
            dpg("q1", "Is an anime apothecary girl holding a glowing green flask?", &[]),
            dpg("q2", "Are wooden shelves lined with potion bottles behind her?", &["q1"]),
        ],
        &["watermark or text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_15_anime_coastal_bicycle",
        "aesthetic_sdxl_dialect",
        "summer anime key visual of a high school girl riding a mint bicycle along a sunlit seaside road with towering cumulus clouds",
        "A bright nostalgic anime key visual of a girl riding a mint-green bicycle along a sunlit ocean road beneath towering white summer cumulus clouds.",
        "16:9",
        5111,
        true,
        vec![
            dpg("q1", "Is an anime girl riding a mint-green bicycle along a coastal road?", &[]),
            dpg("q2", "Are bright ocean water and towering summer cumulus clouds visible?", &["q1"]),
        ],
        &["watermark or text"],
        true,
    ));
    items.push(make_dpg_item(
        "ln_aes_16_anime_dragon_rider",
        "aesthetic_sdxl_dialect",
        "armored knight girl perched on the neck of a silver winged dragon soaring above golden sunset clouds, epic anime fantasy art",
        "An epic anime fantasy illustration of an armored knight girl riding atop a silver winged dragon soaring over golden sunset clouds.",
        "16:9",
        5112,
        true,
        vec![
            dpg("q1", "Is an armored anime knight riding a silver winged dragon?", &[]),
            dpg("q2", "Are they flying above golden sunset clouds?", &["q1"]),
        ],
        &["watermark or text"],
        true,
    ));

    // =========================================================================
    // TRACK 2: Image-Edit (`edit`, 16 items — Official 7-Category GEdit-Bench)
    // =========================================================================

    // background_replace (3)
    items.push(make_edit_item(
        "ln_edit_01_bg_sunset_beach",
        "background_replace",
        "change the background of <edit:ref1> to a warm sunset beach",
        "Replace only the background of the original image with a warm sunset beach while preserving the foreground subject's identity, pose, and framing.",
        "images/edit/edit_01_bg_beach_sunset.png",
        "3:4",
        5113,
        false,
        true,
        &[],
        &[],
        &["background replaced with warm sunset beach", "foreground subject preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_02_bg_galaxy",
        "background_replace",
        "replace the background of <edit:ref1> with a glowing purple spiral galaxy in deep space",
        "Replace only the background with a glowing purple spiral galaxy in space while keeping the foreground subject untouched.",
        "images/edit/edit_02_bg_galaxy.png",
        "1:1",
        5114,
        false,
        true,
        &[],
        &[],
        &["background replaced with deep-space spiral galaxy", "foreground subject intact"],
    ));
    items.push(make_edit_item(
        "ln_edit_03_bg_snowy_alps",
        "background_replace",
        "replace the background behind <edit:ref1> with snow-covered alpine peaks at morning",
        "Swap only the background behind the subject to snow-covered alpine mountains at morning while keeping the subject unchanged.",
        "images/ref/ref_06_human_kb_puffer_city.png",
        "3:4",
        5115,
        true,
        true,
        &[],
        &[],
        &["background swapped to snowy alpine mountains", "person identity and pose preserved"],
    ));

    // object_add (2)
    items.push(make_edit_item(
        "ln_edit_04_add_tophat",
        "object_add",
        "put a classic black silk top hat on the cat's head in <edit:ref1>, keep everything else the same",
        "Add a classic black silk top hat neatly on top of the cat's head while preserving the cat and entire surrounding scene.",
        "images/edit/edit_03_add_tophat.png",
        "3:4",
        5116,
        false,
        false,
        &[],
        &[],
        &["black top hat naturally placed on cat head", "rest of image preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_05_add_dog_chair",
        "object_add",
        "add a friendly golden retriever sitting on the left chair in <edit:ref1>, keep the room unchanged",
        "Add a golden retriever sitting naturally on the chair on the left while preserving the rest of the room.",
        "images/edit/edit_04_add_dog_chair.png",
        "4:3",
        5117,
        false,
        false,
        &[],
        &[],
        &["golden retriever added on left chair", "room layout and lighting preserved"],
    ));

    // object_remove (3 — with explicit absence_checks!)
    items.push(make_edit_item(
        "ln_edit_06_remove_man",
        "object_remove",
        "remove the man in the brown jacket from <edit:ref1> and reconstruct the background cleanly",
        "Cleanly remove the man wearing the brown jacket from the image while preserving all remaining people and the background.",
        "images/edit/edit_05_remove_person.png",
        "3:4",
        5118,
        true,
        false,
        &[],
        &["the man in the brown jacket"],
        &["man in brown jacket completely removed", "remaining people and background intact"],
    ));
    items.push(make_edit_item(
        "ln_edit_07_remove_house",
        "object_remove",
        "remove the house in the background of <edit:ref1>, fill with natural foliage and sky",
        "Completely remove the house in the background while keeping the foreground subject and framing untouched.",
        "images/edit/edit_06_remove_house.png",
        "9:16",
        5119,
        true,
        false,
        &[],
        &["the house in the background"],
        &["background house completely removed", "foreground subject unchanged"],
    ));
    items.push(make_edit_item(
        "ln_edit_08_remove_dog_couple",
        "object_remove",
        "remove the black dog from <edit:ref1> while keeping both people and the background completely intact",
        "Cleanly remove the black dog from the scene while keeping both people and the original setting unchanged.",
        "images/ref/ref_05_human_kb_couple_beach.png",
        "3:2",
        5120,
        true,
        false,
        &[],
        &["black dog"],
        &["black dog cleanly removed", "both people and background preserved"],
    ));

    // outfit_change (2)
    items.push(make_edit_item(
        "ln_edit_09_outfit_tuxedos",
        "outfit_change",
        "change everyone's outfits in <edit:ref1> to tailored black tuxedos with bow ties, keep faces and background the same",
        "Change the subjects' clothing to tailored black tuxedos with bow ties while preserving their exact faces, poses, and background.",
        "images/edit/edit_07_outfit_tuxedos.png",
        "3:4",
        5121,
        true,
        false,
        &[],
        &[],
        &["subjects now wear tailored black tuxedos", "identities and background preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_10_outfit_crimson_leather",
        "outfit_change",
        "change the jacket on <edit:ref1> to a weathered crimson leather jacket, keep face, pose, and background identical",
        "Replace only the subject's jacket with a weathered crimson leather jacket while preserving face, pose, and background.",
        "images/ref/ref_06_human_kb_puffer_city.png",
        "3:4",
        5122,
        true,
        false,
        &[],
        &[],
        &["jacket changed to weathered crimson leather", "face, pose, and background unchanged"],
    ));

    // relighting (2)
    items.push(make_edit_item(
        "ln_edit_11_relight_factory_night",
        "relighting",
        "relight <edit:ref1> at midnight with dramatic floodlights shining across the factory facade",
        "Transform the lighting of the factory to midnight illuminated by dramatic architectural floodlights while keeping structure identical.",
        "images/edit/edit_08_relight_factory_night.png",
        "3:2",
        5123,
        false,
        true,
        &[],
        &[],
        &["nighttime sky and dramatic spotlights", "factory architecture preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_12_relight_golden_cafe",
        "relighting",
        "relight <edit:ref1> with warm golden hour directional window sunlight and soft long shadows",
        "Relight the portrait with warm golden-hour directional sunlight and soft shadows while keeping person, clothing, and setting intact.",
        "images/ref/ref_03_human_man_coffeeshop.png",
        "4:3",
        5124,
        true,
        false,
        &[],
        &[],
        &["warm golden-hour directional sunlight applied", "person and layout preserved"],
    ));

    // style_transfer (2)
    items.push(make_edit_item(
        "ln_edit_13_style_starry_night",
        "style_transfer",
        "restyle <edit:ref1> into Van Gogh's swirling oil painting style like Starry Night while keeping the exact scene layout",
        "Restyle the entire image into Van Gogh's swirling impasto oil-painting brushwork while preserving the exact composition.",
        "images/edit/edit_09_style_vangogh.png",
        "4:3",
        5125,
        false,
        true,
        &[],
        &[],
        &["swirling Van Gogh oil-painting texture", "exact original scene layout preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_14_style_watercolor",
        "style_transfer",
        "transform <edit:ref1> into a delicate ink-and-watercolor architectural illustration on textured paper",
        "Convert the scene into a delicate ink-and-watercolor illustration on textured cold-press paper while keeping the subject and layout exact.",
        "images/ref/ref_09_object_aviator_bear.png",
        "4:3",
        5126,
        false,
        true,
        &[],
        &[],
        &["delicate ink and watercolor illustration style", "subject shape and composition preserved"],
    ));

    // text_edit (2 — OCR verified!)
    items.push(make_edit_item(
        "ln_edit_15_text_sign_direction",
        "text_edit",
        "change the text on the black sign in <edit:ref1> to say \"PICK A NEW DIRECTION\" in matching white lettering",
        "Replace only the text on the black sign so it reads \"PICK A NEW DIRECTION\" in matching lettering while keeping everything else untouched.",
        "images/edit/edit_10_text_sign_edit.png",
        "3:4",
        5127,
        false,
        false,
        &["PICK A NEW DIRECTION"],
        &[],
        &["black sign clearly reads 'PICK A NEW DIRECTION'", "surroundings preserved"],
    ));
    items.push(make_edit_item(
        "ln_edit_16_text_sign_open_late",
        "text_edit",
        "edit the black sign in <edit:ref1> so it reads \"OPEN LATE NIGHT\" and keep the rest of the photo unchanged",
        "Replace only the sign text so it reads \"OPEN LATE NIGHT\" while keeping the sign frame and background identical.",
        "images/edit/edit_10_text_sign_edit.png",
        "3:4",
        5128,
        false,
        false,
        &["OPEN LATE NIGHT"],
        &[],
        &["black sign clearly reads 'OPEN LATE NIGHT'", "rest of photo unchanged"],
    ));

    // =========================================================================
    // TRACK 3: Image-Reference (`ref`, 16 items — `<ref1>` DINOv2 + DPG + Elo)
    // =========================================================================

    items.push(make_ref_item(
        "ln_ref_01_woman_desert_sword",
        "<ref1> standing in a golden desert at sunset holding a steel sword",
        "The exact person from the reference image standing in vast golden desert dunes at sunset holding a steel sword in a newly composed scene.",
        "images/ref/ref_01_human_woman_desert_sword.png",
        "3:4",
        5129,
        true,
        vec![
            dpg("q1", "Is the person standing outdoors in a desert dune landscape?", &[]),
            dpg("q2", "Is the scene illuminated by golden sunset light?", &["q1"]),
            dpg("q3", "Is the person holding a steel sword?", &["q1"]),
        ],
        &["plain studio backdrop copied from reference"],
    ));
    items.push(make_ref_item(
        "ln_ref_02_woman_alpine_hiker",
        "<ref1> hiking on a rocky alpine ridge wearing a green windbreaker at sunrise",
        "The exact reference person wearing a green windbreaker hiking along a sunlit rocky alpine ridge at sunrise.",
        "images/ref/ref_01_human_woman_desert_sword.png",
        "4:3",
        5130,
        true,
        vec![
            dpg("q1", "Is the person wearing a green windbreaker?", &[]),
            dpg("q2", "Are they hiking on a rocky alpine mountain ridge at sunrise?", &["q1"]),
        ],
        &["original reference backdrop"],
    ));
    items.push(make_ref_item(
        "ln_ref_03_woman_library_reading",
        "<ref1> browsing antique books in a cozy candlelit library wearing a burgundy sweater",
        "The exact reference woman wearing a burgundy sweater browsing antique shelves inside a warm library.",
        "images/ref/ref_02_human_woman_charsheet.png",
        "3:4",
        5131,
        true,
        vec![
            dpg("q1", "Is the woman wearing a burgundy sweater?", &[]),
            dpg("q2", "Is she inside a library surrounded by antique bookshelves?", &["q1"]),
        ],
        &["blank white studio background"],
    ));
    items.push(make_ref_item(
        "ln_ref_04_woman_rainy_tokyo",
        "<ref1> holding a clear umbrella on a rainy neon Tokyo crosswalk at night",
        "The exact reference woman holding a transparent umbrella on a rain-slicked neon-lit Tokyo street at night.",
        "images/ref/ref_02_human_woman_charsheet.png",
        "3:4",
        5132,
        true,
        vec![
            dpg("q1", "Is the woman holding a clear umbrella?", &[]),
            dpg("q2", "Is she on a rainy neon city street at night?", &["q1"]),
        ],
        &["plain studio backdrop"],
    ));
    items.push(make_ref_item(
        "ln_ref_05_man_rainy_cafe",
        "<ref1> drinking coffee and reading a newspaper beside a rainy cafe window",
        "The exact reference man seated beside a raindrop-streaked cafe window drinking coffee and reading a newspaper.",
        "images/ref/ref_03_human_man_coffeeshop.png",
        "4:3",
        5133,
        true,
        vec![
            dpg("q1", "Is the man seated inside a cafe beside a rainy window?", &[]),
            dpg("q2", "Is he drinking coffee or holding a mug with a newspaper?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_06_man_campfire_guitar",
        "<ref1> playing an acoustic guitar beside a crackling campfire under a starry night sky",
        "The exact reference man playing an acoustic guitar by a warm glowing campfire beneath a starry night sky.",
        "images/ref/ref_04_human_man_campfire_guitar.png",
        "4:3",
        5134,
        true,
        vec![
            dpg("q1", "Is the man playing an acoustic guitar?", &[]),
            dpg("q2", "Is he sitting beside a glowing campfire at night under stars?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_07_couple_golden_beach",
        "the couple and black dog from <ref1> walking together along a sandy ocean beach at sunset",
        "Both people and their black dog from the reference image walking along a sandy ocean beach during golden sunset.",
        "images/ref/ref_05_human_kb_couple_beach.png",
        "3:2",
        5135,
        true,
        vec![
            dpg("q1", "Are both people from the reference walking on a sandy beach?", &[]),
            dpg("q2", "Is their black dog walking alongside them?", &["q1"]),
            dpg("q3", "Is it sunset over the ocean?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_08_man_neon_puffer",
        "<ref1> wearing a white puffer jacket and sunglasses walking down a neon city street at night",
        "The exact reference man wearing a white puffer jacket and sunglasses on a nighttime neon-lit city street.",
        "images/ref/ref_06_human_kb_puffer_city.png",
        "3:4",
        5136,
        true,
        vec![
            dpg("q1", "Is the man wearing a white puffer jacket and sunglasses?", &[]),
            dpg("q2", "Is he on a neon-lit city street at night?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_09_kitten_butterfly_garden",
        "<ref1> chasing an orange butterfly across a sunlit backyard flower garden",
        "The exact kitten from the reference image playfully chasing an orange butterfly through a sunlit green flower garden.",
        "images/ref/ref_07_animal_kitten_garden.png",
        "1:1",
        5137,
        false,
        vec![
            dpg("q1", "Is the kitten outdoors in a sunlit green garden?", &[]),
            dpg("q2", "Is an orange butterfly fluttering near the kitten?", &["q1"]),
        ],
        &["indoor studio backdrop"],
    ));
    items.push(make_ref_item(
        "ln_ref_10_kitten_snowy_window",
        "<ref1> curled up on a knit wool blanket beside a frosted winter window watching snow fall",
        "The exact reference kitten curled up on a cozy knit blanket next to a frosted window overlooking falling snow.",
        "images/ref/ref_07_animal_kitten_garden.png",
        "4:3",
        5138,
        false,
        vec![
            dpg("q1", "Is the kitten resting on a knit wool blanket?", &[]),
            dpg("q2", "Is there a winter window with snow visible outside?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_11_stork_misty_lake",
        "<ref1> wading along the reedy shore of a misty mountain lake at golden sunrise",
        "The exact stork from the reference image wading near reeds along a misty mountain lake at sunrise.",
        "images/ref/ref_08_animal_stork_lake.png",
        "4:3",
        5139,
        false,
        vec![
            dpg("q1", "Is the stork wading in shallow water near reeds?", &[]),
            dpg("q2", "Are misty mountains visible in the sunrise background?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_12_stork_wooden_dock",
        "<ref1> perched proudly on a weathered wooden fishing dock at twilight",
        "The exact reference stork standing on a weathered wooden dock overlooking calm twilight water.",
        "images/ref/ref_08_animal_stork_lake.png",
        "4:3",
        5140,
        false,
        vec![
            dpg("q1", "Is the stork standing on a weathered wooden dock?", &[]),
            dpg("q2", "Is the background calm water at twilight?", &["q1"]),
        ],
        &[],
    ));
    items.push(make_ref_item(
        "ln_ref_13_bear_autumn_bench",
        "<ref1> sitting on a mossy wooden park bench surrounded by fallen golden autumn leaves",
        "The exact aviator teddy bear from the reference image sitting on a mossy park bench covered with golden autumn leaves.",
        "images/ref/ref_09_object_aviator_bear.png",
        "4:3",
        5141,
        false,
        vec![
            dpg("q1", "Is the aviator teddy bear sitting on a wooden park bench?", &[]),
            dpg("q2", "Are golden autumn leaves scattered around the bench?", &["q1"]),
        ],
        &["plain studio backdrop"],
    ));
    items.push(make_ref_item(
        "ln_ref_14_bear_cockpit_maps",
        "<ref1> resting beside vintage leather flight maps and brass goggles on a wooden workbench",
        "The exact aviator teddy bear placed beside vintage flight charts and brass aviator goggles on a sunlit wooden bench.",
        "images/ref/ref_09_object_aviator_bear.png",
        "4:3",
        5142,
        false,
        vec![
            dpg("q1", "Is the aviator teddy bear on a wooden workbench?", &[]),
            dpg("q2", "Are vintage maps or brass goggles placed beside it?", &["q1"]),
        ],
        &["plain white background"],
    ));
    items.push(make_ref_item(
        "ln_ref_15_shoe_gym_floor",
        "<ref1> resting on a polished hardwood basketball court with blurred arena bleachers behind",
        "A crisp product photo of the exact basketball shoe from the reference resting on a polished hardwood basketball court.",
        "images/ref/ref_10_object_basketball_shoe.png",
        "4:3",
        5143,
        false,
        vec![
            dpg("q1", "Is the basketball shoe resting on a polished wooden gym floor?", &[]),
            dpg("q2", "Are arena bleachers softly blurred in the background?", &["q1"]),
        ],
        &["plain studio cutout background"],
    ));
    items.push(make_ref_item(
        "ln_ref_16_shoe_rain_asphalt",
        "<ref1> placed on rain-wet dark streetball court asphalt reflecting warm orange sunset light",
        "A dramatic commercial product photo of the exact reference basketball shoe sitting on wet outdoor court asphalt reflecting orange sunset light.",
        "images/ref/ref_10_object_basketball_shoe.png",
        "16:9",
        5144,
        false,
        vec![
            dpg("q1", "Is the basketball shoe resting on wet dark outdoor asphalt?", &[]),
            dpg("q2", "Are warm orange sunset reflections visible on the wet surface?", &["q1"]),
        ],
        &["plain studio cutout background"],
    ));

    PromptExpanderCorpus {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        corpus_name: "cozy-prompt-expander-large-n-v1".to_owned(),
        description: "Large-N 144-item 3-track real-benchmark Prompt-Expander Corpus (#4457, #4543; Owner decision 2026-12-15): Track 1 T2I (112: 36 GenEval + 36 DPG presence/absence + 24 OCR posters/manga/signage + 16 Aesthetic/SDXL-dialect), Track 2 Image-Edit (16: 7-category GEdit-Bench), Track 3 Image-Reference (16: DINOv2 subject preservation + DPG new-scene adherence).".to_owned(),
        items,
    }
}
