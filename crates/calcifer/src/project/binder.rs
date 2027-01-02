//! The one binder: a box's written fields, by its tool's types, as the call its function gets. The browser's Render and `cozy run`
//! all use it. Original supplies media and roles. Enhanced supplies only inference text. A Text
//! box's (put in by `Doc::inline`) and a version of words' (its file's, xs-204), read as a picture's version is; a slot takes only what's
//! written in it; a pickup is a render's own, else as it's written. What's past a bound is clamped and said. It knows
//! no model. A mention its tool can't use where it's written is never sent: `unusable` is the one rule, and the page strikes it through
//! with the same reason (cl-944).
mod character;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use api::{
    error::{Error, Kind},
    interface::{Callable, Field, PromptSpec, Snap, Struct, Type, Wire},
    invocation_plan::{
        AssetRole, AvailableAsset, InvocationPlan, PromptBody, PromptBundle, PromptForm,
        RefLimits, SelectedRef, asset_key,
    },
    calcifer::project::{Pickup, Unused},
    calcifer::tool::{MEDIA, PLATFORM, snap},
};
use needs::labels;
use serde_json::{Map, Value, json};

use super::{
    folder::{self, Files, Lock},
    format::{Doc, EnhancedPrompt, Standing, TEXT, is_bare_self},
    graph::{self, MentionRole, SELF, Span, mentions, name_key},
};
use crate::runs::clip::Range;

/// What the video that's edited in place is called in words, which its model has beside them: its makers call it so too.
const EDITED_CLIP: &str = "the guide video";

/// What a payload holds in place of a part of a video, until it's cut: `cut:<n>`, the `n`th of `Bound::cuts`.
pub(crate) const CUT: &str = "cut:";

/// A part of a video, cut on this computer before it's sent.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cut {
    pub source: String,
    pub range: Range,
}

/// One box's call, as it's asked for.
#[derive(Clone, Copy)]
pub(crate) struct Call<'a> {
    /// Who asks: the box, or `cozy run`'s run.
    pub name: &'a str,
    /// Its tool as written, for what's said.
    pub tool: &'a str,
    /// Its package, whose own extras it reads.
    pub package: &'a str,
    /// Its package in words, as what's said names it (`tool::title`): MiniMax H3.
    pub title: &'a str,
    pub callable: &'a Callable,
    /// Its written fields, each text box put in as its words.
    pub fields: &'a Map<String, Value>,
    /// The model's own tags, which stay text.
    pub reserved: &'a [String],
    pub doc: &'a Doc,
    /// The box itself: what `<self.1>` and a take's `own` mean.
    pub own: Option<usize>,
    pub lock: &'a Lock,
    pub stand: &'a [Standing],
    /// Files that no machine has any more. Naming one is refused; what a take left to be gone on from is done without.
    pub gone: &'a BTreeSet<String>,
    /// What this one render picks up from, in place of what its box says.
    pub pickup: Option<&'a Pickup>,
    /// A direct run's own named files, which its prompts' mentions read after the project's boxes.
    pub inline: &'a [Inline],
    /// The Enhanced draft this call sends instead of Original's words: the one its box shows, written from its Original and references as
    /// they are now (`Doc::enhanced_in_force`). Original still owns every attachment.
    pub enhanced: Option<&'a EnhancedPrompt>,
}

/// A file a direct run names in its own `references` (`[{name, image|video|audio}]`): `<name>` in its prompts sends it, as a
/// box's file would go. Without named mentions, the primary prompt receives the files in caller order.
#[derive(Clone, Debug)]
pub(crate) struct Inline {
    pub name: String,
    /// `image`, `video` or `audio`.
    pub kind: String,
    /// Its digest, `sha256:<hex>`.
    pub file: String,
}

/// What a call is.
#[derive(Debug, Default)]
pub(crate) struct Bound {
    pub payload: Map<String, Value>,
    pub warnings: Vec<String>,
    pub cuts: Vec<Cut>,
    /// Exact RFC 6901 JSON pointer paths in `payload` that hold a `cut:<n>` placeholder.
    pub cut_slots: Vec<String>,
    /// The mentions its tool can't use, left out.
    pub unused: Vec<Unused>,
    /// Invocation parameters actually applied from `enhanced.inferred_params` for user-unset
    /// inferable fields (`xs-291`).
    pub inferred_params: BTreeMap<String, Value>,
    /// Semantic reference IDs selected for this invocation (`cl-1851`).
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by the prompt enhancer (`cl-1851`).
    pub omitted_references: Vec<String>,
}

/// How many files `spec`'s prompt takes, in words: `at most 4 pictures`.
fn at_most(spec: &PromptSpec, max: usize) -> String {
    let what = match spec.kinds() { [one] => noun(one), _ => "file" };
    format!("at most {max} {what}{}", if max == 1 { "" } else { "s" })
}

/// `code` of a call whose words name something that isn't there, or that can't be used where it's written.
pub(crate) const BROKEN: &str = "reference_broken";

/// Of what binding a call refuses, what its box says at rest too: a name in its words is at fault, not something still to be chosen.
const SAID_AHEAD: [&str; 13] = [
    BROKEN, "character_reference", "malformed_edit_mention", "malformed_slot_mention", "unknown_slot_mention", "slot_kind_mismatch", "multiple_slot_targets", "slot_conflict",
    "edit_text_unsupported", "edit_unsupported", "multiple_edit_targets", "mention_not_orbit", "reference_unbound",
];

/// A name in a box's words that doesn't work.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Broken {
    /// As written, without its brackets. Empty: it's about several.
    pub mention: String,
    /// What's wrong and what helps, for people.
    pub why: String,
    /// The box it names, which has nothing yet: no fault once that's being made.
    pub empty: Option<String>,
}

impl Broken {
    /// All that's wrong, as one line.
    pub(crate) fn said(broken: &[Self]) -> String {
        broken.iter().map(|one| one.why.as_str()).collect::<Vec<_>>().join(" ")
    }
}

/// Why a value isn't cut: it can't be, or its file isn't measured yet, as one that's still arriving.
#[derive(Debug)]
enum Uncut {
    Never(String),
    NotYet(String),
}

/// A box a mention names, as a function is sent it.
struct Named {
    /// The mention as its box spells it: `Amy.2`, `walk:48-120`.
    key: String,
    /// What its file is: `image`, `video`, `audio`, or another role's name.
    kind: String,
    /// Its file's hash, or `cut:<n>` for a range.
    file: String,
    files: Files,
    /// Cached asset visual description (from VLM auto-captioning or manual edit, #4408 Phase 3).
    description: String,
    /// What its version's file says of itself (`orbit`), sent beside its description.
    metadata: Map<String, Value>,
    made_by: String,
    own: bool,
    asset_type: Option<String>,
    /// All of a video, as the part that was asked for can't be cut before it's measured.
    uncut: bool,
}

/// A declared top-level media slot field on the target tool (`Type::Asset`, `Type::Media`, or a list of either).
struct DeclaredSlot<'a> {
    field: &'a Field,
    kind: &'a str,
    extras: Option<&'a Struct>,
    many: bool,
}

/// A prompt-embedded `<slot:asset>` mention bound into a tool's declared slot field.
struct SlotBinding {
    canonical_key: String,
    written: String,
    value: Value,
    file: String,
    is_media: bool,
}

/// Accumulated reference/warning state while binding mentions across Original carry-over and active prompt text.
struct PromptBindState {
    characters: Vec<character::Subject>,
    references: Vec<Value>,
    keys: HashMap<String, usize>,
    names: HashMap<String, String>,
    said: Vec<String>,
    nothing: Vec<String>,
    missing_keys: BTreeSet<String>,
    /// Its model knows pictures by their numbers (`labels::by_number`), and the words don't count them themselves: a file that's there already is that
    /// reference, whatever it's called here.
    by_number: bool,
}

impl PromptBindState {
    /// The key of the reference that `one` is: itself, or the one that has its file already.
    fn attach(&mut self, one: Value) -> String {
        let key = one["key"].as_str().unwrap_or_default().to_owned();
        let held = labels::same_as(&self.references, &one, &str::to_owned).filter(|_| self.by_number);
        let idx = held.unwrap_or(self.references.len());
        match held {
            Some(idx) => labels::joins(&mut self.references[idx], &one),
            None => self.references.push(one),
        }
        self.keys.insert(key, idx);
        self.references[idx]["key"].as_str().unwrap_or_default().to_owned()
    }

    /// What a rewrite calls the reference that `id` names.
    fn attached(&self, id: &str) -> Option<&str> {
        let key = canonical_media_key(id);
        let (_, &idx) = self.keys.iter().find(|(held, _)| canonical_media_key(held) == key)?;
        let one = self.references.get(idx)?;
        one["metadata"]["semantic_id"].as_str().or(one["key"].as_str())
    }
}

struct Binder<'a> {
    call: &'a Call<'a>,
    bound: Bound,
    /// It writes a pickup's take, the one use of what a take left to be gone on from (its `latents`).
    picking: bool,
    /// Mentions that name nothing, as written.
    nothing: Vec<String>,
    /// A list with more files than it takes, and how many that is.
    over: Option<String>,
    /// Mentions of a video by angle, where the video isn't an orbit.
    unturned: Vec<String>,
    /// Malformed `<edit:...>` mentions (e.g. `<edit:>`, `<edit:a:b>`), as written.
    malformed_edits: Vec<String>,
    /// Malformed `<slot:...>` mentions (e.g. `<first-frame:>`, `<first-frame: a>`), as written.
    malformed_slots: Vec<String>,
    /// `<slot:...>` mentions naming a slot the target tool does not declare: `(raw_inner, slot_key)`.
    unknown_slots: Vec<(String, String)>,
    /// `<slot:...>` mentions targeting an asset whose media kind does not match the slot's declared kind:
    /// `(raw_inner, slot_field, expected_kind, actual_kind)`.
    wrong_slot_kinds: Vec<(String, String, String, String)>,
    /// Additional distinct `<slot:...>` mentions on a single-value slot: `(slot_field, first_written, extra_written)`.
    duplicate_slots: Vec<(String, String, String)>,
    /// Prompt `<slot:...>` mentions conflicting with an explicit value already written in the slot field: `(slot_field, written)`.
    slot_conflicts: Vec<(String, String)>,
    /// Prompt-bound values to merge into declared top-level slot fields, keyed by `field.name`.
    slot_bindings: BTreeMap<String, Vec<SlotBinding>>,
    /// First canonical target seen for each single-value slot across prompts: `field.name -> (canonical_key, written)`.
    slot_seen: HashMap<String, (String, String)>,
    /// First canonical `<edit:...>` target seen across prompts in this call: `(canonical_key, written)`.
    edit_target: Option<(String, String)>,
    /// Additional distinct `<edit:...>` targets beyond the single allowed edit target.
    extra_edits: Vec<String>,
    /// `<edit:...>` mentions targeting text assets (unsupported).
    text_edits: Vec<String>,
    /// Canonical keys of `<edit:...>` targets seen across all prompt fields in this call.
    edited_keys: BTreeSet<String>,
    /// Bound before it's sent (`foreseen`): a mention of a box with no file yet goes as its kind, with no file.
    foreseen: bool,
    /// Names that reached a typed prompt or slot, including explicit slot mentions.
    used_inline: BTreeSet<String>,
    /// A named run must fail if the prompt's limit would discard an attachment.
    inline_overflow: Option<String>,
    /// A bad Character selection is never silently omitted from a shot.
    character_error: Option<String>,
    /// A required reference (e.g. `minimax-h3/edit` swap donor or `orbit`) was dropped by an enhanced plan.
    reference_error: Option<String>,
    /// The enhanced prompt chose something that nothing here goes by.
    lost_choice: bool,
    /// What's named here and doesn't work, each a sentence with what helps.
    broken: Vec<Broken>,
    /// The first box named here whose file can't be had, and why: what a person put in is never left out of a run.
    lost: Option<(String, String)>,
    selected_looks: HashMap<usize, (String, bool)>,
}

impl<'a> Binder<'a> {
    fn new(call: &'a Call<'a>, foreseen: bool) -> Self {
        Self {
            call,
            bound: Bound::default(),
            picking: false,
            nothing: vec![],
            unturned: vec![],
            malformed_edits: vec![],
            malformed_slots: vec![],
            unknown_slots: vec![],
            wrong_slot_kinds: vec![],
            duplicate_slots: vec![],
            slot_conflicts: vec![],
            slot_bindings: BTreeMap::new(),
            slot_seen: HashMap::new(),
            edit_target: None,
            extra_edits: vec![],
            text_edits: vec![],
            edited_keys: BTreeSet::new(),
            foreseen,
            used_inline: BTreeSet::new(),
            inline_overflow: None,
            character_error: None,
            reference_error: None,
            lost_choice: false,
            broken: vec![],
            over: None,
            lost: None,
            selected_looks: HashMap::new(),
        }
    }
}

/// What `call`'s words name that its tool can't use, which its box shows struck through, and all that a render of it would be refused for. It binds
/// as a run would, sending nothing.
pub(crate) fn judged(call: &Call) -> (Vec<Unused>, Vec<Broken>) {
    let mut binder = Binder::new(call, false);
    let bound = bound(&mut binder);
    let unused = bound.as_ref().map_or(&binder.bound, |bound| bound).unused.clone();
    let broken = match bound {
        Err(why) if why.code == BROKEN => std::mem::take(&mut binder.broken),
        Err(why) if SAID_AHEAD.contains(&why.code.as_str()) => {
            let said = why.message.strip_prefix(&format!("{}: ", call.name)).unwrap_or(&why.message).to_owned();
            vec![Broken { why: why.remedy.clone().map_or(said.clone(), |remedy| format!("{said} {remedy}")), ..Broken::default() }]
        }
        _ => vec![],
    };
    (unused, broken)
}

/// Why a render of `call` is refused, but for a box in its words that has nothing yet: that may be made first.
pub(crate) fn hindered(call: &Call) -> Option<Error> {
    let mut binder = Binder::new(call, false);
    let why = bound(&mut binder).err()?;
    (why.code != BROKEN || binder.broken.iter().any(|one| one.empty.is_none())).then_some(why)
}

/// `broken` of box `name`, as a render is refused. None: nothing is.
pub(crate) fn refusal(name: &str, broken: &[Broken]) -> Option<Error> {
    (!broken.is_empty()).then(|| Error::new(Kind::Validation, BROKEN, format!("{name}: {}", Broken::said(broken))))
}

/// Retired per-model pixel-preservation toggle keys that must be refused on direct `cozy run` /
/// YAML edits and stripped from existing saved canvas boxes.
pub(crate) fn retired_option_reason(package_or_tool: &str, field: &str) -> Option<String> {
    api::calcifer::tool::retired_option_reason(package_or_tool, field)
}

/// Universal normalized crop/outpaint framing field forwarded across image edit tools.
pub(crate) const EDIT_FRAME_FIELD: &str = "edit_frame";
const EDIT_FRAME_MAX_SPAN: f64 = 8.0;
const EDIT_FRAME_EPS: f64 = 1e-6;

/// Validate a normalized `edit_frame` object (`{ x, y, w, h }`) before forwarding it to runtime.
pub(crate) fn validate_edit_frame_value(call_name: &str, value: &Value) -> Result<Value, Error> {
    let invalid = |msg: String| {
        Error::new(Kind::Validation, "invalid_edit_frame", msg)
            .remedy("Adjust the crop/outpaint frame so it overlaps the source image, or reset it.")
    };
    let Some(obj) = value.as_object() else {
        return Err(invalid(format!(
            "{call_name}: `edit_frame` must be an object with numeric `x`, `y`, `w`, and `h` fields."
        )));
    };
    let mut unexpected: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !matches!(*k, "x" | "y" | "w" | "h" | "preserve_interior"))
        .collect();
    unexpected.sort_unstable();
    if !unexpected.is_empty() {
        return Err(invalid(format!(
            "{call_name}: `edit_frame` has unexpected field(s) {} (valid fields: x, y, w, h, preserve_interior).",
            unexpected.join(", ")
        )));
    }
    let read_num = |key: &str| -> Result<f64, Error> {
        let Some(v) = obj.get(key).and_then(Value::as_f64).filter(|n| n.is_finite()) else {
            return Err(invalid(format!(
                "{call_name}: `edit_frame.{key}` must be a finite number."
            )));
        };
        Ok(v)
    };
    let x = read_num("x")?;
    let y = read_num("y")?;
    let w = read_num("w")?;
    let h = read_num("h")?;
    let preserve_interior = match obj.get("preserve_interior") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(invalid(format!(
                "{call_name}: `edit_frame.preserve_interior` must be a boolean."
            )));
        }
    };
    if w <= 0.0 || h <= 0.0 || w > EDIT_FRAME_MAX_SPAN || h > EDIT_FRAME_MAX_SPAN {
        return Err(invalid(format!(
            "{call_name}: `edit_frame` `w` and `h` must be greater than 0 and at most {EDIT_FRAME_MAX_SPAN:.0}."
        )));
    }
    let ox0 = x.max(0.0);
    let oy0 = y.max(0.0);
    let ox1 = (x + w).min(1.0);
    let oy1 = (y + h).min(1.0);
    if ox1 - ox0 <= EDIT_FRAME_EPS || oy1 - oy0 <= EDIT_FRAME_EPS {
        return Err(invalid(format!(
            "{call_name}: `edit_frame` must overlap the source image."
        )));
    }
    if preserve_interior {
        Ok(json!({ "x": x, "y": y, "w": w, "h": h, "preserve_interior": true }))
    } else {
        Ok(json!({ "x": x, "y": y, "w": w, "h": h }))
    }
}

/// Whether all that `call`'s enhanced prompt chose is found as it would be sent. Else that is made anew, not sent: it was written for other names, or
/// for a clip that wasn't measured yet.
pub(crate) fn finds_chosen(call: &Call) -> bool {
    let mut binder = Binder::new(call, false);
    drop(bound(&mut binder));
    !binder.lost_choice
}

/// `call` bound. Err: nothing sensible can be sent, said free before any machine is involved.
pub(crate) fn bind(call: &Call) -> Result<Bound, Error> {
    if let Some(asset) = call.own.and_then(|i| call.doc.assets.get(i))
        && super::migrate::request_vocab::meaning_step(&asset.target, &asset.inputs).is_some_and(|step| step > call.doc.vocab)
    {
        return Err(Error::new(Kind::Unavailable, "request_migration_pending", "Reopen the project to finish upgrading its request fields."));
    }
    bound(&mut Binder::new(call, false))
}

fn bound(binder: &mut Binder<'_>) -> Result<Bound, Error> {
    let call = binder.call;
    binder.scan_edited();
    binder.fields()?;
    if let Some(message) = binder.character_error.take() {
        return Err(Error::new(Kind::Validation, "character_reference", message));
    }
    if let Some(message) = binder.reference_error.take() {
        return Err(Error::new(Kind::Validation, "reference_required", message));
    }
    if let Some(refused) = refusal(call.name, &binder.broken) {
        return Err(refused);
    }
    if let Some((name, message)) = binder.lost.take() {
        return Err(Error::new(Kind::NotFound, "file_missing", message).remedy(format!("Render {name} again, or take it out of {}.", call.name)));
    }
    binder.apply_slot_bindings();
    let declared = &call.callable.request;
    if call.pickup.is_some() && !declared.fields.iter().any(|field| matches!(field.ty.plain(), Type::Pickup(_))) {
        binder.warn(format!("{}: {} can't pick up from a take, so it renders the whole thing.", call.name, call.tool));
    }
    let mut unknown_direct: Vec<String> = Vec::new();
    for written in call.fields.keys().filter(|written| {
        let key = written.as_str();
        let skip_platform = call.own.is_some() && PLATFORM.contains(&key);
        !skip_platform && !api::calcifer::tool::RUNTIME_ENVELOPE_FIELDS.contains(&key)
    }) {
        let lower = written.to_ascii_lowercase();
        if let Some(reason) = call
            .callable
            .retired_fields
            .get(written)
            .or_else(|| call.callable.retired_fields.get(&lower))
            .cloned()
            .or_else(|| retired_option_reason(call.package, &lower))
        {
            // Existing saved canvas boxes may still have a retired boolean toggle
            // (`keep_unchanged` / `snapback` / `diff_snapback` / `face_identity` / `transparent`)
            // persisted from an earlier release; strip those silently on project boxes
            // (`call.own.is_some()`), but NEVER silently drop retired prompt/schema fields
            // (`instructions`, `summary`, `beats`, `soundscape`, `music`, etc.) — fail loudly instead.
            let is_legacy_toggle = matches!(
                lower.as_str(),
                "keep_unchanged" | "snapback" | "diff_snapback" | "face_identity" | "transparent"
            );
            if call.own.is_none() || !is_legacy_toggle {
                return Err(Error::new(Kind::Usage, "option_retired", format!("{}: {reason}", call.name))
                    .remedy(api::calcifer::tool::retired_option_remedy(&lower)));
            }
            continue;
        }
        if declared.fields.iter().all(|field| field.name != **written) {
            if declared.open {
                if let Some(value) = call.fields.get(written) {
                    binder.bound.payload.insert(written.clone(), value.clone());
                }
            } else if call.own.is_none() {
                // Owner decision (2026-12-22 / cr-455 / cl-1453): direct `cozy run` calls fail
                // fast on undeclared fields instead of silently warning and dropping them.
                unknown_direct.push(written.clone());
            } else {
                binder.warn(format!("{}: {} has no input {written}, so Cozy ignored it.", call.name, call.tool));
            }
        }
    }
    if !unknown_direct.is_empty() {
        unknown_direct.sort();
        return Err(crate::runs::bind::refuse_unknown_fields(
            call.name,
            None,
            call.callable,
            &unknown_direct,
        ));
    }
    if !binder.malformed_edits.is_empty() {
        let said: Vec<String> = binder.malformed_edits.iter().map(|raw| format!("<{raw}>")).collect();
        let msg = format!("{}: {} is not a valid edit mention; write `<edit:name>`.", call.name, said.join(", "));
        return Err(Error::new(Kind::Validation, "malformed_edit_mention", msg)
            .remedy("Write `<edit:name>` with a valid asset name, or remove the `edit:` prefix."));
    }
    if !binder.malformed_slots.is_empty() {
        let said: Vec<String> = binder.malformed_slots.iter().map(|raw| format!("<{raw}>")).collect();
        let msg = format!("{}: {} is not a valid slot mention; write `<slot:name>`.", call.name, said.join(", "));
        return Err(Error::new(Kind::Validation, "malformed_slot_mention", msg)
            .remedy("Write `<slot-name:asset>` with a valid asset name, or remove the prefix."));
    }
    if !binder.unknown_slots.is_empty() {
        let available = binder.declared_slot_names();
        let avail_note = if available.is_empty() {
            String::new()
        } else {
            format!(" (available slots: {})", available.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", "))
        };
        let said: Vec<String> = binder
            .unknown_slots
            .iter()
            .map(|(raw, slot_key)| format!("<{raw}> (`{slot_key}`)"))
            .collect();
        let msg = format!("{}: {} cannot bind here — {} has no such slot{avail_note}.", call.name, said.join(", "), call.title);
        return Err(Error::new(Kind::Validation, "unknown_slot_mention", msg)
            .remedy("Use a slot declared by this tool, or remove the prefix to pass the asset as a plain `<name>` reference."));
    }
    if !binder.wrong_slot_kinds.is_empty() {
        let said: Vec<String> = binder
            .wrong_slot_kinds
            .iter()
            .map(|(raw, slot_field, expected, actual)| format!("<{raw}> is {}, but `{slot_field}` requires {}", a(actual), a(expected)))
            .collect();
        let msg = format!("{}: {}.", call.name, said.join("; "));
        return Err(Error::new(Kind::Validation, "slot_kind_mismatch", msg)
            .remedy("Mention an asset of the media type required by that slot."));
    }
    if !binder.duplicate_slots.is_empty() {
        let said: Vec<String> = binder
            .duplicate_slots
            .iter()
            .map(|(slot_field, first, extra)| format!("`{slot_field}` already bound <{first}>, also found <{extra}>"))
            .collect();
        let msg = format!("{}: Only one asset can bind to a single-value slot per run ({}).", call.name, said.join("; "));
        return Err(Error::new(Kind::Validation, "multiple_slot_targets", msg)
            .remedy("Keep only one `<slot:name>` mention per slot, and use plain `<name>` for additional references."));
    }
    if !binder.slot_conflicts.is_empty() {
        let said: Vec<String> = binder
            .slot_conflicts
            .iter()
            .map(|(slot_field, written)| format!("`{slot_field}` is already set explicitly and conflicts with <{written}>"))
            .collect();
        let msg = format!("{}: {}.", call.name, said.join("; "));
        return Err(Error::new(Kind::Validation, "slot_conflict", msg)
            .remedy("Set the slot either in its dedicated field or via `<slot:name>` in the prompt, not with two different assets."));
    }
    if !binder.text_edits.is_empty() {
        let said: Vec<String> = binder.text_edits.iter().map(|raw| format!("<{raw}>")).collect();
        let msg = format!("{}: {} targets a text asset, which cannot be edited with `<edit:name>`.", call.name, said.join(", "));
        return Err(Error::new(Kind::Validation, "edit_text_unsupported", msg)
            .remedy("Use `<name>` to inline a text asset, and reserve `<edit:name>` for image or video assets."));
    }
    if binder.edit_target.is_some() && !call.callable.supports_instruction_edit() {
        let msg = format!(
            "{}: {} does not support instruction-based image editing (`<edit:name>`).",
            call.name, call.title
        );
        return Err(Error::new(Kind::Validation, "edit_unsupported", msg)
            .remedy(api::calcifer::tool::INSTRUCTION_EDIT_UNSUPPORTED_REMEDY));
    }
    if !binder.extra_edits.is_empty() {
        let first = binder.edit_target.as_ref().map(|(_, written)| written.as_str()).unwrap_or_default();
        let extra: Vec<String> = binder.extra_edits.iter().map(|raw| format!("<{raw}>")).collect();
        let msg = format!(
            "{}: Only one asset can be edited per run; use `<name>` for additional references (already editing <{first}>, also found {}).",
            call.name,
            extra.join(", ")
        );
        return Err(Error::new(Kind::Validation, "multiple_edit_targets", msg)
            .remedy("Keep `<edit:name>` on the single asset you are editing and change the others to `<name>`."));
    }
    if !binder.nothing.is_empty() {
        let said: Vec<String> = binder.nothing.iter().map(|mention| call.doc.not_there(mention, call.reserved, call.lock)).collect();
        let refused = Error::new(Kind::Validation, "input_missing", format!("{}: {}", call.name, said.join("; ")));
        return Err(refused.remedy(format!("Write <self.1> to name a fixed version, or edit {}'s text.", call.name)));
    }
    if let Some(first) = binder.unturned.first() {
        let name = graph::mention(first).map_or(first.as_str(), |mention| mention.name);
        let said: Vec<String> = binder.unturned.iter().map(|key| format!("<{key}>")).collect();
        let said = format!("{}: {} asks for an angle, but {name} isn't an orbit video.", call.name, said.join(", "));
        return Err(Error::new(Kind::Validation, "mention_not_orbit", said).remedy(format!("Turn on Orbit for {name}'s box, or name its frames instead, like <{name}:48-120>.")));
    }
    // A text-only prompt can expand project text, but a saved media mention must
    // not turn into a bare name just because this field no longer accepts media.
    for field in &declared.fields {
        if matches!(field.ty.plain(), Type::Prompt(spec) if spec.kinds().is_empty())
            && let Some(unused) = binder.bound.unused.iter().find(|item| item.at == field.name)
        {
            return Err(Error::new(Kind::Validation, "reference_unbound", unused.line(call.name))
                .remedy(format!("Remove <{}> from {} or describe it in words.", unused.mention, field.name)));
        }
    }
    let mut payload = std::mem::take(&mut binder.bound.payload);
    // A box renders with the default in place of a choice its tool doesn't have, and says so. A run asked for it now.
    if call.own.is_none() {
        for field in &declared.fields {
            if let (Type::Literal(members), Some(value)) = (field.ty.plain(), payload.get(&field.name))
                && !value.is_null()
                && !members.contains(value)
                && nearest(members, value).is_none()
            {
                return Err(crate::runs::bind::refuse_choice(call.name, &field.name, members, value));
            }
        }
    }
    binder.rows(declared, &mut payload, call.name);
    if let Some(why) = binder.over.take() {
        return Err(Error::new(Kind::Validation, "too_many_files", why));
    }
    binder.bound.payload = payload;
    for field in declared.fields.iter().filter(|field| field.wire == Wire::Required && !binder.bound.payload.contains_key(&field.name)) {
        if matches!(field.ty.plain(), Type::Unknown) {
            let said = format!("{}: {} needs {}, which this version of Cozy can't fill in. Update Cozy.", call.name, call.tool, field.name);
            return Err(Error::new(Kind::Unavailable, "tool_input_unknown", said).next("cozy update"));
        }
        if !matches!(field.ty.plain(), Type::Model | Type::Tree) {
            if binder.video_plate() == Some(field.name.as_str()) {
                return Err(Error::new(Kind::Usage, "tool_input_missing", format!("{} needs a source video to edit.", call.name))
                    .remedy("Use <Edit:Video1> in the prompt, replacing Video1 with your video’s name."));
            }
            // As the box asks it: "choose its Edit (Character swap, Head swap or Style transfer)", never its wire name.
            let (step, label, options) = api::calcifer::tool::asked(field);
            let options = options.map(|options| format!(" ({options})")).unwrap_or_default();
            let said = format!("{} can't render until you {step} its {label}{options}.", call.name);
            let step = step.chars().next().map(|first| first.to_uppercase().chain(step.chars().skip(1)).collect::<String>()).unwrap_or_default();
            return Err(Error::new(Kind::Usage, "tool_input_missing", said).remedy(format!("{step} {}'s {label}.", call.name)));
        }
    }
    binder.bound.warnings.dedup();
    Ok(std::mem::take(&mut binder.bound))
}

/// What a render of `call` would send, foreseen before anything is (cl-1103): bound as `bind` binds it, nothing refused, and a mention
/// of a box with no file yet (one a render makes first) sent as its kind with none. What its function's needs rules read, so its
/// machine is told what to fetch ahead of it (a guess, an upcoming job) and its quote counts what it will wait for.
pub(crate) fn foreseen(call: &Call) -> Map<String, Value> {
    let mut binder = Binder::new(call, true);
    binder.scan_edited();
    let _ = binder.fields();
    binder.apply_slot_bindings();
    let mut payload = std::mem::take(&mut binder.bound.payload);
    binder.rows(&call.callable.request, &mut payload, call.name);
    if call.callable.request.open {
        for (k, v) in call.fields {
            if !payload.contains_key(k) {
                payload.insert(k.clone(), v.clone());
            }
        }
    }
    payload
}

/// Infer the media kind (`"image"`, `"video"`, `"audio"`, or `"file"` when unknown on a
/// multi-kind tool) for a reference JSON object WITHOUT mutating the caller's object (`cl-1851`).
pub(crate) fn infer_reference_kind(
    obj: &Map<String, Value>,
    media_kinds: &HashMap<&str, &str>,
    prompt_spec: Option<&PromptSpec>,
) -> String {
    if let Some(explicit) = obj
        .get("type")
        .or_else(|| obj.get("kind"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return explicit.to_ascii_lowercase();
    }
    let file = obj
        .get("file")
        .or_else(|| obj.get("media"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default();
    if let Some(&kind) = media_kinds.get(file) {
        return kind.to_owned();
    }
    let raw_role = obj.get("role").and_then(Value::as_str).unwrap_or_default();
    if obj.get("voice_owner").is_some_and(|v| !v.is_null())
        || obj.get("began_s").is_some_and(|v| !v.is_null())
        || raw_role.eq_ignore_ascii_case("audio")
    {
        return "audio".to_owned();
    }
    if obj.get("use_audio").is_some_and(|v| !v.is_null()) {
        return "video".to_owned();
    }
    if let Some(ext) = file.rsplit('.').next().filter(|_| file.contains('.')) {
        match ext.to_ascii_lowercase().as_str() {
            "mp4" | "mov" | "webm" | "mkv" | "avi" | "m4v" => return "video".to_owned(),
            "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aac" | "opus" => return "audio".to_owned(),
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "avif" => return "image".to_owned(),
            _ => {}
        }
    }
    if let Some(kinds) = prompt_spec.map(PromptSpec::kinds)
        && kinds.len() == 1
    {
        return kinds[0].to_ascii_lowercase();
    }
    "file".to_owned()
}

/// Convert bound `prompt.references` wire objects into semantic [`AvailableAsset`] descriptors
/// (`cl-1851`), preserving character sheet `group`/`semantic_id`, `locked_edit`, `locked_include`,
/// unnamed references, and every caller-supplied wire field (`raw_ref`) verbatim.
pub(crate) fn available_assets_from_references(
    references: &[Value],
    pinned_references: &[String],
) -> Vec<AvailableAsset> {
    available_assets_from_references_with_kinds(references, pinned_references, &HashMap::new(), None)
}

/// Like [`available_assets_from_references`], additionally inferring media kind from staged input
/// `media_kinds` (`digest -> "image" | "video" | "audio"`) and the target tool's `prompt_spec`
/// so references omitting `"type"` (e.g. a video reference) are never coerced into `"image"`.
pub(crate) fn available_assets_from_references_with_kinds(
    references: &[Value],
    pinned_references: &[String],
    media_kinds: &HashMap<&str, &str>,
    prompt_spec: Option<&PromptSpec>,
) -> Vec<AvailableAsset> {
    let pinned_keys: BTreeSet<String> = pinned_references
        .iter()
        .map(|id| asset_key(id))
        .filter(|k| !k.is_empty())
        .collect();
    // Collect explicit normalized IDs upfront so synthetic IDs for unnamed references never collide.
    let mut used_keys: BTreeSet<String> = BTreeSet::new();
    for r in references {
        if let Some(obj) = r.as_object() {
            let meta_id = obj
                .get("metadata")
                .and_then(Value::as_object)
                .and_then(|m| m.get("semantic_id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let key = obj
                .get("key")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("id"))
                .or_else(|| obj.get("label"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(id) = meta_id.or(key) {
                used_keys.insert(asset_key(id));
            }
        }
    }
    let mut out = Vec::with_capacity(references.len());
    for (idx, r) in references.iter().enumerate() {
        let obj: Map<String, Value> = match r {
            Value::Object(map) => map.clone(),
            Value::String(s) if !s.trim().is_empty() => {
                let mut map = Map::new();
                map.insert("file".into(), json!(s.trim()));
                map
            }
            _ => continue,
        };
        let key = obj
            .get("key")
            .or_else(|| obj.get("name"))
            .or_else(|| obj.get("id"))
            .or_else(|| obj.get("label"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim();
        let meta = obj.get("metadata").and_then(Value::as_object);
        let explicit_id = meta
            .and_then(|m| m.get("semantic_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(key);
        let semantic_id = if !explicit_id.is_empty() {
            explicit_id.to_owned()
        } else {
            let mut n = idx + 1;
            loop {
                let candidate = format!("ref_{n}");
                if used_keys.insert(asset_key(&candidate)) {
                    break candidate;
                }
                n += 1;
            }
        };
        let group = meta
            .and_then(|m| m.get("group"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let kind = infer_reference_kind(&obj, media_kinds, prompt_spec);
        let raw_role = obj.get("role").and_then(Value::as_str).unwrap_or("reference");
        let sheet = meta.and_then(|m| m.get("sheet")).and_then(Value::as_str);
        let role = match (raw_role, sheet, kind.as_str()) {
            ("edit", _, _) => AssetRole::Edit,
            (_, Some("body"), _) => AssetRole::CharacterBody,
            (_, Some("face"), _) => AssetRole::CharacterFace,
            (_, _, "audio") => AssetRole::Audio,
            (other, _, _) => AssetRole::from_str_lenient(other),
        };
        let locked_edit = role == AssetRole::Edit;
        let meta_locked_include = meta
            .and_then(|m| m.get("locked_include"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_pinned = pinned_keys.contains(&asset_key(&semantic_id))
            || group
                .as_deref()
                .is_some_and(|g| pinned_keys.contains(&asset_key(g)));
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let asset_type = obj
            .get("asset_type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let metadata = meta.cloned().unwrap_or_default();
        let asset = obj
            .get("file")
            .or_else(|| obj.get("media"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        out.push(AvailableAsset {
            id: semantic_id,
            group,
            kind,
            role,
            asset,
            description,
            mentioned: true,
            locked_edit,
            locked_include: locked_edit || meta_locked_include || is_pinned,
            slot_only: false,
            asset_type,
            metadata,
            raw_ref: Some(obj),
        });
    }
    out
}

/// Target model's declared [`PromptForm`] (defaults to [`PromptForm::Words`]).
pub(crate) fn prompt_form_for_package(package: &str) -> PromptForm {
    api::builtins::find(package)
        .and_then(|b| b.spec.prompting.form)
        .unwrap_or(PromptForm::Words)
}

/// Returns the semantic human prompt for `call` with `<text_box>` mentions expanded cycle-safely,
/// declared top-level `<slot:asset>` and missing/deleted project-box mentions stripped, and
/// `<self.N>` normalized to the box's canonical semantic ID, preserving `<ashlyn>`,
/// `<Edit:Photo>`, `<Face:ashlyn>`, `<Photo>` verbatim (zero premature slot-label baking, `cl-1851`).
pub(crate) fn semantic_human_prompt(call: &Call<'_>) -> Option<String> {
    let primary = primary_prompt_field(call.callable)?;
    let raw_val = call.fields.get(primary)?;
    let raw = match raw_val {
        Value::String(s) => s.as_str(),
        Value::Object(obj) => {
            // Structured prompt object (`{ "text": "...", "references": [...] }`): text-box
            // expansion already ran via `Doc::worded` (and we re-run cycle-safely here), while
            // inline `<key>` references belong to `obj["references"]` rather than project lookup.
            let text = obj.get("text").and_then(Value::as_str)?;
            let expanded = call.doc.expand_text_mentions(text, call.reserved);
            let trimmed = expanded.trim();
            return (!trimmed.is_empty()).then(|| trimmed.to_owned());
        }
        _ => return None,
    };
    let expanded = call.doc.expand_text_mentions(&call.with_frames(raw).unwrap_or_else(|| raw.to_owned()), call.reserved);
    let binder = Binder::new(call, true);
    let prompt_spec = call
        .callable
        .request
        .fields
        .iter()
        .find(|f| f.name == primary)
        .and_then(|f| match f.ty.plain() {
            Type::Prompt(spec) => Some(spec),
            _ => None,
        });
    // What a file goes by where it's sent once (`PromptBindState::attach`): the rewriter's list has it by that name alone.
    let mut names: HashMap<(String, String), String> = HashMap::new();
    let part = |mention: &graph::Mention| format!("{:?}", mention.span);
    let once = prompt_spec.is_some_and(|spec| labels::by_number(spec) && !labels::counts(spec, &expanded));
    for mention in mentions(&expanded).into_iter().filter(|_| once).filter_map(|inner| binder.mention_of(inner)) {
        let Some(asset) = binder.box_of(&mention).map(|j| &call.doc.assets[j]).filter(|asset| asset.character().is_some()) else { continue };
        let Ok(take) = asset.character_reference(&mention, call.lock) else { continue };
        let group = character::group_of(&asset.name, &mention, take.look);
        names.entry((take.face.clone(), part(&mention))).or_insert_with(|| format!("{group}.face"));
        if let Some(body) = &take.body { names.entry((body.clone(), part(&mention))).or_insert_with(|| format!("{group}.body")); }
    }
    let tokens = tokenize_prompt_mentions(&expanded, &mut |inner| {
        if binder.tag(inner) {
            return PromptAction::Keep;
        }
        let Some(mention) = binder.mention_of(inner) else {
            return PromptAction::Keep;
        };
        if !call.inline.is_empty()
            && binder.box_of(&mention).is_none()
            && binder.inline(&mention).is_none()
            && prompt_spec.is_some_and(|spec| {
                spec.labels.iter().any(|rule| {
                    rule.template.starts_with('<')
                        && (rule.template.contains("{n}") || rule.template.contains("{i}"))
                        && (0..call.inline.len())
                            .any(|idx| spec.render_rule(rule, idx, "", "") == format!("<{inner}>"))
                })
            })
        {
            return PromptAction::Keep;
        }
        if let Some(j) = binder.box_of(&mention)
            && call.doc.assets[j].character().is_some()
        {
            return PromptAction::Keep;
        }
        if mention.is_edit()
            && binder.video_plate().is_some()
            && binder.kind_of(&mention).as_deref() == Some("video")
        {
            return PromptAction::Strip;
        }
        if binder.is_edited_clip(&mention) {
            return PromptAction::Words(EDITED_CLIP.to_owned());
        }
        if let MentionRole::Slot(raw_prefix) = mention.role {
            let slot_key = graph::slot_field_key(raw_prefix);
            if binder.declared_slot(&slot_key).is_some() || binder.picks_up(&slot_key) {
                return PromptAction::Strip;
            }
        }
        if binder.kind_of(&mention).is_none() {
            if is_bare_self(inner) {
                return PromptAction::Keep;
            }
            return PromptAction::Strip;
        }
        if once && (mention.role.is_reference() || mention.is_edit()) && let Some(named) = binder.found(&mention).flatten().filter(|named| named.kind != TEXT) {
            let name = names.entry((named.file.clone(), part(&mention))).or_insert_with(|| named.key.clone());
            if canonical_media_key(name) != canonical_media_key(&named.key) {
                return PromptAction::Words(format!("<{}{name}>", mention.written_prefix()));
            }
        }
        if name_key(mention.name) == SELF
            && let Some(j) = binder.box_of(&mention)
        {
            let resolved = format!(
                "<{}{}>",
                mention.written_prefix(),
                mention.spelled(&call.doc.assets[j].name)
            );
            return PromptAction::Words(resolved);
        }
        PromptAction::Keep
    });
    let text = render_tokenized_prompt(tokens, &HashMap::new());
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Identifies a tool's declared primary positive prompt field: first non-negative `Type::Prompt(_)`,
/// else first `Type::Str` matching `prompt`.
pub(crate) fn primary_prompt_field(callable: &Callable) -> Option<&str> {
    let fields = &callable.request.fields;
    fields
        .iter()
        .find(|f| f.name != "negative_prompt" && matches!(f.ty.plain(), Type::Prompt(_)))
        .or_else(|| {
            fields.iter().find(|f| {
                *f.ty.plain() == Type::Str && f.name == "prompt"
            })
        })
        .map(|f| f.name.as_str())
}

impl Call<'_> {
    /// `text` without what's said for its writer alone, or isn't kept yet (`kept::with_frames`). None: it has nothing of that.
    fn with_frames(&self, text: &str) -> Option<String> {
        match super::kept::with_frames(self.doc, self.lock, self.stand, self.own, text) {
            Cow::Owned(text) => Some(text),
            Cow::Borrowed(_) => None,
        }
    }

    /// The nonempty Enhanced value used by this call, also reported by the render preview.
    pub(super) fn enhanced_value(&self, field: &Field) -> Option<&str> {
        let enhanced = self.enhanced?;
        if primary_prompt_field(self.callable) == Some(field.name.as_str()) {
            enhanced.prompt_non_empty()
        } else if field.name == "negative_prompt" {
            enhanced.negative_non_empty()
        } else {
            None
        }
    }
}

impl<'a> Binder<'a> {
    /// A blank or absent Enhanced entry leaves the original field in force.
    fn effective_value(&self, field: &Field) -> Option<Cow<'a, Value>> {
        if let Some(value) = self.call.enhanced_value(field) {
            return Some(Cow::Owned(Value::String(value.to_owned())));
        }
        self.call.fields.get(&field.name).map(|value| match value {
            Value::String(text) => self.call.with_frames(text).map_or(Cow::Borrowed(value), |text| Cow::Owned(Value::String(text))),
            _ => Cow::Borrowed(value),
        })
    }

    /// Resolves a validated inferred top-level parameter from `call.enhanced.inferred_params`
    /// ONLY when it may be chosen (`Field::is_expandable`) and the user did NOT explicitly set the field
    /// (or any alias of it) to a non-null value (`xs-291`).
    fn inferred_top_level_value(&self, field: &Field) -> Option<Value> {
        let enhanced = self.call.enhanced?;
        if !field.is_expandable() {
            return None;
        }
        // Never override an explicit `edit_frame` or `first_frame` geometry with an inferred `aspect_ratio`.
        if field.name == "aspect_ratio"
            && (self.call.fields.get(EDIT_FRAME_FIELD).is_some_and(|v| !v.is_null())
                || self.call.fields.get("first_frame").is_some_and(|v| !v.is_null())
                || self.slot_bindings.contains_key("first_frame"))
        {
            return None;
        }
        // The shape, the megapixels or the frame that a person has set since win over the original's size (cl-1806).
        if field.name == api::param_inference::KEEP_SIZE
            && api::param_inference::sized_by_hand(self.call.callable, &api::param_inference::collect_explicit_fields(self.call.fields))
        {
            return None;
        }
        // Respect declared `When` predicates (e.g. `carried_frames` only applies when `pickup` is set).
        if let Some(when) = field.when() {
            let peer_val = if when.field == "pickup" && self.call.pickup.is_some() {
                Cow::Owned(Value::Bool(true))
            } else {
                let peer = self.call.callable.field(&when.field);
                self.call
                    .fields
                    .get(&when.field)
                    .filter(|v| !v.is_null())
                    .or_else(|| {
                        peer.and_then(|p| {
                            p.aliases()
                                .find_map(|alias| self.call.fields.get(alias).filter(|v| !v.is_null()))
                        })
                    })
                    .or_else(|| peer.and_then(|p| p.default.as_ref()))
                    .map_or(Cow::Owned(Value::Null), Cow::Borrowed)
            };
            if !when.holds(peer_val.as_ref()) {
                return None;
            }
        }
        if self.call.fields.get(&field.name).is_some_and(|v| !v.is_null()) {
            return None;
        }
        if field
            .aliases()
            .any(|alias| self.call.fields.get(alias).is_some_and(|v| !v.is_null()))
        {
            return None;
        }
        let raw_val = enhanced.inferred_params.get(&field.name)?;
        let spec = api::param_inference::InferableParamSpec::from_interface_field_for_inputs(
            self.call.callable,
            &field.name,
            field,
            self.call.fields,
        )?;
        api::param_inference::sanitize_param_value(raw_val, &spec)
    }

    /// Returns the original prompt string (with any `<text_box>` wrappers expanded cycle-safely)
    /// when `field` is the primary prompt field currently overridden by a non-empty `enhanced.prompt`,
    /// so Original's media references, `<edit:...>` targets, and `<slot:...>` attachments are always
    /// carried forward even when Enhanced uses a model's native reference convention without `<name>`
    /// angle brackets.
    fn overridden_original_prompt(&self, field: &Field) -> Option<String> {
        if primary_prompt_field(self.call.callable) != Some(field.name.as_str()) {
            return None;
        }
        self.call.enhanced_value(field)?;
        let raw = self.call.fields.get(&field.name).and_then(Value::as_str).unwrap_or_default();
        Some(self.call.doc.expand_text_mentions(&self.call.with_frames(raw).unwrap_or_else(|| raw.to_owned()), self.call.reserved))
    }
    fn declared_slot(&self, slot_key: &str) -> Option<DeclaredSlot<'a>> {
        let field = self
            .call
            .callable
            .request
            .fields
            .iter()
            .find(|f| graph::slot_field_key(&f.name) == slot_key)?;
        match field.ty.plain() {
            Type::Asset(kind) if is_file(kind) => Some(DeclaredSlot { field, kind: kind.as_str(), extras: None, many: false }),
            Type::Media { kind, extras } if is_file(kind) => Some(DeclaredSlot { field, kind: kind.as_str(), extras: Some(extras), many: false }),
            Type::List(item) => match item.plain() {
                Type::Asset(kind) if is_file(kind) => Some(DeclaredSlot { field, kind: kind.as_str(), extras: None, many: true }),
                Type::Media { kind, extras } if is_file(kind) => Some(DeclaredSlot { field, kind: kind.as_str(), extras: Some(extras), many: true }),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `slot_key` names the field that a box's `<pickup:Quay>` fills.
    fn picks_up(&self, slot_key: &str) -> bool {
        self.call.own.is_some() && pickup_field(self.call.callable).is_some_and(|field| graph::slot_field_key(&field.name) == slot_key)
    }

    fn declared_slot_names(&self) -> Vec<String> {
        let plate = self.video_plate();
        self.call
            .callable
            .request
            .fields
            .iter()
            .filter(|f| self.declared_slot(&graph::slot_field_key(&f.name)).is_some())
            .map(|f| if plate == Some(f.name.as_str()) { "Edit".to_owned() } else { f.name.clone() })
            .collect()
    }

    fn apply_slot_bindings(&mut self) {
        let bindings = std::mem::take(&mut self.slot_bindings);
        for (field_name, items) in bindings {
            let Some(slot) = self.declared_slot(&graph::slot_field_key(&field_name)) else { continue };
            let ptr = pointer("", &field_name);
            if slot.many {
                let mut arr = match self.bound.payload.remove(&field_name) {
                    Some(Value::Array(existing)) => existing,
                    _ => vec![],
                };
                for item in items {
                    if !arr.contains(&item.value) {
                        let idx = arr.len();
                        let cut_ptr = if item.is_media { format!("{ptr}/{idx}/file") } else { format!("{ptr}/{idx}") };
                        self.record_cut_slot(&cut_ptr, &item.file);
                        arr.push(item.value);
                    }
                }
                if !arr.is_empty() {
                    self.bound.payload.insert(field_name, Value::Array(arr));
                }
            } else if let Some(item) = items.into_iter().next() {
                match self.bound.payload.get(&field_name) {
                    Some(existing) if *existing != item.value => {
                        self.slot_conflicts.push((field_name, item.written));
                    }
                    Some(_) => {}
                    None => {
                        let cut_ptr = if item.is_media { pointer(&ptr, "file") } else { ptr };
                        self.record_cut_slot(&cut_ptr, &item.file);
                        self.bound.payload.insert(field_name, item.value);
                    }
                }
            }
        }
    }
    fn record_cut_slot(&mut self, ptr: &str, value: &str) {
        if value.starts_with(CUT) {
            self.bound.cut_slots.push(ptr.to_owned());
        }
    }

    fn scan_edited(&mut self) {
        let mut keys = BTreeSet::new();
        for field in &self.call.callable.request.fields {
            if let Type::Prompt(_) = field.ty.plain()
                && let Some(orig) = self.overridden_original_prompt(field)
            {
                self.collect_edited_text(&orig, &mut keys);
                continue;
            }
            let Some(value) = self.effective_value(field) else { continue };
            self.collect_edited(&field.ty, &value, &mut keys);
        }
        self.edited_keys = keys;
    }

    fn collect_edited_text(&self, text: &str, edited_keys: &mut BTreeSet<String>) {
        for inner in mentions(text) {
            if self.tag(inner) {
                continue;
            }
            let Some(mention) = self.mention_of(inner) else { continue };
            // The video that's edited isn't a reference too (`is_edited_clip`).
            if mention.is_edit() && !self.text_box(&mention)
                && let Some(kind) = self.kind_of(&mention)
                && !(kind == "video" && self.video_plate().is_some())
            {
                edited_keys.insert(self.canonical_target_key(&mention));
            }
        }
    }

    fn collect_edited(&self, ty: &Type, value: &Value, edited_keys: &mut BTreeSet<String>) {
        if value.is_null() {
            return;
        }
        match (ty.plain(), value) {
            (Type::Prompt(_), Value::String(text)) => {
                self.collect_edited_text(text, edited_keys);
            }
            (Type::List(item), Value::Array(rows)) => {
                for row in rows {
                    self.collect_edited(item, row, edited_keys);
                }
            }
            (Type::Struct(members), Value::Object(written)) => {
                for (key, val) in written {
                    if let Some(field) = members.fields.iter().find(|field| field.name == *key) {
                        self.collect_edited(&field.ty, val, edited_keys);
                    }
                }
            }
            _ => {}
        }
    }

    fn is_edited_mention(&self, mention: &graph::Mention) -> bool {
        mention.is_edit() || self.edited_keys.contains(&self.canonical_target_key(mention))
    }

    /// A model-native rewrite can keep positional references while removing all Cozy mentions.
    /// Bind this unambiguous case in caller order, leaving the prompt text (often JSON) untouched.
    /// Never guess where an extra file belongs when the caller already chose an order or a slot.
    fn bind_inline(&mut self) -> Result<(), Error> {
        let call = self.call;
        if call.inline.is_empty() {
            return Ok(());
        }
        if let Some(message) = self.inline_overflow.take() {
            return Err(Error::new(Kind::Validation, "reference_unbound", message)
                .remedy("Remove excess references or use a tool that accepts more attachments."));
        }
        let mut names = BTreeSet::new();
        for file in call.inline {
            if !names.insert(name_key(&file.name)) || call.doc.find(&file.name).is_some() {
                return Err(Error::new(
                    Kind::Validation,
                    "reference_name_conflict",
                    format!("{}: reference {} repeats a reference or project name.", call.name, file.name),
                ).remedy("Give each attached file a unique name distinct from project assets."));
            }
        }
        let missing: Vec<_> = call.inline.iter()
            .filter(|file| !self.used_inline.contains(&file.name))
            .map(|file| file.name.as_str())
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let refused = || Error::new(
            Kind::Validation,
            "reference_unbound",
            format!("{}: could not bind the supplied references: {}.", call.name, missing.join(", ")),
        ).remedy("Mention each attachment as <name> in a supported prompt or slot, or remove unused files from references.");
        if !self.used_inline.is_empty() {
            return Err(refused());
        }
        let at = primary_prompt_field(call.callable).ok_or_else(refused)?;
        let field = call.callable.request.fields.iter().find(|f| f.name == at).ok_or_else(refused)?;
        let Type::Prompt(spec) = field.ty.plain() else { return Err(refused()) };
        if let Some(max) = spec.max && call.inline.len() > max {
            return Err(Error::new(Kind::Validation, "reference_unbound",
                format!("{}: {at} takes {}, got {}.", call.name, at_most(spec, max), call.inline.len()))
                .remedy("Remove excess references or use a tool that accepts more attachments."));
        }
        let takes: Vec<_> = spec.kinds().iter().map(String::as_str).collect();
        if call.inline.iter().any(|file| self.unusable(&file.name, &takes, &file.kind).is_some()) {
            return Err(refused());
        }
        let prompt = self.bound.payload.get_mut(at).and_then(Value::as_object_mut).ok_or_else(refused)?;
        if prompt.get("references").is_some_and(|refs| !refs.as_array().is_some_and(Vec::is_empty)) {
            return Err(refused());
        }
        let refs = call.inline.iter().map(|file| json!({
            "key": file.name, "type": file.kind, "file": file.file, "description": "", "role": "reference"
        })).collect();
        prompt.insert("references".into(), Value::Array(refs));
        Ok(())
    }

    fn record_inline(&mut self, named: &Named) {
        if self.call.inline.iter().any(|file| file.name == named.key && file.file == named.file) {
            self.used_inline.insert(named.key.clone());
        }
    }

    /// Each declared field, as it's written.
    fn fields(&mut self) -> Result<(), Error> {
        let call = self.call;
        for field in &call.callable.request.fields {
            let at = field.name.as_str();
            if call.callable.retired_fields.contains_key(at)
                || retired_option_reason(call.package, at).is_some()
            {
                continue;
            }
            let ptr = pointer("", at);
            if let Type::Pickup(members) = field.ty.plain() {
                let written = call.fields.get(at).filter(|written| !written.is_null());
                let value = match (call.pickup, written) {
                    (Some(pickup), _) => Some(self.pickup(field, &ptr, members, &json!(pickup.take), pickup.out_frame)?),
                    // Written, in a run's own call or in a draft that goes on from a take: `{take: "<shot_1.3>", out_frame}`.
                    (None, Some(written)) => Some(self.written_pickup(field, &ptr, members, written)?),
                    (None, None) => None,
                };
                if let Some(value) = value {
                    self.bound.payload.insert(at.to_owned(), value);
                }
                continue;
            }
            let (value, applied_inferred) = match self.effective_value(field) {
                Some(v) if !v.is_null() => (v, None),
                other => match self.inferred_top_level_value(field) {
                    Some(inferred) => (Cow::Owned(inferred.clone()), Some(inferred)),
                    None => match other {
                        Some(v) => (v, None),
                        None => continue,
                    },
                },
            };
            let carried = self.overridden_original_prompt(field);
            let bound = match (field.ty.plain(), value.as_ref(), carried.as_deref()) {
                (Type::Str, Value::String(_), _) if self.call.enhanced_value(field).is_some() => {
                    Some(value.as_ref().clone())
                }
                (Type::Prompt(spec), Value::String(text), Some(orig)) => {
                    Some(self.prompt_with_carried(at, &ptr, spec, text, Some(orig)))
                }
                _ => self.typed(at, &ptr, &field.ty, &value)?,
            };
            if let Some(value) = bound {
                if let Some(inferred_val) = applied_inferred {
                    self.bound
                        .inferred_params
                        .insert(field.name.clone(), inferred_val);
                }
                self.bound.payload.insert(at.to_owned(), value);
            }
        }
        self.bind_inline()?;
        if let Some(value) = self.bound.payload.get_mut(EDIT_FRAME_FIELD) {
            if !value.is_null() {
                *value = validate_edit_frame_value(call.name, value)?;
            }
        } else if let Some(value) = call.fields.get(EDIT_FRAME_FIELD).filter(|v| !v.is_null()) {
            if call.own.is_none() {
                let normalized = validate_edit_frame_value(call.name, value)?;
                self.bound.payload.insert(EDIT_FRAME_FIELD.to_owned(), normalized);
            } else {
                self.warn(format!(
                    "{}: {} does not support crop/outpaint `edit_frame`, so Cozy ignored it.",
                    call.name, call.tool
                ));
            }
        }
        if call.own.is_none() {
            for &env_key in api::calcifer::tool::RUNTIME_ENVELOPE_FIELDS {
                if env_key != EDIT_FRAME_FIELD
                    && !self.bound.payload.contains_key(env_key)
                    && let Some(value) = call.fields.get(env_key)
                {
                    self.bound.payload.insert(env_key.to_owned(), value.clone());
                }
            }
        }
        Ok(())
    }

    /// Why `inner`, which is `kind`, can't be used where `takes` is what's taken: None, it can. Words take words (`text`); a slot of `file` takes any
    /// file. The page's `<` offers only what this uses (Unsupported.tsx `usable`, the same rule).
    fn unusable(&self, inner: &str, takes: &[&str], kind: &str) -> Option<String> {
        if takes.contains(&kind) || (takes.contains(&"file") && MEDIA.contains(&kind)) {
            return None;
        }
        let here = if declares(&self.call.callable.request, kind) { " there" } else { "" };
        let takes: Vec<String> = takes.iter().filter(|kind| **kind != TEXT).map(|kind| format!("{}s", noun(kind))).collect();
        let only = if takes.is_empty() { "words".to_owned() } else { takes.join(" and ") };
        Some(format!("{} is {}, and {} takes only {only}{here}", graph::strip_role(inner).1, a(kind), self.call.title))
    }

    /// The video that's edited in place, as its field or the words' mark names it, whatever stands before or after.
    fn edited_clip(&self) -> Option<Cow<'a, str>> {
        let plate = self.video_plate()?;
        let own = |inner: &&str| {
            self.mention_of(inner).is_some_and(|mention| {
                let marks = mention.is_edit() || matches!(mention.role, MentionRole::Slot(raw) if graph::slot_field_key(raw) == plate);
                marks && self.kind_of(&mention).as_deref() == Some("video")
            })
        };
        if let Some(held) = self.call.fields.get(plate).and_then(Value::as_str).and_then(|held| mentions(held).into_iter().next()) {
            return Some(Cow::Borrowed(held));
        }
        self.call.callable.request.fields.iter().filter(|field| matches!(field.ty.plain(), Type::Prompt(_))).find_map(|field| {
            let text = self.call.doc.expand_text_mentions(self.call.fields.get(&field.name)?.as_str()?, self.call.reserved);
            mentions(&text).into_iter().find(own).map(|inner| Cow::Owned(inner.to_owned()))
        })
    }

    /// Whether `mention` names the video that's edited in place once more, all of what's edited: its model has it already, as its makers ask for it,
    /// and isn't given it again as a reference (cl-1965). Another part of it is another video.
    fn is_edited_clip(&self, mention: &graph::Mention) -> bool {
        if !mention.role.is_reference() {
            return false;
        }
        let file = |mention: &graph::Mention| self.found(&graph::Mention { span: None, ..*mention }).flatten().map(|named| named.file);
        // A file put into the field as it is.
        let given = self.video_plate().and_then(|plate| self.call.fields.get(plate)?.as_str()).map(str::trim).filter(|plate| plate.starts_with("sha256:"));
        if let Some(given) = given {
            return mention.span.is_none() && file(mention).is_some_and(|file| file == given);
        }
        let Some(clip) = self.edited_clip() else { return false };
        let Some(clip) = self.mention_of(&clip) else { return false };
        let same = self.canonical_target_key(&graph::Mention { role: mention.role, ..clip }) == self.canonical_target_key(mention);
        same || clip.span == mention.span && file(&clip).is_some_and(|clip| file(mention) == Some(clip))
    }

    /// Whether a field of its own holds `mention`'s box, as an upscale's holds the clip it works on: in words that take no file it's a name then.
    fn in_a_field(&self, mention: &graph::Mention) -> bool {
        let Some(j) = self.box_of(mention) else { return false };
        let fields = self.call.callable.request.fields.iter().filter(|field| self.declared_slot(&graph::slot_field_key(&field.name)).is_some());
        let held = fields.filter_map(|field| self.call.fields.get(&field.name)?.as_str());
        held.flat_map(mentions).filter_map(graph::mention).any(|held| self.box_of(&held) == Some(j))
    }

    /// `inner`, written at `at`, can't be used, for `why`: struck through there, and what a render is refused for.
    fn refused(&mut self, at: &str, inner: &str, why: String) {
        let helps = format!("{why}. {}, or choose another model.", self.out(at));
        self.left_out(at, inner, why);
        self.broke(inner, helps, None);
    }

    /// What's written of `inner` doesn't work: `why`, with what helps. `empty`: the box that has nothing yet, which is no fault while it's being made.
    /// Before anything is sent (`foreseen`), nothing is refused.
    fn broke(&mut self, inner: &str, why: String, empty: Option<String>) {
        if !self.foreseen && !self.broken.iter().any(|held| held.why == why) {
            self.broken.push(Broken { mention: inner.to_owned(), why, empty });
        }
    }

    /// `inner`, written at `at`, names nothing.
    fn missing(&mut self, at: &str, inner: &str) {
        if self.comes(inner) { return }
        let why = match self.in_no_project() {
            true => format!("There's no {} here, as this run is in no project. {}.", graph::strip_role(inner).1, self.out(at)),
            false => self.call.doc.missing_reason(self.call.own, inner, self.call.reserved, self.call.lock, &self.out(at)),
        };
        self.broke(inner, why, None);
    }

    /// Whether `inner` is a picture kept of a take that's looked for in the new one before this box is made.
    fn comes(&self, inner: &str) -> bool {
        self.call.own.is_some_and(|i| super::kept::comes(self.call.doc, self.call.lock, self.call.stand, i, inner))
    }

    /// Whether there's no box that a name could mean.
    fn in_no_project(&self) -> bool {
        self.call.own.is_none() && self.call.doc.assets.is_empty()
    }

    /// How a name is taken out of `at`. A field that its box doesn't show is filled from the words of its prompt (`<Upscale:Clip>`).
    fn out(&self, at: &str) -> String {
        let field = at.split('.').next().unwrap_or(at);
        let prompt = self.call.callable.field(field).is_some_and(|field| matches!(field.ty.plain(), Type::Prompt(_)));
        let shown = self.call.own.is_none_or(|i| self.call.doc.assets[i].typed().contains_key(field));
        if prompt || !shown { "Take it out of the prompt".to_owned() } else { format!("Take it out of its {}", field.replace('_', " ")) }
    }

    /// Whether `inner`, which names nothing, is just a word in angle brackets (`asks_for_words`). A name that was one, of a deleted box or take, isn't.
    fn is_a_word(&self, inner: &str) -> bool {
        asks_for_words(self.call.callable) && !self.call.doc.was_named(inner, self.call.lock)
    }

    /// `inner`, written at `at`, left out for `why`.
    fn left_out(&mut self, at: &str, inner: &str, why: String) {
        let unused = Unused { mention: inner.to_owned(), at: at.to_owned(), why };
        if !self.bound.unused.contains(&unused) {
            self.bound.unused.push(unused);
        }
    }

    fn warn(&mut self, said: String) {
        if !self.bound.warnings.contains(&said) {
            self.bound.warnings.push(said);
        }
    }

    fn tag(&self, inner: &str) -> bool {
        self.call.doc.literal_tag(self.call.reserved, inner)
            && !self.call.inline.iter().any(|file| name_key(&file.name) == name_key(inner))
    }

    /// `value`, written at `at`, as `ty` takes it. None: it's empty, and absent is its default.
    fn typed(&mut self, at: &str, ptr: &str, ty: &Type, value: &Value) -> Result<Option<Value>, Error> {
        if value.is_null() {
            return Ok(None);
        }
        Ok(Some(match (ty.plain(), value) {
            (Type::Str, Value::String(text)) => json!(self.words(at, text)),
            (Type::Prompt(spec), Value::String(text)) => self.prompt(at, ptr, spec, text),
            (Type::Prompt(spec), Value::Object(_)) => {
                let mut whole = value.clone();
                labels::respell(&mut whole);
                labels::attach_once(spec, &mut whole, &str::to_owned);
                if !spec.labels.is_empty() {
                    for inner in labels::label(spec, &self.call.callable.request, &self.request(), &mut whole) {
                        graph::mention(&inner).iter().for_each(|mention| self.record_edit_target(mention, &inner));
                    }
                }
                whole
            }
            (Type::Asset(kind), _) if is_file(kind) => match self.slot(at, kind, value, false)?.into_iter().next() {
                Some(named) => {
                    self.record_cut_slot(ptr, &named.file);
                    json!(named.file)
                }
                None => return Ok(None),
            },
            // Written whole, as a run gives a file with the files beside it (`video=… video.latents=…`).
            (Type::Media { kind, extras }, Value::Object(written)) => {
                let file = written.get("file").unwrap_or(&Value::Null);
                match self.slot(at, kind, file, false)?.into_iter().next() {
                    Some(named) => self.given(at, ptr, &named, extras, written)?,
                    None => return Ok(None),
                }
            }
            (Type::Media { kind, extras }, _) => match self.slot(at, kind, value, false)?.into_iter().next() {
                Some(named) => {
                    self.record_cut_slot(&pointer(ptr, "file"), &named.file);
                    self.media(&named, extras)
                }
                None => return Ok(None),
            },
            (Type::List(item), _) if matches!(item.plain(), Type::Asset(kind) if is_file(kind)) => {
                let Type::Asset(kind) = item.plain() else { unreachable!() };
                let items = self.slot(at, kind, value, true)?;
                Value::Array(
                    items
                        .into_iter()
                        .enumerate()
                        .map(|(idx, named)| {
                            self.record_cut_slot(&format!("{ptr}/{idx}"), &named.file);
                            json!(named.file)
                        })
                        .collect(),
                )
            }
            (Type::List(item), _) if matches!(item.plain(), Type::Media { .. }) => {
                let Type::Media { kind, extras } = item.plain() else { unreachable!() };
                let items = self.slot(at, kind, value, true)?;
                Value::Array(
                    items
                        .iter()
                        .enumerate()
                        .map(|(idx, named)| {
                            self.record_cut_slot(&format!("{ptr}/{idx}/file"), &named.file);
                            self.media(named, extras)
                        })
                        .collect(),
                )
            }
            (Type::List(item), Value::Array(rows)) => {
                let mut out = vec![];
                for (n, row) in rows.iter().enumerate() {
                    let idx = out.len();
                    out.extend(self.typed(&format!("{at}.{n}"), &format!("{ptr}/{idx}"), item, row)?);
                }
                Value::Array(out)
            }
            (Type::Struct(members), Value::Object(written)) => Value::Object(self.members(at, ptr, members, written)?),
            (Type::Shape, Value::String(ratio)) => json!(ratio.trim()),
            _ => value.clone(),
        }))
    }

    fn members(&mut self, at: &str, ptr: &str, members: &Struct, written: &Map<String, Value>) -> Result<Map<String, Value>, Error> {
        let mut out = Map::new();
        for (key, value) in written {
            match members.fields.iter().find(|field| field.name == *key) {
                Some(field) => {
                    if let Some(value) = self.typed(&format!("{at}.{key}"), &pointer(ptr, key), &field.ty, value)? {
                        out.insert(key.clone(), value);
                    }
                }
                None if self.call.own.is_none() => {
                    let valid: Vec<&str> = members.fields.iter().map(|f| f.name.as_str()).collect();
                    return Err(crate::runs::bind::refuse_nested_unknown_field(
                        self.call.name,
                        at,
                        key,
                        &valid,
                    ));
                }
                None => self.warn(format!("{}'s {at}: {} has no {key}, so Cozy ignored it.", self.call.name, self.call.tool)),
            }
        }
        Ok(out)
    }

    /// Words: each text box is in them already, a version of words goes as its words, a tag stays, and any other box goes as its name, left out.
    fn words(&mut self, at: &str, text: &str) -> String {
        let mut nothing = vec![];
        // A multimodal ask receives positional image labels in its already
        // formatted prompt and system instructions. It has a separate images
        // argument. Such positions are never reads of same-named media boxes.
        let multimodal = matches!(at, "prompt" | "system")
            && self.call.fields.get("images").and_then(Value::as_array).is_some_and(|files| !files.is_empty());
        let tokens = tokenize_prompt_mentions(text, &mut |inner| {
            if self.tag(inner) || (multimodal && native_image_label(inner)) {
                return PromptAction::Keep;
            }
            let Some(mention) = self.mention_of(inner) else {
                return PromptAction::Keep;
            };
            if self.box_of(&mention).is_some_and(|j| self.call.doc.assets[j].character().is_some()) {
                self.character_error.get_or_insert_with(|| format!(
                    "<{inner}> needs an image-capable prompt. {at} takes text only."
                ));
                return PromptAction::Strip;
            }
            let Some(kind) = self.kind_of(&mention) else {
                if self.call.own.is_none() {
                    return PromptAction::Keep;
                }
                if is_bare_self(inner) {
                    if !nothing.iter().any(|held| held == inner) {
                        nothing.push(inner.to_owned());
                    }
                    return PromptAction::Keep;
                }
                if self.is_a_word(inner) {
                    return PromptAction::Keep;
                }
                self.missing(at, inner);
                return PromptAction::Strip;
            };
            if self.text_box(&mention) {
                return PromptAction::Keep;
            }
            if let Some(why) = self.unusable(inner, &[TEXT], &kind) {
                // What a chat is told beside its question names boxes by their names.
                if self.call.callable.field(super::chat::MESSAGES).is_some() { self.left_out(at, inner, why) } else if !self.in_a_field(&mention) { self.refused(at, inner, why) }
                return PromptAction::Words(mention.name.to_owned());
            }
            let words = self.named(&mention).flatten().filter(|named| named.kind == TEXT).and_then(|named| self.words_of(&named));
            if words.is_none() {
                self.no_file(at, inner, &mention);
            }
            PromptAction::Words(words.unwrap_or_else(|| mention.name.to_owned()))
        });
        let text = render_tokenized_prompt(tokens, &HashMap::new());
        self.nothing.extend(nothing);
        text
    }

    fn video_plate(&self) -> Option<&'a str> {
        self.declared_slot("plate")
            .filter(|s| s.field.wire == Wire::Required && !s.many && s.kind == "video")
            .map(|s| s.field.name.as_str())
    }

    fn record_edit_target(&mut self, mention: &graph::Mention, inner: &str) {
        let canonical = self.canonical_target_key(mention);
        match &self.edit_target {
            None => self.edit_target = Some((canonical, inner.to_owned())),
            Some((first, _)) if *first != canonical => {
                if !self.extra_edits.iter().any(|held| held == inner) {
                    self.extra_edits.push(inner.to_owned());
                }
            }
            _ => {}
        }
    }

    fn canonical_target_key(&self, mention: &graph::Mention) -> String {
        let base = self
            .box_of(mention)
            .map(|j| name_key(&self.call.doc.assets[j].name))
            .unwrap_or_else(|| name_key(mention.name));
        mention.spelled(&base)
    }

    fn check_malformed_prompt_roles(&mut self, text: &str) {
        for raw in graph::bracketed(text) {
            let (_, stripped) = graph::strip_role(raw);
            if graph::mention(raw).is_none()
                && let Some((name, _)) = stripped.split_once('.')
                && self.call.doc.dotted_box(stripped).is_none()
                && self.call.doc.find(name).is_some_and(|j| self.call.doc.assets[j].character().is_some())
            {
                self.character_error.get_or_insert_with(|| format!("<{raw}> is not a valid Character Look."));
            }
            // `<Post office>` is meant as a name: the box called so, or none, and then nobody would see that it's missing.
            if let Some(name) = graph::as_said(raw).filter(|_| !graph::counts(raw) && !asks_for_words(self.call.callable) && !self.tag(raw)) {
                let named = graph::mention(&name).and_then(|read| self.call.doc.find(read.name));
                let help = named.map_or_else(|| format!("{}.", self.out("prompt")), |_| format!("Did you mean <{name}>?"));
                self.broke(raw, format!("There's no box called {}. {help}", graph::strip_role(raw).1), None);
            }
            match graph::malformed_role(raw) {
                Some(MentionRole::Edit) => {
                    if !self.malformed_edits.iter().any(|held| held == raw) {
                        self.malformed_edits.push(raw.to_owned());
                    }
                }
                Some(MentionRole::Slot(prefix)) => {
                    let key = graph::slot_field_key(prefix);
                    if (key == "face" || self.declared_slot(&key).is_some() || raw.ends_with(':'))
                        && !self.malformed_slots.iter().any(|held| held == raw)
                    {
                        self.malformed_slots.push(raw.to_owned());
                    }
                }
                _ => {}
            }
        }
    }

    fn bind_prompt_mention(
        &mut self,
        at: &str,
        _ptr: &str,
        takes: &[&str],
        inner: &str,
        carried_only: bool,
        state: &mut PromptBindState,
    ) -> PromptAction {
        if self.tag(inner) {
            return PromptAction::Keep;
        }
        let Some(mut mention) = self.mention_of(inner) else {
            return PromptAction::Keep;
        };
        if let Some(j) = self.box_of(&mention)
            && self.call.doc.assets[j].character().is_some()
        {
            return match self.bind_character(j, &mention, takes, state) {
                Ok(key) => PromptAction::BoundRef { key },
                Err(why) => {
                    self.character_error.get_or_insert_with(|| format!("<{inner}>: {why}."));
                    self.left_out(at, inner, why);
                    PromptAction::Strip
                }
            };
        }
        if mention.role.is_face() && self.declared_slot("face").is_none() {
            self.character_error.get_or_insert_with(|| format!("<{inner}> needs a Character with an approved Look."));
            return PromptAction::Strip;
        }
        // Count the edit before assigning this mention to the required video input.
        // Existing slot handling checks ranges, explicit field conflicts and duplicates.
        if mention.is_edit() && self.video_plate().is_some() && self.kind_of(&mention).as_deref() == Some("video") {
            self.record_edit_target(&mention, inner);
            mention.role = MentionRole::Slot("plate");
        }
        if let MentionRole::Slot(raw_prefix) = mention.role {
            let slot_key = graph::slot_field_key(raw_prefix);
            // `<pickup:Quay>`: what's rendered goes on from there (`Doc::picks_up`), and the model is told nothing of it in words.
            if self.picks_up(&slot_key) {
                if self.kind_of(&mention).is_none() {
                    self.missing(at, inner);
                    state.missing_keys.insert(mention.spelled(&name_key(mention.name)).to_ascii_lowercase());
                }
                return PromptAction::Strip;
            }
            let Some(slot) = self.declared_slot(&slot_key) else {
                if !self.unknown_slots.iter().any(|(raw, _)| raw == inner) {
                    self.unknown_slots.push((inner.to_owned(), slot_key.clone()));
                }
                self.left_out(at, inner, format!("{} has no {} slot", self.call.title, slot_key.replace('_', " ")));
                return PromptAction::Keep;
            };
            let slot_name = slot.field.name.clone();
            let slot_kind = slot.kind;
            let slot_extras = slot.extras;
            let slot_many = slot.many;
            let Some(kind) = self.kind_of(&mention) else {
                if is_bare_self(inner) {
                    if !state.nothing.iter().any(|held| held == inner) {
                        state.nothing.push(inner.to_owned());
                    }
                    return PromptAction::Keep;
                }
                self.missing(at, inner);
                state.missing_keys.insert(mention.spelled(&name_key(mention.name)).to_ascii_lowercase());
                return PromptAction::Strip;
            };
            if self.text_box(&mention) || kind == TEXT || (slot_kind != "file" && kind != slot_kind) {
                if !self.wrong_slot_kinds.iter().any(|(raw, _, _, _)| raw == inner) {
                    self.wrong_slot_kinds
                        .push((inner.to_owned(), slot_name.clone(), slot_kind.to_owned(), kind.clone()));
                }
                self.left_out(
                    at,
                    inner,
                    format!("{}'s {} takes {}, not {}", self.call.title, slot_name.replace('_', " "), a(slot_kind), a(&kind)),
                );
                return PromptAction::Keep;
            }
            let canonical = self.canonical_target_key(&mention);
            if !slot_many {
                match self.slot_seen.get(&slot_name) {
                    None => {
                        self.slot_seen.insert(slot_name.clone(), (canonical.clone(), inner.to_owned()));
                    }
                    Some((first_key, first_written)) if *first_key != canonical => {
                        if !self.duplicate_slots.iter().any(|(f, _, w)| f == &slot_name && w == inner) {
                            self.duplicate_slots.push((slot_name.clone(), first_written.clone(), inner.to_owned()));
                        }
                        return PromptAction::Strip;
                    }
                    Some(_) => return PromptAction::Strip,
                }
            }
            let Some(named) = self.named(&mention).flatten() else {
                if self.foreseen {
                    let placeholder = Named {
                        key: inner.to_owned(),
                        kind,
                        file: String::new(),
                        files: Files::new(),
                        description: self.box_of(&mention).map(|j| self.call.doc.assets[j].description.clone()).unwrap_or_default(),
                        metadata: Map::new(),
                        made_by: String::new(),
                        own: false,
                        asset_type: self.box_of(&mention).and_then(|j| self.call.doc.assets[j].asset_type.clone()),
                        uncut: false,
                    };
                    let value = match slot_extras {
                        Some(extras) => self.media(&placeholder, extras),
                        None => json!(""),
                    };
                    let entry = self.slot_bindings.entry(slot_name).or_default();
                    if !entry.iter().any(|held| held.canonical_key == canonical) {
                        entry.push(SlotBinding {
                            canonical_key: canonical,
                            written: inner.to_owned(),
                            value,
                            file: String::new(),
                            is_media: slot_extras.is_some(),
                        });
                    }
                } else {
                    self.no_file(at, inner, &mention);
                }
                return PromptAction::Strip;
            };
            if slot_kind != "file" && named.kind != slot_kind {
                if !self.wrong_slot_kinds.iter().any(|(raw, _, _, _)| raw == inner) {
                    self.wrong_slot_kinds
                        .push((inner.to_owned(), slot_name.clone(), slot_kind.to_owned(), named.kind.clone()));
                }
                self.left_out(
                    at,
                    inner,
                    format!("{}'s {} takes {}, not {}", self.call.title, slot_name.replace('_', " "), a(slot_kind), a(&named.kind)),
                );
                return PromptAction::Keep;
            }
            self.record_inline(&named);
            // Slot attachments use the original full asset (`named.file`).
            let value = match slot_extras {
                Some(extras) => self.media(&named, extras),
                None => json!(named.file),
            };
            let entry = self.slot_bindings.entry(slot_name).or_default();
            if !entry.iter().any(|held| held.canonical_key == canonical) {
                entry.push(SlotBinding {
                    canonical_key: canonical,
                    written: inner.to_owned(),
                    value,
                    file: named.file,
                    is_media: slot_extras.is_some(),
                });
            }
            return PromptAction::Strip;
        }
        let Some(kind) = self.kind_of(&mention) else {
            if is_bare_self(inner) {
                if !state.nothing.iter().any(|held| held == inner) {
                    state.nothing.push(inner.to_owned());
                }
                return PromptAction::Keep;
            }
            if self.is_a_word(inner) {
                return PromptAction::Keep;
            }
            // Only a word there, as in `cozy run`'s prompt for a book cover, `<title>`.
            if self.in_no_project() {
                state.said.push(format!("{}: there's no {} here, so Cozy left it out.", self.call.name, mention.name));
            } else {
                self.missing(at, inner);
            }
            state.missing_keys.insert(mention.spelled(&name_key(mention.name)).to_ascii_lowercase());
            return PromptAction::Strip;
        };
        if self.text_box(&mention) {
            if mention.is_edit() && !self.text_edits.iter().any(|held| held == inner) {
                self.text_edits.push(inner.to_owned());
            }
            return PromptAction::Keep;
        }
        if self.is_edited_clip(&mention) {
            self.found(&mention).flatten().iter().for_each(|named| self.record_inline(named));
            return PromptAction::Words(EDITED_CLIP.to_owned());
        }
        if mention.is_edit() && kind == TEXT {
            if !self.text_edits.iter().any(|held| held == inner) {
                self.text_edits.push(inner.to_owned());
            }
            return PromptAction::Keep;
        }
        if carried_only && kind == TEXT {
            return PromptAction::Keep;
        }
        // To the project's assistant a box that has nothing to show, or not what it can look at, is a name like any other: it reads the box itself.
        if self.call.own.is_some_and(|i| self.call.doc.assets[i].id == super::assistant::ID)
            && (self.unusable(inner, takes, &kind).is_some() || !self.box_has_takes(&mention) && self.named(&mention).flatten().is_none())
        {
            return PromptAction::Keep;
        }
        if let Some(why) = self.unusable(inner, takes, &kind) {
            if !self.in_a_field(&mention) { self.refused(at, inner, why) }
            return PromptAction::Words(mention.name.to_owned());
        }
        if mention.is_edit() {
            self.record_edit_target(&mention, inner);
        }
        let is_edited = self.is_edited_mention(&mention);
        let role = if is_edited { "edit" } else { "reference" };
        let Some(named) = self.named(&mention).flatten() else {
            if self.foreseen {
                let foreseen_key = self
                    .box_of(&mention)
                    .map(|j| mention.spelled(&self.call.doc.assets[j].name))
                    .unwrap_or_else(|| mention.spelled(mention.name));
                match state.keys.get(&foreseen_key).copied() {
                    Some(idx) => {
                        if is_edited {
                            state.references[idx]["role"] = json!("edit");
                        }
                    }
                    None => {
                        let idx = state.references.len();
                        state.keys.insert(foreseen_key.clone(), idx);
                        let description = self
                            .box_of(&mention)
                            .map_or("", |j| self.call.doc.assets[j].description.as_str());
                        let mut reference = json!({
                            "key": foreseen_key,
                            "type": kind,
                            "file": "",
                            "description": description,
                            "role": role,
                        });
                        if let Some(asset_type) = self.box_of(&mention).and_then(|j| self.call.doc.assets[j].asset_type.as_ref()) {
                            reference["asset_type"] = json!(asset_type);
                        }
                        state.references.push(reference);
                    }
                }
            }
            self.no_file(at, inner, &mention);
            return PromptAction::Words(mention.name.to_owned());
        };
        // A part that couldn't be cut is sent whole, which may be a kind this can't use.
        if let Some(why) = self.unusable(inner, takes, &named.kind) {
            if named.uncut { self.left_out(at, inner, why) } else { self.refused(at, inner, why) }
            return PromptAction::Words(mention.name.to_owned());
        }
        if named.kind == TEXT {
            if mention.is_edit() {
                if !self.text_edits.iter().any(|held| held == inner) {
                    self.text_edits.push(inner.to_owned());
                }
                return PromptAction::Keep;
            }
            if carried_only {
                return PromptAction::Keep;
            }
            let words = self.words_of(&named);
            if words.is_none() {
                self.no_file(at, inner, &mention);
            }
            return PromptAction::Words(words.unwrap_or_else(|| mention.name.to_owned()));
        }
        self.record_inline(&named);
        let key = match state.keys.get(&named.key).copied() {
            Some(idx) => {
                if is_edited {
                    state.references[idx]["role"] = json!("edit");
                    state.references[idx]["file"] = json!(named.file);
                }
                state.references[idx]["key"].as_str().unwrap_or(&named.key).to_owned()
            }
            None => {
                // H3 finds a picture by the name in its words, and a part of a take isn't found by its box's alone.
                state.names.insert(named.key.clone(), if mention.part.is_some() { mention.spelled(mention.name) } else { mention.name.to_owned() });
                let mut reference = json!({
                    "key": named.key,
                    "type": named.kind,
                    "file": named.file,
                    "description": named.description,
                    "role": role,
                });
                if let Some(asset_type) = &named.asset_type {
                    reference["asset_type"] = json!(asset_type);
                }
                if !named.metadata.is_empty() {
                    reference["metadata"] = Value::Object(named.metadata.clone());
                }
                state.attach(reference)
            }
        };
        PromptAction::BoundRef { key }
    }

    /// Whether a person named more than `spec` takes, which is refused. A run's own files are, as they're bound (`inline_overflow`).
    fn too_many(&mut self, at: &str, spec: &PromptSpec, state: &PromptBindState) -> bool {
        let count = state.references.len();
        let Some(max) = spec.max.filter(|max| count > *max) else { return false };
        let has = format!("{} takes {}; this has {count}", self.call.title, at_most(spec, max));
        if !state.characters.is_empty() {
            let why = format!("{}: {has}, as a Character counts as two, its face and body sheets.", self.call.name);
            self.character_error.get_or_insert(why);
        } else if self.call.inline.is_empty() {
            let out = self.out(at).replace("it out", &format!("{} out", count - max));
            self.broke("", format!("{has}. {out}."), None);
        }
        true
    }

    /// A prompt: its text, rendered once via the manifest's `labels` rules (`xs-253`), and each box
    /// it mentions, once, with `<edit:...>` promoted to slot 0 before numbering and `max` truncation.
    /// Interface-declared `<slot:name>` mentions bind directly into the matching tool slot
    /// and are stripped cleanly from prompt text.
    fn prompt(&mut self, at: &str, ptr: &str, spec: &PromptSpec, text: &str) -> Value {
        self.prompt_with_carried(at, ptr, spec, text, None)
    }

    fn prompt_with_carried(
        &mut self,
        at: &str,
        ptr: &str,
        spec: &PromptSpec,
        text: &str,
        carried: Option<&str>,
    ) -> Value {
        let takes: Vec<&str> = spec.kinds().iter().map(String::as_str).chain(["text"]).collect();
        // Only Original can bind, reorder or promote an attachment.
        self.check_malformed_prompt_roles(carried.unwrap_or(text));
        let mut state = PromptBindState {
            characters: vec![],
            references: vec![],
            keys: HashMap::new(),
            names: HashMap::new(),
            said: vec![],
            nothing: vec![],
            missing_keys: BTreeSet::new(),
            // By the person's own words: a rewrite counts a list that has each file once.
            by_number: labels::by_number(spec) && !labels::counts(spec, carried.unwrap_or(text)),
        };
        let is_primary = primary_prompt_field(self.call.callable) == Some(at);
        let form = prompt_form_for_package(self.call.package);

        // Stage 3 unified path for enhanced prompts (`cl-1851`):
        // Original supplies the semantic allowlist of `available_assets`, while `call.enhanced`
        // supplies the `InvocationPlan` (`prompt`, optional `selected_references`/`omitted_references`,
        // `pinned_references`). Stage 3 deterministically prunes omitted optional assets, enforces
        // required minimums, expands semantic `<id>` / `<group>` tags into native labels, and
        // deterministically grounds H3 `<Subject N>` sheet definitions.
        if let Some(original) = carried {
            let orig_tokens = tokenize_prompt_mentions(original, &mut |inner| {
                self.bind_prompt_mention(at, ptr, &takes, inner, true, &mut state)
            });
            self.too_many(at, spec, &state);
            let ep = self.call.enhanced;
            let pinned_refs: &[String] = ep.map_or(&[], |e| e.pinned_references.as_slice());
            let available_assets = available_assets_from_references(&state.references, pinned_refs);
            let has_selection = ep.is_some_and(|e| {
                !e.selected_references.is_empty() || !e.omitted_references.is_empty()
            });
            // A rewrite kept from before may have chosen the edited video as a reference too.
            let chosen: Vec<&String> = ep.into_iter().flat_map(|ep| &ep.selected_references)
                .filter(|id| !self.mention_of(id).is_some_and(|mention| self.is_edited_clip(&mention))).collect();
            let plan_refs = has_selection.then(|| chosen.iter().map(|id| SelectedRef::new(state.attached(id).unwrap_or(id))).collect::<Vec<_>>());

            // Strip any missing/deleted mentions recorded from Original AND normalize author
            // aliases (e.g. dotted-box `<hero.v1>` -> `<hero_v1>`, `<self.1>` -> `<Shot.1>`)
            // to their bound canonical reference keys so Stage 3 tag expansion matches cleanly
            // without touching native `<Picture N>` / `<imageN>` tags or character mentions.
            let cleaned_text = {
                let missing_keys = &state.missing_keys;
                let toks = tokenize_prompt_mentions(text, &mut |inner| {
                    if native_image_label(inner) || self.tag(inner) {
                        return PromptAction::Keep;
                    }
                    let Some(mention) = self.mention_of(inner) else {
                        return PromptAction::Keep;
                    };
                    if self.is_edited_clip(&mention) {
                        return PromptAction::Words(EDITED_CLIP.to_owned());
                    }
                    let resolved_name = self
                        .box_of(&mention)
                        .map_or(mention.name, |j| self.call.doc.assets[j].name.as_str());
                    let key = mention.spelled(&name_key(resolved_name)).to_ascii_lowercase();
                    if missing_keys.contains(&key)
                        || missing_keys.contains(
                            &mention.spelled(&name_key(mention.name)).to_ascii_lowercase(),
                        )
                    {
                        return PromptAction::Strip;
                    }
                    if let Some(found) = state.attached(&key) {
                        let canonical = format!("<{}{found}>", mention.written_prefix());
                        if canonical != format!("<{inner}>") {
                            return PromptAction::Words(canonical);
                        }
                    }
                    PromptAction::Keep
                });
                render_tokenized_prompt(toks, &HashMap::new())
            };

            let explicit_edit_mode = self.call.fields.get("edit").and_then(Value::as_str);
            let edit_mode = explicit_edit_mode.map(str::to_owned).or_else(|| {
                let chosen = self.inferred_top_level_value(self.call.callable.field("edit")?)?;
                chosen.as_str().map(str::to_owned)
            });
            let mut bundle = PromptBundle {
                human_prompt: original.to_owned(),
                available_assets,
                target_model: format!(
                    "{}/{}",
                    self.call.package.trim().strip_prefix("_/").unwrap_or(self.call.package.trim()),
                    self.call.callable.name
                ),
                prompt_form: form.kind(),
                locked_params: BTreeMap::new(),
                inferable_params: vec![],
                ref_limits: RefLimits::for_callable_with_edit_mode(
                    self.call.package,
                    self.call.callable,
                    Some(spec),
                    edit_mode.as_deref(),
                ),
                edit_mode,
                negative_prompt: None,
                aspect_ratio: None,
                duration_s: None,
                generate_audio: None,
                hear_source_audio: None,
                shots_before: None,
            };
            bundle.lock_required_single_reference();
            // What it chose and can't be found is never left out: the person sees which, and nothing is sent.
            let lost = chosen.into_iter()
                .map(|id| state.attached(id).unwrap_or(id))
                .find(|id| bundle.find_asset(id).is_none() && bundle.group_assets(id).is_empty() && !bundle.has_slot_only_asset(id));
            if let Some(id) = lost {
                let why = format!("The enhanced prompt uses {id}, which your own prompt doesn't mention. Press Refresh at the enhanced prompt.");
                self.lost_choice = true;
                self.broken.push(Broken { mention: id.to_owned(), why, empty: None });
                return Value::Null;
            }
            let plan = InvocationPlan {
                workflow: None,
                references: plan_refs,
                params: BTreeMap::new(),
                prompt: PromptBody::from_wire_str(&cleaned_text, form),
            };
            let request_map = self.request().as_object().cloned().unwrap_or_default();
            let mut bound_plan = needs::bind_invocation_plan(
                &bundle,
                plan,
                self.call.callable,
                Some(spec),
                &request_map,
                true,
            );

            // Guard tools/edit modes that cannot run without their required reference(s)
            // (e.g. `minimax-h3/edit` character_swap/head_swap/motion_transfer — whether
            // explicit or inferred by Qwen-4 — or `orbit`). A box that names none itself goes as it does without a rewrite.
            if let Some(min) = bundle.ref_limits.as_ref().and_then(|l| l.min_total)
                && bundle.selectable_asset_ids().len() >= min
                && bound_plan.references.len() < min
            {
                self.reference_error.get_or_insert_with(|| format!(
                    "{}: {} requires at least {min} reference{}, but the enhanced prompt omitted all required references.",
                    self.call.name,
                    self.call.title,
                    if min == 1 { "" } else { "s" }
                ));
                return Value::Null;
            }

            // Record `left_out` warnings for any overflow references truncated by `spec.max`
            // inside Stage 3 (never refusing a valid Qwen-4 subset already pruned to `<= spec.max`).
            if let Some(max_refs) = spec.max {
                for id in &bound_plan.truncated_ids {
                    self.left_out(at, id, format!("{} takes {}", self.call.title, at_most(spec, max_refs)));
                }
            }

            let six_section = !state.characters.is_empty()
                && api::guides::for_tool(
                    self.call.package.rsplit('/').next().unwrap_or(self.call.package),
                    None,
                    None,
                )
                .is_some_and(|g| g.prompting.dialect == "six_section");
            if six_section {
                match state.ground_six_section_rewrite(
                    &bound_plan.prompt_text,
                    &mut bound_plan.references,
                    self.video_plate().is_some(),
                ) {
                    Err(why) => {
                        self.character_error.get_or_insert_with(|| why.to_owned());
                        return Value::Null;
                    }
                    Ok(Ok(grounded)) => {
                        bound_plan.prompt_text = grounded;
                    }
                    // Who is who isn't clear in it: the person's own words, with all they named.
                    Ok(Err(why)) => {
                        state.said.push(why.into());
                        labels::promote_edit(spec, &mut state.references);
                        if let Err(why) = state.number_character_images() {
                            self.character_error.get_or_insert_with(|| why.to_owned());
                            return Value::Null;
                        }
                        let label_by_key = labels::labels(
                            spec,
                            &self.call.callable.request,
                            &self.request(),
                            &state.references,
                            &state.names,
                            false,
                        );
                        bound_plan.prompt_text = state.character_text(
                            orig_tokens,
                            label_by_key,
                            true,
                            spec.renders_description(),
                            self.video_plate().is_some(),
                        );
                        bound_plan.references = std::mem::take(&mut state.references);
                        bound_plan.selected_ids.clear();
                        bound_plan.omitted_ids.clear();
                    }
                }
            } else if !state.characters.is_empty() && !has_selection {
                // Non-selecting rewriters (custom `.wasm` packages, official native rewriters, and
                // saved pre-PR rewrites) cannot prune references; keep RC's exact Character
                // binding check so dropping a Character's sheet labels falls back to the original
                // prompt with the RC warning note (`cl-1629`, `cl-1851`).
                let label_by_key = labels::labels(
                    spec,
                    &self.call.callable.request,
                    &self.request(),
                    &bound_plan.references,
                    &state.names,
                    false,
                );
                if !state.keeps_non_six_section_rewrite(
                    &bound_plan.prompt_text,
                    &label_by_key,
                    spec.renders_description(),
                    self.video_plate().is_some(),
                ) {
                    state.said.push(
                        character::WHO_IS_WHO.into(),
                    );
                    labels::promote_edit(spec, &mut state.references);
                    let fallback_labels = labels::labels(
                        spec,
                        &self.call.callable.request,
                        &self.request(),
                        &state.references,
                        &state.names,
                        false,
                    );
                    bound_plan.prompt_text = state.character_text(
                        orig_tokens,
                        fallback_labels,
                        false,
                        spec.renders_description(),
                        self.video_plate().is_some(),
                    );
                    if spec.renders_description() && !state.references.is_empty() {
                        bound_plan.prompt_text =
                            labels::collapse_inline_spaces(&bound_plan.prompt_text);
                    }
                    bound_plan.references = std::mem::take(&mut state.references);
                    bound_plan.selected_ids.clear();
                    bound_plan.omitted_ids.clear();
                }
            }

            for (idx, r) in bound_plan.references.iter().enumerate() {
                if let Some(file) = r.get("file").and_then(Value::as_str) {
                    self.record_cut_slot(&format!("{ptr}/references/{idx}/file"), file);
                }
            }

            if is_primary && (has_selection || !bound_plan.omitted_ids.is_empty()) {
                self.bound.selected_references = bound_plan.selected_ids;
                self.bound.omitted_references = bound_plan.omitted_ids;
            }
            for w in bound_plan.warnings {
                state.said.push(w);
            }
            state.said.into_iter().for_each(|line| self.warn(line));
            self.nothing.extend(state.nothing);
            return json!({"text": bound_plan.prompt_text, "references": bound_plan.references});
        }

        let segments = tokenize_prompt_mentions(text, &mut |inner| {
            // A direct run may already carry native positional labels. Only recognize
            // positions backed by its attachments, and let real asset names win.
            if !self.call.inline.is_empty()
                && self.mention_of(inner).is_some_and(|m| self.box_of(&m).is_none() && self.inline(&m).is_none())
                && spec.labels.iter().any(|rule| {
                    rule.template.starts_with('<')
                        && (rule.template.contains("{n}") || rule.template.contains("{i}"))
                        && (0..self.call.inline.len()).any(|idx| {
                            spec.render_rule(rule, idx, "", "") == format!("<{inner}>")
                        })
                })
            {
                return PromptAction::Keep;
            }
            self.bind_prompt_mention(at, ptr, &takes, inner, false, &mut state)
        });

        // 1. Before numbering and `max` truncation, so the edit target is always reference 1 (xs-253).
        labels::promote_edit(spec, &mut state.references);

        // 2. Enforce `spec.max` references. What's past it is left out, struck through on its box, and its mention leaves the text.
        if self.too_many(at, spec, &state) && let Some(max_refs) = spec.max {
            if !state.characters.is_empty() {
                return Value::Null;
            }
            let dropped = state.references.split_off(max_refs);
            let dropped_keys: Vec<&str> = dropped.iter().filter_map(|r| r.get("key").and_then(Value::as_str)).collect();
            if !self.call.inline.is_empty() {
                let said: Vec<String> = dropped_keys.iter().map(|k| format!("<{k}>")).collect();
                self.inline_overflow = Some(format!(
                    "{}: {} takes {}, so it goes without {}.",
                    self.call.name,
                    self.call.title,
                    at_most(spec, max_refs),
                    said.join(", ")
                ));
            } else {
                for key in dropped_keys {
                    self.left_out(at, key, format!("{} takes {}", self.call.title, at_most(spec, max_refs)));
                }
            }
        }

        let six_section = !state.characters.is_empty()
            && api::guides::for_tool(self.call.package.rsplit('/').next().unwrap_or(self.call.package), None, None)
                .is_some_and(|g| g.prompting.dialect == "six_section");
        if six_section && let Err(why) = state.number_character_images() {
            self.character_error.get_or_insert_with(|| why.to_owned());
            return Value::Null;
        }
        // 3. Record cut slots against the final post-promotion, post-truncation reference indices.
        for (idx, r) in state.references.iter().enumerate() {
            if let Some(file) = r.get("file").and_then(Value::as_str) {
                self.record_cut_slot(&format!("{ptr}/references/{idx}/file"), file);
            }
        }

        // 4. Compute each kept reference's rendered label once from `spec.labels` (xs-253).
        let label_by_key = labels::labels(spec, &self.call.callable.request, &self.request(), &state.references, &state.names, carried.is_some());

        // 5. Render final prompt text from tokenized segments.
        let mut rendered_text = if state.characters.is_empty() {
            render_tokenized_prompt(segments, &label_by_key)
        } else {
            state.character_text(segments, label_by_key, six_section, spec.renders_description(), self.video_plate().is_some())
        };
        if spec.renders_description() && !state.references.is_empty() {
            // Collapse extra spaces left by empty `{description}` substitutions (matching SDXL),
            // while preserving intentional line breaks.
            rendered_text = labels::collapse_inline_spaces(&rendered_text);
        }

        state.said.into_iter().for_each(|line| self.warn(line));
        self.nothing.extend(state.nothing);
        json!({"text": rendered_text, "references": state.references})
    }

    /// What this call sends so far: what was asked, and what binding made of it.
    fn request(&self) -> Value {
        let mut request = self.call.fields.clone();
        request.extend(self.bound.payload.iter().map(|(at, value)| (at.clone(), value.clone())));
        Value::Object(request)
    }

    /// The box `mention` names at `at` has no file yet, or had one that can't be had (`lost`).
    fn no_file(&mut self, at: &str, inner: &str, mention: &graph::Mention) {
        let (name, call) = (mention.spelled(mention.name), self.call);
        if self.box_has_takes(mention) {
            let file = self.found(mention).flatten().and_then(|named| call.lock.files.get(&named.file));
            let what = match file.map(folder::File::field) {
                Some("image") => "picture",
                Some("audio") => "sound",
                Some("video") => "video",
                _ => "file",
            };
            let why = match file.filter(|file| file.stays()) {
                Some(file) if call.gone.contains(&file.sha256) => format!("was only on {}, and Cozy can't get it from there", file.machine),
                Some(file) => format!("is only on {}", file.machine),
                None => "isn't on this computer".into(),
            };
            let message = format!("{}: <{name}>'s {what} {why}.", call.name);
            self.lost.get_or_insert((mention.name.to_owned(), message));
            return;
        }
        let Some((j, asset)) = self.box_of(mention).map(|j| (j, &call.doc.assets[j])) else { return };
        // Its box holds a file that hasn't come here yet, as from another computer.
        if asset.pin.is_some() {
            return self.warn(format!("{}'s {at}: <{name}> hasn't arrived yet, so Cozy sends its name instead.", call.name));
        }
        let first = if call.doc.makes(j) { "Render it first" } else { "Add one first" };
        let (why, of) = (format!("{} has no {} yet. {first}, or {}.", asset.name, noun(&asset.kind), lower(&self.out(at))), asset.name.clone());
        self.broke(inner, why, Some(of));
    }

    /// The words a version of words holds (xs-204): what a mention of it says in place, as a Text box's do. None: its file isn't here.
    fn words_of(&self, named: &Named) -> Option<String> {
        self.call.doc.words(self.call.lock.files.get(&named.file)?)
    }

    /// The box `mention` names: None, nothing.
    fn box_of(&self, mention: &graph::Mention) -> Option<usize> {
        match name_key(mention.name) == SELF {
            true => self.call.own.filter(|_| mention.version.is_some()),
            false => self.call.doc.find(mention.name).or_else(|| self.call.doc.dotted_box(mention.name)),
        }
    }

    /// `inner` as a mention: a box written with a dotted name, whole, else by the grammar.
    fn mention_of<'m>(&self, inner: &'m str) -> Option<graph::Mention<'m>> {
        let (role, stripped) = graph::strip_role(inner);
        match self.call.doc.dotted_box(stripped) {
            Some(_) => Some(graph::Mention { role, name: stripped, version: None, part: None, span: None }),
            None => graph::mention(inner),
        }
    }

    /// Whether `mention` is a Text box's: its words are in already (`Doc::inline`), and one left in by a cycle stays as written.
    fn text_box(&self, mention: &graph::Mention) -> bool {
        self.box_of(mention).is_some_and(|j| self.call.doc.assets[j].text.is_some())
    }

    /// What `mention` is, as far as it's known with nothing cut: `image`, `video`, `audio`, `text`, or an extra's name. An orbit's angle is
    /// a picture, and a box with no file yet is the kind it makes. None: it names nothing.
    fn kind_of(&self, mention: &graph::Mention) -> Option<String> {
        if self.text_box(mention) {
            return Some("text".to_owned());
        }
        let kind = match self.found(mention)? {
            Some(named) => named.kind,
            None => self.call.doc.assets[self.box_of(mention)?].kind.clone(),
        };
        Some(match mention.span {
            Some(span) if span.is_single_frame() && kind == "video" => "image".to_owned(),
            _ => kind,
        })
    }

    /// What `mention` sends, a part of it cut. None: it names nothing; Some(None): its box has no file.
    fn named(&mut self, mention: &graph::Mention) -> Option<Option<Named>> {
        if self.box_of(mention).is_some_and(|j| self.call.doc.assets[j].character().is_some()) {
            self.character_error.get_or_insert_with(|| format!(
                "<{}> is a Character. Use it in a prompt or select a concrete file for this field.", mention.name
            ));
            return None;
        }
        let gone = self.call.gone;
        let Some(mut named) = self.found(mention)?.filter(|named| !gone.contains(&named.file)) else { return Some(None) };
        named.files.retain(|_, sha256| !gone.contains(sha256));
        let cut = match mention.span {
            None => return Some(Some(named)),
            Some(Span::Frames(from, to)) => self.range(&named, from, to).map(|cut| Some((cut, named.kind.clone()))),
            Some(span @ (Span::Frame(_) | Span::Second(_) | Span::LastFrame)) => {
                self.single_frame(&named, span).map(|cut| Some((cut, "image".to_owned())))
            }
            Some(span @ (Span::Angle(_) | Span::Turn(_, _))) => self.turned(&named, span),
        };
        match cut {
            // A cut is a file of its own: what its source's file says of itself, and a picture's version's other files, aren't its.
            Ok(Some((file, kind))) => {
                if kind != named.kind {
                    named.files.clear();
                }
                named.metadata.clear();
                (named.file, named.kind) = (file, kind);
            }
            Ok(None) => self.unturned.push(named.key.clone()),
            Err(why) => {
                let asked = named.key.clone();
                if let Some(j) = self.box_of(mention) {
                    named.key = graph::Mention { span: None, ..*mention }.spelled(&self.call.doc.assets[j].name);
                }
                match why {
                    Uncut::Never(why) => self.broke(&asked, format!("{} {why}", named.key), None),
                    Uncut::NotYet(why) => {
                        named.uncut = true;
                        self.warn(format!("{}: <{asked}> {why}, so Cozy sends all of it.", self.call.name));
                    }
                }
            }
        }
        Some(Some(named))
    }

    /// Whether the referenced box has any succeeded take (whose file is missing/unavailable on this computer),
    /// as opposed to an unrendered/text-only character or placeholder node with zero takes.
    fn box_has_takes(&self, mention: &graph::Mention) -> bool {
        let Some(j) = self.box_of(mention) else { return false };
        let asset = &self.call.doc.assets[j];
        self.call.stand[j].files.as_ref().is_some_and(|files| !files.is_empty())
            || self
                .call
                .lock
                .asset(&asset.name)
                .and_then(folder::Asset::latest_succeeded)
                .is_some()
    }

    /// What `mention` names, before any part of it is cut. None: it names nothing; Some(None): its box has no file.
    fn found(&self, mention: &graph::Mention) -> Option<Option<Named>> {
        let Call { doc, lock, stand, .. } = self.call;
        let Some(j) = self.box_of(mention) else { return self.inline(mention).map(Some) };
        let asset = &doc.assets[j];
        let (files, number) = match mention.version {
            Some(number) => (doc.live_version_files(j, number, lock)?, Some(number)),
            None => match stand[j].files.as_ref().filter(|files| !files.is_empty()) {
                Some(files) => (files.clone(), stand[j].version()),
                None => match lock.asset(&asset.name).and_then(folder::Asset::latest_succeeded) {
                    Some(newest) => (newest.files.clone(), Some(newest.number)),
                    None => return Some(None),
                },
            },
        };
        let (kind, file) = match mention.part {
            Some(part) => match files.get(part) {
                Some(file) => (part.to_owned(), file.clone()),
                None => ("image".to_owned(), lock.asset(&asset.name)?.version(number?)?.picture(part)?.clone()),
            },
            None => {
                let main = folder::main_of(&files)?.clone();
                let role = files.iter().find(|(_, sha256)| **sha256 == main).map(|(role, _)| role.clone()).unwrap_or_default();
                let kind = MEDIA.iter().find(|media| **media == role).map(|media| (*media).to_owned());
                (kind.or_else(|| lock.files.get(&main).and_then(folder::File::media).map(str::to_owned)).unwrap_or(role), main)
            }
        };
        let version = number.and_then(|number| lock.asset(&asset.name)?.version(number));
        let made_by = version.and_then(|version| version.tool.clone()).unwrap_or_default();
        let metadata = version.map(|version| version.metadata_of(&file)).unwrap_or_default();
        let asset_type = asset.asset_type.clone();
        // The frame of how the shot before ended says where everything stands. It isn't what the box itself is described as.
        let (description, asset_type) = match mention.part {
            Some(super::kept::ENDED) => (String::new(), Some("environment".to_owned())),
            Some(super::kept::BEST) => (String::new(), Some("prop".to_owned())),
            _ => (asset.description.clone(), asset_type),
        };
        Some(Some(Named { key: mention.spelled(&asset.name), kind, file, files, description, metadata, made_by, own: Some(j) == self.call.own, asset_type, uncut: false }))
    }

    /// The run's own reference `mention` names, whole: no version, part or range of it.
    fn inline(&self, mention: &graph::Mention) -> Option<Named> {
        if mention.version.is_some() || mention.part.is_some() || mention.span.is_some() {
            return None;
        }
        let own = self.call.inline.iter().find(|inline| name_key(&inline.name) == name_key(mention.name))?;
        let files = Files::from([(own.kind.clone(), own.file.clone())]);
        Some(Named { key: own.name.clone(), kind: own.kind.clone(), file: own.file.clone(), files, description: String::new(), metadata: Map::new(), made_by: String::new(), own: false, asset_type: None, uncut: false })
    }

    /// Frames `from` to `to` of a video, to be cut: past its end, to its end.
    fn range(&mut self, named: &Named, from: u32, to: Option<u32>) -> Result<String, Uncut> {
        if named.kind != "video" {
            return Err(Uncut::Never(format!("is {}, and only a video can take a range. Name it whole.", a(&named.kind))));
        }
        let frames = self.call.lock.files.get(&named.file).map_or(0, |file| file.frames as u32);
        let to = match (to, frames) {
            (Some(to), frames) if frames > 0 && to > frames => {
                self.warn(format!("{}: <{}> runs past its {frames} frames, so Cozy cut it at the end.", self.call.name, named.key));
                None
            }
            (to, _) => to,
        };
        if to.is_some_and(|to| to <= from) || (frames > 0 && from >= frames) {
            return Err(Uncut::Never(format!("has only {frames} frames. Name another part of it.")));
        }
        Ok(self.cut(&named.file, Range::Frames { from, to }))
    }

    /// Single frame of a canvas video (`<Video1:7.2s>`, `<Video1:172>`, `<Video1:last>`),
    /// extracted on demand as a PNG image without creating stray canvas nodes (`cl-1845` §2.4).
    fn single_frame(&mut self, named: &Named, span: Span) -> Result<String, Uncut> {
        if named.kind != "video" {
            return Err(Uncut::Never(format!("is {}, and only a video has frames. Name it whole.", a(&named.kind))));
        }
        let file = self.call.lock.files.get(&named.file);
        let measured = file.map_or(0, |f| match f.frames {
            0 if f.fps > 0.0 => (f.lasts_ms() as f64 / 1000.0 * f.fps).round() as u64,
            frames => frames,
        });
        let frames = u32::try_from(measured).unwrap_or(u32::MAX);
        let fps = file.map_or(0.0, |f| f.fps);
        let idx = match span {
            Span::Frame(n) => {
                if frames > 0 && n >= frames {
                    self.warn(format!(
                        "{}: <{}> asks for frame {n} past its {frames} frames, so Cozy used its last frame.",
                        self.call.name, named.key
                    ));
                    frames - 1
                } else {
                    n
                }
            }
            Span::Second(sec) => {
                if fps <= 0.0 {
                    if self.foreseen {
                        0
                    } else {
                        return Err(Uncut::NotYet("isn't measured yet, so no timestamp frame of it can be found".into()));
                    }
                } else {
                    let raw = (sec * fps).round();
                    let raw_u64 = if raw.is_finite() && raw >= 0.0 { raw as u64 } else { 0 };
                    if frames > 0 && raw_u64 >= u64::from(frames) {
                        self.warn(format!(
                            "{}: <{}> asks for {sec}s past its {frames} frames, so Cozy used its last frame.",
                            self.call.name, named.key
                        ));
                        frames - 1
                    } else {
                        u32::try_from(raw_u64).unwrap_or(u32::MAX)
                    }
                }
            }
            Span::LastFrame => {
                if frames == 0 {
                    if self.foreseen {
                        0
                    } else {
                        return Err(Uncut::NotYet("isn't measured yet, so its last frame can't be found".into()));
                    }
                } else {
                    frames - 1
                }
            }
            _ => unreachable!("non-single-frame span"),
        };
        Ok(self.cut(&named.file, Range::Frame(idx)))
    }

    /// An orbit's frame at an angle, as a picture, or its turn from one angle to another, as a clip, to be cut, with the kind it is. An angle
    /// is the frame `floor(angle / degrees × frames) mod frames`, as the page shows it, and a turn the frames shown while turning. A looping
    /// orbit's angles wrap, and its turn may cross 0°; another's are held to its turn, said. None: the video isn't an orbit.
    fn turned(&mut self, named: &Named, span: Span) -> Result<Option<(String, String)>, Uncut> {
        /// Below a frame's rounding, so 120° of 48 frames is frame 16.
        const EVEN: f64 = 1e-9;
        if named.kind != "video" {
            return Err(Uncut::Never(format!("is {}, and only an orbit video can take an angle. Name it whole.", a(&named.kind))));
        }
        let Some(orbit) = named.metadata.get("orbit").and_then(Value::as_object) else { return Ok(None) };
        let degrees = orbit.get("degrees").and_then(Value::as_f64).filter(|degrees| degrees.is_finite() && *degrees > 0.0).unwrap_or(360.0);
        let loops = orbit.get("loops").and_then(Value::as_bool) != Some(false);
        let measured = self.call.lock.files.get(&named.file).map_or(0, |file| match file.frames {
            0 => (file.lasts_ms() as f64 / 1000.0 * file.fps).round() as u64,
            frames => frames,
        });
        let frames = u32::try_from(measured).unwrap_or(u32::MAX);
        if frames == 0 {
            return Err(Uncut::NotYet("isn't measured yet, so no angle of it can be found".into()));
        }
        let at = |angle: f64| angle * f64::from(frames) / degrees;
        let first = |angle: f64| (at(angle) + EVEN).floor() as u32;
        let end = |angle: f64| (at(angle) - EVEN).ceil() as u32;
        let range = match span {
            Span::Frames(..) | Span::Frame(_) | Span::Second(_) | Span::LastFrame => {
                unreachable!("only orbit angle/turn spans reach turned()")
            }
            Span::Angle(angle) if loops => Range::Frame(first(angle.rem_euclid(degrees)) % frames),
            Span::Angle(angle) => {
                if angle < 0.0 {
                    self.warn(format!("{}: <{}> is before 0°, so Cozy used its first frame.", self.call.name, named.key));
                } else if angle > degrees {
                    self.warn(format!("{}: <{}> is past its {degrees}° turn, so Cozy used its last frame.", self.call.name, named.key));
                }
                Range::Frame(first(angle.clamp(0.0, degrees)).min(frames - 1))
            }
            Span::Turn(from, to) if loops => {
                let turn = if to - from >= degrees { degrees } else { (to - from).rem_euclid(degrees) };
                if turn <= 0.0 {
                    return Err(Uncut::Never(format!("has no such part of its {degrees}° turn. Name another.")));
                }
                let mut start = from.rem_euclid(degrees);
                if start >= degrees || first(start) >= frames {
                    start = 0.0;
                }
                let from = first(start);
                match end(start + turn).clamp(from + 1, from + frames) {
                    to if to <= frames => Range::Frames { from, to: (to < frames).then_some(to) },
                    to => Range::Wrapped { from, to: to - frames },
                }
            }
            Span::Turn(from, to) => {
                if from < 0.0 {
                    self.warn(format!("{}: <{}> starts before 0°, so Cozy started at 0°.", self.call.name, named.key));
                }
                if to > degrees {
                    self.warn(format!("{}: <{}> runs past its {degrees}° turn, so Cozy cut it at the end.", self.call.name, named.key));
                }
                let (start, stop) = (from.clamp(0.0, degrees), to.clamp(0.0, degrees));
                if stop <= start {
                    return Err(Uncut::Never(format!("has no such part of its {degrees}° turn, which doesn't loop past 0°. Name another.")));
                }
                let from = first(start).min(frames - 1);
                let to = end(stop).clamp(from + 1, frames);
                Range::Frames { from, to: (to < frames).then_some(to) }
            }
        };
        let kind = if matches!(range, Range::Frame(_)) { "image" } else { "video" };
        Ok(Some((self.cut(&named.file, range), kind.to_owned())))
    }

    /// `range` of `source`, cut once however often it's named: what the payload holds in its place.
    fn cut(&mut self, source: &str, range: Range) -> String {
        let cut = Cut { source: source.to_owned(), range };
        let n = self.bound.cuts.iter().position(|held| *held == cut).unwrap_or_else(|| {
            self.bound.cuts.push(cut);
            self.bound.cuts.len() - 1
        });
        format!("{CUT}{n}")
    }

    /// The files a slot takes from what's written in it: each mention, else a hash of the project's. A mention of the wrong kind is left
    /// out, as a prompt's is; a hash, with a warning (decision 8).
    fn slot(&mut self, at: &str, kind: &str, value: &Value, many: bool) -> Result<Vec<Named>, Error> {
        let written: Vec<&str> = match value {
            Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
            Value::String(text) => vec![text.as_str()],
            _ => vec![],
        };
        let mut found = vec![];
        for text in written {
            let said = mentions(text);
            if said.is_empty() {
                let text = text.trim();
                if text.is_empty() {
                    continue;
                }
                match self.call.lock.matching(&text.trim_start_matches("sha256:").to_ascii_lowercase()).as_slice() {
                    [file] if kind != "file" && file.media().is_some_and(|media| media != kind) => {
                        self.broke(text, format!("Its {} takes {}, and what's there is {}. Choose another.", at.replace('_', " "), a(kind), a(file.media().unwrap_or_default())), None);
                    }
                    [file] => found.push(Named { key: String::new(), kind: file.media().unwrap_or(kind).to_owned(), file: file.sha256.clone(), files: Files::new(), description: String::new(), metadata: Map::new(), made_by: String::new(), own: false, asset_type: None, uncut: false }),
                    _ => found.push(Named { key: String::new(), kind: kind.to_owned(), file: text.to_owned(), files: Files::new(), description: String::new(), metadata: Map::new(), made_by: String::new(), own: false, asset_type: None, uncut: false }),
                }
                continue;
            }
            for inner in said {
                let Some(mention) = self.mention_of(inner) else { continue };
                let Some(held) = self.kind_of(&mention) else {
                    if is_bare_self(inner) {
                        self.nothing.push(inner.to_owned());
                    } else {
                        self.missing(at, inner);
                    }
                    continue;
                };
                if let Some(why) = self.unusable(inner, &[kind], &held) {
                    self.refused(at, inner, why);
                    continue;
                }
                match self.named(&mention).flatten() {
                    None if self.foreseen => found.push(Named {
                        key: inner.to_owned(),
                        kind: held,
                        file: String::new(),
                        files: Files::new(),
                        description: self.box_of(&mention).map(|j| self.call.doc.assets[j].description.clone()).unwrap_or_default(),
                        metadata: Map::new(),
                        made_by: String::new(),
                        own: false,
                        asset_type: self.box_of(&mention).and_then(|j| self.call.doc.assets[j].asset_type.clone()),
                        uncut: false,
                    }),
                    None => self.no_file(at, inner, &mention),
                    Some(named) if kind != "file" && named.kind != kind => {
                        let why = self.unusable(inner, &[kind], &named.kind).unwrap_or_default();
                        if named.uncut { self.left_out(at, inner, why) } else { self.refused(at, inner, why) }
                    }
                    Some(named) => found.push(named),
                }
            }
        }
        if !many && found.len() > 1 {
            self.broke("", format!("Its {} takes one file; this has {}. Keep one of them.", at.replace('_', " "), found.len()), None);
            found.truncate(1);
        }
        for named in &found {
            self.record_inline(named);
        }
        Ok(found)
    }

    /// A file with its description, and the extras its struct names: what its version holds by that name, when this package made it.
    fn media(&self, named: &Named, extras: &Struct) -> Value {
        let mut out = Map::from_iter([("type".to_owned(), json!(named.kind)), ("file".to_owned(), json!(named.file)), ("description".to_owned(), json!(named.description))]);
        if !named.metadata.is_empty() {
            out.insert("metadata".to_owned(), Value::Object(named.metadata.clone()));
        }
        let ours = made_here(&named.made_by, self.call.package);
        for extra in &extras.fields {
            let value = match extra.name.as_str() {
                "own" => json!(named.own),
                _ if !self.picking && matches!(extra.ty.plain(), Type::Asset(kind) if kind == "latents") => Value::Null,
                role => named.files.get(role).filter(|_| ours).map_or(Value::Null, |sha256| json!(sha256)),
            };
            out.insert(extra.name.clone(), value);
        }
        Value::Object(out)
    }

    /// A file written with the files it's given beside it (`{file, latents}`): what its version holds, and over that each declared extra
    /// that holds a file, as a slot of its kind takes it. Any other is left out, said.
    fn given(&mut self, at: &str, ptr: &str, named: &Named, extras: &Struct, written: &Map<String, Value>) -> Result<Value, Error> {
        self.record_cut_slot(&pointer(ptr, "file"), &named.file);
        let Value::Object(mut out) = self.media(named, extras) else { unreachable!("a file goes as an object") };
        for (key, value) in written.iter().filter(|(key, _)| !["type", "file", "description", "metadata"].contains(&key.as_str())) {
            let kind = extras.fields.iter().find(|extra| extra.name == *key).and_then(|extra| match extra.ty.plain() {
                Type::Asset(kind) => Some(kind.clone()),
                _ => None,
            });
            let Some(kind) = kind else {
                if self.call.own.is_none() {
                    if crate::runs::bind::is_disallowed_locator_key(key) {
                        out.insert(key.clone(), value.clone());
                        continue;
                    }
                    let mut valid: Vec<&str> = vec!["type", "file", "description", "metadata"];
                    for extra in &extras.fields {
                        if !valid.contains(&extra.name.as_str()) {
                            valid.push(extra.name.as_str());
                        }
                    }
                    return Err(crate::runs::bind::refuse_nested_unknown_field(
                        self.call.name,
                        at,
                        key,
                        &valid,
                    ));
                }
                self.warn(format!("{}'s {at}: {} takes no file called {key} with it, so Cozy ignored it.", self.call.name, self.call.tool));
                continue;
            };
            if let Some(file) = self.slot(&format!("{at}.{key}"), &kind, value, false)?.into_iter().next() {
                self.record_cut_slot(&pointer(ptr, key), &file.file);
                out.insert(key.clone(), json!(file.file));
            }
        }
        Ok(Value::Object(out))
    }

    /// A pickup as it's written: its take (a mention, or a file with what it's given) and the frame it's picked up at.
    fn written_pickup(&mut self, field: &Field, ptr: &str, members: &Struct, written: &Value) -> Result<Value, Error> {
        let at = &field.name;
        let malformed = || {
            let said = format!("{}'s {at} needs its take and the frame it's picked up at.", self.call.name);
            Error::new(Kind::Usage, "pickup_malformed", said).remedy(format!("Write it as {at}.take=<box.N or a video file> and {at}.out_frame=<frame>."))
        };
        let Value::Object(written) = written else { return Err(malformed()) };
        let out_frame = written.get("out_frame").and_then(Value::as_u64).and_then(|frame| u32::try_from(frame).ok());
        let (Some(take), Some(out_frame)) = (written.get("take"), out_frame) else { return Err(malformed()) };
        for key in written.keys().filter(|key| !members.fields.iter().any(|member| member.name == **key)) {
            if self.call.own.is_none() {
                let valid: Vec<&str> = members.fields.iter().map(|f| f.name.as_str()).collect();
                return Err(crate::runs::bind::refuse_nested_unknown_field(
                    self.call.name,
                    at,
                    key,
                    &valid,
                ));
            }
            self.warn(format!("{}'s {at}: {} has no {key}, so Cozy ignored it.", self.call.name, self.call.tool));
        }
        self.pickup(field, ptr, members, take, out_frame)
    }

    /// Pick up from here: the take, bound as the pickup's `take` is declared (a box's take by mention, or a file), and the frame it's
    /// picked up at, on the frames it may land on.
    fn pickup(&mut self, field: &Field, ptr: &str, members: &Struct, take: &Value, out_frame: u32) -> Result<Value, Error> {
        let name = self.call.name;
        let at = format!("{}.take", field.name);
        self.picking = true;
        let took = match members.fields.iter().find(|member| member.name == "take") {
            Some(member) => self.typed(&at, &pointer(ptr, "take"), &member.ty, take),
            None => Ok(None),
        };
        self.picking = false;
        let took = took?;
        let Some(took) = took else {
            let shown = take.get("file").unwrap_or(take);
            let said = format!("{name}: {} isn't a take Cozy can pick up from.", shown.as_str().map_or_else(|| shown.to_string(), str::to_owned));
            return Err(Error::new(Kind::Validation, "pickup_no_take", said).remedy("Pick up from one of a video box's takes, like <shot_1.3>, or a video file."));
        };
        let landed = snapped(out_frame, snap(members));
        if landed != out_frame {
            self.warn(format!("{name}: a pickup can't land on frame {out_frame}, so it picks up at frame {landed}."));
        }
        // What the take left is its end: a pickup before that goes on from the video there.
        let frames = took["file"].as_str().and_then(|file| self.call.lock.files.get(file)).map_or(0, |file| file.frames);
        let mut took = took;
        if u64::from(landed) < frames && let Some(latents) = took.get_mut("latents") {
            *latents = Value::Null;
        }
        // A box whose words go on from another box's take holds its own part alone. Any other pickup holds what it went on from too.
        let from = graph::mentions(take.as_str().unwrap_or_default()).first().and_then(|inner| self.call.doc.mentioned(self.call.own?, inner));
        let alone = from.is_some() && self.call.own.and_then(|i| self.call.doc.picks_up(i, self.call.callable)).map(|(j, _)| j) == from.map(|(j, _)| j);
        if let Some(own) = took.get_mut("own") {
            *own = json!(!alone);
        }
        let mut out = Map::new();
        for member in &members.fields {
            match member.name.as_str() {
                "take" => drop(out.insert("take".into(), took.clone())),
                "out_frame" => drop(out.insert("out_frame".into(), json!(landed))),
                _ => {}
            }
        }
        Ok(Value::Object(out))
    }

    /// Each list held to its count (one of files is refused, `over`) and each row to its own bounds, and each number, choice and shape to what it takes, with a line for each
    /// that moved.
    fn rows(&mut self, declared: &Struct, fields: &mut Map<String, Value>, of: &str) {
        // What applies only while a field beside it has a value (`When`) goes without it, as its default. A box keeps its
        // value, dulled, until it applies again; a run's own is said.
        for (key, when) in declared.inactive(fields) {
            if let Some(given) = fields.remove(&key)
                && self.call.own.is_none()
            {
                self.warn(format!("{of}'s {key} applies {}, so Cozy ignored {} and used the default.", declared.said(&when), shown(&given)));
            }
        }
        // The length of what's made in as many goes as it takes.
        let longest = crate::runs::goes::longest(self.call.callable, fields).filter(|_| self.call.pickup.is_none());
        for field in &declared.fields {
            let key = field.name.as_str();
            let Some(value) = fields.get_mut(key) else {
                // A list of rows a box opens with: as many as it takes, each its defaults.
                if let (Type::List(item), Some(least)) = (field.ty.plain(), field.constraints.min_length)
                    && matches!(item.plain(), Type::Struct(_))
                    && field.wire == Wire::Required
                {
                    fields.insert(key.to_owned(), Value::Array(vec![json!({}); least as usize]));
                }
                continue;
            };
            match field.ty.plain() {
                Type::Int | Type::Float if value.is_number() => {
                    let (low, high) = limits(field);
                    let high = longest.filter(|(length, _)| *length == key).map(|(_, most)| most).or(high);
                    let at = value.as_f64().unwrap_or_default();
                    let held = at.clamp(low.unwrap_or(f64::NEG_INFINITY), high.unwrap_or(f64::INFINITY));
                    if held != at {
                        let bound = if at > held { "at most" } else { "at least" };
                        self.warn(format!("{of}'s {key} takes {bound} {held}, not {at}, so Cozy used {held}."));
                        *value = if *field.ty.plain() == Type::Int { json!(held as i64) } else { json!(held) };
                    }
                }
                Type::Literal(members) if !value.is_null() && !members.contains(value) => {
                    let offered: Vec<String> = members.iter().filter(|member| !member.is_null()).map(shown).collect();
                    let offered = either(&offered);
                    match nearest(members, value) {
                        Some(held) => {
                            self.warn(format!("{of}'s {key} takes {offered}, not {}, so Cozy used {}.", shown(value), shown(&held)));
                            *value = held;
                        }
                        None => {
                            self.warn(format!("{of}'s {key} takes {offered}, not {}, so Cozy used the default.", shown(value)));
                            fields.remove(key);
                        }
                    }
                }
                Type::Shape => {
                    if let Some(held) = value.as_str().and_then(|ratio| shape(field, ratio))
                        && Some(held.as_str()) != value.as_str()
                    {
                        self.warn(format!("{of}'s {key} doesn't take {}, so Cozy used {held}, the nearest shape it takes.", shown(value)));
                        *value = json!(held);
                    }
                }
                Type::List(item) => {
                    let Value::Array(rows) = value else { continue };
                    let over = field.constraints.max_length.filter(|most| rows.len() as u64 > *most);
                    if let Some(most) = over && crate::runs::bind::holds_file(item) {
                        self.over = self.over.take().or_else(|| crate::runs::bind::too_many(&format!("{of}'s {key}"), rows.len() as u64, most));
                    } else if let Some(most) = over {
                        self.warn(format!("{of}'s {key} takes at most {most}, not {}, so Cozy used the first {most}.", rows.len()));
                        rows.truncate(most as usize);
                    }
                    if let Some(least) = field.constraints.min_length.filter(|least| (rows.len() as u64) < *least) {
                        rows.resize_with(least as usize, || json!({}));
                    }
                    if let Type::Struct(row) = item.plain() {
                        for (n, one) in rows.iter_mut().enumerate() {
                            if let Value::Object(one) = one {
                                self.rows(row, one, &format!("{of}'s {key} {}", n + 1));
                            }
                        }
                    }
                }
                Type::Struct(members) => {
                    if let Value::Object(one) = value {
                        self.rows(members, one, &format!("{of}'s {key}"));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Whether `kind` is a file a slot takes.
fn is_file(kind: &str) -> bool {
    MEDIA.contains(&kind) || kind == "file"
}

/// Whether any field of `request` takes a file of `kind`, at any depth.
fn declares(request: &Struct, kind: &str) -> bool {
    request.fields.iter().any(|field| takes(&field.ty, kind))
}

/// Whether `callable` is asked in words that may hold angle brackets of their own: a chat is asked about `<div>`, a voice is told to `<laugh>`.
pub(crate) fn asks_for_words(callable: &Callable) -> bool {
    callable.field(super::chat::MESSAGES).is_some() || !MEDIA.iter().any(|kind| declares(&callable.request, kind))
}

fn takes(ty: &Type, kind: &str) -> bool {
    match ty {
        Type::Prompt(spec) => spec.kinds().iter().any(|held| held == kind),
        Type::Asset(held) | Type::Media { kind: held, .. } => held == kind || (held == "file" && MEDIA.contains(&kind)),
        Type::Pickup(_) => kind == "video",
        Type::List(item) | Type::Map(item) => takes(item, kind),
        Type::Struct(members) => declares(members, kind),
        Type::Union { branches, .. } => branches.iter().any(|branch| takes(branch, kind)),
        _ => false,
    }
}

/// A value as people read it: a word without its quotes.
/// The field of `callable` that a pickup fills.
pub(super) fn pickup_field(callable: &Callable) -> Option<&Field> {
    callable.request.fields.iter().find(|field| matches!(field.ty.plain(), Type::Pickup(_)))
}

fn shown(value: &Value) -> String {
    value.as_str().map_or_else(|| value.to_string(), str::to_owned)
}

/// `a`, `a or b`, `a, b or c`.
fn either(words: &[String]) -> String {
    match words {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

/// `a picture`, `a video`, `a sound`, `text`.
fn a(kind: &str) -> String {
    match kind {
        "image" => "a picture".into(),
        "video" => "a video".into(),
        "audio" => "a sound".into(),
        "text" => "text".into(),
        "file" => "a file".into(),
        other => format!("its {other}"),
    }
}

/// What people call a file of `kind`.
fn noun(kind: &str) -> &str {
    match kind {
        "image" => "picture",
        "audio" => "sound",
        other => other,
    }
}

/// A sentence as the rest of another.
fn lower(sentence: &str) -> String { sentence[..1].to_lowercase() + &sentence[1..] }

enum PromptAction {
    Keep,
    Words(String),
    BoundRef { key: String },
    Strip,
}

enum PromptToken {
    Literal(String),
    BoundRef { key: String },
    StripBoundary,
}

/// Walks `text` replacing valid mentions via `with`, returning a structured token list so
/// `BoundRef` labels can be resolved AFTER edit-target promotion and `max` truncation.
fn tokenize_prompt_mentions(text: &str, with: &mut dyn FnMut(&str) -> PromptAction) -> Vec<PromptToken> {
    let mut tokens = Vec::new();
    let mut current = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after
            .find(['<', '>', '\n'])
            .filter(|&end| after.as_bytes()[end] == b'>')
            .map(|end| &after[..end]);
        current.push_str(&rest[..open]);
        match inner.filter(|inner| graph::mention(inner).is_some()) {
            Some(inner) => match with(inner) {
                PromptAction::Keep => {
                    current.push('<');
                    current.push_str(inner);
                    current.push('>');
                    rest = &after[inner.len() + 1..];
                }
                PromptAction::Words(words) => {
                    current.push_str(&words);
                    rest = &after[inner.len() + 1..];
                }
                PromptAction::BoundRef { key } => {
                    if !current.is_empty() {
                        tokens.push(PromptToken::Literal(std::mem::take(&mut current)));
                    }
                    tokens.push(PromptToken::BoundRef { key });
                    rest = &after[inner.len() + 1..];
                }
                PromptAction::Strip => {
                    tokens.push(PromptToken::Literal(std::mem::take(&mut current)));
                    tokens.push(PromptToken::StripBoundary);
                    rest = &after[inner.len() + 1..];
                }
            },
            None => {
                current.push('<');
                rest = after;
            }
        }
    }
    current.push_str(rest);
    if !current.is_empty() || tokens.is_empty() {
        tokens.push(PromptToken::Literal(current));
    }
    tokens
}

/// Render tokenized prompt segments using `label_by_key`, tidying whitespace around stripped `<slot:name>` tags.
fn render_tokenized_prompt(tokens: Vec<PromptToken>, label_by_key: &HashMap<String, String>) -> String {
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut has_strip = false;
    for tok in tokens {
        match tok {
            PromptToken::Literal(s) => current.push_str(&s),
            // A reference left out (past `max`) leaves no name behind: the model never sees it.
            PromptToken::BoundRef { key } => match label_by_key.get(&key) {
                Some(label) => current.push_str(label),
                None => {
                    has_strip = true;
                    chunks.push(std::mem::take(&mut current));
                }
            },
            PromptToken::StripBoundary => {
                has_strip = true;
                chunks.push(std::mem::take(&mut current));
            }
        }
    }
    if !has_strip {
        return current;
    }
    chunks.push(current);
    join_stripped_chunks(&chunks)
}

/// Joins text segments left around stripped `<slot:name>` mentions, collapsing only whitespace directly
/// orphaned by the removed tags while preserving intentional user newlines elsewhere.
pub(crate) fn join_stripped_chunks(chunks: &[String]) -> String {
    let mut out = String::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        if idx == 0 {
            out.push_str(chunk);
            continue;
        }
        let mut next = chunk.as_str();
        let at_line_start = out.is_empty() || out.ends_with('\n');
        if at_line_start {
            next = next.trim_start_matches([' ', '\t']);
            if let Some(after_nl) = next.strip_prefix("\r\n").or_else(|| next.strip_prefix('\n')) {
                next = after_nl;
            }
        } else {
            let prev_has_space = out.ends_with([' ', '\t']);
            if prev_has_space {
                next = next.trim_start_matches([' ', '\t']);
            }
            if next.is_empty() || next.starts_with(['\n', '\r']) || (prev_has_space && next.starts_with([',', '.', ';', ':', '!', '?'])) {
                while out.ends_with([' ', '\t']) {
                    out.pop();
                }
            }
        }
        out.push_str(next);
    }
    if chunks.last().is_some_and(String::is_empty) {
        while out.ends_with([' ', '\t']) {
            out.pop();
        }
        if out.ends_with("\r\n") {
            out.truncate(out.len() - 2);
        } else if out.ends_with('\n') {
            out.pop();
        }
    }
    out
}

/// Whether `made_by`, `org/package/function@release`, is of `package`: a package reads only its own extras.
pub(crate) fn made_here(made_by: &str, package: &str) -> bool {
    let of = |path: &str| path.rsplit('/').next().unwrap_or(path).to_owned();
    let function = made_by.split('@').next().unwrap_or(made_by);
    function.rsplit_once('/').is_some_and(|(made, _)| of(made) == of(package))
}

/// `frame` on the frames `snap` allows: the nearest, and none before its first.
pub(crate) fn snapped(frame: u32, snap: Snap) -> u32 {
    let every = snap.every.max(1);
    let base = snap.offset % every;
    let first = snap.first.max(snap.offset);
    let lowest = first + (every + base - first % every) % every;
    if frame <= lowest {
        return lowest;
    }
    let below = frame - (frame + every - base) % every;
    let above = below + every;
    if frame - below <= above - frame { below.max(lowest) } else { above }
}

/// A number's ends: what it declares, else what a box is told.
fn limits(field: &Field) -> (Option<f64>, Option<f64>) {
    let extra = |key: &str| field.extra.get(key).and_then(Value::as_f64);
    let c = &field.constraints;
    (c.ge.or(c.gt).or_else(|| extra("min")), c.le.or(c.lt).or_else(|| extra("max")))
}

/// The choice nearest `value` when it and the choices are numbers in the same words (`768p` among `1080p`, `1440p`: `1080p`;
/// 3 among 2 and 4: 2, the smaller on a tie). A resolution as people say it, which `cozy run` lets through for a choice of
/// them (`runs/bind.rs` `tiers`), is one: 1080 is 1080p, 4k is 2160p. None: they aren't, and it goes as its default.
fn nearest(members: &[Value], value: &Value) -> Option<Value> {
    let number = |value: &Value| -> Option<(f64, String)> {
        match value {
            Value::Number(number) => Some((number.as_f64()?, String::new())),
            Value::String(text) => {
                let text = text.trim();
                let digits = text.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(text.len());
                Some((text[..digits].parse().ok()?, text[digits..].to_ascii_lowercase()))
            }
            _ => None,
        }
    };
    let (mut at, mut words) = number(value)?;
    if members.iter().any(|member| number(member).is_some_and(|(_, said)| said == "p")) && matches!(words.as_str(), "" | "k") {
        at *= if words == "k" { 540.0 } else { 1.0 };
        words = "p".to_owned();
    }
    members
        .iter()
        .filter_map(|member| number(member).filter(|(_, said)| *said == words).map(|(n, _)| (n, member)))
        .min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()).then(a.0.total_cmp(&b.0)))
        .map(|(_, member)| member.clone())
}

/// `ratio` held to what a shape takes: the nearest allowed, else within its ends. None: it's no ratio, and goes as written.
fn shape(field: &Field, ratio: &str) -> Option<String> {
    let value = |text: &str| -> Option<f64> {
        let (w, h) = text.split_once(':')?;
        let (w, h) = (w.trim().parse::<f64>().ok()?, h.trim().parse::<f64>().ok()?);
        (w > 0.0 && h > 0.0).then_some(w / h)
    };
    let at = value(ratio)?;
    let ratios = field.extra.get("ratios");
    let allowed: Vec<&str> = ratios.and_then(|ratios| ratios["allowed"].as_array()).into_iter().flatten().filter_map(Value::as_str).collect();
    if !allowed.is_empty() {
        let near = allowed.iter().filter_map(|text| Some((*text, value(text)?))).min_by(|a, b| (a.1.ln() - at.ln()).abs().total_cmp(&(b.1.ln() - at.ln()).abs()));
        return near.map(|(text, _)| text.to_owned());
    }
    let (low, high) = (ratios.and_then(|ratios| ratios["min"].as_f64()), ratios.and_then(|ratios| ratios["max"].as_f64()));
    let held = at.clamp(low.unwrap_or(0.0), high.unwrap_or(f64::INFINITY));
    Some(match held == at {
        true => ratio.trim().to_owned(),
        false if held >= 1.0 => format!("{}:1", trimmed(held)),
        false => format!("1:{}", trimmed(1.0 / held)),
    })
}

fn trimmed(number: f64) -> String {
    let text = format!("{number:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// RFC 6901 JSON pointer segment appended to `prefix`.
fn pointer(prefix: &str, key: &str) -> String {
    let escaped = key.replace('~', "~0").replace('/', "~1");
    format!("{prefix}/{escaped}")
}

/// Replaces `cut:<n>` placeholders strictly at the recorded `slots` (RFC 6901 JSON pointers)
/// so literal `"cut:0"` text in user prompts or non-media fields is never overwritten.
pub(crate) fn cuts_filled(value: &mut Value, slots: &[String], files: &[String]) {
    for ptr in slots {
        if let Some(Value::String(text)) = value.pointer_mut(ptr)
            && let Some(file) = text.strip_prefix(CUT).and_then(|n| n.parse::<usize>().ok()).and_then(|n| files.get(n))
        {
            *text = file.clone();
        }
    }
}

/// Native positional image labels (`<image1>`, `<image_2>`, ...) are never project lookups.
pub(crate) fn native_image_label(inner: &str) -> bool {
    let lower = inner.to_ascii_lowercase();
    let Some(n) = lower.strip_prefix("image") else {
        return false;
    };
    let n = n.strip_prefix('_').unwrap_or(n);
    !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
}

/// Canonical lookup key for a project media mention (`hero.2`, `hero_copy`, etc.).
pub(crate) fn canonical_media_key(key: &str) -> String {
    match super::graph::mention(key) {
        Some(m) => m.spelled(&name_key(m.name)).to_ascii_lowercase(),
        None => name_key(key),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a box sends, which the machine's own labelling (`needs::labels::settle`) must leave as it is.
    fn bind(call: &Call) -> Result<Bound, Error> {
        let bound = super::bind(call)?;
        let mut again = bound.payload.clone();
        needs::labels::settle(&call.callable.request, &mut again, &str::to_owned);
        assert_eq!(again, bound.payload);
        Ok(bound)
    }
    use super::super::folder::Folder;
    use super::super::format::State as AssetState;
    use super::super::written::{Boxed, Written};
    use api::interface::Callable;

    fn orbit_binder<'a>(
        call: &'a Call<'a>,
        loops: bool,
    ) -> (Binder<'a>, Named) {
        let mut meta = Map::new();
        meta.insert("orbit".into(), json!({"degrees": 360.0, "loops": loops}));
        let sha = format!("sha256:{}", "a".repeat(64));
        let named = Named {
            key: "spin".into(),
            kind: "video".into(),
            file: sha,
            files: Files::new(),
            description: String::new(),
            metadata: meta,
            made_by: String::new(),
            own: false,
            asset_type: None,
            uncut: false,
        };
        (Binder::new(call, false), named)
    }

    fn make_orbit_fixtures(frames: u64) -> (tempfile::TempDir, Callable, Map<String, Value>, Doc, Lock) {
        let dir = tempfile::tempdir().unwrap();
        let callable: Callable = serde_json::from_value(json!({
            "name": "test/tool",
            "request": { "fields": [] }
        }))
        .unwrap();
        let fields = Map::new();
        let mut lock = Lock::default();
        let sha = format!("sha256:{}", "a".repeat(64));
        lock.files.insert(
            sha.clone(),
            folder::File {
                sha256: sha,
                path: format!("files/{}.mp4", "a".repeat(64)),
                frames,
                fps: 24.0,
                here: true,
                ..Default::default()
            },
        );
        let doc = Doc::of(&Folder::at(dir.path()), &Written::default(), &lock).unwrap();
        (dir, callable, fields, doc, lock)
    }

    #[test]
    fn orbit_looping_turn_near_360_wraps_cleanly_without_full_video_clamp() {
        let (_dir, callable, fields, doc, lock) = make_orbit_fixtures(48);
        let gone = BTreeSet::new();
        let call = Call {
            name: "shot",
            tool: "test/tool",
            package: "test",
            title: "Test",
            callable: &callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &[],
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };

        // Start within EVEN * degrees / frames of 360° must wrap start to 0.0 -> frames 0..4, not 0..48.
        let (mut binder, named) = orbit_binder(&call, true);
        let res = binder.turned(&named, Span::Turn(359.9999999999, 30.0)).unwrap().unwrap();
        assert_eq!(res.0, "cut:0");
        assert_eq!(binder.bound.cuts[0].range, Range::Frames { from: 0, to: Some(4) });

        // -1e-17.rem_euclid(360.0) == 360.0 in IEEE 754: must normalize start to 0.0 -> frames 0..4.
        let (mut binder, named) = orbit_binder(&call, true);
        let _ = binder.turned(&named, Span::Turn(-1e-17, 30.0)).unwrap().unwrap();
        assert_eq!(binder.bound.cuts[0].range, Range::Frames { from: 0, to: Some(4) });
    }

    #[test]
    fn orbit_non_looping_negative_angles_warn_and_clamp() {
        let (_dir, callable, fields, doc, lock) = make_orbit_fixtures(48);
        let gone = BTreeSet::new();
        let call = Call {
            name: "shot",
            tool: "test/tool",
            package: "test",
            title: "Test",
            callable: &callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &[],
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };

        let (mut binder, named) = orbit_binder(&call, false);
        let _ = binder.turned(&named, Span::Angle(-15.0)).unwrap().unwrap();
        assert_eq!(binder.bound.cuts[0].range, Range::Frame(0));
        assert!(binder.bound.warnings.iter().any(|w| w.contains("before 0°")));

        let (mut binder, named) = orbit_binder(&call, false);
        let _ = binder.turned(&named, Span::Turn(-30.0, 90.0)).unwrap().unwrap();
        assert_eq!(binder.bound.cuts[0].range, Range::Frames { from: 0, to: Some(12) });
        assert!(binder.bound.warnings.iter().any(|w| w.contains("starts before 0°")));

        let (mut binder, named) = orbit_binder(&call, false);
        assert!(binder.turned(&named, Span::Turn(-30.0, -10.0)).is_err());
    }

    #[test]
    fn cuts_filled_preserves_literal_cut_placeholder_in_prompt_and_strings() {
        let mut payload = json!({
            "prompt": {
                "text": "cut:0",
                "references": [
                    {"key": "clip:0-10", "type": "video", "file": "cut:0", "description": ""}
                ]
            },
            "note": "cut:0",
            "video": "cut:0"
        });
        let slots = vec![
            "/prompt/references/0/file".to_owned(),
            "/video".to_owned(),
        ];
        let digest = format!("sha256:{}", "b".repeat(64));
        cuts_filled(&mut payload, &slots, std::slice::from_ref(&digest));
        // Recorded media cut slots are replaced.
        assert_eq!(payload["prompt"]["references"][0]["file"], json!(digest));
        assert_eq!(payload["video"], json!(digest));
        // User prompt text and plain string fields containing literal "cut:0" are NEVER overwritten.
        assert_eq!(payload["prompt"]["text"], json!("cut:0"));
        assert_eq!(payload["note"], json!("cut:0"));
    }

    #[test]
    fn binder_records_cut_slots_only_for_cut_media_fields() {
        let dir = tempfile::tempdir().unwrap();
        let sha = format!("sha256:{}", "c".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            sha.clone(),
            folder::File {
                sha256: sha.clone(),
                path: format!("files/{}.mp4", "c".repeat(64)),
                frames: 100,
                fps: 24.0,
                here: true,
                ..Default::default()
            },
        );
        let mut written = Written::default();
        written.boxes.push(Boxed {
            id: "clip-id".into(),
            name: "clip".into(),
            fields: vec![("node_kind".into(), json!("video"))],
            at: None,
        });
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![Standing {
            state: AssetState::Current(1),
            files: Some(Files::from([("video".into(), sha)])),
            inputs: None,
            reads: vec![],
            ..Default::default()
        }];
        let callable: Callable = serde_json::from_value(json!({
            "name": "test/tool",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["video"]}, "wire": "required"},
                    {"name": "caption", "type": "str", "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let mut fields = Map::new();
        fields.insert("prompt".into(), json!("Keep literal cut:0 and reference <clip:0-24>"));
        fields.insert("caption".into(), json!("cut:0"));
        let gone = BTreeSet::new();
        let call = Call {
            name: "shot",
            tool: "test/tool",
            package: "test",
            title: "Test",
            callable: &callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let mut bound = bind(&call).unwrap();
        assert_eq!(bound.cuts.len(), 1);
        assert_eq!(bound.cut_slots, vec!["/prompt/references/0/file".to_owned()]);
        let digest = format!("sha256:{}", "d".repeat(64));
        let mut payload = Value::Object(std::mem::take(&mut bound.payload));
        cuts_filled(&mut payload, &bound.cut_slots, std::slice::from_ref(&digest));
        assert_eq!(payload["prompt"]["references"][0]["file"], json!(digest));
        assert_eq!(payload["prompt"]["text"], json!("Keep literal cut:0 and reference <clip:0-24>"));
        assert_eq!(payload["caption"], json!("cut:0"));
    }

    #[test]
    fn character_sheet_pairs_follow_edit_promotion_and_survive_a_bad_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in 'a'..='f' {
            lock.files.insert(hash(c), folder::File {
                sha256: hash(c), path: format!("files/{c}.png"), here: true, ..Default::default()
            });
        }
        let person = |name: &str, face, body| Boxed {
            name: name.into(), id: format!("{name}-id"), at: None,
            fields: vec![("node_kind".into(), json!("image")), ("character".into(), json!({
                "raws":[], "looks":[
                    {"id":"default","name":"Default","approved":"first","description":"distinct coat",
                     "takes":[{"id":"first","face":hash(face),"body":hash(body),
                               "identity":hash('f'),"description":"old coat"}]},
                    {"id":"winter","name":"Winter","approved":"second",
                     "takes":[{"id":"second","face":hash(face),"body":hash('e'),"description":"blue coat"}]}
                ]
            }))],
        };
        let written = Written { head: vec![], boxes: vec![
            person("Alice", 'a','b'), person("Bob",'c','d'),
            Boxed { id:"plate".into(), name:"Plate".into(), at:None,
                fields: vec![("node_kind".into(), json!("image"))] },
        ]};
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![Standing::default(), Standing::default(), Standing {
            state: AssetState::Current(1), files: Some(Files::from([("image".into(),hash('e'))])),
            ..Default::default()
        }];
        let iface = api::builtins::find("minimax-h3").unwrap().interface();
        let callable = iface.callables.iter().find(|c| c.name=="generate").unwrap();
        let run = |prompt: &str, rewrite: Option<&str>, gone: BTreeSet<String>| {
            let fields = Map::from_iter([("prompt".to_owned(),json!(prompt))]);
            let enhanced = rewrite.map(|s| EnhancedPrompt { prompt:Some(s.into()),..Default::default() });
            bind(&Call {name:"shot", tool:"minimax-h3/generate",package:"_/minimax-h3",title:"H3",
                callable,fields:&fields,reserved:&[],doc:&doc,own:None,lock:&lock,stand:&stand,
                gone:&gone,pickup:None,inline:&[],enhanced:enhanced.as_ref()})
        };
        let text = "<Alice> greets <Bob> in <edit:Plate>. <Alice> smiles.";
        let bound = run(text, None, BTreeSet::new()).unwrap();
        let wire = &bound.payload["prompt"];
        let ordered = wire["references"].as_array().unwrap().iter().map(|r| r["file"].clone()).collect::<Vec<_>>();
        // Preserve RC sheet order: edit plate first, then each character's `face` before `body`.
        assert_eq!(ordered, ['e','a','b','c','d'].map(|c| json!(hash(c))));
        let prompt = wire["text"].as_str().unwrap();
        assert!(prompt.contains("<Subject 1> greets <Subject 2>"), "{prompt}");
        assert!(prompt.contains("distinct coat") && !prompt.contains("old coat"));
        assert!(prompt.lines().any(|l| l.starts_with("<Subject 1>") && l.contains("<Picture 2>") && l.contains("<Picture 3>")));
        assert!(prompt.lines().any(|l| l.starts_with("<Subject 2>") && l.contains("<Picture 4>") && l.contains("<Picture 5>")));
        // A rewrite tells its scene with numbers of its own choice: each person keeps theirs, whoever was mentioned first (`cl-1851`).
        let told = |rewrite: &str| {
            let bound = run(text, Some(rewrite), BTreeSet::new()).unwrap();
            let wire = &bound.payload["prompt"];
            let files = wire["references"].as_array().unwrap().iter().map(|r| r["file"].clone()).collect::<Vec<_>>();
            assert_eq!(files, ['e','a','b','c','d'].map(|c| json!(hash(c))), "{rewrite}");
            (wire["text"].as_str().unwrap().to_owned(), bound.warnings.iter().any(|w| w == character::WHO_IS_WHO))
        };
        let sheets = |n: usize, face: usize| format!("<Subject {n}> is one person. Use the facial features from <Picture {face}> and the build and clothing from <Picture {}>. Show the person once, without the sheet layout. distinct coat", face + 1);
        let scene = "summary:\n[reference generation] <Subject 1> greets <Subject 2> in <Plate>.\n\nretention_analysis:\n<Subject 1>: partially_preserved - the smile is new.\n\ndetailed_description:\n[Shot 1] <Subject 1> smiles at <Subject 2>.";
        let (alice, bob) = (2, 4);
        for (first, second, numbered) in [("Alice", "Bob", [sheets(1, alice), sheets(2, bob)]), ("Bob", "Alice", [sheets(1, bob), sheets(2, alice)])] {
            let (prompt, lost) = told(&format!("subject_definitions:\n<Subject 1> is the person shown in <{first}>; discard the sheet of <{first}>.\nThe person of <{second}.face> and <{second}.body> is <Subject 2>.\n<Plate> is the yard.\n\n{scene}"));
            let (definitions, rest) = prompt.split_once("\n\n").unwrap();
            assert_eq!(definitions, format!("subject_definitions:\n{}\n<Plate> is the yard.", numbered.join("\n")));
            assert_eq!(rest, scene);
            assert!(!lost);
        }
        // Somebody from a plain picture is the first: their line stays, and nobody else gets their number.
        let (prompt, lost) = told(&format!("subject_definitions:\n<Subject 1> is the gardener in <Plate>.\n<Subject 2> is <Alice>.\n<Subject 3> is <Bob>.\n\n{scene}"));
        assert_eq!(prompt.split_once("\n\n").unwrap().0, format!("subject_definitions:\n{}\n{}\n<Subject 1> is the gardener in <Plate>.", sheets(2, alice), sheets(3, bob)));
        assert!(!lost);
        // Where it isn't clear who is who, the person's own words are sent, and that's said.
        for unclear in ["Two people in a park", "subject_definitions:\n<Subject 1> is <Alice> beside <Bob>.\n\nsummary:\n<Subject 1> waves in a park.", "subject_definitions:\n<Subject 1> is <Alice>.\n<Subject 1> is <Bob>.\n\nsummary:\n<Subject 1> waves in a park."] {
            let (prompt, lost) = told(unclear);
            assert!(lost && prompt.contains("<Subject 1> greets <Subject 2>") && !prompt.contains("park"), "{prompt}");
        }
        assert_eq!(run("<plate> at dusk", None, BTreeSet::new()).unwrap().payload["prompt"]["text"], "<plate> at dusk");
        assert!(run("<Alice> meets <Alice.Winter>", None, BTreeSet::new()).is_err());
        assert!(run("<Bob>", None, BTreeSet::from([hash('d')])).is_err());
        let face = run("<Face:Bob>", None, BTreeSet::from([hash('d')])).unwrap();
        assert_eq!(face.payload["prompt"]["references"].as_array().unwrap().len(), 1);
        assert!(!face.payload["prompt"]["text"].as_str().unwrap().contains("source video"));
        assert!(run("<Face:Bob>", None, BTreeSet::from([hash('c')])).is_err());
        for prompt in ["<Face:Alice> <Alice>", "<Alice> <Face:Alice.Winter>", "<Face:Plate>", "<Face:Missing>"] {
            assert!(run(prompt, None, BTreeSet::new()).is_err(), "{prompt}");
        }
    }

    /// What a picture model's guide shows the assistant is what that model gets, but for the names, which become its labels: none of the object that the
    /// rewriter answers with. A picture that's changed in place is the first one, as the guide says to write it.
    #[test]
    fn a_guides_examples_reach_their_model_as_they_stand() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in 'a'..='f' {
            lock.files.insert(hash(c), folder::File { sha256: hash(c), path: format!("files/{c}.png"), here: true, ..Default::default() });
        }
        // The last has mara's picture.
        let names = ["mara", "ashlyn", "elena", "kenji", "photo", "Kitchen", "mara_copy"];
        let boxed = |name: &&str| Boxed { name: (*name).into(), id: format!("{name}-id"), at: None, fields: vec![("node_kind".into(), json!("image"))] };
        let doc = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes: names.iter().map(boxed).collect() }, &lock).unwrap();
        let stand: Vec<_> = ('a'..='f').chain(['a']).map(|c| Standing { state: AssetState::Current(1), files: Some(Files::from([("image".into(), hash(c))])), ..Default::default() }).collect();
        for (model, function, label) in [("flux.3-klein", "image", "image N"), ("qwen-image-2", "image", "<imageN>"), ("ideogram-4-6", "image", "image N"), ("minimax-h3-image", "generate", "<Picture N>"), ("p-h3-image", "generate", "<Picture N>")] {
            let builtin = api::builtins::find(model).unwrap();
            let interface = builtin.interface();
            let callable = interface.callables.iter().find(|callable| callable.name == function).unwrap();
            let sent = |short: &str, full: &str| {
                let fields = Map::from_iter([("prompt".to_owned(), json!(short))]);
                let enhanced = EnhancedPrompt { prompt: Some(full.into()), active: true, ..Default::default() };
                let bound = bind(&Call { name: "shot", tool: model, package: builtin.package, title: builtin.spec.title, callable, fields: &fields, reserved: &[], doc: &doc, own: None, lock: &lock,
                    stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: Some(&enhanced) }).unwrap();
                let prompt = &bound.payload["prompt"];
                let files: Vec<String> = prompt["references"].as_array().into_iter().flatten().map(|held| held["file"].as_str().unwrap().to_owned()).collect();
                (prompt["text"].as_str().or(prompt.as_str()).unwrap().to_owned(), files)
            };
            let whole = api::guides::whole(model, &[]).unwrap();
            let examples: Vec<&str> = whole.split_once("## Whole examples").unwrap().1.split("```").skip(1).step_by(2).map(str::trim).collect();
            assert!(!examples.is_empty(), "{model}");
            for example in examples {
                let shown: Vec<&str> = names.into_iter().filter(|name| example.contains(&format!("<{name}>"))).collect();
                let short = format!("A picture. {}", shown.iter().map(|name| format!("<{name}>")).collect::<Vec<_>>().join(" "));
                let (text, files) = sent(&short, example);
                let labelled = shown.iter().enumerate().fold(example.to_owned(), |text, (n, name)| text.replace(&format!("<{name}>"), &label.replace('N', &(n + 1).to_string())));
                assert_eq!(files.len(), shown.len(), "{model}: {text}");
                match serde_json::from_str::<Value>(&labelled) {
                    Ok(object) => {
                        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), object, "{model}");
                        assert!(object.get("instruction_caption").is_some() || object.get("compositional_deconstruction").is_some(), "{model}: {text}");
                    }
                    Err(_) => assert_eq!(text, labelled, "{model}"),
                }
            }
            let (text, files) = sent("Put <mara> in <edit:Kitchen>.", "Place the woman in <mara> at the stove of <Kitchen>.");
            let [first, second] = ["1", "2"].map(|n| label.replace('N', n));
            assert_eq!((text, files), (format!("Place the woman in {second} at the stove of {first}."), vec![hash('f'), hash('a')]), "{model}");
            // One file is sent once, however many boxes have it (Paul, 2027-01-01).
            // The last is a maker's own rewriter's, which writes the numbers of the list it was given.
            for full in ["", "Put <mara> beside <mara_copy> in <Kitchen>.", &format!("Put {second} beside {second} in {first}.")] {
                let (text, files) = sent("Put <mara> beside <mara_copy> in <edit:Kitchen>.", full);
                assert_eq!((text, files), (format!("Put {second} beside {second} in {first}."), vec![hash('f'), hash('a')]), "{model} {full}");
            }
        }
    }

    /// A Character's own sheet, named as a picture too, is that sheet and goes once, whichever comes first. Two names of one file are one picture to
    /// Orbit as well, which takes no second.
    #[test]
    fn a_characters_own_sheet_and_a_copy_go_once() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in 'a'..='c' {
            lock.files.insert(hash(c), folder::File { sha256: hash(c), path: format!("files/{c}.png"), here: true, ..Default::default() });
        }
        let boxed = |name: &str, character: Option<Value>| Boxed {
            name: name.into(), id: format!("{name}-id"), at: None,
            fields: [("node_kind".into(), json!("image"))].into_iter().chain(character.map(|held| ("character".into(), held))).collect(),
        };
        let looks = json!({"raws": [], "looks": [{"id": "default", "name": "Default", "approved": "first",
            "takes": [{"id": "first", "face": hash('a'), "body": hash('b'), "description": "distinct coat"}]}]});
        let written = Written { head: vec![], boxes: vec![boxed("Alice", Some(looks)), boxed("portrait", None), boxed("hero", None), boxed("hero_copy", None)] };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let picture = |c| Standing { state: AssetState::Current(1), files: Some(Files::from([("image".into(), hash(c))])), ..Default::default() };
        let stand = vec![Standing::default(), picture('a'), picture('c'), picture('c')];
        let sent = |model: &str, function: &str, prompt: &str| {
            let builtin = api::builtins::find(model).unwrap();
            let interface = builtin.interface();
            let callable = interface.callables.iter().find(|callable| callable.name == function).unwrap();
            let fields = Map::from_iter([("prompt".to_owned(), json!(prompt))]);
            let bound = bind(&Call {
                name: "shot", tool: model, package: builtin.package, title: builtin.spec.title, callable, fields: &fields, reserved: &[], doc: &doc, own: None, lock: &lock,
                stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
            }).unwrap();
            let prompt = &bound.payload["prompt"];
            let mut files: Vec<String> = prompt["references"].as_array().unwrap().iter().map(|held| held["file"].as_str().unwrap().to_owned()).collect();
            files.sort();
            (prompt["text"].as_str().unwrap().to_owned(), files)
        };
        // The rewriter reads only names that its list has.
        for (prompt, told) in [("<hero> beside <hero_copy>", "<hero> beside <hero>"), ("As in <portrait>, <Alice> smiles.", "As in <Alice.face>, <Alice> smiles.")] {
            let builtin = api::builtins::find("qwen-image-2").unwrap();
            let interface = builtin.interface();
            let callable = interface.callables.iter().find(|callable| callable.name == "image").unwrap();
            let fields = Map::from_iter([("prompt".to_owned(), json!(prompt))]);
            let (bundle, _) = crate::enhance::compile_project_bundle(&Call {
                name: "shot", tool: "qwen-image-2", package: builtin.package, title: builtin.spec.title, callable, fields: &fields, reserved: &[], doc: &doc, own: None, lock: &lock,
                stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
            }, &[]).unwrap().unwrap();
            assert_eq!(bundle.human_prompt, told);
            for name in mentions(told) {
                assert!(bundle.find_asset(name).is_some() || !bundle.group_assets(name).is_empty(), "{name}: {:?}", bundle.selectable_asset_ids());
            }
        }
        for (model, label) in [("qwen-image-2", "<image1>"), ("flux.3-klein", "image 1")] {
            for prompt in ["<Alice> smiles as in <portrait>.", "As in <portrait>, <Alice> smiles."] {
                let (text, files) = sent(model, "image", prompt);
                assert_eq!(files, [hash('a'), hash('b')], "{model} {text}");
                assert!(text.contains(&format!("facial features from {label}")) && text.to_lowercase().contains(&format!("as in {label}")), "{model} {text}");
            }
        }
        assert_eq!(sent("orbit", "orbit", "<hero>, and <hero_copy>").1, [hash('c')]);
        // A prompt that brings its own files, as from the command line.
        let klein = api::builtins::find("flux.3-klein").unwrap();
        let interface = klein.interface();
        let callable = interface.callables.iter().find(|callable| callable.name == "image").unwrap();
        let own = |key: &str, c: char| json!({"key": key, "type": "image", "file": hash(c)});
        let fields = Map::from_iter([("prompt".to_owned(), json!({"text": "<her> in the coat of <look>, by <sea>.", "references": [own("her", 'a'), own("look", 'a'), own("sea", 'b')]}))]);
        let bound = bind(&Call {
            name: "flux.3-klein/image", tool: "flux.3-klein/image", package: klein.package, title: klein.spec.title, callable, fields: &fields, reserved: &[], doc: &doc, own: None, lock: &lock,
            stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
        }).unwrap();
        assert_eq!(bound.payload["prompt"]["text"], "image 1 in the coat of image 1, by image 2.");
        assert_eq!(bound.payload["prompt"]["references"].as_array().unwrap().len(), 2);
        // Who counts the pictures themselves counts each name.
        let (text, files) = sent("flux.3-klein", "image", "<hero>, <hero_copy> and <portrait>. The coat is from image 3.");
        assert_eq!((text.as_str(), files.len()), ("image 1, image 2 and image 3. The coat is from image 3.", 3));
    }

    /// Orbit turns around one picture. A Character is two, so it's refused with the reason, not turned around as its face sheet alone. A second
    /// picture is struck through on its box, not lost without a word.
    #[test]
    fn orbit_turns_around_one_picture_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in 'a'..='d' {
            lock.files.insert(hash(c), folder::File { sha256: hash(c), path: format!("files/{c}.png"), here: true, ..Default::default() });
        }
        let boxed = |name: &str, character: Option<Value>| Boxed {
            name: name.into(), id: format!("{name}-id"), at: None,
            fields: [("node_kind".into(), json!("image"))].into_iter().chain(character.map(|held| ("character".into(), held))).collect(),
        };
        let looks = json!({"raws": [], "looks": [{"id": "default", "name": "Default", "approved": "first",
            "takes": [{"id": "first", "face": hash('a'), "body": hash('b'), "description": "distinct coat"}]}]});
        let written = Written { head: vec![], boxes: vec![boxed("Alice", Some(looks)), boxed("hero", None), boxed("back_view", None)] };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let picture = |c| Standing { state: AssetState::Current(1), files: Some(Files::from([("image".into(), hash(c))])), ..Default::default() };
        let stand = vec![Standing::default(), picture('c'), picture('d')];
        let interface = api::builtins::find("orbit").unwrap().interface();
        let callable = interface.callables.iter().find(|callable| callable.name == "orbit").unwrap();
        let run = |prompt: &str| {
            let fields = Map::from_iter([("prompt".to_owned(), json!(prompt))]);
            bind(&Call {
                name: "turn", tool: "orbit/orbit", package: "_/orbit", title: "Orbit", callable, fields: &fields, reserved: &[], doc: &doc, own: None, lock: &lock,
                stand: &stand, gone: &BTreeSet::new(), pickup: None, inline: &[], enhanced: None,
            })
        };
        let refused = run("<Alice>").unwrap_err();
        assert_eq!(refused.message, "turn: Orbit takes at most 1 picture; this has 2, as a Character counts as two, its face and body sheets.");
        let refused = run("<hero> <back_view>").unwrap_err();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "turn: Orbit takes at most 1 picture; this has 2. Take 1 out of the prompt."));
        let sent: Vec<_> = run("<hero>").unwrap().payload["prompt"]["references"].as_array().unwrap().iter().map(|held| held["file"].clone()).collect();
        assert_eq!(sent, [json!(hash('c'))]);
    }

    #[test]
    fn character_prose_rewrites_survive_on_h3_image_qwen2_and_klein_while_dropping_sheets_still_rejects() {
        // Exact `headlock`-style 4-ref workload (`cl-1629`): `<edit:hold>` + 2-sheet `<Character>`
        // (face + body) + extra reference `<sophia>` across `minimax-h3-image`, `qwen-image-2`,
        // and `flux.3-klein`.
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in 'a'..='d' {
            lock.files.insert(
                hash(c),
                folder::File {
                    sha256: hash(c),
                    path: format!("files/{c}.png"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hold-id".into(),
                    name: "hold".into(),
                    at: None,
                    fields: vec![("node_kind".into(), json!("image"))],
                },
                Boxed {
                    id: "char-id".into(),
                    name: "Character".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "character".into(),
                            json!({
                                "raws": [],
                                "looks": [{
                                    "id": "default",
                                    "name": "Default",
                                    "approved": "t1",
                                    "description": "dark-haired warrior in black leather armor",
                                    "takes": [{
                                        "id": "t1",
                                        "face": hash('b'),
                                        "body": hash('c'),
                                        "description": "dark-haired warrior in black leather armor"
                                    }]
                                }]
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "sophia-id".into(),
                    name: "sophia".into(),
                    at: None,
                    fields: vec![("node_kind".into(), json!("image"))],
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hash('a'))])),
                ..Default::default()
            },
            Standing::default(),
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hash('d'))])),
                ..Default::default()
            },
        ];
        let gone = BTreeSet::new();
        let raw_prompt = "Edit <edit:hold> to replace the seated woman with <Character> and the standing woman with <sophia>, replace the grey studio with a dark stone dungeon, and remove Shutterstock watermarks.";
        let fields = Map::from_iter([
            ("prompt".to_owned(), json!(raw_prompt)),
            (
                "edit_frame".to_owned(),
                json!({"x": -0.0954, "y": 0.0, "w": 1.5155, "h": 0.9354}),
            ),
        ]);

        let bind_tool = |pkg_slug: &str, fn_name: &str, tool_name: &str, f: &Map<String, Value>, rewrite: Option<&str>| {
            let builtin = api::builtins::find(pkg_slug).unwrap();
            let iface = builtin.interface();
            let callable = iface.callables.iter().find(|c| c.name == fn_name).unwrap();
            let enhanced = rewrite.map(|s| EnhancedPrompt {
                prompt: Some(s.to_owned()),
                ..Default::default()
            });
            bind(&Call {
                name: "headlock",
                tool: tool_name,
                package: builtin.package,
                title: builtin.spec.title,
                callable,
                fields: f,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: enhanced.as_ref(),
            })
            .unwrap()
        };

        // 1. MiniMax-H3-Image: Qwen-4 semantic `<Character>` rewrite expands cleanly without
        //    prose-scraping warnings, in canonical `body`-first sheet order (`cl-1851`).
        let h3_img_rewrite = "<Picture 1> is <Subject 1>, showing two women in a headlock pose in a studio. The woman shown in <Picture 2> and <Picture 3> is <Subject 2>. The woman shown in <Picture 4> is <Subject 3>. The target image shows <Subject 2> seated in a headlock held by <Subject 3> inside a dimly lit stone dungeon with zero watermarks.";
        let h3_ok = bind_tool(
            "minimax-h3-image",
            "generate",
            "minimax-h3-image/generate",
            &fields,
            Some(h3_img_rewrite),
        );
        assert!(
            h3_ok.warnings.is_empty(),
            "minimax-h3-image valid prose rewrite must emit zero warnings, got: {:?}",
            h3_ok.warnings
        );
        assert_eq!(h3_ok.payload["prompt"]["text"], json!(h3_img_rewrite));
        let h3_refs: Vec<_> = h3_ok.payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].clone())
            .collect();
        // Edit plate (`a`), then Character `face` (`b`) before `body` (`c`), then `sophia` (`d`) (exact RC order).
        assert_eq!(h3_refs, ['a', 'b', 'c', 'd'].map(|c| json!(hash(c))));

        // Dropping Character's body sheet (`<Picture 3>`) from a non-selecting rewrite (saved
        // pre-PR or custom rewriter without `selected_references`) MUST still warn & fall back!
        let h3_dropped = bind_tool(
            "minimax-h3-image",
            "generate",
            "minimax-h3-image/generate",
            &fields,
            Some("<Picture 1> replaced with <Picture 2> and <Picture 4> in a stone dungeon."),
        );
        assert!(
            h3_dropped
                .warnings
                .iter()
                .any(|w| w == character::WHO_IS_WHO),
            "dropping <Picture 3> must warn and fall back, got: {:?}",
            h3_dropped.warnings
        );
        let h3_fallback = h3_dropped.payload["prompt"]["text"].as_str().unwrap();
        assert!(
            h3_fallback.contains("<Picture 2>") && h3_fallback.contains("<Picture 3>"),
            "fallback must restore both Character sheets: {h3_fallback}"
        );
        assert!(
            !h3_fallback.starts_with("subject_definitions:"),
            "minimax-h3-image fallback must not emit H3 Video six-section headers: {h3_fallback}"
        );

        // 2. Qwen-Image 2.1: valid non-selecting prose rewrite survives with ZERO warnings, while
        //    dropping `<image2>` falls back with the RC note; meanwhile a selecting Qwen-4 rewrite
        //    deliberately omitting `Character.face` prunes it cleanly with ZERO warnings!
        let qwen_rewrite = "Edit <image1> to replace the seated woman with the dark-haired warrior using facial features from <image2> and build and black leather armor from <image3>, and replace the standing woman with the woman from <image4>. Replace the grey studio background with a dimly lit stone dungeon and remove all watermarks.";
        let qwen_ok = bind_tool(
            "qwen-image-2",
            "image",
            "qwen-image-2/image",
            &fields,
            Some(qwen_rewrite),
        );
        assert!(
            qwen_ok.warnings.is_empty(),
            "qwen-image-2 valid prose rewrite must emit zero warnings, got: {:?}",
            qwen_ok.warnings
        );
        assert_eq!(qwen_ok.payload["prompt"]["text"], json!(qwen_rewrite));

        let qwen_dropped = bind_tool(
            "qwen-image-2",
            "image",
            "qwen-image-2/image",
            &fields,
            Some("Edit <image1> using <image3> and <image4> in a stone dungeon."),
        );
        assert!(
            qwen_dropped
                .warnings
                .iter()
                .any(|w| w == character::WHO_IS_WHO),
            "dropping <image2> in non-selecting rewrite must warn and fall back, got: {:?}",
            qwen_dropped.warnings
        );

        let qwen_builtin = api::builtins::find("qwen-image-2").unwrap();
        let qwen_iface = qwen_builtin.interface();
        let qwen_callable = qwen_iface.callables.iter().find(|c| c.name == "image").unwrap();
        let qwen_pruned_ep = EnhancedPrompt {
            prompt: Some("Edit <hold> from behind, replacing the seated woman with <Character> and the standing woman with <sophia> in a stone dungeon.".into()),
            selected_references: vec!["hold".into(), "Character.body".into(), "sophia".into()],
            omitted_references: vec!["Character.face".into()],
            ..Default::default()
        };
        let qwen_pruned = bind(&Call {
            name: "headlock",
            tool: "qwen-image-2/image",
            package: qwen_builtin.package,
            title: qwen_builtin.spec.title,
            callable: qwen_callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(0),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&qwen_pruned_ep),
        })
        .unwrap();
        assert!(qwen_pruned.warnings.is_empty(), "{:?}", qwen_pruned.warnings);
        assert_eq!(
            qwen_pruned.payload["prompt"]["text"],
            json!("Edit <image1> from behind, replacing the seated woman with <image2> and the standing woman with <image3> in a stone dungeon.")
        );
        let pruned_files: Vec<_> = qwen_pruned.payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].clone())
            .collect();
        assert_eq!(pruned_files, vec![json!(hash('a')), json!(hash('c')), json!(hash('d'))]);
        assert_eq!(qwen_pruned.selected_references, vec!["hold", "Character.body", "sophia"]);
        assert_eq!(qwen_pruned.omitted_references, vec!["Character.face"]);

        // 3. Face-only `<Face:Character>` keeps ONLY face sheet (`hash('b')`) with locked_include!
        let face_fields = Map::from_iter([(
            "prompt".to_owned(),
            json!("Edit <edit:hold> to put <Face:Character>'s face on the seated woman."),
        )]);
        let qwen_face_rewrite = "Edit <hold> to replace only the seated woman's face with the facial features from <Character.face>, keeping her original outfit and pose.";
        let qwen_face_ok = bind_tool(
            "qwen-image-2",
            "image",
            "qwen-image-2/image",
            &face_fields,
            Some(qwen_face_rewrite),
        );
        assert!(qwen_face_ok.warnings.is_empty(), "{:?}", qwen_face_ok.warnings);
        assert_eq!(
            qwen_face_ok.payload["prompt"]["text"],
            json!("Edit <image1> to replace only the seated woman's face with the facial features from <image2>, keeping her original outfit and pose.")
        );
        let face_refs: Vec<_> = qwen_face_ok.payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].clone())
            .collect();
        assert_eq!(face_refs, vec![json!(hash('a')), json!(hash('b'))]);

        // 4. FLUX.3 Klein: natural ordinal aliases (`second image`, `third image`) survive cleanly
        //    while word-boundary check rejects `"image 20"` spoofing `"image 2"`, and a bare
        //    `"A woman on a beach"` without labels falls back with the RC warning note.
        let klein_rewrite = "In the first image, replace the seated woman with the warrior from the second image and third image, and replace the standing woman with the woman from image 4 in a stone dungeon.";
        let klein_ok = bind_tool(
            "flux-3-klein",
            "image",
            "flux.3-klein/image",
            &fields,
            Some(klein_rewrite),
        );
        assert!(
            klein_ok.warnings.is_empty(),
            "flux.3-klein valid prose rewrite with ordinal labels must emit zero warnings, got: {:?}",
            klein_ok.warnings
        );
        assert_eq!(klein_ok.payload["prompt"]["text"], json!(klein_rewrite));

        let klein_spoof = bind_tool(
            "flux-3-klein",
            "image",
            "flux.3-klein/image",
            &fields,
            Some("Edit image 1 using image 20 and image 3 with image 4."),
        );
        assert!(
            klein_spoof
                .warnings
                .iter()
                .any(|w| w == character::WHO_IS_WHO),
            "image 20 must not satisfy image 2 label check: {:?}",
            klein_spoof.warnings
        );

        let bare_beach = bind_tool(
            "flux-3-klein",
            "image",
            "flux.3-klein/image",
            &fields,
            Some("A woman on a beach."),
        );
        assert!(
            bare_beach
                .warnings
                .iter()
                .any(|w| w == character::WHO_IS_WHO),
            "label-less non-selecting rewrite must fall back: {:?}",
            bare_beach.warnings
        );

        // 5. Ideogram 4.6 direct-send preserves user words verbatim with only reference labels
        //    expanded (no synthetic JSON wrapper when rewriter is off, matching RC).
        let ideo_builtin = api::builtins::find("ideogram-4-6").unwrap();
        let ideo_iface = ideo_builtin.interface();
        let ideo_callable = ideo_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let ideo_direct = bind(&Call {
            name: "headlock",
            tool: "ideogram-4-6/generate",
            package: ideo_builtin.package,
            title: ideo_builtin.spec.title,
            callable: ideo_callable,
            fields: &Map::from_iter([("prompt".to_owned(), json!("<Character> on a sunlit beach"))]),
            reserved: &[],
            doc: &doc,
            own: Some(0),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap();
        let ideo_text = ideo_direct.payload["prompt"]["text"].as_str().unwrap();
        assert!(
            !ideo_text.trim_start().starts_with('{'),
            "Ideogram direct-send must not wrap user words into JSON: {ideo_text}"
        );
        assert!(
            ideo_text.contains("Use the facial features from image 1 and the build and clothing from image 2")
                && ideo_text.ends_with("Character 1 on a sunlit beach"),
            "unexpected direct Ideogram text: {ideo_text}"
        );
    }

    #[test]
    fn character_face_scope_uses_only_the_approved_face_in_a_mixed_edit() {
        let temp = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for (c, ext) in [('a',"png"),('b',"png"),('c',"png"),('d',"mp4")] {
            lock.files.insert(hash(c), folder::File {
                sha256:hash(c),path:format!("files/{c}.{ext}"),here:true,..Default::default()
            });
        }
        let person = |name: &str, face, body, description: &str| Boxed {
            name:name.into(),id:format!("{name}-id"),at:None,
            fields:vec![("node_kind".into(),json!("image")),("character".into(),json!({
                "raws":["<Private>"], "rawPins":[{"sha256":hash('f')}], "looks":[
                    {"id":"default","name":"Default","approved":"first","takes":[
                        {"id":"first","face":hash(face),"body":hash(body),"description":description}
                    ]},
                    {"id":"winter","name":"Winter","approved":"second","description":"neon tutu","takes":[
                        {"id":"second","face":hash(face),"description":"silver cape"}
                    ]}
                ]
            }))],
        };
        let text = "<Edit:Video1> Cast <Face:Mara.Winter> beside <Jay>. <Face:Mara.Winter> waves.";
        let written = Written { head:vec![],boxes:vec![
            person("Mara",'a','e',"violet suit"), person("Jay",'b','c',"blue shirt"),
            Boxed {id:"v".into(),name:"Video1".into(),at:None,fields:vec![("node_kind".into(),json!("video")),("approved".into(),json!("d".repeat(64)))]},
            Boxed {id:"s".into(),name:"Swap".into(),at:None,fields:vec![
                ("node_kind".into(),json!("video")),("tool".into(),json!("minimax-h3/edit")),
                ("prompt".into(),json!(text)),("edit".into(),json!("character_swap")),
            ]},
        ]};
        let folder = Folder::at(temp.path());
        let doc = Doc::of(&folder,&written,&lock).unwrap();
        let stand = doc.stand(&lock);
        let shot = doc.find("Swap").unwrap();
        let read = stand[shot].reads.iter().find(|r| r.asset==doc.find("Mara").unwrap()).unwrap();
        assert_eq!(read.files, Files::from([("image".into(),hash('a'))]));
        let fields = doc.inputs_of(shot);
        let iface = api::builtins::find("minimax-h3").unwrap().interface();
        let callable = iface.callables.iter().find(|c| c.name=="edit").unwrap();
        let mut call = Call {name:"Swap",tool:"minimax-h3/edit",package:"_/minimax-h3",title:"H3",
            callable,fields:&fields,reserved:&[],doc:&doc,own:Some(shot),lock:&lock,stand:&stand,
            gone:&BTreeSet::new(),pickup:None,inline:&[],enhanced:None};
        let (_bundle, canonical) = crate::enhance::compile_project_bundle(&call, &[]).unwrap().unwrap();
        let media = canonical.media.iter().map(|m| m.asset.clone()).collect::<Vec<_>>();
        // Plate (`d`), `<Face:Mara>` (`a`), then Jay `face` (`b`) before `body` (`c`) (RC order).
        assert_eq!(media, ['d','a','b','c'].map(hash));
        assert!(!serde_json::to_string(&canonical).unwrap().contains("tutu"));
        let rewrite = EnhancedPrompt {prompt:Some("subject_definitions:\n<Subject 1> from <Picture 1> wears a stolen dress.\n<Subject 2> from <Picture 2> and <Picture 3>.\nsummary:\nWaving in daylight.\nretention_analysis:\n<Subject 1>: fully_preserved - stolen satin suit.\n<Subject 2>: keep green glasses.".into()),..Default::default()};
        for enhanced in [None,Some(&rewrite)] {
            call.enhanced = enhanced;
            let result = bind(&call).unwrap();
            assert_eq!(result.payload["plate"],json!(hash('d')));
            assert_eq!(result.payload["edit"],"character_swap");
            let wire = &result.payload["prompt"];
            let refs = wire["references"].as_array().unwrap();
            assert_eq!(refs.iter().map(|r| r["file"].clone()).collect::<Vec<_>>(), ['a','b','c'].map(|c| json!(hash(c))));
            assert_eq!(refs[0]["metadata"]["scope"],"face");
            assert_eq!(refs[0]["description"],"");
            let prompt = wire["text"].as_str().unwrap();
            let line = |n| prompt.lines().find(|s| s.starts_with(&format!("<Subject {n}> is"))).unwrap();
            assert!(line(1).contains("<Picture 1> for facial identity only") && line(1).contains("hair, body, clothing, expression and performance"));
            assert!(line(2).contains("<Picture 2>") && line(2).contains("<Picture 3>") && line(2).contains("blue shirt"));
            assert!(!line(2).contains("original hair"));
            if enhanced.is_some() {
                assert!(prompt.contains("Waving in daylight.") && prompt.contains("keep green glasses."), "{prompt}");
            }
            for omitted in ["tutu","silver cape","stolen dress","stolen satin","violet suit",&hash('f'),&hash('e')] {
                assert!(!wire.to_string().contains(omitted));
            }
        }
    }

    #[test]
    fn edit_mention_binding_roles_cardinality_validation() {
        let dir = tempfile::tempdir().unwrap();
        let sha = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (hero_orig, hero_clean) = (sha('1'), sha('2'));
        let (prop_orig, prop_clean) = (sha('3'), sha('4'));
        let raw_orig = sha('5');
        let other_raw_orig = sha('6');

        let mut lock = Lock::default();
        for (digest, ext) in [
            (&hero_orig, "png"),
            (&hero_clean, "webp"),
            (&prop_orig, "png"),
            (&prop_clean, "webp"),
            (&raw_orig, "png"),
            (&other_raw_orig, "png"),
        ] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.{ext}", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }

        let mut written = Written::default();
        written.boxes.push(Boxed {
            id: "hero-id".into(),
            name: "hero".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "sword-id".into(),
            name: "sword".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("prop"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "raw-id".into(),
            name: "raw".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "other-raw-id".into(),
            name: "other_raw".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("prop"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "style-id".into(),
            name: "style".into(),
            fields: vec![("text".into(), json!("warm painted lighting"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "unmade-id".into(),
            name: "unmade".into(),
            fields: vec![("node_kind".into(), json!("image"))],
            at: None,
        });

        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hero_orig.clone()), ("cleaned".into(), hero_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), prop_orig.clone()), ("cleaned".into(), prop_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), raw_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), other_raw_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing { state: AssetState::Words, files: Some(Files::new()), inputs: None, reads: vec![], ..Default::default() },
            Standing { state: AssetState::Missing, files: None, inputs: None, reads: vec![], ..Default::default() },
        ];

        let callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"},
                    {"name": "sections", "type": {"list": {"fields": [
                        {"name": "description", "type": {"prompt": ["image"]}, "wire": "required"}
                    ]}}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();

        let gone = BTreeSet::new();
        macro_rules! make_call {
            ($fields:expr) => {
                Call {
                    name: "shot",
                    tool: "minimax-h3/generate",
                    package: "_/minimax-h3",
                    title: "MiniMax H3",
                    callable: &callable,
                    fields: $fields,
                    reserved: &[],
                    doc: &doc,
                    own: None,
                    lock: &lock,
                    stand: &stand,
                    gone: &gone,
                    pickup: None,
                    inline: &[],
                    enhanced: None,
                }
            };
        }

        // 1. Single `<edit:hero>` + plain `<sword>`: wire text is bare `<hero>`, edit and plain both keep their original files; roles `"edit"` and `"reference"`
        let fields_single: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Repaint <edit:hero> holding <sword>"
        }))
        .unwrap();
        let bound = bind(&make_call!(&fields_single)).unwrap();
        assert_eq!(bound.payload["prompt"]["text"], json!("Repaint <hero> holding <sword>"));
        let refs = bound.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0]["key"], json!("hero"));
        assert_eq!(refs[0]["role"], json!("edit"));
        assert_eq!(refs[0]["file"], json!(hero_orig));
        assert_eq!(refs[1]["key"], json!("sword"));
        assert_eq!(refs[1]["role"], json!("reference"));
        assert_eq!(refs[1]["file"], json!(prop_orig));

        // 2. Mixed `<hero>` first then `<edit:hero>` in the same prompt: upgrades role to `"edit"` with original `hero_orig`
        let fields_mixed: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Reference <hero> then modify <edit:hero> in place"
        }))
        .unwrap();
        let bound_mixed = bind(&make_call!(&fields_mixed)).unwrap();
        assert_eq!(bound_mixed.payload["prompt"]["text"], json!("Reference <hero> then modify <hero> in place"));
        let refs_mixed = bound_mixed.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs_mixed.len(), 1);
        assert_eq!(refs_mixed[0]["key"], json!("hero"));
        assert_eq!(refs_mixed[0]["role"], json!("edit"));
        assert_eq!(refs_mixed[0]["file"], json!(hero_orig));

        // 3. Repeating the SAME canonical edit target across prompt fields is allowed
        let fields_dup: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Edit <edit:hero>",
            "sections": [{"description": "Keep editing <EDIT:hero> with <sword>"}]
        }))
        .unwrap();
        let bound_dup = bind(&make_call!(&fields_dup)).unwrap();
        assert_eq!(bound_dup.payload["sections"][0]["description"]["references"][0]["role"], json!("edit"));
        assert_eq!(bound_dup.payload["sections"][0]["description"]["references"][0]["file"], json!(hero_orig));

        // 4. Two DISTINCT edit targets (even across prompt fields) are refused with `multiple_edit_targets`
        let fields_two: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Edit <edit:hero>",
            "sections": [{"description": "And also <edit:sword>"}]
        }))
        .unwrap();
        let err_two = bind(&make_call!(&fields_two)).unwrap_err();
        assert_eq!(err_two.kind, Kind::Validation);
        assert_eq!(err_two.code, "multiple_edit_targets");

        // 5. Malformed `<edit:>` is refused with `malformed_edit_mention`
        let fields_malformed: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Broken <edit:> mention"
        }))
        .unwrap();
        let err_malformed = bind(&make_call!(&fields_malformed)).unwrap_err();
        assert_eq!(err_malformed.kind, Kind::Validation);
        assert_eq!(err_malformed.code, "malformed_edit_mention");

        // 6. `<edit:style>` targeting a text box is refused with `edit_text_unsupported`
        let fields_text: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Try editing <edit:style>"
        }))
        .unwrap();
        let err_text = bind(&make_call!(&fields_text)).unwrap_err();
        assert_eq!(err_text.kind, Kind::Validation);
        assert_eq!(err_text.code, "edit_text_unsupported");

        // 8. `foreseen` mode emits bare canonical key and `"role": "edit"` for unmade edit targets (including cross-field)
        let fields_foreseen: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Show <unmade> with <sword>",
            "sections": [{"description": "Edit <edit:unmade> closely"}]
        }))
        .unwrap();
        let payload_foreseen = foreseen(&make_call!(&fields_foreseen));
        let refs_foreseen_sum = payload_foreseen["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs_foreseen_sum[0]["key"], json!("unmade"));
        assert_eq!(refs_foreseen_sum[0]["role"], json!("edit"));
        assert_eq!(refs_foreseen_sum[1]["key"], json!("sword"));
        assert_eq!(refs_foreseen_sum[1]["role"], json!("reference"));
        let refs_foreseen_beat = payload_foreseen["sections"][0]["description"]["references"].as_array().unwrap();
        assert_eq!(refs_foreseen_beat[0]["key"], json!("unmade"));
        assert_eq!(refs_foreseen_beat[0]["role"], json!("edit"));

        // 9. Cross-field mixed `<hero>` in field 1 + `<edit:hero>` in field 2: BOTH fields receive intact `hero_orig` and `"role": "edit"`,
        //    while non-edited `<sword>` keeps its original and `"role": "reference"`
        let fields_cross: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Show <hero> holding <sword>",
            "sections": [{"description": "Modify <edit:hero> in place"}]
        }))
        .unwrap();
        let bound_cross = bind(&make_call!(&fields_cross)).unwrap();
        let sum_refs = bound_cross.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(sum_refs[0]["key"], json!("hero"));
        assert_eq!(sum_refs[0]["role"], json!("edit"));
        assert_eq!(sum_refs[0]["file"], json!(hero_orig));
        assert_eq!(sum_refs[1]["key"], json!("sword"));
        assert_eq!(sum_refs[1]["role"], json!("reference"));
        assert_eq!(sum_refs[1]["file"], json!(prop_orig));
        let beat_refs = bound_cross.payload["sections"][0]["description"]["references"].as_array().unwrap();
        assert_eq!(beat_refs[0]["key"], json!("hero"));
        assert_eq!(beat_refs[0]["role"], json!("edit"));
        assert_eq!(beat_refs[0]["file"], json!(hero_orig));
    }

    #[test]
    fn asset_description_forwarded_in_prompt_references_and_media_slots() {
        let dir = tempfile::tempdir().unwrap();
        let hero_sha = format!("sha256:{}", "a".repeat(64));
        let plain_sha = format!("sha256:{}", "b".repeat(64));
        let mut lock = Lock::default();
        for (name, sha) in [("hero", &hero_sha), ("plain", &plain_sha)] {
            lock.files.insert(
                sha.clone(),
                folder::File {
                    sha256: sha.clone(),
                    path: format!("files/{}.png", sha.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
            lock.asset_mut(name, "image").versions.push(folder::Version {
                number: 1,
                files: Files::from([("image".to_owned(), sha.clone())]),
                ..Default::default()
            });
        }
        let mut written = Written::default();
        written.boxes.push(Boxed {
            id: "hero-id".into(),
            name: "hero".into(),
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("asset_type".into(), json!("character")),
                ("description".into(), json!("Tall red-haired ranger in a waxed canvas coat.")),
            ],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "plain-id".into(),
            name: "plain".into(),
            fields: vec![("node_kind".into(), json!("image"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "future-id".into(),
            name: "future".into(),
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("description".into(), json!("A glowing brass lantern.")),
            ],
            at: None,
        });
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let callable: Callable = serde_json::from_value(json!({
            "name": "minimax-h3/generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"},
                    {"name": "first_frame", "type": {"media": "image"}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let gone = BTreeSet::new();
        let fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<hero> stands beside <plain>",
            "first_frame": "<hero>"
        }))
        .unwrap();
        let call = Call {
            name: "shot",
            tool: "minimax-h3/generate",
            package: "minimax-h3",
            title: "MiniMax-H3",
            callable: &callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let bound = bind(&call).unwrap();
        let refs = bound.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0]["key"], json!("hero"));
        assert_eq!(refs[0]["description"], json!("Tall red-haired ranger in a waxed canvas coat."));
        assert_eq!(refs[1]["key"], json!("plain"));
        assert_eq!(refs[1]["description"], json!(""));
        assert_eq!(
            bound.payload["first_frame"]["description"],
            json!("Tall red-haired ranger in a waxed canvas coat.")
        );

        let fields_foreseen: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<future> lights the pier"
        }))
        .unwrap();
        let call_foreseen = Call { fields: &fields_foreseen, ..call };
        let payload_foreseen = foreseen(&call_foreseen);
        let refs_foreseen = payload_foreseen["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs_foreseen[0]["key"], json!("future"));
        assert_eq!(refs_foreseen[0]["description"], json!("A glowing brass lantern."));
    }

    #[test]
    fn retired_preserve_toggles_refuse_direct_runs_and_warn_on_saved_boxes() {
        let dir = tempfile::tempdir().unwrap();
        let lock = Lock::default();
        let mut written = Written::default();
        written.boxes.push(Boxed {
            id: "shot-id".into(),
            name: "shot".into(),
            fields: vec![("node_kind".into(), json!("image"))],
            at: None,
        });
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();

        let qwen_callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let ideo_callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "retired_fields": {
                "snapback": "The `snapback` option is retired; use `<edit:name>` in your prompt instead.",
                "diff_snapback": "The `diff_snapback` option is retired; use `<edit:name>` in your prompt instead."
            },
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();

        // 1. Direct `cozy run` (`own: None`) refuses `keep_unchanged` on `qwen-image-2` loudly!
        let qwen_fields: Map<String, Value> =
            serde_json::from_value(json!({"prompt": "a cat", "keep_unchanged": false})).unwrap();
        let direct_qwen = Call {
            name: "qwen-image-2/generate",
            tool: "qwen-image-2/generate",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable: &qwen_callable,
            fields: &qwen_fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let err_qwen = bind(&direct_qwen).unwrap_err();
        assert_eq!(err_qwen.kind, Kind::Usage);
        assert_eq!(err_qwen.code, "option_retired");
        assert!(err_qwen.message.contains("keep_unchanged"));
        assert!(!err_qwen.message.contains("Owner decision"));
        assert!(!err_qwen.message.contains("2026-"));

        // 2. Direct `cozy run` (`own: None`) refuses `snapback` and `diff_snapback` on `ideogram-4-6`!
        for retired in ["snapback", "diff_snapback"] {
            let ideo_fields: Map<String, Value> =
                serde_json::from_value(json!({"prompt": "a dog", retired: true})).unwrap();
            let direct_ideo = Call {
                name: "ideogram-4-6/generate",
                tool: "ideogram-4-6/generate",
                package: "_/ideogram-4-6",
                title: "Ideogram 4.6",
                callable: &ideo_callable,
                fields: &ideo_fields,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            };
            let err_ideo = bind(&direct_ideo).unwrap_err();
            assert_eq!(err_ideo.kind, Kind::Usage);
            assert_eq!(err_ideo.code, "option_retired");
            assert!(err_ideo.message.contains(retired));
            assert!(!err_ideo.message.contains("Owner decision"));
            assert!(!err_ideo.message.contains("2026-"));
        }

        // 3. Existing saved box (`own: Some(0)`) strips stale `keep_unchanged` silently without
        //    blocking the render or alarming the user.
        let saved_box = Call { own: Some(0), ..direct_qwen };
        let bound_saved = bind(&saved_box).unwrap();
        assert!(!bound_saved.payload.contains_key("keep_unchanged"));
        assert!(bound_saved.warnings.is_empty(), "expected clean silent strip, got {:?}", bound_saved.warnings);

        // 4. Older published Hub manifests (e.g. `qwen-image-2@0.17.0`) still declare
        //    `keep_unchanged` with `default: true` in `request.fields`. The binder MUST still:
        //    - strip `keep_unchanged` on saved canvas boxes (`own: Some(0)`) in both `bind` and `foreseen`,
        //    - refuse explicit `keep_unchanged` on direct `cozy run` (`own: None`),
        //    - succeed cleanly on direct `cozy run` when caller did NOT pass `keep_unchanged`.
        let legacy_qwen_callable: Callable = serde_json::from_value(json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "optional"},
                    {"name": "keep_unchanged", "type": "bool", "wire": "optional", "default": true}
                ]
            }
        }))
        .unwrap();
        let saved_legacy = Call {
            callable: &legacy_qwen_callable,
            own: Some(0),
            ..direct_qwen
        };
        let bound_legacy_saved = bind(&saved_legacy).unwrap();
        assert!(!bound_legacy_saved.payload.contains_key("keep_unchanged"));
        assert!(bound_legacy_saved.warnings.is_empty());
        assert!(!foreseen(&saved_legacy).contains_key("keep_unchanged"));

        let direct_legacy_explicit = Call {
            callable: &legacy_qwen_callable,
            own: None,
            ..direct_qwen
        };
        let err_legacy = bind(&direct_legacy_explicit).unwrap_err();
        assert_eq!(err_legacy.code, "option_retired");

        let clean_fields: Map<String, Value> =
            serde_json::from_value(json!({"prompt": "a cat"})).unwrap();
        let direct_legacy_clean = Call {
            callable: &legacy_qwen_callable,
            fields: &clean_fields,
            own: None,
            ..direct_qwen
        };
        let bound_clean = bind(&direct_legacy_clean).unwrap();
        assert!(!bound_clean.payload.contains_key("keep_unchanged"));

        // 5. Owner decision (2026-12-23): `transparent` on `qwen-image-2` refuses loudly on direct
        //    `cozy run` (`own: None`), strips cleanly on existing saved canvas boxes (`own: Some(0)`),
        //    and is hidden/stripped even when declared on an older published Hub manifest.
        let transparent_fields: Map<String, Value> =
            serde_json::from_value(json!({"prompt": "a cat", "transparent": true})).unwrap();
        let direct_transparent = Call {
            fields: &transparent_fields,
            own: None,
            ..direct_qwen
        };
        let err_transparent = bind(&direct_transparent).unwrap_err();
        assert_eq!(err_transparent.kind, Kind::Usage);
        assert_eq!(err_transparent.code, "option_retired");
        assert!(err_transparent.message.contains("transparent"));
        assert!(err_transparent.message.contains("birefnet"));
        assert!(!err_transparent.message.contains("Owner decision"));
        assert!(!err_transparent.message.contains("2026-"));

        let saved_transparent = Call { own: Some(0), ..direct_transparent };
        let bound_saved_transparent = bind(&saved_transparent).unwrap();
        assert!(!bound_saved_transparent.payload.contains_key("transparent"));
        assert!(bound_saved_transparent.warnings.is_empty());

        let legacy_transparent_callable: Callable = serde_json::from_value(json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "optional"},
                    {"name": "transparent", "type": "bool", "wire": "optional", "default": false}
                ]
            }
        }))
        .unwrap();
        let saved_legacy_transparent = Call {
            callable: &legacy_transparent_callable,
            own: Some(0),
            ..direct_transparent
        };
        let bound_legacy_transparent = bind(&saved_legacy_transparent).unwrap();
        assert!(!bound_legacy_transparent.payload.contains_key("transparent"));
        assert!(bound_legacy_transparent.warnings.is_empty());
        assert!(!foreseen(&saved_legacy_transparent).contains_key("transparent"));

        let direct_legacy_transparent = Call {
            callable: &legacy_transparent_callable,
            own: None,
            ..direct_transparent
        };
        assert_eq!(bind(&direct_legacy_transparent).unwrap_err().code, "option_retired");

        let direct_legacy_transparent_clean = Call {
            callable: &legacy_transparent_callable,
            fields: &clean_fields,
            own: None,
            ..direct_qwen
        };
        let bound_transparent_clean = bind(&direct_legacy_transparent_clean).unwrap();
        assert!(!bound_transparent_clean.payload.contains_key("transparent"));
    }

    #[test]
    fn slot_mention_binding_validation_and_prompt_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let sha = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (opening_orig, opening_clean) = (sha('1'), sha('2'));
        let (ending_orig, ending_clean) = (sha('3'), sha('4'));
        let (hero_orig, hero_clean) = (sha('5'), sha('6'));
        let raw_orig = sha('7');
        let clip_orig = sha('8');

        let mut lock = Lock::default();
        for (digest, ext, frames) in [
            (&opening_orig, "png", 0),
            (&opening_clean, "webp", 0),
            (&ending_orig, "png", 0),
            (&ending_clean, "webp", 0),
            (&hero_orig, "png", 0),
            (&hero_clean, "webp", 0),
            (&raw_orig, "png", 0),
            (&clip_orig, "mp4", 100),
        ] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.{ext}", digest.trim_start_matches("sha256:")),
                    frames,
                    fps: if frames > 0 { 24.0 } else { 0.0 },
                    here: true,
                    ..Default::default()
                },
            );
        }

        let mut written = Written::default();
        written.boxes.push(Boxed {
            id: "opening-id".into(),
            name: "opening".into(),
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("asset_type".into(), json!("character")),
                ("description".into(), json!("Opening cliff shot.")),
            ],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "ending-id".into(),
            name: "ending".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("prop"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "hero-id".into(),
            name: "hero".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "raw-id".into(),
            name: "raw".into(),
            fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "clip-id".into(),
            name: "clip".into(),
            fields: vec![("node_kind".into(), json!("video"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "style-id".into(),
            name: "style".into(),
            fields: vec![("text".into(), json!("cinematic 35mm"))],
            at: None,
        });
        written.boxes.push(Boxed {
            id: "unmade-id".into(),
            name: "unmade".into(),
            fields: vec![("node_kind".into(), json!("image"))],
            at: None,
        });

        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), opening_orig.clone()), ("cleaned".into(), opening_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), ending_orig.clone()), ("cleaned".into(), ending_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hero_orig.clone()), ("cleaned".into(), hero_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), raw_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("video".into(), clip_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing { state: AssetState::Words, files: Some(Files::new()), inputs: None, reads: vec![], ..Default::default() },
            Standing { state: AssetState::Missing, files: None, inputs: None, reads: vec![], ..Default::default() },
        ];

        let h3_callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image", "video", "audio"]}, "wire": "optional"},
                    {"name": "sections", "type": {"list": {"fields": [
                        {"name": "description", "type": {"prompt": ["image", "video", "audio"]}, "wire": "optional"}
                    ]}}, "wire": "optional"},
                    {"name": "first_frame", "type": {"union": ["null", {"asset": "image"}]}, "wire": "optional"},
                    {"name": "last_frame", "type": {"union": ["null", {"asset": "image"}]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();

        let gone = BTreeSet::new();
        macro_rules! h3_call {
            ($fields:expr) => {
                Call {
                    name: "shot",
                    tool: "minimax-h3/generate",
                    package: "_/minimax-h3",
                    title: "MiniMax H3",
                    callable: &h3_callable,
                    fields: $fields,
                    reserved: &[],
                    doc: &doc,
                    own: None,
                    lock: &lock,
                    stand: &stand,
                    gone: &gone,
                    pickup: None,
                    inline: &[],
                    enhanced: None,
                }
            };
        }

        // 1. `<first-frame:opening>` and `<last-frame:ending>` bind directly to slots with full original images,
        //    strip cleanly from prompt text, and emit ZERO prompt references (clean FL2VA mode).
        let fields_fl2va: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening> <last-frame:ending> The camera glides smoothly forward."
        }))
        .unwrap();
        let bound = bind(&h3_call!(&fields_fl2va)).unwrap();
        assert_eq!(bound.payload["first_frame"], json!(opening_orig));
        assert_eq!(bound.payload["last_frame"], json!(ending_orig));
        assert_eq!(bound.payload["prompt"]["text"], json!("The camera glides smoothly forward."));
        assert_eq!(bound.payload["prompt"]["references"], json!([]));
        assert_eq!(judged(&h3_call!(&fields_fl2va)), (vec![], vec![]));
        for (first, last) in [("FirstFrame", "LastFrame"), ("first_frame", "LAST_FRAME")] {
            let mut aliases = fields_fl2va.clone();
            aliases.insert("prompt".into(), json!(format!("<{first}:opening> <{last}:ending> The camera glides smoothly forward.")));
            assert_eq!(bind(&h3_call!(&aliases)).unwrap().payload, bound.payload);
        }

        // 2. Mixed `<first-frame:opening>` + plain `<hero>` + `<last-frame:ending>`:
        //    keyframes and plain `<hero>` keep their original files.
        let fields_mixed: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening>\n<hero> walks toward the cliff.\n<last-frame:ending>"
        }))
        .unwrap();
        let bound_mixed = bind(&h3_call!(&fields_mixed)).unwrap();
        assert_eq!(bound_mixed.payload["first_frame"], json!(opening_orig));
        assert_eq!(bound_mixed.payload["last_frame"], json!(ending_orig));
        assert_eq!(bound_mixed.payload["prompt"]["text"], json!("<hero> walks toward the cliff."));
        let refs_mixed = bound_mixed.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs_mixed.len(), 1);
        assert_eq!(refs_mixed[0]["key"], json!("hero"));
        assert_eq!(refs_mixed[0]["file"], json!(hero_orig));

        // 4. Repeating the exact same canonical target across prompt fields (kebab + snake/upper) is idempotent.
        let fields_repeat: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening> Opening shot.",
            "sections": [{"description": "Keep starting from <FIRST_FRAME:opening> smoothly."}]
        }))
        .unwrap();
        let bound_repeat = bind(&h3_call!(&fields_repeat)).unwrap();
        assert_eq!(bound_repeat.payload["first_frame"], json!(opening_orig));
        assert_eq!(bound_repeat.payload["prompt"]["text"], json!("Opening shot."));
        assert_eq!(bound_repeat.payload["sections"][0]["description"]["text"], json!("Keep starting from smoothly."));

        // 5. Two distinct `<first-frame:...>` mentions fail loudly with `multiple_slot_targets`.
        let fields_dup: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening> Move forward.",
            "sections": [{"description": "<first-frame:ending> Keep going."}]
        }))
        .unwrap();
        let err_dup = bind(&h3_call!(&fields_dup)).unwrap_err();
        assert_eq!(err_dup.kind, Kind::Validation);
        assert_eq!(err_dup.code, "multiple_slot_targets");

        // 6. Conflicting explicit `first_frame` + `<first-frame:...>` fails loudly with `slot_conflict`;
        //    identical explicit `first_frame` + `<first-frame:...>` succeeds cleanly.
        let fields_conflict: Map<String, Value> = serde_json::from_value(json!({
            "first_frame": "<ending>",
            "prompt": "<first-frame:opening> Pan left."
        }))
        .unwrap();
        let err_conflict = bind(&h3_call!(&fields_conflict)).unwrap_err();
        assert_eq!(err_conflict.kind, Kind::Validation);
        assert_eq!(err_conflict.code, "slot_conflict");

        let fields_same_explicit: Map<String, Value> = serde_json::from_value(json!({
            "first_frame": "<opening>",
            "prompt": "<first-frame:opening> Pan left."
        }))
        .unwrap();
        let bound_same = bind(&h3_call!(&fields_same_explicit)).unwrap();
        assert_eq!(bound_same.payload["first_frame"], json!(opening_orig));
        assert_eq!(bound_same.payload["prompt"]["text"], json!("Pan left."));

        // 7. Undeclared slot fails loudly with `unknown_slot_mention` and reports in `unused`.
        let fields_unknown_slot: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<mask:opening> Pan left."
        }))
        .unwrap();
        let err_unknown = bind(&h3_call!(&fields_unknown_slot)).unwrap_err();
        assert_eq!(err_unknown.kind, Kind::Validation);
        assert_eq!(err_unknown.code, "unknown_slot_mention");
        assert!(err_unknown.message.contains("first_frame"));
        let (unused, broken) = judged(&h3_call!(&fields_unknown_slot));
        assert_eq!((unused.len(), broken.len()), (1, 1), "{broken:?}");

        // 8. Wrong media kind (video or text) for image slot fails loudly with `slot_kind_mismatch`.
        let fields_video_in_image: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:clip> Pan left."
        }))
        .unwrap();
        let err_vid = bind(&h3_call!(&fields_video_in_image)).unwrap_err();
        assert_eq!(err_vid.kind, Kind::Validation);
        assert_eq!(err_vid.code, "slot_kind_mismatch");
        let (unused, broken) = judged(&h3_call!(&fields_video_in_image));
        assert_eq!((unused.len(), broken.len()), (1, 1), "{broken:?}");

        let fields_text_in_image: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:style> Pan left."
        }))
        .unwrap();
        let err_txt = bind(&h3_call!(&fields_text_in_image)).unwrap_err();
        assert_eq!(err_txt.kind, Kind::Validation);
        assert_eq!(err_txt.code, "slot_kind_mismatch");

        // 9. Malformed `<first-frame:>` fails loudly with `malformed_slot_mention`.
        let fields_malformed: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Broken <first-frame:> tag."
        }))
        .unwrap();
        let err_malformed = bind(&h3_call!(&fields_malformed)).unwrap_err();
        assert_eq!(err_malformed.kind, Kind::Validation);
        assert_eq!(err_malformed.code, "malformed_slot_mention");

        // 10. Interface-driven generalization: required `plate` video slot on `minimax-h3/edit` binds `<plate:clip:0-24>`
        //     directly into `payload["plate"]`, records `/plate` in `cut_slots`, and satisfies `Wire::Required`.
        let edit_callable: Callable = serde_json::from_value(json!({
            "name": "edit",
            "request": {
                "fields": [
                    {"name": "plate", "type": {"asset": "video"}, "wire": "required"},
                    {"name": "prompt", "type": {"prompt": ["image", "video", "audio"]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let fields_plate: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<plate:clip:0-24> Turn daylight into neon rain."
        }))
        .unwrap();
        let edit_call = Call {
            tool: "minimax-h3/edit",
            callable: &edit_callable,
            fields: &fields_plate,
            ..h3_call!(&fields_plate)
        };
        let bound_plate = bind(&edit_call).unwrap();
        assert_eq!(bound_plate.payload["plate"], json!("cut:0"));
        assert_eq!(bound_plate.cut_slots, vec!["/plate".to_owned()]);
        assert_eq!(bound_plate.payload["prompt"]["text"], json!("Turn daylight into neon rain."));

        // The ordinary Edit spelling must agree with saved Plate prompts, including trims.
        let edited = |text: &str, field: Option<&str>| {
            let mut fields = Map::from_iter([("prompt".to_owned(), json!(text))]);
            if let Some(plate) = field {
                fields.insert("plate".into(), json!(plate));
            }
            bind(&Call { fields: &fields, ..edit_call })
        };
        let alias = edited("<Edit:clip:0-24> Turn daylight into neon rain.", None).unwrap();
        assert_eq!(alias.payload, bound_plate.payload);
        assert_eq!(alias.cuts, bound_plate.cuts);
        assert_eq!(alias.cut_slots, bound_plate.cut_slots);
        for text in ["<edit:clip> Swap her in <edit:hero>.", "<edit:hero> Swap her in <edit:clip>."] {
            assert_eq!(edited(text, None).unwrap_err().code, "multiple_edit_targets");
        }
        assert_eq!(edited("<Edit:clip> Change the light.", Some("<clip:0-24>")).unwrap_err().code, "slot_conflict");
        let missing = edited("Change the light.", None).unwrap_err();
        assert_eq!(missing.code, "tool_input_missing");
        assert!(serde_json::to_string(&missing).unwrap().contains("<Edit:Video1>"));
        let both = edited("<Edit:clip> Keep the camera of <clip>.", Some("<clip>")).unwrap();
        assert_eq!(both.payload["plate"], json!(clip_orig));
        // Its model gets the video that's edited once, wherever the words name it again. Another part of it is another video.
        let told = |bound: &Bound| (bound.payload["prompt"]["text"].as_str().unwrap().to_owned(), bound.payload["prompt"]["references"].as_array().map_or(0, Vec::len));
        assert_eq!(told(&both), ("Keep the camera of the guide video.".to_owned(), 0));
        for (text, field) in [("In <clip> it rains. <Edit:clip>", None), ("In <clip> it rains.", Some("<clip>")), ("In <Clip> it rains.", Some("<clip>"))] {
            assert_eq!(told(&edited(text, field).unwrap()), ("In the guide video it rains.".to_owned(), 0), "{text}");
        }
        assert_eq!(told(&edited("<Edit:clip> The light of <clip:0-24>.", None).unwrap()).1, 1);
        let same_video = Map::from_iter([("prompt".to_owned(), json!("<Edit:clip> Change the light."))]);
        let generated = bind(&h3_call!(&same_video)).unwrap();
        assert!(!generated.payload.contains_key("plate"));
        assert_eq!(generated.payload["prompt"]["references"][0]["role"], "edit");

        // 11. `Type::Media` slot binds full media object with description, and `foreseen` fills unmade slot placeholders.
        let media_callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"},
                    {"name": "first_frame", "type": {"media": "image"}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let fields_media: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening> Slowly pull back."
        }))
        .unwrap();
        let bound_media = bind(&Call { callable: &media_callable, fields: &fields_media, ..h3_call!(&fields_media) }).unwrap();
        assert_eq!(bound_media.payload["first_frame"]["file"], json!(opening_orig));
        assert_eq!(bound_media.payload["first_frame"]["description"], json!("Opening cliff shot."));

        let fields_foreseen: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:unmade> Slowly pull back."
        }))
        .unwrap();
        let foreseen_payload = foreseen(&h3_call!(&fields_foreseen));
        assert_eq!(foreseen_payload["first_frame"], json!(""));
        assert_eq!(foreseen_payload["prompt"]["text"], json!("Slowly pull back."));

        // 12. `edit_frame` passes through cleanly without unknown-input warnings and rejects invalid frames.
        let fields_outpaint: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<edit:opening> Extend the cliffside into a widescreen panorama.",
            "edit_frame": { "x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0 }
        }))
        .unwrap();
        let bound_outpaint = bind(&h3_call!(&fields_outpaint)).unwrap();
        assert_eq!(
            bound_outpaint.payload["edit_frame"],
            json!({ "x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0 })
        );
        assert!(
            bound_outpaint.warnings.iter().all(|w| !w.contains("edit_frame")),
            "edit_frame must not emit an unknown-input warning: {:?}",
            bound_outpaint.warnings
        );

        let fields_bad_frame: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<edit:opening> Bad frame.",
            "edit_frame": { "x": 1.5, "y": 0.0, "w": 1.0, "h": 1.0 }
        }))
        .unwrap();
        let err_bad_frame = bind(&h3_call!(&fields_bad_frame)).unwrap_err();
        assert_eq!(err_bad_frame.kind, Kind::Validation);
        assert_eq!(err_bad_frame.code, "invalid_edit_frame");
    }

    #[test]
    fn enhanced_prompt_always_runs_over_original_and_falls_back_when_blank() {
        let dir = tempfile::tempdir().unwrap();
        let sha = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (hero_orig, hero_clean) = (sha('1'), sha('2'));
        let raw_orig = sha('3');
        let mut lock = Lock::default();
        for (digest, ext) in [(&hero_orig, "png"), (&hero_clean, "webp"), (&raw_orig, "png")] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.{ext}", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }

        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
                    at: None,
                },
                Boxed {
                    id: "raw-id".into(),
                    name: "raw".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hero_orig.clone()), ("cleaned".into(), hero_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), raw_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
        ];

        // 1. Model with `negative_prompt` and edit support (e.g., Fibo 2): both positive and negative override Original.
        let cfg_edit_callable: Callable = serde_json::from_value(json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"},
                    {"name": "negative_prompt", "type": {"union": ["null", "str"]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "original prompt with <hero>",
            "negative_prompt": "original manual negative"
        }))
        .unwrap();
        let gone = BTreeSet::new();
        let enhanced_full = EnhancedPrompt {
            prompt: Some("score_9, <edit:hero>, <raw> under moonlight".into()),
            negative_prompt: Some("score_4, blurry, watermark".into()),
            ..Default::default()
        };
        let call = Call {
            name: "shot",
            tool: "fibo-2/image",
            package: "_/fibo-2",
            title: "Fibo 2",
            callable: &cfg_edit_callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(2),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&enhanced_full),
        };
        let bound = bind(&call).unwrap();
        assert_eq!(bound.payload["prompt"]["text"], json!("score_9, <hero>, <raw> under moonlight"));
        assert_eq!(bound.payload["negative_prompt"], json!("score_4, blurry, watermark"));
        // Under cl-1386 (#4784, 61314bcad), Original owns all media attachments and edit roles:
        // Enhanced supplies the rendered text without adding `<raw>` or promoting `<hero>` to `edit`.
        let refs = bound.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0]["key"], json!("hero"));
        assert_eq!(refs[0]["role"], json!("reference"));
        assert_eq!(refs[0]["file"], json!(hero_orig));
        assert!(!refs.iter().any(|r| r["key"] == json!("raw")));
        // `foreseen` also uses the active enhanced prompt + negative_prompt.
        let prev = foreseen(&call);
        assert_eq!(prev["prompt"]["text"], json!("score_9, <hero>, <raw> under moonlight"));
        assert_eq!(prev["negative_prompt"], json!("score_4, blurry, watermark"));

        // 2. Blank/whitespace enhanced falls back cleanly to Original prompt and manual negative_prompt.
        let enhanced_blank = EnhancedPrompt {
            prompt: Some("   ".into()),
            negative_prompt: None,
            ..Default::default()
        };
        let call_blank = Call { enhanced: Some(&enhanced_blank), ..call };
        let bound_blank = bind(&call_blank).unwrap();
        assert_eq!(bound_blank.payload["prompt"]["text"], json!("original prompt with <hero>"));
        assert_eq!(bound_blank.payload["negative_prompt"], json!("original manual negative"));

        // 3. Model WITHOUT `negative_prompt` (e.g., FLUX / Qwen): overrides positive cleanly and omits negative_prompt.
        let flux_callable: Callable = serde_json::from_value(json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"}
                ]
            }
        }))
        .unwrap();
        let flux_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "original prompt with <hero>"
        }))
        .unwrap();
        let enhanced_no_refs = EnhancedPrompt {
            prompt: Some("Portrait of the woman from image 1 in soft golden hour light".into()),
            negative_prompt: Some("ignored negative".into()),
            ..Default::default()
        };
        let flux_call = Call {
            tool: "flux-2/image",
            package: "_/flux-2",
            title: "FLUX.2",
            callable: &flux_callable,
            fields: &flux_fields,
            enhanced: Some(&enhanced_no_refs),
            ..call
        };
        let bound_flux = bind(&flux_call).unwrap();
        assert_eq!(
            bound_flux.payload["prompt"]["text"],
            json!("Portrait of the woman from image 1 in soft golden hour light")
        );
        assert!(!bound_flux.payload.contains_key("negative_prompt"));
        // Original's `<hero>` image reference is ALWAYS carried forward even when Enhanced has zero
        // `<...>` brackets, so `<hero>` stays attached.
        let flux_refs = bound_flux.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(flux_refs.len(), 1);
        assert_eq!(flux_refs[0]["key"], json!("hero"));
        assert_eq!(flux_refs[0]["role"], json!("reference"));
        assert_eq!(flux_refs[0]["file"], json!(hero_orig));
        assert!(bound_flux.warnings.is_empty());

        // When NEITHER Original nor Enhanced references any image, no references are attached.
        let flux_plain_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "a quiet alpine valley at dawn"
        }))
        .unwrap();
        let flux_plain_call = Call {
            fields: &flux_plain_fields,
            ..flux_call
        };
        let bound_flux_plain = bind(&flux_plain_call).unwrap();
        assert_eq!(bound_flux_plain.payload["prompt"]["references"], json!([]));

        // 4. Plain `Type::Str` primary prompt tool (e.g., Kandinsky-6) also honors enhanced positive + negative.
        let str_callable: Callable = serde_json::from_value(json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "prompt", "type": "str", "wire": "required"},
                    {"name": "negative_prompt", "type": "str", "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let str_fields: Map<String, Value> = serde_json::from_value(json!({ "prompt": "orig" })).unwrap();
        let str_enh = EnhancedPrompt {
            prompt: Some("Enhanced prose".into()),
            negative_prompt: Some("blurry".into()),
            ..Default::default()
        };
        let str_call = Call {
            tool: "kandinsky-6/generate",
            package: "_/kandinsky-6",
            title: "Kandinsky 6",
            callable: &str_callable,
            fields: &str_fields,
            enhanced: Some(&str_enh),
            ..call
        };
        let bound_str = bind(&str_call).unwrap();
        assert_eq!(bound_str.payload["prompt"], json!("Enhanced prose"));
        assert_eq!(bound_str.payload["negative_prompt"], json!("blurry"));
    }

    #[test]
    fn enhanced_prompt_without_brackets_preserves_original_image_edit_and_slot_bindings() {
        let dir = tempfile::tempdir().unwrap();
        let sha = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (alice_orig, alice_clean) = (sha('a'), sha('b'));
        let (scene_orig, scene_clean) = (sha('c'), sha('d'));
        let opening_orig = sha('e');
        let prop_orig = sha('f');
        let mut lock = Lock::default();
        for (digest, ext) in [
            (&alice_orig, "png"),
            (&alice_clean, "webp"),
            (&scene_orig, "png"),
            (&scene_clean, "webp"),
            (&opening_orig, "png"),
            (&prop_orig, "png"),
        ] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.{ext}", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }

        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "alice-id".into(),
                    name: "alice".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("character")),
                        ("description".into(), json!("Woman with auburn hair in a navy beret.")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "scene-id".into(),
                    name: "scene".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("environment")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "opening-id".into(),
                    name: "opening".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("environment")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "prop-id".into(),
                    name: "prop".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("prop")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "notes-id".into(),
                    name: "notes".into(),
                    fields: vec![("text".into(), json!("warm 35mm film grain"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), alice_orig.clone()), ("cleaned".into(), alice_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), scene_orig.clone()), ("cleaned".into(), scene_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), opening_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), prop_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
            Standing::default(),
        ];

        let callable: Callable = serde_json::from_value(json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "wire": "required"},
                    {"name": "first_frame", "type": {"union": ["null", {"asset": "image"}]}, "wire": "optional"}
                ]
            }
        }))
        .unwrap();
        let fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:opening> Place <alice> inside <edit:scene> using <notes>"
        }))
        .unwrap();
        let gone = BTreeSet::new();
        // Enhanced prompt uses natural positional prose with ZERO `<...>` brackets for Original refs,
        // and even references an extra `<prop>` directly.
        let enhanced = EnhancedPrompt {
            prompt: Some("Keep the lighting of Image 1 while placing the woman from Image 2 beside <prop>.".into()),
            negative_prompt: None,
            ..Default::default()
        };
        let call = Call {
            name: "shot",
            tool: "ideogram-4-6/image",
            package: "_/ideogram-4-6",
            title: "Ideogram 4.6",
            callable: &callable,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(5),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&enhanced),
        };
        let bound = bind(&call).unwrap();
        // 1. Enhanced text stays clean (no `<alice>` or `<edit:scene>` leaked into text).
        assert_eq!(
            bound.payload["prompt"]["text"],
            json!("Keep the lighting of Image 1 while placing the woman from Image 2 beside <prop>.")
        );
        // 2. Original's `<first-frame:opening>` slot is still bound!
        assert_eq!(bound.payload["first_frame"], json!(opening_orig));
        // 3. Under xs-253 (`promote_edit_to_front`) + cl-1386 (#4784, 61314bcad), `<edit:scene>`
        //    is promoted to slot 0 (`role == "edit"`), followed by Original's `<alice>`, while
        //    Enhanced's extra `<prop>` does NOT invent an attachment and `<notes>` stays a text box.
        let refs = bound.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0]["key"], json!("scene"));
        assert_eq!(refs[0]["role"], json!("edit"));
        assert_eq!(refs[0]["file"], json!(scene_orig));
        assert_eq!(refs[1]["key"], json!("alice"));
        assert_eq!(refs[1]["role"], json!("reference"));
        assert_eq!(refs[1]["file"], json!(alice_orig));
        assert!(!refs.iter().any(|r| r["file"] == json!(prop_orig)));
        // 6. `foreseen` carries Original refs + slot bindings identically.
        let prev = foreseen(&call);
        assert_eq!(prev["first_frame"], json!(opening_orig));
        assert_eq!(prev["prompt"]["references"].as_array().unwrap().len(), 2);

        // 7. Native-bracket model (e.g. MiniMax-H3) mentioning `<alice>` & `<edit:scene>` in BOTH
        //    Original and Enhanced never duplicates references or triggers `multiple_edit_targets`.
        let enhanced_native = EnhancedPrompt {
            prompt: Some("subject_definitions:\n<alice>: woman\n<edit:scene>: cafe".into()),
            negative_prompt: None,
            ..Default::default()
        };
        let native_call = Call {
            enhanced: Some(&enhanced_native),
            ..call
        };
        let bound_native = bind(&native_call).unwrap();
        let native_refs = bound_native.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(native_refs.len(), 2);
        assert_eq!(native_refs[0]["key"], json!("scene"));
        assert_eq!(native_refs[0]["role"], json!("edit"));
        assert_eq!(native_refs[1]["key"], json!("alice"));

        // 8. Text box in Original wrapping media/edit/slot mentions (`<cast>` -> `"<first-frame:opening> <alice> in <edit:scene>"`)
        //    is expanded cycle-safely when Enhanced has zero `<...>` brackets so nested refs stay bound.
        let cast_written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "alice-id".into(),
                    name: "alice".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
                    at: None,
                },
                Boxed {
                    id: "scene-id".into(),
                    name: "scene".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("environment"))],
                    at: None,
                },
                Boxed {
                    id: "opening-id".into(),
                    name: "opening".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("environment"))],
                    at: None,
                },
                Boxed {
                    id: "cast-id".into(),
                    name: "cast".into(),
                    fields: vec![("text".into(), json!("<first-frame:opening> <alice> inside <edit:scene>"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let cast_doc = Doc::of(&Folder::at(dir.path()), &cast_written, &lock).unwrap();
        let cast_stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), alice_orig.clone()), ("cleaned".into(), alice_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), scene_orig.clone()), ("cleaned".into(), scene_clean.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), opening_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
            Standing::default(),
        ];
        let cast_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<cast> in golden hour light"
        }))
        .unwrap();
        let cast_enh = EnhancedPrompt {
            prompt: Some("Golden hour edit of Image 1 placing the woman from Image 2 near the window.".into()),
            negative_prompt: None,
            ..Default::default()
        };
        let cast_call = Call {
            doc: &cast_doc,
            own: Some(4),
            stand: &cast_stand,
            fields: &cast_fields,
            enhanced: Some(&cast_enh),
            ..call
        };
        let bound_cast = bind(&cast_call).unwrap();
        assert_eq!(bound_cast.payload["first_frame"], json!(opening_orig));
        let cast_refs = bound_cast.payload["prompt"]["references"].as_array().unwrap();
        assert_eq!(cast_refs.len(), 2);
        assert_eq!(cast_refs[0]["key"], json!("scene"));
        assert_eq!(cast_refs[0]["role"], json!("edit"));
        assert_eq!(cast_refs[0]["file"], json!(scene_orig));
        assert_eq!(cast_refs[1]["key"], json!("alice"));
        assert_eq!(cast_refs[1]["role"], json!("reference"));
        assert_eq!(cast_refs[1]["file"], json!(alice_orig));
    }

    #[test]
    fn qwen_image_2_reserved_image_tags_bind_enhanced_prompt_without_input_missing() {
        let dir = tempfile::tempdir().unwrap();
        let sha = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let (alice_orig, alice_clean, scene_orig) = (sha('a'), sha('b'), sha('c'));
        let mut lock = Lock::default();
        for (digest, ext) in [
            (&alice_orig, "png"),
            (&alice_clean, "webp"),
            (&scene_orig, "png"),
        ] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.{ext}", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }

        // Pull reserved tags directly from the embedded `qwen-image-2` builtin manifest.
        let qwen_builtin = api::builtins::find("qwen-image-2").expect("qwen-image-2 builtin");
        let qwen_iface = qwen_builtin.interface();
        let image_callable = qwen_iface
            .callables
            .iter()
            .find(|c| c.name == "image")
            .expect("qwen-image-2/image callable");
        let reserved = image_callable
            .tool
            .as_ref()
            .expect("image tool decl")
            .reserved
            .clone();
        for idx in 1..=10 {
            let tag = format!("image{idx}");
            assert!(
                reserved.iter().any(|r| r == &tag),
                "qwen-image-2/image must reserve `{tag}`"
            );
        }
        let upscale_callable = qwen_iface
            .callables
            .iter()
            .find(|c| c.name == "upscale")
            .expect("qwen-image-2/upscale callable");
        assert_eq!(
            upscale_callable
                .tool
                .as_ref()
                .expect("upscale tool decl")
                .reserved,
            reserved
        );

        let enhanced_text = "Place the woman from <image2> inside <image1>, matching the warm lighting and keeping <image1>'s background fixed.";
        lock.reserved
            .insert("qwen-image-2/image".into(), reserved.clone());
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "alice-id".into(),
                    name: "alice".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("character")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "scene-id".into(),
                    name: "scene".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("environment")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("qwen-image-2/image")),
                        (
                            "prompt".into(),
                            json!("Place <alice> inside <edit:scene>"),
                        ),
                        (
                            "enhanced".into(),
                            json!({
                                "qwen-image-2/image": {
                                    "prompt": enhanced_text
                                }
                            }),
                        ),
                    ],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        // With `qwen-image-2`'s reserved tags, `<image1>` / `<image2>` are never flagged as missing boxes.
        assert_eq!(doc.missing_inputs(2, &reserved, &lock), None);

        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([
                    ("image".into(), alice_orig.clone()),
                    ("cleaned".into(), alice_clean.clone()),
                ])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), scene_orig.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
        ];
        let fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Place <alice> inside <edit:scene>"
        }))
        .unwrap();
        let gone = BTreeSet::new();
        let enhanced = EnhancedPrompt {
            prompt: Some(enhanced_text.into()),
            negative_prompt: None,
            ..Default::default()
        };
        let call = Call {
            name: "shot",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable: image_callable,
            fields: &fields,
            reserved: &reserved,
            doc: &doc,
            own: Some(2),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&enhanced),
        };
        let bound = bind(&call)
            .expect("qwen-image-2 enhanced prompt with <image1>/<image2> must bind cleanly");
        assert_eq!(bound.payload["prompt"]["text"], json!(enhanced_text));
        // Under xs-253 (`promote_edit_to_front`), `<edit:scene>` is promoted to slot 0 (`<image1>`)
        // and `<alice>` is slot 1 (`<image2>`).
        let refs = bound.payload["prompt"]["references"]
            .as_array()
            .unwrap();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0]["key"], json!("scene"));
        assert_eq!(refs[0]["role"], json!("edit"));
        assert_eq!(refs[0]["file"], json!(scene_orig));
        assert_eq!(refs[1]["key"], json!("alice"));
        assert_eq!(refs[1]["role"], json!("reference"));
        assert_eq!(refs[1]["file"], json!(alice_orig));
    }

    #[test]
    fn sdxl_refuses_instruction_edit_while_allowing_references_img2img_and_inpaint() {
        let dir = tempfile::tempdir().unwrap();
        let hero_sha = format!("sha256:{}", "1".repeat(64));
        let mask_sha = format!("sha256:{}", "2".repeat(64));
        let mut lock = Lock::default();
        for digest in [&hero_sha, &mask_sha] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.png", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "mask-id".into(),
                    name: "mask".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), hero_sha.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), mask_sha.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
        ];
        let sdxl_interface = api::interface::Interface::parse(&json!({
            "format": "cozy.package/1",
            "package": "_/sdxl",
            "release": "0.1.0",
            "functions": [{
                "name": "image",
                "supports_edit": false,
                "request": {
                    "fields": [
                        {"name": "prompt", "type": {"prompt": {"kinds": ["image"], "labels": [{"as": "{description}"}]}}},
                        {"name": "image", "type": {"union": ["null", {"asset": "image"}]}, "wire": "optional"},
                        {"name": "control", "type": {"union": ["null", {"list": {"fields": [
                            {"name": "image", "type": {"asset": "image"}},
                            {"name": "kind", "type": "str"},
                            {"name": "strength", "type": "float"}
                        ]}}]}, "wire": "optional"}
                    ]
                },
                "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
            }]
        }))
        .expect("synthetic sdxl interface");
        let sdxl_callable = &sdxl_interface.callables[0];
        let gone = BTreeSet::new();

        // 1. `<edit:hero>` on SDXL is refused cleanly with `edit_unsupported`.
        let edit_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Change <edit:hero>'s jacket to crimson leather"
        }))
        .unwrap();
        for (tool, package) in [("sdxl/image", "_/sdxl"), ("sdxl/generate", "sdxl")] {
            let err = bind(&Call {
                name: "shot",
                tool,
                package,
                title: "SDXL",
                callable: sdxl_callable,
                fields: &edit_fields,
                reserved: &[],
                doc: &doc,
                own: Some(2),
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            })
            .unwrap_err();
            assert_eq!(err.kind, Kind::Validation);
            assert_eq!(err.code, "edit_unsupported");
            assert!(err.message.contains("does not support instruction-based image editing"));
            let remedy = err.remedy.as_deref().unwrap_or_default();
            assert!(remedy.contains("Qwen-Image 2.1"));
            assert!(remedy.contains("FLUX.3 Klein"));
        }

        // 1b. Multiple `<edit:...>` mentions on SDXL still report `edit_unsupported` first (not `multiple_edit_targets`).
        let multi_edit_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Combine <edit:hero> and <edit:mask>"
        }))
        .unwrap();
        let err_multi = bind(&Call {
            name: "shot",
            tool: "sdxl/image",
            package: "_/sdxl",
            title: "SDXL",
            callable: sdxl_callable,
            fields: &multi_edit_fields,
            reserved: &[],
            doc: &doc,
            own: Some(2),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!(err_multi.kind, Kind::Validation);
        assert_eq!(err_multi.code, "edit_unsupported");

        // 2. Plain `<hero>` references, explicit `image` img2img, and ControlNet `inpaint` still bind cleanly.
        let ref_and_inpaint_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Portrait styled like <hero> under golden hour light",
            "image": "<hero>",
            "control": [{"image": "<mask>", "kind": "inpaint", "strength": 1.0}]
        }))
        .unwrap();
        let bound = bind(&Call {
            name: "shot",
            tool: "sdxl/image",
            package: "_/sdxl",
            title: "SDXL",
            callable: sdxl_callable,
            fields: &ref_and_inpaint_fields,
            reserved: &[],
            doc: &doc,
            own: Some(2),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .expect("SDXL reference, img2img, and ControlNet inpaint must continue to bind cleanly");
        assert_eq!(bound.payload["image"], json!(hero_sha));
        assert_eq!(bound.payload["control"][0]["kind"], json!("inpaint"));
        assert_eq!(bound.payload["control"][0]["image"], json!(mask_sha));
        assert_eq!(bound.payload["prompt"]["references"][0]["role"], json!("reference"));
    }

    #[test]
    fn xs_253_single_path_mention_rendering_across_all_families() {
        let dir = tempfile::tempdir().unwrap();
        let mut lock = Lock::default();
        let mut stand = Vec::new();
        let mut boxes = Vec::new();
        for (idx, (name, desc)) in [
            ("hero.v1", Some("a red-haired knight in steel armor")),
            ("canvas.bg", Some("sunlit courtyard")),
            ("prop1", None),
            ("prop2", None),
            ("prop3", None),
        ]
        .iter()
        .enumerate()
        {
            let sha = format!("sha256:{}", format!("{:x}", idx + 1).repeat(64));
            lock.files.insert(
                sha.clone(),
                folder::File {
                    sha256: sha.clone(),
                    path: format!("files/{name}.png"),
                    here: true,
                    ..Default::default()
                },
            );
            let mut bfields = vec![("node_kind".into(), json!("image"))];
            if let Some(d) = desc {
                bfields.push(("description".into(), json!(d)));
            }
            boxes.push(Boxed {
                id: format!("id-{idx}"),
                name: (*name).into(),
                fields: bfields,
                at: None,
            });
            stand.push(Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), sha)])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            });
        }
        let doc = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes }, &lock).unwrap();
        let gone = BTreeSet::new();

        let bind_for = |pkg: &str, fn_name: &str, prompt_field: &str, extra: Value, enhanced: Option<EnhancedPrompt>| {
            let builtin = api::builtins::find(pkg).unwrap_or_else(|| panic!("builtin {pkg}"));
            let iface = builtin.interface();
            let callable = iface
                .callables
                .iter()
                .find(|c| c.name == fn_name)
                .unwrap_or_else(|| panic!("{pkg}/{fn_name} callable"));
            let fields: Map<String, Value> = extra.as_object().unwrap().clone();
            let bound = bind(&Call {
                name: "shot",
                tool: &format!("{pkg}/{fn_name}"),
                package: pkg,
                title: builtin.summary,
                callable,
                fields: &fields,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: enhanced.as_ref(),
            })
            .unwrap_or_else(|e| panic!("{pkg}/{fn_name} bind failed: {e}"));
            (
                bound.payload[prompt_field]["text"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                bound.payload[prompt_field]["references"]
                    .as_array()
                    .unwrap()
                    .clone(),
                bound.unused,
            )
        };

        // 1. Qwen-Image 2.1: `<image{n}>` + edit promoted to slot 0 (`<image1>`)!
        let (text, refs, _) = bind_for(
            "_/qwen-image-2",
            "image",
            "prompt",
            json!({ "prompt": "Place <hero.v1> inside <edit:canvas.bg>" }),
            None,
        );
        assert_eq!(text, "Place <image2> inside <image1>");
        assert_eq!(refs[0]["key"], json!("canvas_bg"));
        assert_eq!(refs[0]["role"], json!("edit"));
        assert_eq!(refs[1]["key"], json!("hero_v1"));

        // 2. FLUX.3 Klein: default `image {n}` vs layout `<ref_image_{i}>` via CEL `when` rules
        //    (render-time `prompt_upsampling` removed by xs-261 B7).
        let (text, _, _) = bind_for(
            "_/flux-3-klein",
            "image",
            "prompt",
            json!({ "prompt": "Move <hero.v1> into <edit:canvas.bg>" }),
            None,
        );
        assert_eq!(text, "Move image 2 into image 1");
        let (text, _, _) = bind_for(
            "_/flux-3-klein",
            "image",
            "prompt",
            json!({
                "prompt": "Move <hero.v1> into <edit:canvas.bg>",
                "regions": [{"prompt": "center", "box": [0.1, 0.1, 0.9, 0.9]}]
            }),
            None,
        );
        assert_eq!(text, "Move <ref_image_1> into <ref_image_0>");

        // 3. MiniMax-H3-Image & P-H3-Image: `<Picture {n}>`!
        for (pkg, func) in [("_/minimax-h3-image", "generate"), ("_/p-h3-image", "generate")] {
            let (text_p, refs_p, _) = bind_for(
                pkg,
                func,
                "prompt",
                json!({ "prompt": "Merge <hero.v1> into <edit:canvas.bg>" }),
                None,
            );
            assert_eq!(text_p, "Merge <Picture 2> into <Picture 1>", "{pkg}");
            assert_eq!(refs_p[0]["key"], json!("canvas_bg"));
        }

        // 4. Synthetic PromptSpec tests: `max` truncation + edit safety, 1-ref `.` -> ` `, and `{description}` + enhanced collapse!
        let try_synthetic = |spec_json: Value, extra: Value, enhanced: Option<EnhancedPrompt>| {
            let iface = api::interface::Interface::parse(&json!({
                "format": "cozy.package/1",
                "package": "acme/prompt-test",
                "release": "0.1.0",
                "functions": [{
                    "name": "image",
                    "request": {"fields": [{"name": "prompt", "type": {"prompt": spec_json}}]},
                    "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
                }]
            }))
            .unwrap();
            let fields: Map<String, Value> = extra.as_object().unwrap().clone();
            bind(&Call {
                name: "shot",
                tool: "acme/prompt-test/image",
                package: "acme/prompt-test",
                title: "Prompt Test",
                callable: &iface.callables[0],
                fields: &fields,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: enhanced.as_ref(),
            })
        };
        let bind_synthetic = |spec_json: Value, extra: Value, enhanced: Option<EnhancedPrompt>| {
            let bound = try_synthetic(spec_json, extra, enhanced).unwrap();
            (
                bound.payload["prompt"]["text"].as_str().unwrap().to_owned(),
                bound.payload["prompt"]["references"].as_array().unwrap().clone(),
                bound.unused,
            )
        };

        let capped_spec = json!({
            "kinds": ["image"],
            "labels": [
                {"as": "{name}", "normalize_dots": true, "when": "size(references) == 1"},
                {"as": "<image_{n}>"}
            ],
            "max": 4,
            "promote_edit_to_front": true
        });
        let (text1, _, _) = bind_synthetic(
            capped_spec.clone(),
            json!({ "prompt": "Studio shot of <hero.v1>" }),
            None,
        );
        assert_eq!(text1, "Studio shot of hero v1");
        let (text2, refs2, _) = bind_synthetic(
            capped_spec.clone(),
            json!({ "prompt": "Combine <hero.v1> <prop1> <prop2> into <edit:canvas.bg>" }),
            None,
        );
        assert_eq!((refs2.len(), &refs2[0]["key"]), (4, &json!("canvas_bg")));
        assert!(text2.contains("<image_1>"), "edit target rendered as <image_1>: {text2}");
        assert!(text2.contains("<image_2>"), "hero rendered as <image_2>: {text2}");
        let over = try_synthetic(capped_spec, json!({ "prompt": "Combine <hero.v1> <prop1> <prop2> <prop3> into <edit:canvas.bg>" }), None).unwrap_err();
        assert_eq!(over.message, "shot: Prompt Test takes at most 4 pictures; this has 5. Take 1 out of the prompt.");

        let desc_spec = json!({
            "kinds": ["image"],
            "labels": [{"as": "{description}"}]
        });
        let (text_desc, _, _) = bind_synthetic(
            desc_spec.clone(),
            json!({ "prompt": "Portrait of <hero.v1> in golden hour" }),
            None,
        );
        assert_eq!(
            text_desc,
            "Portrait of a red-haired knight in steel armor in golden hour"
        );
        let (text_desc_enh, _, _) = bind_synthetic(
            desc_spec,
            json!({ "prompt": "Portrait of <hero.v1>" }),
            Some(EnhancedPrompt {
                prompt: Some("Detailed portrait of <hero.v1> with cinematic lighting".into()),
                negative_prompt: None,
                ..Default::default()
            }),
        );
        assert_eq!(
            text_desc_enh,
            "Detailed portrait of with cinematic lighting",
            "enhanced mode must collapse <hero.v1> without duplicating description"
        );
    }

    #[test]
    fn xs_247_retired_fields_refuse_loudly_from_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let lock = Lock::default();
        let stand: Vec<Standing> = Vec::new();
        let gone = BTreeSet::new();
        let doc = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes: vec![] }, &lock).unwrap();

        let iface_doc = json!({
            "format": "cozy.package/1",
            "package": "_/demo",
            "release": "0.1.0",
            "family": "flux2",
            "functions": [{
                "name": "generate",
                "request": { "fields": [{ "name": "prompt", "type": "string", "required": true }] },
                "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] },
                "retired_fields": {
                    "keep_unchanged": "Use `<edit:name>` in the prompt instead."
                }
            }]
        });
        let iface = api::interface::Interface::parse(&iface_doc).unwrap();
        let fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "a cat",
            "keep_unchanged": true
        }))
        .unwrap();
        let err = bind(&Call {
            name: "shot",
            tool: "demo/generate",
            package: "_/demo",
            title: "Demo",
            callable: &iface.callables[0],
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!(err.code, "option_retired");
        assert!(err.message.contains("Use `<edit:name>`"));
    }

    #[test]
    fn a_mention_of_a_box_without_a_picture_or_whose_picture_is_lost_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "c1".into(),
                    name: "mio".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("asset_type".into(), json!("character")),
                        ("description".into(), json!("young woman with platinum bob")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "c2".into(),
                    name: "vega".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let mut lock = Lock::default();
        let vega_sha = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned();
        lock.assets.insert(
            "vega".into(),
            folder::Asset {
                versions: vec![folder::Version {
                    number: 1,
                    files: Files::from([("image".into(), vega_sha.clone())]),
                    ..Default::default()
                }],
                ..Default::default()
            },
        );
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        lock.away(&vega_sha, "pod", 9, "vega.png", false);
        let gone = BTreeSet::from([vega_sha]);
        let qwen = api::builtins::find("qwen-image-2").unwrap().interface();
        let callable = qwen.callables.iter().find(|c| c.name == "image").unwrap();

        // 1. `<mio>` has no picture yet.
        let fields_mio: Map<String, Value> =
            serde_json::from_value(json!({ "prompt": "Design sheet of <mio>" })).unwrap();
        let refused = bind(&Call {
            name: "mio_sheet",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable,
            fields: &fields_mio,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .err()
        .unwrap();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "mio_sheet: mio has no picture yet. Add one first, or take it out of the prompt."));

        // 2. `<vega>` had a picture, and no machine has it any more: nothing is sent without it.
        let fields_vega: Map<String, Value> =
            serde_json::from_value(json!({ "prompt": "Portrait of <vega>" })).unwrap();
        let refused = bind(&Call {
            name: "vega_sheet",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable,
            fields: &fields_vega,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .err()
        .unwrap();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), ("file_missing", "vega_sheet: <vega>'s picture was only on pod, and Cozy can't get it from there."));
    }

    #[test]
    fn missing_and_deleted_mentions_are_refused_with_what_helps() {
        let dir = tempfile::tempdir().unwrap();
        let sha1 = format!("sha256:{}", "1".repeat(64));
        let sha2 = format!("sha256:{}", "2".repeat(64));
        let style_sha = format!("sha256:{}", "3".repeat(64));

        let mut lock = Lock::default();
        for digest in [&sha1, &sha2, &style_sha] {
            lock.files.insert(
                digest.clone(),
                folder::File {
                    sha256: digest.clone(),
                    path: format!("files/{}.png", digest.trim_start_matches("sha256:")),
                    here: true,
                    ..Default::default()
                },
            );
        }
        // `foo` has live version 1 and deleted (discarded) version 2.
        lock.assets.insert(
            "foo".into(),
            folder::Asset {
                id: "foo-id".into(),
                name: "foo".into(),
                kind: "image".into(),
                versions: vec![folder::Version {
                    number: 1,
                    files: Files::from([("image".into(), sha1.clone())]),
                    ..Default::default()
                }],
                discarded: vec![folder::Version {
                    number: 2,
                    files: Files::from([("image".into(), sha2.clone())]),
                    ..Default::default()
                }],
                numbered: 2,
                ..Default::default()
            },
        );
        // `style` was deleted (tombstoned in lock).
        lock.assets.insert(
            "style#1".into(),
            folder::Asset {
                id: "style-id".into(),
                name: "style".into(),
                kind: "image".into(),
                deleted_ms: Some(super::super::now_ms()),
                held: Some(style_sha),
                ..Default::default()
            },
        );

        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "foo-id".into(),
                    name: "foo".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("prompt".into(), json!("A portrait in <style> lighting")),
                        ("last_frame".into(), json!("<style>")),
                    ],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();
        let qwen = api::builtins::find("qwen-image-2").unwrap().interface();
        let image_callable = qwen.callables.iter().find(|c| c.name == "image").unwrap();
        let h3 = api::builtins::find("minimax-h3").unwrap().interface();
        let h3_callable = h3.callables.iter().find(|c| c.name == "generate").unwrap();
        let h3_upscale = h3.callables.iter().find(|c| c.name == "upscale").unwrap();

        // (a) A deleted box.
        assert_eq!(doc.bare_self_error(1, &[]), None);
        let fields_style: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "A portrait in <style> lighting"
        }))
        .unwrap();
        let refused = bind(&Call {
            name: "shot",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable: image_callable,
            fields: &fields_style,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "shot: style was deleted. Take it out of the prompt, or bring it back with Undo."));

        // (b) A name that never was one, in a run of its own in this project.
        let fields_ghost: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<Phantom> waves cheerfully"
        }))
        .unwrap();
        let refused = bind(&Call {
            name: "qwen-image-2/image",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable: image_callable,
            fields: &fields_ghost,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "qwen-image-2/image: There's no Phantom in this project. Take it out of the prompt, or add a box with that name."));

        // The same in a run outside a project: a word in its prompt, and nothing for a slot.
        let nowhere = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes: vec![] }, &lock).unwrap();
        let alone = |prompt: &str, callable| {
            let fields = Map::from_iter([("prompt".to_owned(), json!(prompt))]);
            bind(&Call {
                name: "run", tool: "run", package: "_/minimax-h3", title: "MiniMax H3", callable, fields: &fields, reserved: &[], doc: &nowhere, own: None, lock: &lock,
                stand: &[], gone: &gone, pickup: None, inline: &[], enhanced: None,
            })
        };
        assert_eq!(alone("<Phantom> waves", image_callable).unwrap().warnings, ["run: there's no Phantom here, so Cozy left it out."]);
        assert_eq!(alone("<first_frame:Phantom> A wave", h3_callable).unwrap_err().message, "run: There's no Phantom here, as this run is in no project. Take it out of the prompt.");

        // (c) A deleted version, and one that never was.
        let fields_ver: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "Blend <foo.1> with <foo.2> and <foo.9>"
        }))
        .unwrap();
        let refused = bind(&Call {
            name: "shot",
            tool: "qwen-image-2/image",
            package: "_/qwen-image-2",
            title: "Qwen Image 2.1",
            callable: image_callable,
            fields: &fields_ver,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "shot: foo.2 was deleted. Take it out of the prompt, or bring it back with Undo. foo has no take 9, only 1. Name one of those."));

        // (d) In a slot, written in the prompt or in its own field.
        let fields_slot: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<first-frame:deleted> Camera pushes forward through mist.",
            "last_frame": "<style>",
            "duration_s": 5
        }))
        .unwrap();
        let refused = bind(&Call {
            name: "shot",
            tool: "minimax-h3/generate",
            package: "_/minimax-h3",
            title: "MiniMax H3",
            callable: h3_callable,
            fields: &fields_slot,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap_err();
        assert_eq!((refused.code.as_str(), refused.message.as_str()), (BROKEN, "shot: There's no deleted in this project. Take it out of the prompt, or add a box with that name. style was deleted. Take it out of its last frame, or bring it back with Undo."));

        // (e) Bare `<self>`, `<edit:self>`, and `<first-frame:self>` cycle guard MUST stay refused with `input_missing`.
        for (prompt, callable, tool, pkg, title) in [
            ("Edit <self> brightly", image_callable, "qwen-image-2/image", "_/qwen-image-2", "Qwen Image 2.1"),
            ("<edit:self> brighten lighting", image_callable, "qwen-image-2/image", "_/qwen-image-2", "Qwen Image 2.1"),
            ("<first-frame:self> Pan forward", h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3"),
        ] {
            let fields_self: Map<String, Value> =
                serde_json::from_value(json!({ "prompt": prompt })).unwrap();
            let err = bind(&Call {
                name: "shot",
                tool,
                package: pkg,
                title,
                callable,
                fields: &fields_self,
                reserved: &[],
                doc: &doc,
                own: Some(1),
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            })
            .expect_err("bare <self> must still be refused as a cycle guard");
            assert_eq!(err.kind, Kind::Validation);
            assert_eq!(err.code, "input_missing");
            assert!(err.message.contains("self.1"), "unexpected error: {}", err.message);
        }

        // (f) Retired prompt / multi-beat fields (`instructions`, `summary`, `beats`, `soundscape`, `music`)
        //     and MiniMax H3 upscale's retired `strength` (replaced by `denoise`, xs-282)
        //     must fail loudly with `option_retired` even on saved project boxes (`own: Some(...)`).
        for (callable, tool, pkg, title, retired) in [
            (image_callable, "qwen-image-2/image", "_/qwen-image-2", "Qwen Image 2.1", "instructions"),
            (h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3", "instructions"),
            (h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3", "summary"),
            (h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3", "beats"),
            (h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3", "soundscape"),
            (h3_callable, "minimax-h3/generate", "_/minimax-h3", "MiniMax H3", "music"),
            (h3_upscale, "minimax-h3/upscale", "_/minimax-h3", "MiniMax H3", "strength"),
        ] {
            let fields_retired: Map<String, Value> =
                serde_json::from_value(json!({ retired: "legacy" })).unwrap();
            let err = bind(&Call {
                name: "shot",
                tool,
                package: pkg,
                title,
                callable,
                fields: &fields_retired,
                reserved: &[],
                doc: &doc,
                own: Some(1),
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            })
            .expect_err("retired prompt/multi-beat field must fail loudly even on project box");
            assert_eq!(err.code, "option_retired", "{tool}.{retired}: {err:?}");
        }
    }

    #[test]
    fn direct_project_run_fails_fast_on_unknown_fields_and_preserves_runtime_envelope() {
        // Owner decision (2026-12-22) / cr-455 / cl-1453: every real `cozy run` binds through a
        // project (`own: None`); undeclared top-level and nested fields MUST fail fast instead of
        // being silently stripped with a warning, while runtime envelope fields pass cleanly.
        let dir = tempfile::tempdir().unwrap();
        let lock = Lock::default();
        let doc = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes: vec![] }, &lock).unwrap();
        let stand = vec![];
        let gone = BTreeSet::new();
        let klein_iface = api::builtins::find("flux-3-klein").unwrap().interface();
        let klein_gen = klein_iface.callables.iter().find(|c| c.name == "generate").unwrap();

        for (payload, needle) in [
            (json!({"prompt": "a red fox", "num_images": 2}), "outputs a single image"),
            (json!({"prompt": "a red fox", "batch_size": 2}), "outputs a single image"),
            (json!({"prompt": "a red fox", "fps": 24}), "fps"),
            (
                json!({"prompt": "a red fox", "regions": [{"box": [0, 0, 1, 1], "prompt": "sky", "bogus": 1}]}),
                "regions.0.bogus",
            ),
        ] {
            let fields: Map<String, Value> = serde_json::from_value(payload).unwrap();
            let err = bind(&Call {
                name: "_/flux.3-klein/generate",
                tool: "_/flux.3-klein/generate",
                package: "_/flux.3-klein",
                title: "FLUX.3 Klein",
                callable: klein_gen,
                fields: &fields,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            })
            .unwrap_err();
            assert_eq!(err.kind, Kind::Validation);
            assert_eq!(err.code, "request_payload_invalid");
            assert!(err.message.contains(needle), "expected {needle} in {}", err.message);
        }

        // Valid runtime envelope fields (`profile`, `lora_mode`, `attention_backend`, `edit_frame`)
        // pass through `own: None` cleanly without emitting unknown-input warnings.
        let ok_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "a red fox",
            "seed": 0,
            "profile": "fast",
            "lora_mode": "bake",
            "attention_backend": "cudnn",
            "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
        }))
        .unwrap();
        let bound = bind(&Call {
            name: "_/flux.3-klein/generate",
            tool: "_/flux.3-klein/generate",
            package: "_/flux.3-klein",
            title: "FLUX.3 Klein",
            callable: klein_gen,
            fields: &ok_fields,
            reserved: &[],
            doc: &doc,
            own: None,
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap();
        assert!(bound.warnings.is_empty(), "unexpected warnings: {:?}", bound.warnings);
        assert_eq!(bound.payload["seed"], json!(0));
        assert_eq!(bound.payload["profile"], json!("fast"));
        assert_eq!(bound.payload["lora_mode"], json!("bake"));
        assert_eq!(bound.payload["attention_backend"], json!("cudnn"));
        assert_eq!(bound.payload["edit_frame"], json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}));
    }

    /// xs-222: a run that asks for a choice its tool doesn't have is refused with the ones it has. Its nearest size is still taken.
    #[test]
    fn a_run_is_refused_a_choice_its_tool_does_not_have() {
        let dir = tempfile::tempdir().unwrap();
        let lock = Lock::default();
        let doc = Doc::of(&Folder::at(dir.path()), &Written { head: vec![], boxes: vec![] }, &lock).unwrap();
        let h3 = api::builtins::find("minimax-h3").unwrap().interface();
        let generate = h3.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let sized: Callable = serde_json::from_value(json!({
            "name": "generate", "request": {"fields": [{"name": "size", "type": {"literal": ["1080p", "1440p"]}, "wire": "optional"}]},
        })).unwrap();
        let asked = |callable: &Callable, fields: Value| bind(&Call {
            name: "_/minimax-h3/generate", tool: "_/minimax-h3/generate", package: "_/minimax-h3", title: "MiniMax H3", callable,
            fields: fields.as_object().unwrap(), reserved: &[], doc: &doc, own: None, lock: &lock, stand: &[], gone: &BTreeSet::new(),
            pickup: None, inline: &[], enhanced: None,
        });
        let refused = asked(generate, json!({"prompt": "a red fox", "quality": "draft"})).unwrap_err();
        assert_eq!(refused.code, "request_payload_invalid");
        assert!(refused.message.ends_with("quality: \"draft\" is not one of fast, standard, full"), "{}", refused.message);
        for quality in ["fast", "standard", "full"] {
            assert_eq!(asked(generate, json!({"prompt": "a red fox", "quality": quality})).unwrap().payload["quality"], json!(quality));
        }
        assert_eq!(asked(&sized, json!({"size": "1100p"})).unwrap().payload["size"], json!("1080p"));
    }

    #[test]
    fn canvas_box_forwards_edit_frame_only_when_declared_by_tool() {
        let dir = tempfile::tempdir().unwrap();
        let sha = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            sha.clone(),
            folder::File {
                sha256: sha.clone(),
                path: format!("files/{}.png", "a".repeat(64)),
                here: true,
                ..Default::default()
            },
        );
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "src-id".into(),
                    name: "src".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
                Boxed {
                    id: "edit-box-id".into(),
                    name: "edit_box".into(),
                    fields: vec![("node_kind".into(), json!("image"))],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = vec![
            Standing {
                state: AssetState::Current(1),
                files: Some(Files::from([("image".into(), sha.clone())])),
                inputs: None,
                reads: vec![],
                ..Default::default()
            },
            Standing::default(),
        ];
        let gone = BTreeSet::new();
        let klein_iface = api::builtins::find("flux-3-klein").unwrap().interface();
        let klein_image = klein_iface.callables.iter().find(|c| c.name == "image").unwrap();
        let klein_upscale = klein_iface.callables.iter().find(|c| c.name == "upscale").unwrap();

        // 1. `flux.3-klein/image` declares `edit_frame`: binds cleanly with zero warnings.
        let image_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<edit:src> extend horizon",
            "edit_frame": {"x": -0.5, "y": 0, "w": 2, "h": 1}
        }))
        .unwrap();
        let bound_image = bind(&Call {
            name: "edit_box",
            tool: "flux.3-klein/image",
            package: "_/flux.3-klein",
            title: "FLUX.3 Klein",
            callable: klein_image,
            fields: &image_fields,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap();
        assert!(bound_image.warnings.is_empty(), "unexpected warnings: {:?}", bound_image.warnings);
        assert_eq!(bound_image.payload["edit_frame"], json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}));

        // 1b. Workflow (1) Pure Outpainting `preserve_interior: true` passes through with zero
        //     warnings and is preserved verbatim in the bound payload (`cr-584`).
        let pure_fields: Map<String, Value> = serde_json::from_value(json!({
            "prompt": "<edit:src> extend horizon",
            "edit_frame": {"x": -0.5, "y": 0, "w": 2, "h": 1, "preserve_interior": true}
        }))
        .unwrap();
        let bound_pure = bind(&Call {
            name: "edit_box",
            tool: "flux.3-klein/image",
            package: "_/flux.3-klein",
            title: "FLUX.3 Klein",
            callable: klein_image,
            fields: &pure_fields,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap();
        assert!(bound_pure.warnings.is_empty(), "preserve_interior: true must emit zero warnings: {:?}", bound_pure.warnings);
        assert_eq!(
            bound_pure.payload["edit_frame"],
            json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0, "preserve_interior": true})
        );

        // 2. `flux.3-klein/upscale` does NOT declare `edit_frame`: canvas box must not inject it.
        let upscale_fields: Map<String, Value> = serde_json::from_value(json!({
            "image": "<src>",
            "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
        }))
        .unwrap();
        let bound_upscale = bind(&Call {
            name: "edit_box",
            tool: "flux.3-klein/upscale",
            package: "_/flux.3-klein",
            title: "FLUX.3 Klein",
            callable: klein_upscale,
            fields: &upscale_fields,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        })
        .unwrap();
        assert!(
            !bound_upscale.payload.contains_key("edit_frame"),
            "undeclared edit_frame must not be injected on canvas box: {:?}",
            bound_upscale.payload
        );
        assert!(
            bound_upscale.warnings.iter().any(|w| w.contains("edit_frame")),
            "expected warning when ignoring saved edit_frame on non-edit tool: {:?}",
            bound_upscale.warnings
        );
    }

    #[test]
    fn a_box_sends_the_settings_it_shows_whatever_the_rewriter_chose() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let src_hash = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            src_hash.clone(),
            folder::File {
                sha256: src_hash.clone(),
                path: "files/src.png".into(),
                here: true,
                width: 1024,
                height: 1024,
                ..Default::default()
            },
        );
        lock.asset_mut("src", "image").versions.push(folder::Version {
            number: 1,
            files: Files::from([("image".into(), src_hash)]),
            ..Default::default()
        });
        let clip = format!("sha256:{}", "b".repeat(64));
        let file = folder::File { sha256: clip.clone(), path: "files/clip.mp4".into(), here: true, width: 832, height: 480, ..Default::default() };
        lock.files.insert(clip.clone(), file);
        lock.asset_mut("clip", "video").versions.push(folder::Version { number: 1, files: Files::from([("video".into(), clip)]), ..Default::default() });
        let doc = Doc::of(
            &folder,
            &super::super::written::Written {
                head: vec![],
                boxes: vec![
                    super::super::written::Boxed {
                        id: "src".into(),
                        name: "src".into(),
                        fields: vec![("node_kind".into(), json!("image"))],
                        at: None,
                    },
                    super::super::written::Boxed { id: "clip".into(), name: "clip".into(), fields: vec![("node_kind".into(), json!("video"))], at: None },
                    super::super::written::Boxed {
                        id: "box".into(),
                        name: "shot".into(),
                        fields: vec![
                            ("node_kind".into(), json!("image")),
                            ("tool".into(), json!("qwen-image-2/image")),
                            ("prompt".into(), json!("wide panoramic sunset")),
                        ],
                        at: None,
                    },
                ],
            },
            &lock,
        )
        .unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();
        let bound = |callable: &Callable, fields: Value, inferred: Value| {
            let enhanced = EnhancedPrompt {
                prompt: Some("A sweeping wide panoramic golden sunset.".into()),
                inferred_params: serde_json::from_value(inferred).unwrap(),
                ..Default::default()
            };
            let fields = fields.as_object().unwrap();
            bind(&Call {
                name: "shot",
                tool: "",
                package: "",
                title: "",
                callable,
                fields,
                reserved: &[],
                doc: &doc,
                own: Some(2),
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: Some(&enhanced),
            })
            .unwrap()
        };

        let qwen2 = api::builtins::find("qwen-image-2").unwrap().interface();
        let image = qwen2.callables.iter().find(|c| c.name == "image").unwrap();
        let inferred = json!({"aspect_ratio": "16:9", "turbo": false});
        // What a person could set is set while they haven't; a seed isn't, nor what the function doesn't have or can't take.
        let unset = bound(image, json!({"prompt": "wide sunset"}), json!({"aspect_ratio": "16:9", "turbo": false, "seed": 7, "strength": 2, "megapixels": "large"}));
        assert_eq!((&unset.payload["aspect_ratio"], &unset.payload["turbo"]), (&json!("16:9"), &json!(false)));
        assert_eq!(unset.inferred_params, BTreeMap::from([("aspect_ratio".into(), json!("16:9")), ("turbo".into(), json!(false))]));
        let kept = bound(image, json!({"prompt": "Make it snow in <edit:src>, same size as the original"}), json!({"megapixels": 1.98, "keep_size": true}));
        assert_eq!((&kept.payload["megapixels"], &kept.payload["keep_size"]), (&json!(1.98), &json!(true)));
        for by_hand in [json!({"megapixels": 8}), json!({"aspect_ratio": "1:1"})] {
            let mut fields = json!({"prompt": "Make it snow in <edit:src>, same size as the original"});
            fields.as_object_mut().unwrap().extend(by_hand.as_object().unwrap().clone());
            assert!(!bound(image, fields, json!({"megapixels": 1.98, "keep_size": true})).payload.contains_key("keep_size"), "{by_hand}");
        }
        // What a person set stays, and so does the shape of an `edit_frame`.
        let set = bound(image, json!({"prompt": "wide sunset", "aspect_ratio": "1:1", "turbo": true}), inferred.clone());
        assert_eq!((&set.payload["aspect_ratio"], &set.payload["turbo"]), (&json!("1:1"), &json!(true)));
        assert!(set.inferred_params.is_empty());
        let framed = bound(image, json!({"prompt": "Extend <edit:src>", "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}}), inferred);
        assert!(!framed.payload.contains_key("aspect_ratio") && !framed.inferred_params.contains_key("aspect_ratio"));

        // Built-in MiniMax-H3 `generate` applies hidden inferable params when unset, gates `carried_frames`
        // on `pickup`, respects explicit/alias/timeline locks, and rejects what it doesn't have or can't take.
        let h3_model = api::builtins::find("minimax-h3").unwrap().interface();
        let h3_gen = h3_model.callables.iter().find(|c| c.name == "generate").unwrap();
        let h3_edit = h3_model.callables.iter().find(|c| c.name == "edit").unwrap();

        let h3_gen_inferred = json!({
            "duration_s": 12.0,
            "hear_source_audio": true,
            "generate_audio": false,
            "carried_frames": 56,
            "turbo": false,
            "quality": "fast",
            "steps": 40,
            "aspect_ratio": "16:9"
        });
        let h3_gen_unset = bound(h3_gen, json!({"prompt": "a silent 12 second sunset"}), h3_gen_inferred.clone());
        assert_eq!(h3_gen_unset.payload["duration_s"], json!(12.0));
        assert_eq!(h3_gen_unset.payload["hear_source_audio"], json!(true));
        assert_eq!(h3_gen_unset.payload["generate_audio"], json!(false));
        assert!(!h3_gen_unset.payload.contains_key("carried_frames"), "carried_frames requires pickup");
        assert!(!h3_gen_unset.payload.contains_key("steps"), "hidden, and no rewriter's to choose");
        assert_eq!(
            h3_gen_unset.inferred_params,
            BTreeMap::from([
                ("duration_s".into(), json!(12.0)),
                ("hear_source_audio".into(), json!(true)),
                ("generate_audio".into(), json!(false)),
                ("aspect_ratio".into(), json!("16:9")),
                ("quality".into(), json!("fast")),
                ("turbo".into(), json!(false)),
            ])
        );

        // Explicit / timeline-set values and aliases (`duration`) strictly lock out inference.
        let h3_gen_locked = bound(
            h3_gen,
            json!({"prompt": "a sunset", "duration_s": 8.0, "generate_audio": true}),
            h3_gen_inferred.clone(),
        );
        assert_eq!(h3_gen_locked.payload["duration_s"], json!(8.0));
        assert_eq!(h3_gen_locked.payload["generate_audio"], json!(true));
        assert_eq!(
            h3_gen_locked.inferred_params.keys().map(String::as_str).collect::<Vec<_>>(),
            ["aspect_ratio", "hear_source_audio", "quality", "turbo"]
        );
        let h3_gen_alias_locked = bound(
            h3_gen,
            json!({"prompt": "a sunset", "duration": 10.0}),
            h3_gen_inferred.clone(),
        );
        assert!(!h3_gen_alias_locked.inferred_params.contains_key("duration_s"));
        assert!(!h3_gen_alias_locked.payload.contains_key("duration_s"));

        // Out-of-range hallucinated values are rejected cleanly while valid keys survive.
        let h3_gen_bad = bound(
            h3_gen,
            json!({"prompt": "a sunset"}),
            json!({"duration_s": 99.0, "generate_audio": false}),
        );
        assert!(!h3_gen_bad.payload.contains_key("duration_s"));
        assert_eq!(h3_gen_bad.payload["generate_audio"], json!(false));
        assert_eq!(
            h3_gen_bad.inferred_params,
            BTreeMap::from([("generate_audio".into(), json!(false))])
        );

        // Built-in MiniMax-H3 `edit` applies hidden inferable `edit` and audio flags and what a person could set, while rejecting the
        // hidden `composite` and honoring explicit `edit`. It's as long as its clip, whatever a rewriter says.
        let h3_edit_inferred = json!({
            "edit": "head_swap",
            "duration_s": 9.0,
            "hear_source_audio": false,
            "generate_audio": true,
            "composite": "on",
            "turbo": false,
            "quality": "full"
        });
        let h3_edit_unset = bound(
            h3_edit,
            json!({"prompt": "swap the head, synthesize new sound", "plate": "<clip>"}),
            h3_edit_inferred.clone(),
        );
        assert_eq!(h3_edit_unset.payload["edit"], json!("head_swap"));
        assert_eq!(h3_edit_unset.payload["hear_source_audio"], json!(false));
        assert_eq!(h3_edit_unset.payload["generate_audio"], json!(true));
        for hidden in ["composite", "duration_s"] {
            assert!(!h3_edit_unset.payload.contains_key(hidden), "{hidden} is nobody's to choose");
        }
        assert_eq!(
            h3_edit_unset.inferred_params,
            BTreeMap::from([
                ("edit".into(), json!("head_swap")),
                ("hear_source_audio".into(), json!(false)),
                ("generate_audio".into(), json!(true)),
                ("quality".into(), json!("full")),
                ("turbo".into(), json!(false)),
            ])
        );
        let h3_edit_locked = bound(
            h3_edit,
            json!({"prompt": "swap the character", "plate": "<clip>", "edit": "character_swap"}),
            h3_edit_inferred,
        );
        assert_eq!(h3_edit_locked.payload["edit"], json!("character_swap"));
        assert!(!h3_edit_locked.inferred_params.contains_key("edit"));
        assert!(!h3_edit_locked.payload.contains_key("duration_s"), "an interval of a video is sent with these fields too");

        // A model applies nothing that isn't its own to choose.
        let every = json!({"duration_s": 15.0, "hear_source_audio": true, "generate_audio": false, "edit": "head_swap", "aspect_ratio": "16:9", "edit_frame.preserve_interior": true});
        let qwen_model = api::builtins::find("qwen-image-2").unwrap().interface();
        let qwen_callable = qwen_model.callables.iter().find(|c| c.name == "image").unwrap();
        let qwen_sent = bound(qwen_callable, json!({"prompt": "wide sunset"}), every.clone());
        assert_eq!(qwen_sent.inferred_params, BTreeMap::from([("aspect_ratio".into(), json!("16:9"))]));
        for name in ["duration_s", "hear_source_audio", "generate_audio", "edit"] {
            assert!(!qwen_sent.payload.contains_key(name), "qwen-image-2/image sends {name}, which isn't inferable");
        }
        // A saved box with an unticked "Lock interior" has no `preserve_interior`: it stays unlocked.
        for package in ["qwen-image-2", "flux.3-klein", "minimax-h3-image", "p-h3-image"] {
            let model = api::builtins::find(package).unwrap().interface();
            let callable = model.callables.iter().find(|c| c.field("edit_frame").is_some()).unwrap();
            let sent = bound(callable, json!({"prompt": "Extend <edit:src>", "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}}), every.clone());
            assert_ne!(sent.payload["edit_frame"].get("preserve_interior"), Some(&json!(true)), "{package}");
        }

        // LTX 2.5 at 1080p clamps inferred `duration_s > 12` down to `12.0` so hidden duration
        // inference never triggers `InvalidInput`, while 720p keeps `16.0` and explicit user
        // `duration_s=16` at 1080p remains untouched (for explicit package validation).
        let ltx = api::builtins::find("ltx-2.5").unwrap().interface();
        let ltx_gen = ltx.callables.iter().find(|c| c.name == "generate").unwrap();
        let ltx_1080p = bound(
            ltx_gen,
            json!({"prompt": "a 16-second tracking shot", "resolution": "1080p"}),
            json!({"duration_s": 16.0}),
        );
        assert_eq!(ltx_1080p.payload["duration_s"], json!(12.0));
        assert_eq!(
            ltx_1080p.inferred_params,
            BTreeMap::from([("duration_s".into(), json!(12.0))])
        );
        let ltx_720p = bound(
            ltx_gen,
            json!({"prompt": "a 16-second tracking shot", "resolution": "720p"}),
            json!({"duration_s": 16.0}),
        );
        assert_eq!(ltx_720p.payload["duration_s"], json!(16.0));
        assert_eq!(
            ltx_720p.inferred_params,
            BTreeMap::from([("duration_s".into(), json!(16.0))])
        );
        let ltx_1080p_explicit = bound(
            ltx_gen,
            json!({"prompt": "a 16-second tracking shot", "resolution": "1080p", "duration_s": 16.0}),
            json!({"duration_s": 10.0}),
        );
        assert_eq!(ltx_1080p_explicit.payload["duration_s"], json!(16.0));
        assert!(ltx_1080p_explicit.inferred_params.is_empty());
    }

    #[test]
    fn direct_bind_preserves_project_box_own_semantics_without_synthetic_wrapping() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let sha_self = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.files.insert(
            sha_self.clone(),
            folder::File {
                sha256: sha_self.clone(),
                path: "files/self_v1.png".into(),
                here: true,
                width: 1024,
                height: 1024,
                ..Default::default()
            },
        );
        lock.asset_mut("Shot", "image").versions.push(folder::Version {
            number: 1,
            files: Files::from([("image".into(), sha_self.clone())]),
            ..Default::default()
        });
        let written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "shot-id".into(),
                name: "Shot".into(),
                at: None,
                fields: vec![
                    ("node_kind".into(), json!("image")),
                    ("tool".into(), json!("minimax-h3/generate")),
                    (
                        "prompt".into(),
                        json!("Continue from <Edit:self.1> walking past the fog at dusk."),
                    ),
                    ("negative_prompt".into(), json!("Avoid fog and glare")),
                    ("leftover_field".into(), json!(42)),
                    ("keep_unchanged".into(), json!(true)),
                ],
            }],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();

        // 1. MiniMax-H3 (`PromptForm::H3Sections`): `compile_project_bundle` and direct `bind`
        //    must preserve `own: Some(0)` semantics (leftover field ignored with warning, legacy
        //    toggle stripped silently, `<Edit:self.1>` resolved to `Shot.1`) WITHOUT synthetic H3Sections wrapping.
        let h3 = api::builtins::find("minimax-h3").unwrap();
        let h3_iface = h3.interface();
        let h3_gen = h3_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let h3_fields = doc.inputs_of(0);
        let h3_call = Call {
            name: "Shot",
            tool: "minimax-h3/generate",
            package: h3.package,
            title: h3.spec.title,
            callable: h3_gen,
            fields: &h3_fields,
            reserved: &[],
            doc: &doc,
            own: Some(0),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (bundle, canon) = crate::enhance::compile_project_bundle(&h3_call, &[])
            .expect("compile_project_bundle must not fail on project-box leftover fields or legacy toggles")
            .expect("bundle compiled");
        assert_eq!(bundle.available_assets.len(), 1);
        assert_eq!(bundle.available_assets[0].id, "Shot.1");
        assert_eq!(bundle.available_assets[0].asset, sha_self);
        assert!(bundle.available_assets[0].locked_edit);
        assert_eq!(bundle.human_prompt, "Continue from <edit:Shot.1> walking past the fog at dusk.");
        assert!(!bundle.human_prompt.contains("subject_definitions:"));
        assert_eq!(canon.media.len(), 1);
        assert_eq!(canon.media[0].asset, sha_self);
        assert_eq!(canon.media[0].role, "edit");

        // Direct send (`--no-enhance` / rewriter off) preserves verbatim user words with only
        // reference labels expanded — zero H3Sections wrapping, matching RC.
        let h3_direct = bind(&h3_call).expect("direct bind must preserve verbatim user words");
        let h3_direct_text = h3_direct.payload["prompt"]["text"].as_str().unwrap();
        assert_eq!(
            h3_direct_text,
            "Continue from <self> walking past the fog at dusk.",
            "direct H3 send must not fabricate subject_definitions/[Shot 1]: {h3_direct_text}"
        );
        assert!(h3_direct.warnings.iter().any(|w| w.contains("leftover_field")));

        let h3_enhanced = EnhancedPrompt {
            prompt: Some("subject_definitions:\n- <Shot.1>: hero\n\ndetailed_description:\n[Shot 1] Rewritten dusk walk.".into()),
            ..Default::default()
        };
        let h3_sent = bind(&Call { enhanced: Some(&h3_enhanced), ..h3_call }).unwrap();
        let asked_typed = crate::enhance::typed_words(&h3_direct.payload, &h3_sent.payload);
        assert_eq!(
            asked_typed.get("prompt").map(String::as_str),
            Some("Continue from <self> walking past the fog at dusk."),
            "AskedPrompt.typed must stay unwrapped"
        );

        // 2. FLUX.3 Klein (`generate` declares `negative_prompt`): the same, and direct send has Klein's `image 1` label.
        let klein = api::builtins::find("flux.3-klein").unwrap();
        let klein_iface = klein.interface();
        let klein_gen = klein_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let klein_call = Call {
            name: "Shot",
            tool: "flux.3-klein/generate",
            package: klein.package,
            title: klein.spec.title,
            callable: klein_gen,
            fields: &h3_fields,
            reserved: &[],
            doc: &doc,
            own: Some(0),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (klein_bundle, klein_canon) = crate::enhance::compile_project_bundle(&klein_call, &[])
            .expect("compile_project_bundle must succeed on Klein project box")
            .expect("klein bundle compiled");
        assert_eq!(klein_bundle.negative_prompt.as_deref(), Some("Avoid fog and glare"));
        assert_eq!(klein_canon.negative_prompt.as_deref(), Some("Avoid fog and glare"));
        let klein_direct = bind(&klein_call).expect("direct Klein bind must succeed");
        assert_eq!(
            klein_direct.payload["prompt"]["text"],
            json!("Continue from image 1 walking past the fog at dusk.")
        );

        // 3. Ideogram 4.6 (`PromptForm::Json`): direct `bind` leaves raw user words unwrapped
        //    (zero `instruction_caption` JSON fabrication), while an enhanced JSON prompt still
        //    binds cleanly and keeps `AskedPrompt.typed` unwrapped.
        let ideo = api::builtins::find("ideogram-4-6").unwrap();
        let ideo_iface = ideo.interface();
        let ideo_gen = ideo_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let ideo_call = Call {
            name: "Shot",
            tool: "ideogram-4-6/generate",
            package: ideo.package,
            title: ideo.spec.title,
            callable: ideo_gen,
            fields: &h3_fields,
            reserved: &[],
            doc: &doc,
            own: Some(0),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let ideo_direct = bind(&ideo_call).expect("direct Ideogram bind must preserve verbatim words");
        let ideo_direct_text = ideo_direct.payload["prompt"]["text"].as_str().unwrap();
        assert!(
            !ideo_direct_text.trim_start().starts_with('{'),
            "direct Ideogram bind must not fabricate Ideogram JSON: {ideo_direct_text}"
        );
        assert_eq!(ideo_direct_text, "Continue from image 1 walking past the fog at dusk.");

        let ideo_enhanced = EnhancedPrompt {
            prompt: Some(
                json!({
                    "instruction_caption": {
                        "high_level_instruction": "Rewritten dusk walk of <Shot.1>."
                    }
                })
                .to_string(),
            ),
            ..Default::default()
        };
        let ideo_sent = bind(&Call { enhanced: Some(&ideo_enhanced), ..ideo_call }).unwrap();
        let ideo_asked_typed = crate::enhance::typed_words(&ideo_direct.payload, &ideo_sent.payload);
        assert_eq!(
            ideo_asked_typed.get("prompt").map(String::as_str),
            Some("Continue from image 1 walking past the fog at dusk."),
            "AskedPrompt.typed on Ideogram must stay unwrapped"
        );
    }

    #[test]
    fn saved_look_named_face_or_body_stays_readable_while_new_or_renamed_look_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in ['a', 'b', 'c'] {
            lock.files.insert(
                hash(c),
                folder::File {
                    sha256: hash(c),
                    path: format!("files/{c}.png"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let existing_character = json!({
            "raws": [],
            "looks": [
                {
                    "id": "default",
                    "name": "Default",
                    "approved": "t1",
                    "description": "Default studio look",
                    "takes": [{ "id": "t1", "face": hash('a'), "body": hash('b'), "description": "Default studio look" }]
                },
                {
                    "id": "legacy-face-look",
                    "name": "Face",
                    "approved": "t2",
                    "description": "Legacy look literally named Face",
                    "takes": [{ "id": "t2", "face": hash('a'), "body": hash('c'), "description": "Legacy look literally named Face" }]
                }
            ]
        });
        let held_box = Boxed {
            id: "mara-id".into(),
            name: "Mara".into(),
            at: None,
            fields: vec![
                ("node_kind".into(), json!("image")),
                ("character".into(), existing_character.clone()),
            ],
        };
        let written = Written { head: vec![], boxes: vec![held_box.clone()] };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();

        // 1. Existing saved project containing a Look named "Face" reads AND renders cleanly!
        let klein = api::builtins::find("flux.3-klein").unwrap();
        let klein_iface = klein.interface();
        let klein_call = klein_iface.callables.iter().find(|c| c.name == "image").unwrap();
        for prompt in ["<Mara> on a sunny pier", "<Mara.Face> in evening light"] {
            let fields = Map::from_iter([("prompt".into(), json!(prompt))]);
            let bound = bind(&Call {
                name: "shot",
                tool: "flux.3-klein/image",
                package: klein.package,
                title: klein.spec.title,
                callable: klein_call,
                fields: &fields,
                reserved: &[],
                doc: &doc,
                own: None,
                lock: &lock,
                stand: &stand,
                gone: &gone,
                pickup: None,
                inline: &[],
                enhanced: None,
            })
            .unwrap_or_else(|e| panic!("existing saved Look 'Face' must render for {prompt}: {e}"));
            assert_eq!(bound.payload["prompt"]["references"].as_array().unwrap().len(), 2);
        }

        // 2. Editing an unrelated Look on the existing Character leaves legacy "Face" Look untouched.
        let mut keep_legacy = existing_character.clone();
        keep_legacy["looks"].as_array_mut().unwrap().push(json!({
            "id": "winter",
            "name": "Winter",
            "prompt": "wool coat",
            "takes": []
        }));
        let mut ok_patch = Map::from_iter([("character".into(), keep_legacy)]);
        super::super::character::guard(&held_box, &mut ok_patch)
            .expect("adding unrelated Look while keeping existing legacy 'Face' Look must succeed");

        // 3. Creating a NEW Look named "Face" or "Body" is refused!
        for bad_name in ["Face", "Body", "face", "BODY"] {
            let mut add_bad = existing_character.clone();
            add_bad["looks"].as_array_mut().unwrap().push(json!({
                "id": format!("new-{bad_name}"),
                "name": bad_name,
                "prompt": "new outfit",
                "takes": []
            }));
            let mut patch = Map::from_iter([("character".into(), add_bad)]);
            let err = super::super::character::guard(&held_box, &mut patch)
                .expect_err(&format!("creating Look named {bad_name:?} must be refused"));
            assert_eq!(err.code, "character_look");
        }

        // 4. Renaming an existing Look to "Body" or "Face" is refused!
        let mut rename_bad = existing_character;
        rename_bad["looks"][1]["name"] = json!("Body");
        let mut rename_patch = Map::from_iter([("character".into(), rename_bad)]);
        let err = super::super::character::guard(&held_box, &mut rename_patch)
            .expect_err("renaming an existing Look to 'Body' must be refused");
        assert_eq!(err.code, "character_look");
    }

    #[test]
    fn saved_pre_pr_rewrite_preserves_rc_face_before_body_sheet_mapping() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for c in ['a', 'b'] {
            lock.files.insert(
                hash(c),
                folder::File {
                    sha256: hash(c),
                    path: format!("files/{c}.png"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "mara-id".into(),
                    name: "Mara".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "character".into(),
                            json!({
                                "raws": [],
                                "looks": [{
                                    "id": "default",
                                    "name": "Default",
                                    "approved": "t1",
                                    "takes": [{
                                        "id": "t1",
                                        "face": hash('a'),
                                        "body": hash('b'),
                                        "description": "linen workshop apron"
                                    }]
                                }]
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "Shot".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("tool".into(), json!("minimax-h3/generate")),
                        ("prompt".into(), json!("<Mara> throws stoneware clay at a potter's wheel.")),
                    ],
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();
        let fields = doc.inputs_of(1);

        // Pre-PR saved rewrite: holds native `<Picture 1>` (face) and `<Picture 2>` (body) with
        // empty `selected_references` / `omitted_references`. Face and body MUST NOT swap!
        let pre_pr_h3 = EnhancedPrompt {
            prompt: Some("subject_definitions:\n<Subject 1> uses <Picture 1> for face and <Picture 2> for body.\nsummary:\n[reference generation] <Subject 1> shapes a stoneware bowl.\ndetailed_description:\n[Shot 1] <Subject 1> centers clay calmly on a wooden wheel.".into()),
            ..Default::default()
        };
        let h3 = api::builtins::find("minimax-h3").unwrap();
        let h3_iface = h3.interface();
        let h3_gen = h3_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let bound_h3 = bind(&Call {
            name: "Shot",
            tool: "minimax-h3/generate",
            package: h3.package,
            title: h3.spec.title,
            callable: h3_gen,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&pre_pr_h3),
        })
        .unwrap();
        let h3_refs: Vec<_> = bound_h3.payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].clone())
            .collect();
        assert_eq!(h3_refs, vec![json!(hash('a')), json!(hash('b'))], "face (`a`) must stay <Picture 1> and body (`b`) <Picture 2>");
        let h3_text = bound_h3.payload["prompt"]["text"].as_str().unwrap();
        assert!(
            h3_text.contains("Use the facial features from <Picture 1> and the build and clothing from <Picture 2>"),
            "saved pre-PR H3 rewrite must bind <Picture 1> as face and <Picture 2> as body: {h3_text}"
        );

        // Pre-PR saved rewrite on MiniMax-H3-Image also preserves `<Picture 1>` = face, `<Picture 2>` = body.
        let h3_img = api::builtins::find("minimax-h3-image").unwrap();
        let h3_img_iface = h3_img.interface();
        let h3_img_gen = h3_img_iface.callables.iter().find(|c| c.name == "generate").unwrap();
        let pre_pr_img = EnhancedPrompt {
            prompt: Some("The woman shown in <Picture 1> (face) and <Picture 2> (body) is <Subject 1>. The target image shows <Subject 1> shaping clay in morning sunlight.".into()),
            ..Default::default()
        };
        let bound_img = bind(&Call {
            name: "Shot",
            tool: "minimax-h3-image/generate",
            package: h3_img.package,
            title: h3_img.spec.title,
            callable: h3_img_gen,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(1),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&pre_pr_img),
        })
        .unwrap();
        let img_refs: Vec<_> = bound_img.payload["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["file"].clone())
            .collect();
        assert_eq!(img_refs, vec![json!(hash('a')), json!(hash('b'))]);
        assert_eq!(bound_img.payload["prompt"]["text"], json!(pre_pr_img.prompt.unwrap()));
    }

    #[test]
    fn six_section_rewrite_grounds_two_characters_against_sheet_mixup_and_face_only_multi_person_line() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for (c, ext) in [('a', "png"), ('b', "png"), ('c', "png"), ('d', "mp4")] {
            lock.files.insert(
                hash(c),
                folder::File {
                    sha256: hash(c),
                    path: format!("files/{c}.{ext}"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "mara-id".into(),
                    name: "Mara".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "character".into(),
                            json!({
                                "raws": [],
                                "looks": [{
                                    "id": "default",
                                    "name": "Default",
                                    "approved": "t1",
                                    "takes": [{"id": "t1", "face": hash('a'), "body": hash('b'), "description": "crimson wool cloak"}]
                                }]
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "jay-id".into(),
                    name: "Jay".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "character".into(),
                            json!({
                                "raws": [],
                                "looks": [{
                                    "id": "default",
                                    "name": "Default",
                                    "approved": "t2",
                                    "takes": [{"id": "t2", "face": hash('b'), "body": hash('c'), "description": "slate chore jacket"}]
                                }]
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "vid-id".into(),
                    name: "Clip".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("approved".into(), json!("d".repeat(64))),
                    ],
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "Shot".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("tool".into(), json!("minimax-h3/edit")),
                        ("edit".into(), json!("character_swap")),
                        ("prompt".into(), json!("<Edit:Clip> Swap <Face:Mara> beside <Jay> in the courtyard.")),
                    ],
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let stand = doc.stand(&lock);
        let gone = BTreeSet::new();
        let fields = doc.inputs_of(3);
        let h3 = api::builtins::find("minimax-h3").unwrap();
        let h3_iface = h3.interface();
        let h3_edit = h3_iface.callables.iter().find(|c| c.name == "edit").unwrap();
        let base_call = Call {
            name: "Shot",
            tool: "minimax-h3/edit",
            package: h3.package,
            title: h3.spec.title,
            callable: h3_edit,
            fields: &fields,
            reserved: &[],
            doc: &doc,
            own: Some(3),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };

        // 1. A rewrite that mixes Mara's and Jay's sheets doesn't tell who is who in its scene: the person's own words are sent.
        let mixup = EnhancedPrompt {
            prompt: Some("subject_definitions:\nThe person in <Mara.face> and <Jay.body> is <Subject 1>.\n<Subject 2> uses <Jay.face> and <Mara.face>.\n\nsummary:\n[video editing] <Subject 1> greets <Subject 2> in the courtyard.\n\nretention_analysis:\n<Subject 1>: fully_preserved - crimson wool cloak.\n<Subject 2>: partially_preserved - slate chore jacket.\n\ndetailed_description:\n[Shot 1] <Subject 1> nods toward <Subject 2>.".into()),
            selected_references: vec!["Mara.face".into(), "Jay.face".into(), "Jay.body".into()],
            ..Default::default()
        };
        let grounded = bind(&Call { enhanced: Some(&mixup), ..base_call }).unwrap();
        let text = grounded.payload["prompt"]["text"].as_str().unwrap();
        let defs_section = text.split("summary:").next().unwrap();
        assert!(
            defs_section.contains("<Subject 1> is one person. Use <Picture 1> for facial identity only."),
            "Subject 1 must bind ONLY <Picture 1> (face-only): {defs_section}"
        );
        assert!(
            defs_section.contains("<Subject 2> is one person. Use the facial features from <Picture 2> and the build and clothing from <Picture 3>. Show the person once, without the sheet layout. slate chore jacket"),
            "Subject 2 must bind ONLY <Picture 2> (face) and <Picture 3> (body): {defs_section}"
        );
        assert!(
            !defs_section.contains("The person in") && !defs_section.contains("<Subject 2> uses"),
            "model-written mixed subject lines must be stripped completely: {defs_section}"
        );
        assert!(grounded.warnings.iter().any(|w| w == character::WHO_IS_WHO), "{:?}", grounded.warnings);
        assert!(!text.contains("crimson wool cloak"), "face-only Subject 1 must never leak wardrobe: {text}");
        assert!(text.contains("<Subject 1>: partially_preserved - keep the facial identity only."), "{text}");

        // 2. A rewrite that puts face-only `<Subject 1>` onto a multi-person clothing line inside
        //    `retention_analysis:` MUST NEVER let `<Subject 1>` pull clothes/body details from it.
        let mixed_retention = EnhancedPrompt {
            prompt: Some("subject_definitions:\n<Subject 1> is <Mara.face>.\n<Subject 2> is <Jay>.\n\nsummary:\n[video editing] Walk.\n\nretention_analysis:\n<Subject 1> and <Subject 2>: fully_preserved - keep their stolen velvet coats.\n\ndetailed_description:\n[Shot 1] Both walk forward.".into()),
            selected_references: vec!["Mara.face".into(), "Jay.face".into(), "Jay.body".into()],
            ..Default::default()
        };
        let safe = bind(&Call { enhanced: Some(&mixed_retention), ..base_call }).unwrap();
        let safe_text = safe.payload["prompt"]["text"].as_str().unwrap();
        assert!(
            !safe_text.contains("stolen velvet coats"),
            "face-only subject must never pull clothes from a multi-person retention line: {safe_text}"
        );
        assert!(
            safe_text.contains("<Subject 1>: partially_preserved - keep the facial identity only."),
            "fallback must enforce clean face-only retention: {safe_text}"
        );
        assert!(
            safe.warnings.iter().any(|w| w.contains("face-only Character retention")),
            "expected warning on mixed face-only retention fallback: {:?}",
            safe.warnings
        );
    }

    #[test]
    fn character_swap_edit_guards_required_reference_against_omission() {
        let dir = tempfile::tempdir().unwrap();
        let hash = |c: char| format!("sha256:{}", c.to_string().repeat(64));
        let mut lock = Lock::default();
        for (c, ext) in [('a', "png"), ('b', "png"), ('c', "mp4")] {
            lock.files.insert(
                hash(c),
                folder::File {
                    sha256: hash(c),
                    path: format!("files/{c}.{ext}"),
                    here: true,
                    ..Default::default()
                },
            );
        }
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "donor-id".into(),
                    name: "Donor".into(),
                    at: None,
                    fields: vec![("node_kind".into(), json!("image"))],
                },
                Boxed {
                    id: "jay-id".into(),
                    name: "Jay".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        (
                            "character".into(),
                            json!({
                                "raws": [],
                                "looks": [{
                                    "id": "default",
                                    "name": "Default",
                                    "approved": "t1",
                                    "takes": [{"id": "t1", "face": hash('a'), "body": hash('b'), "description": "indigo jacket"}]
                                }]
                            }),
                        ),
                    ],
                },
                Boxed {
                    id: "clip-id".into(),
                    name: "Clip".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("approved".into(), json!("c".repeat(64))),
                    ],
                },
                Boxed {
                    id: "swap-single".into(),
                    name: "SwapSingle".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("tool".into(), json!("minimax-h3/edit")),
                        ("edit".into(), json!("character_swap")),
                        ("prompt".into(), json!("<Edit:Clip> Replace dancer with <Donor>")),
                    ],
                },
                Boxed {
                    id: "swap-char".into(),
                    name: "SwapChar".into(),
                    at: None,
                    fields: vec![
                        ("node_kind".into(), json!("video")),
                        ("tool".into(), json!("minimax-h3/edit")),
                        ("edit".into(), json!("character_swap")),
                        ("prompt".into(), json!("<Edit:Clip> Replace dancer with <Jay>")),
                    ],
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
        let mut stand = doc.stand(&lock);
        stand[0].files = Some(Files::from([("image".into(), hash('a'))]));
        let gone = BTreeSet::new();
        let h3 = api::builtins::find("minimax-h3").unwrap();
        let h3_iface = h3.interface();
        let h3_edit = h3_iface.callables.iter().find(|c| c.name == "edit").unwrap();

        // 1. Single swap donor reference is automatically pinned (`locked_include = true`) in
        //    `PromptBundle` and kept by Stage 3 even if an enhanced prompt tries to omit it!
        let single_fields = doc.inputs_of(3);
        let single_call = Call {
            name: "SwapSingle",
            tool: "minimax-h3/edit",
            package: h3.package,
            title: h3.spec.title,
            callable: h3_edit,
            fields: &single_fields,
            reserved: &[],
            doc: &doc,
            own: Some(3),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: None,
        };
        let (bundle, _) = crate::enhance::compile_project_bundle(&single_call, &[])
            .unwrap()
            .unwrap();
        assert_eq!(bundle.ref_limits.as_ref().and_then(|l| l.min_total), Some(1));
        let donor_asset = bundle.find_asset("Donor").expect("Donor in bundle");
        assert!(donor_asset.locked_include, "sole swap donor must be pinned so Qwen-4 cannot drop it");
        let omit_donor = EnhancedPrompt {
            prompt: Some("subject_definitions:\n- <Donor>: dancer\ndetailed_description:\n[Shot 1] <Donor> dances.".into()),
            selected_references: vec![],
            omitted_references: vec!["Donor".into()],
            ..Default::default()
        };
        let bound_single = bind(&Call { enhanced: Some(&omit_donor), ..single_call }).unwrap();
        // One it chose that nothing here goes by is refused, not left out.
        let lost = EnhancedPrompt { selected_references: vec!["Donor".into(), "Dancer".into()], omitted_references: vec![], ..omit_donor.clone() };
        let refused = bind(&Call { enhanced: Some(&lost), ..single_call }).map(drop).unwrap_err();
        assert!(refused.code == BROKEN && refused.message.contains("uses Dancer,"), "{}", refused.message);
        assert!(!finds_chosen(&Call { enhanced: Some(&lost), ..single_call }) && finds_chosen(&Call { enhanced: Some(&omit_donor), ..single_call }));
        assert_eq!(
            bound_single.payload["prompt"]["references"].as_array().unwrap().len(),
            1,
            "sole required swap donor must not be dropped"
        );
        // One kept from before, which has the edited clip as a reference too, sends it once.
        let mut twice = single_fields.clone();
        twice.insert("prompt".into(), json!("<Edit:Clip> Replace the dancer of <Clip> with <Donor>"));
        let kept = EnhancedPrompt {
            prompt: Some("subject_definitions:\n- <Donor>: dancer\ndetailed_description:\n[Shot 1] <Donor> dances in <Clip>.".into()),
            selected_references: vec!["Donor".into(), "Clip".into()],
            omitted_references: vec![],
            ..Default::default()
        };
        let sent = bind(&Call { fields: &twice, enhanced: Some(&kept), ..single_call }).unwrap().payload;
        assert_eq!(sent["prompt"]["references"].as_array().unwrap().len(), 1, "{sent:?}");
        assert!(sent["prompt"]["text"].as_str().unwrap().contains("dances in the guide video."), "{sent:?}");

        // 2. Multi-sheet character on `character_swap`: omitting ALL sheets (`[]`) is refused
        //    cleanly with `reference_required` before starting a run!
        let char_fields = doc.inputs_of(4);
        let omit_all = EnhancedPrompt {
            prompt: Some("integrated_multimodal_description:\n[Shot 1] Someone dances.".into()),
            selected_references: vec![],
            omitted_references: vec!["Jay.face".into(), "Jay.body".into()],
            ..Default::default()
        };
        let err = bind(&Call {
            name: "SwapChar",
            tool: "minimax-h3/edit",
            package: h3.package,
            title: h3.spec.title,
            callable: h3_edit,
            fields: &char_fields,
            reserved: &[],
            doc: &doc,
            own: Some(4),
            lock: &lock,
            stand: &stand,
            gone: &gone,
            pickup: None,
            inline: &[],
            enhanced: Some(&omit_all),
        })
        .expect_err("character_swap with all swap references omitted must be refused");
        assert_eq!(err.code, "reference_required");

        // 3. The same for a swap that the rewriter chose where nobody set the kind (`cl-1844`). A box that names nobody to swap in
        //    goes with the swap it has, by hand or from a saved rewrite: nothing was left out of it.
        for (words, kind, chosen, refused) in [
            ("<Edit:Clip> Replace the dancer with <Jay>", None, "character_swap", true),
            ("<Edit:Clip> Replace the dancer with <Jay>", None, "vfx_edit", false),
            ("<Edit:Clip> Replace the dancer with <Jay>", Some("vfx_edit"), "character_swap", false),
            ("<Edit:Clip> Replace the dancer with a knight", None, "character_swap", false),
            ("<Edit:Clip> Replace the dancer with a knight", Some("character_swap"), "vfx_edit", false),
        ] {
            let mut fields = char_fields.clone();
            fields.insert("prompt".into(), json!(words));
            match kind {
                Some(kind) => fields.insert("edit".into(), json!(kind)),
                None => fields.remove("edit"),
            };
            let left_out = if words.contains("<Jay>") { omit_all.omitted_references.clone() } else { vec![] };
            let saved = EnhancedPrompt { omitted_references: left_out, inferred_params: BTreeMap::from([("edit".into(), json!(chosen))]), ..omit_all.clone() };
            let bound = bind(&Call { name: "SwapChar", fields: &fields, own: Some(4), enhanced: Some(&saved), ..single_call });
            match bound {
                Err(err) => assert!(refused && err.code == "reference_required", "{words}, {kind:?}, {chosen}: {}", err.message),
                Ok(bound) => {
                    assert!(!refused, "{words}, {kind:?}, {chosen}");
                    assert_eq!(bound.payload["edit"], json!(kind.unwrap_or(chosen)), "{words}");
                }
            }
        }
    }
}
