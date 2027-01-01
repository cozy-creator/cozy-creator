//! cl-1692: a project that a newer Cozy wrote opens in this one, and all that this one doesn't know of it is there once it's saved. No list of
//! places: a field is put into each object that `full`'s project holds, one at a time. `full` names every field of the types it keeps, so
//! a new one doesn't compile until it's in there.
use std::{collections::{BTreeMap, BTreeSet}, path::Path, sync::Arc};

use api::{
    calcifer::{Agreed, On, goes, project::{AutoRouteLora, AutoRouteProvenance, By, Called, Card, Clip, Framing, LookedAt, Made, Pickup, Returned}},
    error::{ErrorInner, Kind},
    ids::RunId,
};
use automerge::{AutoCommit, ObjId, ObjType, ROOT, ReadDoc as _, Value as AmValue, transaction::Transactable as _};
use axum::{body::Bytes, extract::State, http::HeaderMap};
use rusqlite::Connection;
use serde_json::{Map, Value, json};

use super::{
    chat, chat_fit, chat_line, chat_work, db,
    folder::{Along, Asset, Ask, Bound, Coming, FILMS, Failed, File, Lock, MadeFor, OfShot, Owed, Pending, RunFile, Take, Target, Tried, UpscaleOf, Version, WalkFile, Without},
    format::EnhancedPrompt,
    functions, history,
    migrate_tests::build_test_api,
    written::{Boxed, Written},
};
use crate::{compaction, rentals::RenderOrder};

const NEW: &str = "from_a_newer_cozy";
const BOX: &str = "lantern";
/// Words that a save takes from somewhere else, or that this test's writes: what stood there goes, known or not.
const WRITTEN_ANEW: [&str; 10] = [
    "document.assets.*.held_media[]", "document.assets.*.name", "document.assets.*.versions.*.file_exts.*", "document.boxes.*.fields.prompt", "document.boxes.*.field_order[]", "document.head_order[]",
    "document.history.*.record.uid", "document.identity.name", "lock_files.record.ext", "walk.record.walk.messages[].text",
];
/// Rows made of the document's, which each commit writes with it.
const OF_THE_DOCUMENT: [&str; 6] = ["head", "boxes", "fields", "canvas", "crdt_document", "crdt_tail"];

fn sha(digit: char) -> String {
    format!("sha256:{}", digit.to_string().repeat(64))
}

fn run_id() -> RunId {
    RunId::mint([7; 12])
}

fn target() -> Target {
    Target { on: vec![On::Machine("harbour".into())], hub: "http://127.0.0.1:9".into(), any: false }
}

fn refusal() -> api::error::Error {
    api::error::Error::from_inner(ErrorInner {
        kind: Kind::Capacity, code: "no_room".into(), message: "It didn't fit.".into(), remedy: Some("Make room.".into()), next: vec!["cozy status".into()],
        cause: Some("disk".into()), retry_after_s: Some(3), metadata: Some(json!({"free": 1})), status: None,
    })
}

fn summed() -> chat::Summed {
    let file = |n| compaction::File { n, kind: "image".into(), sha256: sha('2'), name: "pier".into() };
    let summary = compaction::Summary { text: "They want fog.".into(), files: vec![file(1)], unseen: vec![file(2)], asked: Some(json!({"text": "More fog.", "references": []})) };
    chat::Summed { summary, from: Some("take-0".into()), answer: true }
}

fn at() -> LookedAt {
    LookedAt { box_id: Some("box-2".into()), take: Some("take-1".into()), segment: Some(1), selected: vec!["box-1".into()] }
}

fn turn() -> chat::Turn {
    let did = chat::Did {
        output: "Read it.".into(), said: "Read pier".into(), failed: true, file: Some(chat::Looked { name: "pier".into(), kind: "image".into(), sha256: sha('2'), of: Some(sha('3')) }),
        saw: Some(chat::Saw { name: "pier".into(), id: "box-2".into(), etag: "\"e\"".into(), rev: Some("4".into()) }),
        again: true, refused: vec!["pier".into()], made: vec![Made { box_id: "box-2".into(), name: "pier".into(), takes: vec!["take-1".into()] }],
    };
    chat::Turn {
        after: Some("take-0".into()), prompt: json!({"text": "A lamp in the fog", "references": [{"key": "pier", "file": sha('2')}]}), field: "words".into(), pasted: vec![(0, 2)],
        told: "The project has two boxes.".into(), returned: vec![Returned { call: "call-0".into(), output: "done".into() }], at: Some(at()),
        calls: vec![Called { id: "call-1".into(), name: "read_box".into(), arguments: "{}".into(), own: true, did: "Read pier".into(), failed: true, made: vec![] }],
        thinking: "Look first.".into(), functions: BTreeSet::from(["read_box".into()]), did: BTreeMap::from([("call-1".into(), did)]), again: true, ended: "It stopped.".into(),
        room: Some(compaction::Room { tokens: 10, fits: 100, target: 50, short_of_ram: true }), summed: Some(summed()), ahead: Some(summed()),
        unsummed: Some(chat_fit::Unsummed { why: "Too short.".into(), tokens: 10, stopped: true }),
    }
}

fn version(number: u32) -> Version {
    let shot = goes::Shot {
        same: goes::Same { look: "ink".into(), people: vec!["Orla, a keeper in a yellow coat".into()], place: "a pier".into(), light: "dusk".into(), camera: "still".into(), sound: "gulls".into(), music: "none".into() },
        segments: vec![goes::Part { start: 0, end: 24, prompt: "She lights the lamp.".into(), ends: "It burns.".into(), sent: "She lights the lamp.".into(), latents: Some(sha('3')), execution_ms: 5 }],
        asked: 2,
    };
    let routed = AutoRouteProvenance {
        router_model: Some("router".into()), tool: "painter/image".into(), checkpoint: Some("ink".into()), loras: vec![AutoRouteLora { model: "fog".into(), strength: Some(0.5) }],
        params: BTreeMap::from([("steps".into(), json!(8))]), prompt: "A lamp".into(), negative_prompt: Some("rain".into()), rationale: Some("ink suits it".into()), better: None, warnings: vec!["slow".into()],
    };
    Version {
        id: format!("take-{number}"), number, original_number: Some(number), created_at_ms: Some(1_000 + i64::from(number)), inputs: "0011223344556677".into(), files: BTreeMap::from([("still-1".into(), sha('1'))]),
        metadata: BTreeMap::from([("still-1".into(), Map::from_iter([("orbit".into(), json!({"yaw": 3}))]))]), seed: Some(9), imported: true, seams: Some(vec![24]), shot: Some(shot), of_shot: None, upscale_of: None,
        run: Some(4), run_id: Some(run_id()), execution_ms: 12, tool: Some("painter/image".into()), pickup: Some(Pickup { take: "<pier.1>".into(), out_frame: 3 }), turn: Some(turn()),
        clips: vec![Clip { clip: "<pier>".into(), first: Some(0), out: Some(9), frames: Some(9), framing: Some(Framing::Fit), at: Some(4), row: Some(1), sha256: Some(sha('2')) }], fps: 24.0,
        without: vec![Without { piece: "part_2".into(), why: "no version yet".into(), absent: true }], warnings: vec!["Soft.".into()], text: Some(format!("A lamp, {number}")),
        fields: Some(Map::from_iter([("prompt".into(), json!("A lamp"))])), with: Some("painter/upscale".into()), routed: Some(routed), inferred_params: BTreeMap::from([("steps".into(), json!(8))]), selected_references: vec!["pier".into()], omitted_references: vec!["pier.face".into()],
        request: Some(Map::from_iter([("prompt".into(), json!({"text": "A lamp"})), ("steps".into(), json!(8))])), failure: Some(refusal()),
    }
}

fn film() -> Version {
    let says = MadeFor { inputs: "0a".into(), along: vec![Along { frame: 12, inputs: "0b".into(), until: Some(80) }] };
    let of = OfShot { shot: "shot-1".into(), made_for: BTreeMap::from([(says.key(), says)]), seq: 2, frames: 120, holds: 124, offset: 22, carry: 39, asked: "take-3".into() };
    Version { text: None, of_shot: Some(of), ..version(FILMS + 1) }
}

fn upscale() -> Version {
    let of = UpscaleOf { take: "take-1".into(), size: "2K".into(), nth: 1 };
    // The rest of a version is gone through in the others: each place more is a Calcifer started more.
    Version {
        id: format!("take-{}", FILMS + 2), number: FILMS + 2, created_at_ms: Some(1_900), files: BTreeMap::from([("still-1".into(), sha('1'))]), upscale_of: Some(of), ..Version::default()
    }
}

fn boxes() -> Vec<Boxed> {
    let rewrite = EnhancedPrompt {
        prompt: Some("A brass lamp glows in sea fog.".into()), negative_prompt: Some("rain".into()), active: true, basis: Some("0123".into()), rewriter: Some("qwen4".into()),
        rewriter_label: Some("Qwen-4".into()), checkpoint: Some("qwen4".into()), reused: Some(true), timing_ms: Some(7), inferred_params: BTreeMap::from([("steps".into(), json!(8))]), selected_references: vec!["pier".into()], omitted_references: vec!["pier.face".into()], pinned_references: vec!["pier".into()],
        workflow: Some(api::workflow::WorkflowChoice { keyword: "Edit".into(), on: Some("pier".into()) }),
    };
    let timeline = json!({
        "version": 1, "fps": {"num": 24, "den": 1}, "frames": 240, "source": {"at": 0, "in": 0, "out": 120, "take_id": "take-1", "sha256": sha('1')},
        "generate": [{"id": "span-1", "start": 120, "end": 240, "prompt": "The fog lifts.", "cut": true, "same": {"look": "ink"}, "segments": [{"start": 120, "end": 240, "prompt": "It lifts.", "ends": "Clear."}]}],
    });
    let boxed = |id: &str, name: &str, fields: Value| Boxed { id: id.into(), name: name.into(), fields: fields.as_object().unwrap().clone().into_iter().collect(), at: None };
    vec![
        boxed("box-1", BOX, json!({
            "tool": "painter/image", "node_kind": "video", "asset_type": "prop", "prompt": "A lamp in the fog", "tone-1": "cold", "description": "A brass lamp", "selected_version": 1, "selected_version_id": "take-1",
            "approved": "111111111111", "starred": true, "rewriter": "qwen4", "models": {"model": {"ref": "ink"}}, "lora": [{"ref": "fog", "strength": 0.5}],
            "enhanced": {"painter/image@ink": rewrite.to_value()}, "video_timeline": timeline,
        })),
        boxed("box-2", "pier", json!({
            "node_kind": "image", "asset_type": "character",
            "character": {"looks": [{"id": "look-1", "name": "Coat", "image": sha('1'), "refs": [sha('2')]}], "raws": ["<lantern.1>"], "rawPins": [sha('1')], "selected": "look-1"},
        })),
        boxed("box-3", "cut", json!({"tool": "cozy/edit", "fps": 24, "tracks": [{"clips": [{"clip": "<lantern>", "in": 0, "out": 9}]}]})),
    ]
}

fn walk() -> WalkFile {
    let next = chat::Next { field: "prompt".into(), after: Some("take-0".into()), asks: true, pasted: vec![(0, 1)], waited: true, returned: vec![Returned { call: "call-1".into(), output: "ok".into() }], at: Some(at()), again: true, refused: Some((compaction::Room { tokens: 9, fits: 8, target: 7, short_of_ram: true }, Some(summed()))) };
    let take = |key: &str| Take {
        key: key.into(), asset: BOX.into(), number: 3, created_at_ms: Some(1_003), asked_as: "0123".into(), reads: BTreeSet::from(["take-0".into()]), target: target(), approve: true, pickup: Some(Pickup { take: "<pier.1>".into(), out_frame: 3 }),
        chat: Some(next.clone()), character_look: Some("look-1".into()), with: Some(api::calcifer::project::With { tool: "painter/upscale".into(), fields: Map::from_iter([("image".into(), json!("<self.1>"))]), of: Some("take-1".into()) }), draft: Some(super::draft_takes::Drafted { id: "draft-1".into(), said: "0123".into() }), video_shot: Some("shot-1".into()), video_span: Some("span-1".into()), seed: Some(4), rewriter: Some("off".into()), no_enhance: true, roomless: 1,
    };
    let landed = RunFile { id: "row-2".into(), run_id: Some(run_id()), run: 4, function: "painter/image".into(), output: "image".into(), sha256: sha('1') };
    let work = |waits| chat_work::Work { name: BOX.into(), target: target(), waits: Some(chat_work::Waits { call: "call-1".into(), what: waits }) };
    let wants = functions::Wants { what: "render pier".into(), takes: BTreeMap::from([("pier-1".into(), 2)]), of: BTreeMap::from([("box-2".into(), "pier".into())]) };
    let started = functions::Started { ask: "render-1".into(), jobs: vec![("take-9".into(), "pier".into())], said: vec!["One picture.".into()] };
    let message = chat_line::Message { key: "take-8".into(), of: "box-1".into(), text: "And gulls?".into(), pasted: vec![(0, 1)], after: Some("take-1".into()), returned: vec![Returned { call: "call-1".into(), output: "ok".into() }], target: target(), at: Some(at()), goes: chat_line::Goes::Held, failure: Some(refusal()) };
    WalkFile {
        bound: None,
        pending: super::owed::OnItsWay::given(BTreeMap::from([("take-7".into(), Pending { kind: "image".into(), job: "take-7".into(), ask: "render-1".into(), asset: BOX.into(), version: version(7), run: 6, take: Some(Box::new(take("take-7"))), words: Some("text".into()), target: target(), stopped: true, box_id: "box-1".into() })])),
        walk: Owed {
            asks: vec![Ask { id: "render-1".into(), digest: "asked-1".into(), target: target(), sent: BTreeSet::from(["pier".into()]), takes: vec![take("take-3")].into(), order: Some(RenderOrder { sku: "small".into(), gpus: Some(1), agreed: Agreed { usd_micros_per_hour: 5 } }), ..Default::default() }].into(),
            asked: BTreeMap::from([("key-1".into(), "digest".into())]), renames: vec![("lamp".into(), BOX.into())],
            runs: BTreeMap::from([(6, Some(Coming { name: BOX.into(), id: "take-7".into(), number: 7, take: false }))]), landing: vec![landed],
            works: BTreeMap::from([
                ("take-1".into(), work(chat_work::Waited::Yes { wants: wants.clone(), given: json!({"box": "pier"}) })),
                ("take-2".into(), work(chat_work::Waited::End(started))),
            ]),
            open: vec![chat_work::Open { answer: "take-3".into(), work: work(chat_work::Waited::Yes { wants, given: json!({"box": "pier"}) }), stood: BTreeMap::from([("box-2".into(), "\"e\"".into())]) }],
            sums: BTreeMap::from([("take-1".into(), chat_fit::Sum { name: BOX.into(), target: target() })]), messages: vec![message],
        },
        unread: vec![], anew: false,
    }
}

/// A project with all of its own that one can keep, in the folder `dir`: a field left empty here is seen by no test that goes by it.
pub(super) fn full(dir: &Path) {
    let asset = Asset {
        id: "box-1".into(), name: BOX.into(), kind: "image".into(), versions: vec![version(1)], numbered: 3, discarded: vec![version(2)], films: vec![film(), upscale()], tried: Some(Tried { inputs: "00".into(), seed: 9 }),
        failed: Some(Failed { inputs: Some("00".into()), error: refusal(), run: Some(4) }), upscales_failed: BTreeMap::from([("take-1".into(), api::calcifer::project::UpscaleFailed { id: "take-9".into(), error: refusal(), run: Some(5) })]), deleted_ms: None, held: Some(sha('4')), held_media: BTreeSet::from([sha('5')]), unread: vec![],
    };
    let file = |digit| (sha(digit), File { ext: ".png".into(), machine: "harbour".into(), length: 5, parts: vec![tensorfs::format::ObjectRef { sha256: "6".repeat(64), length: 5 }], row: true, ..File::default() });
    let lock = Lock {
        files: BTreeMap::from(['1', '2', '3', '4', '5'].map(file)), assets: BTreeMap::from([(BOX.into(), asset)]),
        runs: vec![RunFile { id: "row-1".into(), run_id: Some(run_id()), run: 4, function: "painter/image".into(), output: "image".into(), sha256: sha('1') }],
        reserved: BTreeMap::from([("painter".into(), vec!["glow".into()])]), makes: BTreeMap::from([("painter/image".into(), "image".into())]), releases: BTreeMap::from([("painter@1 hub".into(), "digest".into())]), workflows: BTreeMap::from([("painter".into(), api::workflow::Workflows { ordinary: BTreeMap::from([("image".into(), "image".into())]), flows: vec![], files: vec!["first_frame".into()], slots: BTreeMap::new() })]), ..Lock::default()
    };
    let card = Card { x: 1.0, y: 2.0, w: Some(3.0), collapsed: true };
    let written = Written { head: vec![("defaults".into(), json!({"image": {"tone-1": "warm"}}))], boxes: boxes() };
    let undone = json!({"at_ms": 5, "by": By { via: "page".into(), client: Some("tab".into()) }, "except": ["pier"]});
    let op = |id: u64, changes: Value, undone: Option<Value>| db::OpRow {
        uid: format!("edit-{id}"), id, at_ms: id as i64, by: json!(By { via: "page".into(), client: Some("tab".into()) }).to_string(), words: "Changed it".into(), edits: "[\"tag\"]".into(), changes: changes.to_string(), undone: undone.map(|undone| undone.to_string()), scope: "canvas".into(),
    };
    let changes = json!([
        {"kind": "asset", "name": "gone", "before": boxes()[1], "after": null},
        {"kind": "card", "name": BOX, "before": card, "after": null},
        {"kind": "take", "name": BOX, "id": "take-2", "number": 2, "noun": "version", "before": "listed", "after": "discarded"},
        {"kind": "metadata", "name": BOX, "id": "take-1", "number": 1, "noun": "version", "output": "still-1", "before": {}, "after": {"orbit": {"yaw": 3}}},
        {"kind": "renamed", "from": "lamp", "to": BOX},
    ]);
    let ops = [op(1, changes, Some(undone)), op(2, json!([{"kind": "fields", "name": BOX, "fields": {"tone-1": ["warm", "cold"]}}]), None)];
    let stored = db::Stored {
        canvas: Arc::new(BTreeMap::from([(BOX.into(), db::CardRow { name: BOX.into(), card, seq: 1, by: "tab".into() })])),
        lock: Arc::new(lock), walk: Arc::new(walk()), measured: Arc::new(BTreeMap::from([(sha('1'), serde_json::from_value(json!({"width": 8, "height": 8})).unwrap())])),
        written: Arc::new(written.clone()), ..Default::default()
    };
    let at = dir.join(db::DB);
    db::create(&at, &stored, &ops, &[("asked-1".into(), written.snapshot().1)]).unwrap();
    db::set_identity(&mut db::open(&at).unwrap(), &at, "project-newer", "Harbour", None).unwrap();
}

/// What a newer Cozy does otherwise at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// Another field, in an object.
    Field,
    /// A word this one doesn't know, where one is.
    Word,
}

/// Goes through what a project says, and at the place `at` puts something new in; else it counts the places, or finds what's new.
struct Visit {
    way: Way,
    at: Option<usize>,
    /// At each place in one go.
    all: bool,
    seen: Vec<String>,
    /// Where something new is, and how often.
    found: BTreeMap<String, usize>,
}

/// A word a field can be called. What somebody named has another sign in it in `full`.
fn plain(key: &str) -> bool {
    key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
}

/// An object whose keys are names somebody gave, not fields.
fn names(map: &Map<String, Value>) -> bool {
    map.keys().any(|key| !plain(key))
}

fn step(key: &str) -> &str {
    if plain(key) { key } else { "*" }
}

fn inner(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok().filter(|value: &Value| value.is_object() || value.is_array())
}

impl Visit {
    /// Whether this is the place.
    fn here(&mut self, place: &str) -> bool {
        self.seen.push(place.to_owned());
        self.all || self.at == Some(self.seen.len() - 1)
    }

    fn object(&mut self, map: &mut Map<String, Value>, place: &str) {
        if map.contains_key(NEW) {
            *self.found.entry(place.to_owned()).or_default() += 1;
        }
        let named = names(map);
        if !named && self.way == Way::Field && self.here(place) {
            map.insert(NEW.into(), json!({"kept": true}));
            if !self.all { return; }
        }
        for (key, value) in map.iter_mut().filter(|(key, _)| *key != NEW) {
            self.value(value, &format!("{place}.{}", step(key)));
        }
    }

    fn value(&mut self, value: &mut Value, place: &str) {
        match value {
            Value::Object(map) => self.object(map, place),
            Value::Array(items) => items.iter_mut().for_each(|item| self.value(item, &format!("{place}[]"))),
            Value::String(text) => self.text(text, place),
            _ => {}
        }
    }

    fn text(&mut self, text: &mut String, place: &str) {
        if let Some(mut value) = inner(text) {
            self.value(&mut value, place);
            *text = value.to_string();
            return;
        }
        if text == NEW {
            *self.found.entry(place.to_owned()).or_default() += 1;
        }
        if self.way == Way::Word && self.here(place) {
            NEW.clone_into(text);
        }
    }

    fn document(&mut self, doc: &mut AutoCommit, object: &ObjId, place: &str) {
        let list = doc.object_type(object).unwrap() == ObjType::List;
        let keys: Vec<automerge::Prop> = if list { (0..doc.length(object)).map(automerge::Prop::Seq).collect() } else { doc.keys(object).map(automerge::Prop::Map).collect() };
        let held: Map<String, Value> = keys.iter().filter_map(|key| match key { automerge::Prop::Map(key) => Some((key.clone(), Value::Null)), _ => None }).collect();
        if held.contains_key(NEW) {
            *self.found.entry(place.to_owned()).or_default() += 1;
        }
        let named = names(&held);
        if !list && !named && self.way == Way::Field && self.here(place) {
            let new = doc.put_object(object, NEW, ObjType::Map).unwrap();
            doc.put(&new, "kept", true).unwrap();
            if !self.all { return; }
        }
        for key in keys {
            let at = match &key { automerge::Prop::Seq(_) => format!("{place}[]"), automerge::Prop::Map(key) if key == NEW => continue, automerge::Prop::Map(key) => format!("{place}.{}", step(key)) };
            let Some((value, id)) = doc.get(object, key.clone()).unwrap() else { continue };
            let was = match value {
                AmValue::Object(ObjType::Text) => doc.text(&id).unwrap(),
                AmValue::Object(_) => { self.document(doc, &id, &at); continue }
                AmValue::Scalar(value) => match value.as_str() { Some(text) => text.to_owned(), None => continue },
            };
            let mut text = was.clone();
            self.text(&mut text, &at);
            if text != was {
                doc.put(object, key, text).unwrap();
            }
        }
    }

    /// The whole project in `dir`, its rows and its document.
    fn project(mut self, dir: &Path) -> Self {
        let at = dir.join(db::DB);
        let conn = Connection::open(&at).unwrap();
        conn.busy_timeout(std::time::Duration::from_secs(5)).unwrap();
        let list = |of: &str| conn.prepare(of).unwrap().query_map([], |row| row.get::<_, String>(0)).unwrap().map(Result::unwrap).collect::<Vec<_>>();
        for table in list("SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name").iter().filter(|table| !OF_THE_DOCUMENT.contains(&table.as_str())) {
            for column in list(&format!("SELECT name FROM pragma_table_info('{table}') WHERE pk = 0 ORDER BY cid")) {
                for was in list(&format!("SELECT DISTINCT CAST({column} AS TEXT) FROM {table} WHERE json_valid({column}) AND json_type({column}) IN ('object', 'array')")) {
                    if table == "meta" && list("SELECT value FROM meta WHERE key IN ('rows_at', 'conflicts')").contains(&was) { continue }
                    let mut text = was.clone();
                    self.text(&mut text, &format!("{table}.{column}"));
                    if text != was && (self.all || self.at.is_some()) {
                        conn.execute(&format!("UPDATE {table} SET {column} = ?1 WHERE CAST({column} AS TEXT) = ?2"), [&text, &was]).unwrap();
                    }
                }
            }
        }
        let mut doc = db::document(&conn, &at).unwrap().doc;
        self.document(&mut doc, &ROOT, "document");
        // The rows stand at the document they were made of.
        if (self.all || self.at.is_some()) && doc.pending_ops() > 0 {
            doc.commit();
            db::set_document(&conn, &mut doc);
            conn.execute("DELETE FROM meta WHERE key = 'rows_at'", []).unwrap();
        }
        self
    }
}

fn visit(way: Way, at: Option<usize>, dir: &Path) -> Visit {
    Visit { way, at, all: false, seen: vec![], found: BTreeMap::new() }.project(dir)
}

/// A field that no Cozy knows in each object of the project in `dir`.
pub(super) fn new_everywhere(dir: &Path) {
    drop(Visit { way: Way::Field, at: None, all: true, seen: vec![], found: BTreeMap::new() }.project(dir));
}

/// The project in `dir`, opened as a person's is, and each record of it changed as the edits of one are.
async fn opened_and_saved(way: Way, root: &Path, dir: &Path) -> Result<(), String> {
    let api = build_test_api(root);
    let done = saved_in(&api, way, dir).await;
    // Ended for good, as each holds 10 MB and there are over a thousand places.
    api.down().await.map_err(|error| format!("Calcifer doesn't end: {}", error.message))?;
    api.machines.close();
    api.calcifer.close();
    done
}

async fn saved_in(api: &std::sync::Arc<crate::api::Api>, way: Way, dir: &Path) -> Result<(), String> {
    let said = |what: &str, error: api::error::Error| format!("{what}: {}", error.message);
    let project = api.projects.open(api, dir).map_err(|error| said("not opened", error))?;
    let folder = &project.folder;
    super::format::Doc::load(folder).map_err(|error| said("its boxes aren't read", error))?;
    let failed = |error| said("not saved", error);
    let undone = history::undo(State(api.clone()), axum::extract::Path(project.id.clone()), HeaderMap::new(), Ok(Bytes::from_static(b"{}"))).await;
    if let Err(error) = undone && way == Way::Field {
        return Err(said("not undone", error.0));
    }
    folder.edit(|written| {
        for held in &mut written.boxes {
            held.set("prompt", json!("Another lamp"));
            if let Some(rewrites) = held.get("enhanced").cloned() {
                let mut kept = super::format::enhanced_held(Some(&rewrites)).0;
                kept.values_mut().for_each(|rewrite| rewrite.active = false);
                held.set("enhanced", super::format::enhanced_over(&rewrites, super::format::enhanced_to_value(&kept)));
            }
        }
        Ok(())
    }).map_err(failed)?;
    folder.edit_canvas(|canvas| {
        canvas.values_mut().for_each(|row| row.card.x += 1.0);
        Ok(())
    }).map_err(failed)?;
    folder.update_lock(|lock| {
        for held in lock.assets.values_mut() {
            held.numbered += 1;
            held.versions.iter_mut().chain(&mut held.discarded).chain(&mut held.films).for_each(|version| version.execution_ms += 1);
        }
        lock.files.values_mut().for_each(|file| file.length += 1);
        lock.runs.insert(0, RunFile { id: "row-0".into(), ..lock.runs[0].clone() });
    }).map_err(failed)?;
    folder.update_walk(|walk| {
        walk.pending.values_mut().for_each(|pending| pending.run += 1);
        let first = Ask { id: "render-0".into(), ..Ask::default() };
        walk.walk.asks = std::iter::once(first).chain(std::mem::take(&mut walk.walk.asks)).collect();
        walk.walk.messages.iter_mut().for_each(|message| message.text.push('!'));
        walk.walk.landing.iter_mut().for_each(|row| row.run += 1);
    }).map_err(failed)?;
    folder.close_connections(true, std::time::Instant::now() + std::time::Duration::from_secs(5)).map_err(failed)?;
    Ok(())
}

/// What becomes of something new at each place: a line for each where it isn't well.
async fn at_each_place(way: Way) -> (usize, Vec<String>) {
    let kept = tempfile::tempdir().unwrap();
    let dir = kept.path().join("harbour");
    std::fs::create_dir(&dir).unwrap();
    full(&dir);
    let places = visit(way, None, &dir).seen;
    opened_and_saved(way, kept.path(), &dir).await.expect("with nothing new in it, it opens and is saved");
    let mut wrong = vec![];
    for (at, place) in places.iter().enumerate() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("harbour");
        std::fs::create_dir(&dir).unwrap();
        full(&dir);
        visit(way, Some(at), &dir);
        let was = visit(way, None, &dir).found;
        assert_eq!(was.keys().collect::<Vec<_>>(), [place], "it's put in at one place");
        match opened_and_saved(way, temp.path(), &dir).await {
            Err(why) => wrong.push(format!("{place} | {why}")),
            Ok(()) => {
                let found = visit(way, None, &dir).found;
                // A part of the walk that can't be read is kept whole beside it.
                let aside = place.starts_with("walk.") && found.keys().any(|at| at.starts_with("meta."));
                if !found.contains_key(place) && !aside && !(way == Way::Word && WRITTEN_ANEW.contains(&place.as_str())) {
                    wrong.push(format!("{place} | lost as it's saved"));
                }
            }
        }
    }
    (places.len(), wrong)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_field_this_cozy_doesnt_know_is_kept_wherever_a_project_has_one() {
    let (places, wrong) = at_each_place(Way::Field).await;
    println!("{places} places");
    assert!(wrong.is_empty(), "of {places} places, {} aren't well:\n{}", wrong.len(), wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_word_this_cozy_doesnt_know_never_keeps_a_project_shut() {
    let (places, wrong) = at_each_place(Way::Word).await;
    println!("{places} places");
    assert!(wrong.is_empty(), "of {places} places, {} aren't well:\n{}", wrong.len(), wrong.join("\n"));
}

fn record(dir: &Path, query: &str) -> Value {
    let text: String = Connection::open(dir.join(db::DB)).unwrap().query_row(query, [], |row| row.get(0)).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The box's versions as the project's document has them.
fn in_the_document(dir: &Path) -> Value {
    let at = dir.join(db::DB);
    db::document(&Connection::open(&at).unwrap(), &at).unwrap().record_in("assets", "box-1").unwrap()["versions"].clone()
}

fn newer_files() -> Value {
    json!([{"in": "another shape", "uses": sha('2')}])
}

/// Take `take` of box `of` in a form that this Cozy can't read, in its row and in the document.
pub(super) fn unreadable(dir: &Path, of: &str, take: &str) {
    let at = dir.join(db::DB);
    let conn = Connection::open(&at).unwrap();
    conn.execute("UPDATE versions SET record = json_set(record, '$.files', json(?1)) WHERE json_extract(record, '$.id') = ?2", [&newer_files().to_string(), take]).unwrap();
    let mut doc = db::document(&conn, &at).unwrap().doc;
    let held = ["assets", of, "versions", take].iter().fold(ROOT, |held, key| doc.get(&held, *key).unwrap().unwrap().1);
    let files = doc.put_object(&held, "files", ObjType::List).unwrap();
    let shape = doc.insert_object(&files, 0, ObjType::Map).unwrap();
    doc.put(&shape, "in", "another shape").unwrap();
    doc.put(&shape, "uses", sha('2')).unwrap();
    doc.commit();
    db::set_document(&conn, &mut doc);
}

/// A version that this Cozy can't read is said on its box, and neither a save nor a rename takes it from the project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_version_this_cozy_cant_read_stays_with_its_box() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("harbour");
    std::fs::create_dir(&dir).unwrap();
    full(&dir);
    unreadable(&dir, "box-1", "take-1");
    let was = in_the_document(&dir)["take-1"].clone();
    let api = build_test_api(temp.path());
    let project = api.projects.open(&api, &dir).unwrap();
    let doc = super::format::Doc::load(&project.folder).unwrap();
    assert!(doc.warnings.iter().any(|said| said.name.as_deref() == Some(BOX) && said.message.contains("a take that this Cozy can't read")), "{:?}", doc.warnings);
    assert_eq!(project.folder.lock().unwrap().asset(BOX).unwrap().on_record().map(|version| version.number).collect::<Vec<_>>(), [2, FILMS + 1, FILMS + 2]);
    project.folder.update_lock(|lock| lock.asset_mut(BOX, "image").discarded[0].execution_ms += 1).unwrap();
    super::renamed_under(&project, &project.id, api::calcifer::project::Rename { from: BOX.into(), to: "beacon".into() }, false).map_err(|error| error.0).unwrap();
    assert_eq!(in_the_document(&dir)["take-1"], was);
    assert_eq!(record(&dir, "SELECT record FROM versions WHERE key = 'beacon' AND number = 1")["files"], newer_files());
}

/// The rows of another Cozy may lack what the document has and this one knows: it reads the document, and writes them anew with its first save.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_rows_another_cozy_wrote_arent_taken_for_the_document() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("harbour");
    std::fs::create_dir(&dir).unwrap();
    full(&dir);
    let at = dir.join(db::DB);
    let conn = Connection::open(&at).unwrap();
    conn.execute("UPDATE versions SET record = json_remove(record, '$.routed')", []).unwrap();
    assert!(db::load(&conn, &at).unwrap().lock.asset(BOX).unwrap().versions[0].routed.is_none(), "its own rows it takes as they are");
    conn.execute("UPDATE meta SET value = json_set(value, '$.by', 'another') WHERE key = 'rows_at'", []).unwrap();
    conn.execute("INSERT INTO facts (kind, name, value) VALUES ('newer', 'a', 'b')", []).unwrap();
    assert!(db::load(&conn, &at).unwrap().lock.asset(BOX).unwrap().versions[0].routed.is_some());
    drop(conn);
    let api = build_test_api(temp.path());
    let project = api.projects.open(&api, &dir).unwrap();
    project.folder.edit(|written| written.set("cut", &Map::from_iter([("fps".into(), json!(25))]))).unwrap();
    assert_eq!(record(&dir, "SELECT record FROM versions WHERE number = 1")["routed"]["tool"], "painter/image");
    assert!(project.folder.integrity().unwrap().is_empty());
    project.folder.update_lock(|lock| drop(lock.makes.insert("painter/film".into(), "video".into()))).unwrap();
    let facts: i64 = Connection::open(&at).unwrap().query_row("SELECT COUNT(*) FROM facts WHERE kind = 'newer'", [], |row| row.get(0)).unwrap();
    assert_eq!(facts, 1, "a kind of fact this Cozy doesn't write isn't its to delete");
}

/// Our project, its rows written by another build that reads the same in a document, but lacking something of it.
fn of_another_build(temp: &Path) -> (Arc<crate::api::Api>, Arc<super::Project>, std::path::PathBuf) {
    opened(temp, |dir| {
        let conn = Connection::open(dir.join(db::DB)).unwrap();
        conn.execute("UPDATE versions SET record = json_remove(record, '$.routed')", []).unwrap();
        conn.execute("UPDATE meta SET value = json_set(value, '$.by', substr(json_extract(value, '$.by'), 1, 17) || 'another build') WHERE key = 'rows_at'", []).unwrap();
    })
}

/// Another build's rows are read as they are if it reads the same in a document (cl-1915). Should they lack something of the document all the
/// same, nothing written loses it: that begins from the document, be it an edit or a take that lands. What the walk notes needs none of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_rows_of_a_build_that_reads_the_same_serve_a_look_and_no_save() {
    for lands in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let (_api, project, dir) = of_another_build(temp.path());
        let by = || record(&dir, "SELECT value FROM meta WHERE key = 'rows_at'")["by"].as_str().unwrap().to_owned();
        let routed = || project.folder.lock().unwrap().asset(BOX).unwrap().versions[0].routed.is_some();
        assert!(!routed() && by().ends_with("another build"));
        project.folder.update_walk(|walk| walk.walk.asked.clear()).unwrap();
        assert!(!routed() && by().ends_with("another build"), "it isn't read for that");
        match lands {
            true => project.folder.update_lock(|lock| lock.asset_mut(BOX, "image").versions.push(version(5))).unwrap(),
            false => drop(project.folder.edit(|written| written.set("cut", &Map::from_iter([("fps".into(), json!(25))]))).unwrap()),
        }
        assert!(routed() && by().ends_with(api::commit()));
        assert_eq!(record(&dir, "SELECT record FROM versions WHERE number = 1")["routed"]["tool"], "painter/image");
        assert_eq!(in_the_document(&dir)["take-1"]["routed"]["tool"], "painter/image");
        assert_eq!(in_the_document(&dir).get("take-5").is_some(), lands);
        assert!(project.folder.integrity().unwrap().is_empty());
    }
}

/// A note of the walk's that began on another build's rows, and ends once the project is read from its document, leaves it read from that.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_note_of_the_walk_puts_no_borrowed_rows_back() {
    let temp = tempfile::tempdir().unwrap();
    let (_api, project, _dir) = of_another_build(temp.path());
    let routed = || project.folder.lock().unwrap().asset(BOX).unwrap().versions[0].routed.is_some();
    let ((began, begun), (go, wait)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
    let folder = &project.folder;
    std::thread::scope(|scope| {
        let note = scope.spawn(move || folder.update_walk(|walk| {
            began.send(()).unwrap();
            wait.recv().unwrap();
            walk.walk.asked.clear();
        }));
        begun.recv().unwrap();
        assert!(!routed());
        folder.document().unwrap();
        assert!(routed());
        go.send(()).unwrap();
        note.join().unwrap().unwrap();
    });
    assert!(routed() && folder.walk_now().unwrap().walk.asked.is_empty());
}

/// What a person sends is another thing: a field with a slip in its name is said, and nothing is written.
#[test]
fn a_field_that_somebody_sends_with_a_slip_in_it_is_said() {
    let sent = json!({"painter/image": {"prompt": "A lamp", "actve": true}});
    let error = super::format::enhanced_map(Some(&sent)).unwrap_err();
    assert!(error.message.contains("unknown field `actve`"), "{}", error.message);
    let (held, unread) = super::format::enhanced_held(Some(&sent));
    assert_eq!((held["painter/image"].prompt.as_deref(), unread.len()), (Some("A lamp"), 0));
}

fn opened(temp: &Path, change: impl FnOnce(&Path)) -> (Arc<crate::api::Api>, Arc<super::Project>, std::path::PathBuf) {
    let dir = temp.join("harbour");
    std::fs::create_dir(&dir).unwrap();
    full(&dir);
    change(&dir);
    let api = build_test_api(temp);
    let project = api.projects.open(&api, &dir).unwrap();
    (api, project, dir)
}

/// A box all of whose takes are in a form this Cozy can't read: deleted, it's kept for Undo as any other is, and so are the files its takes
/// name. Once the undo window ended it's gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_of_takes_this_cozy_cant_read_comes_back() {
    for approved in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let (api, project, dir) = opened(temp.path(), |dir| {
            unreadable(dir, "box-1", "take-1");
            unreadable(dir, "box-1", "take-2");
        });
        let folder = &project.folder;
        folder.update_walk(|walk| *walk = WalkFile::default()).unwrap();
        folder.update_lock(|lock| {
            let held = lock.asset_mut(BOX, "image");
            (held.held, held.held_media) = (None, BTreeSet::new());
        }).unwrap();
        if !approved {
            folder.edit(|written| written.unapproved(BOX)).unwrap();
        }
        let boxed = folder.written().unwrap().get(BOX).unwrap().clone();
        let purged = || ["take-1", "take-2"].map(|take| in_the_document(&dir)[take]["purged"].as_bool().unwrap());
        super::assets::deleted(&api, &project, &project.id, BOX).map_err(|error| error.0).unwrap();
        assert!(folder.lock().unwrap().recorded().contains(&sha('2')), "a file that only such a take names is in use");
        assert_eq!(purged(), [false, false], "approved: {approved}");
        super::assets::put_back_box(&project, &project.id, boxed, None).map_err(|error| error.0).unwrap();
        assert_eq!((purged(), folder.lock().unwrap().asset(BOX).unwrap().unread.len()), ([false, false], 2), "approved: {approved}");
        super::assets::deleted(&api, &project, &project.id, BOX).map_err(|error| error.0).unwrap();
        super::purge::purge(folder, i64::MAX / 2).unwrap();
        assert_eq!(purged(), [true, true], "approved: {approved}");
    }
}

/// A render lands on the number of such a take, as when a sync brought that one meanwhile: it gets the next, and the other keeps its row.
/// Should two have one number all the same, neither takes the other's row. And no file is missing that only such a take names.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_that_lands_leaves_one_this_cozy_cant_read_where_it_is() {
    let temp = tempfile::tempdir().unwrap();
    let nowhere = sha('9');
    let (_api, project, dir) = opened(temp.path(), |dir| {
        unreadable(dir, "box-1", "take-1");
        let named = json!([{"in": "another shape", "uses": sha('9')}]).to_string();
        Connection::open(dir.join(db::DB)).unwrap().execute("UPDATE versions SET record = json_set(record, '$.files', json(?1)) WHERE number = 1", [named]).unwrap();
    });
    // From its rows, as after a save.
    let folder = &project.folder;
    folder.edit(|written| written.set("cut", &Map::from_iter([("fps".into(), json!(25))])).map(drop)).unwrap();
    let there = || {
        let lock = folder.lock().unwrap();
        let held = lock.asset(BOX).unwrap();
        (held.unread.iter().map(|take| take.id.clone()).collect::<Vec<_>>(), in_the_document(&dir)["take-1"]["purged"].clone())
    };
    let made = |id: &str| Version { id: id.into(), number: 1, files: BTreeMap::from([("image".into(), sha('1'))]), ..Default::default() };
    folder.update_lock(|lock| {
        let number = lock.number_for(BOX, "image", &made("take-a"));
        assert!(number > 3, "{number}");
        lock.asset_mut(BOX, "image").list(Version { number, ..made("take-a") });
    }).unwrap();
    assert_eq!(there(), (vec!["take-1".to_owned()], json!(false)));
    folder.update_lock(|lock| lock.asset_mut(BOX, "image").list(made("take-b"))).unwrap();
    folder.close_connections(true, std::time::Instant::now() + std::time::Duration::from_secs(5)).unwrap();
    folder.edit(|written| written.set("cut", &Map::from_iter([("fps".into(), json!(30))])).map(drop)).unwrap();
    folder.update_lock(|lock| lock.asset_mut(BOX, "image").kind = "video".into()).unwrap();
    assert_eq!(there(), (vec!["take-1".to_owned()], json!(false)));
    let lock = folder.lock().unwrap();
    assert!(!lock.files.contains_key(&nowhere) && lock.asset(BOX).unwrap().files().all(|file| *file != nowhere));
}

/// A take with something in it that this Cozy reads otherwise is off the list from the first, not only once it was saved.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_is_read_alike_before_and_after_a_save() {
    let temp = tempfile::tempdir().unwrap();
    let (_api, project, _dir) = opened(temp.path(), |dir| {
        let at = dir.join(db::DB);
        let conn = Connection::open(&at).unwrap();
        let mut doc = db::document(&conn, &at).unwrap().doc;
        let held = ["assets", "box-1", "versions", "take-1"].iter().fold(ROOT, |held, key| doc.get(&held, *key).unwrap().unwrap().1);
        doc.put(&held, "seed", "a word").unwrap();
        doc.commit();
        db::set_document(&conn, &mut doc);
    });
    let folder = &project.folder;
    let takes = || {
        folder.close_connections(true, std::time::Instant::now() + std::time::Duration::from_secs(5)).unwrap();
        let lock = folder.lock().unwrap();
        let held = lock.asset(BOX).unwrap();
        (held.on_record().map(|take| take.id.clone()).collect::<Vec<_>>(), held.unread.iter().map(|take| take.id.clone()).collect::<Vec<_>>())
    };
    let first = takes();
    assert_eq!(first, (vec!["take-2".to_owned(), film().id, upscale().id], vec!["take-1".to_owned()]));
    folder.edit(|written| written.set("cut", &Map::from_iter([("fps".into(), json!(25))])).map(drop)).unwrap();
    folder.update_lock(|lock| lock.asset_mut(BOX, "image").discarded[0].execution_ms += 1).unwrap();
    assert_eq!(takes(), first);
}

fn walk_record(dir: &Path) -> Option<Value> {
    use rusqlite::OptionalExtension as _;
    let text: Option<String> = Connection::open(dir.join(db::DB)).unwrap().query_row("SELECT record FROM walk", [], |row| row.get(0)).optional().unwrap();
    text.map(|text| serde_json::from_str(&text).unwrap())
}

/// What only a newer Cozy knows is still to do stays when all is done that this one knows. In a copy of the project it goes with the rest,
/// also while a message that somebody wrote there stays.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_a_newer_cozy_still_has_to_do_stays_with_its_owner() {
    let temp = tempfile::tempdir().unwrap();
    super::bind_calcifer(temp.path()).unwrap();
    let (_api, project, dir) = opened(temp.path(), |_| {});
    let folder = &project.folder;
    folder.update_walk(|walk| walk.pending.clear()).unwrap();
    let bound = walk_record(&dir).unwrap()["bound"].clone();
    Connection::open(dir.join(db::DB)).unwrap().execute("UPDATE walk SET record = json_set(record, '$.walk.from_a_newer_cozy', json('[1]'))", []).unwrap();
    folder.update_walk(|walk| *walk = WalkFile::default()).unwrap();
    assert_eq!(walk_record(&dir).unwrap(), json!({"bound": bound, "walk": {NEW: [1]}}));

    let elsewhere = json!({"project": "another", "calcifer": "another"}).to_string();
    for message in [false, true] {
        folder.update_walk(|walk| walk.walk.messages = if message { self::walk().walk.messages } else { vec![] }).unwrap();
        folder.close_connections(true, std::time::Instant::now() + std::time::Duration::from_secs(5)).unwrap();
        let conn = Connection::open(dir.join(db::DB)).unwrap();
        conn.execute("UPDATE walk SET record = json_set(record, '$.bound', json(?1), '$.walk.from_a_newer_cozy', json('[1]'))", [&elsewhere]).unwrap();
        drop(conn);
        super::folder::Folder::open(&dir, &platform::paths::Home::under(&temp.path().join("cozy"))).unwrap();
        let left = walk_record(&dir);
        assert!(left.as_ref().is_none_or(|left| left["walk"].get(NEW).is_none()), "{message}: {left:?}");
        assert_eq!(folder.walk_now().unwrap().walk.messages.len(), usize::from(message));
    }
}

/// A part of the walk that can't be read is kept aside once, and what's done meanwhile stays done: no message is asked again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_done_stays_done_beside_what_cant_be_read() {
    let temp = tempfile::tempdir().unwrap();
    super::bind_calcifer(temp.path()).unwrap();
    let (_api, project, dir) = opened(temp.path(), |_| {});
    let folder = &project.folder;
    let again = || folder.close_connections(true, std::time::Instant::now() + std::time::Duration::from_secs(5)).unwrap();
    folder.update_walk(|walk| walk.walk.messages.iter_mut().for_each(|message| message.text.push('?'))).unwrap();
    again();
    Connection::open(dir.join(db::DB)).unwrap().execute("UPDATE walk SET record = json_set(record, '$.walk.works.take-1', json('{\"in\":\"another shape\"}'), '$.walk.from_a_newer_cozy', json('[1]'))", []).unwrap();
    assert_eq!((folder.walk_now().unwrap().walk.messages.len(), folder.walk_now().unwrap().unread.len()), (1, 1));
    folder.update_walk(|walk| {
        walk.walk.messages.clear();
        walk.walk.asks.clear();
    }).unwrap();
    for _ in 0..2 {
        again();
        let walk = folder.walk_now().unwrap();
        assert_eq!((walk.walk.messages.len(), walk.walk.asks.len(), walk.unread.len()), (0, 0, 1));
        assert_eq!(walk_record(&dir).unwrap()["walk"][NEW], json!([1]));
        folder.update_walk(|walk| walk.walk.renames.clear()).unwrap();
    }
    let seen = folder.walk_now().unwrap().unread;
    folder.update_walk(|walk| walk.unread.retain(|piece| !seen.contains(piece))).unwrap();
    again();
    assert!(folder.walk_now().unwrap().unread.is_empty(), "what somebody dismissed doesn't come back");
}

/// A rewrite that can't be read stays beside one that is saved, and so does what's said of a file that needs no row here.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_cant_be_read_stays_beside_what_is_saved() {
    let temp = tempfile::tempdir().unwrap();
    let (_api, project, dir) = opened(temp.path(), |dir| {
        Connection::open(dir.join(db::DB)).unwrap().execute("UPDATE lock_files SET record = '{\"from_a_newer_cozy\":1}' WHERE sha256 = ?1", [sha('1')]).unwrap();
    });
    let folder = &project.folder;
    let newer = json!({"prompt": {"in": "another shape"}});
    folder.edit(|written| {
        let held = written.get_mut(BOX)?;
        let mut rewrites = held.get("enhanced").cloned().unwrap();
        rewrites["other/image"] = newer.clone();
        held.set("enhanced", rewrites);
        Ok(())
    }).unwrap();
    let said = super::format::Doc::load(folder).unwrap().warnings;
    assert!(said.iter().any(|said| said.name.as_deref() == Some(BOX) && said.message.contains("other/image")), "{said:?}");
    let sent = json!({"enhanced": {"third/image": {"prompt": "A lamp at dawn"}}});
    folder.edit(|written| written.set(BOX, sent.as_object().unwrap()).map(drop)).unwrap();
    let held = folder.written().unwrap().get(BOX).unwrap().get("enhanced").cloned().unwrap();
    assert_eq!((held["other/image"].clone(), held["third/image"]["prompt"].clone(), held.as_object().unwrap().len()), (newer, json!("A lamp at dawn"), 2));
    folder.update_lock(|lock| drop(lock.makes.insert("painter/film".into(), "video".into()))).unwrap();
    assert_eq!(record(&dir, &format!("SELECT record FROM lock_files WHERE sha256 = '{}'", sha('1')))[NEW], 1);
}
