//! Semantic checks happen on the proposed edit, after three-way merge. The
//! entire graph is visible, but an unrelated stale node cannot block an edit.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::{
    FieldType, Folder, Lock, Planned, Said, TEXT, Told, Tool, ToolField, Value, Write, Written,
    folder, format, graph, name_key, nodes,
};

struct Input {
    owner: String,
    path: String,
    raw: String,
    expected: Vec<String>,
    prose: bool,
}

impl Input {
    fn diagnostic(&self, code: &str, name: &str, available: Vec<u32>, why: &str) -> Said {
        let choices = if available.is_empty() {
            "none".into()
        } else {
            available
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let expected = self.expected.join(" or ");
        let remedy =
            "Choose an available take, correct the reference or leave it unnumbered for a draft.";
        let next = if code != "reference_node_missing" && graph::is_name(name) {
            format!("cozy get {name} --takes")
        } else {
            "cozy get".to_owned()
        };
        Said {
            code: code.into(),
            expected: self.expected.clone(),
            available_takes: Some(available),
            remedy: remedy.into(),
            next: next.clone(),
            ..Said::new(
                &self.path,
                format!(
                    "<{}> {why}. Expected {expected}. Available takes: {choices}. {remedy} Run `{next}`.",
                    self.raw
                ),
            )
        }
    }
}

fn collect(
    owner: &str,
    path: &str,
    value: &Value,
    field: &ToolField,
    tool_fields: &[ToolField],
    inputs: &mut Vec<Input>,
) {
    if value.is_null() {
        return;
    }
    if let Some(items) = value.as_array() {
        for (at, item) in items.iter().enumerate() {
            collect(owner, &format!("{path}.{at}"), item, field, tool_fields, inputs);
        }
        return;
    }
    let mut add = |path: &str, raw: &str, expected: Vec<String>, prose| {
        inputs.push(Input {
            owner: owner.into(),
            path: path.into(),
            raw: raw.into(),
            expected,
            prose,
        });
    };
    match field.ty {
        FieldType::Prompt | FieldType::Words | FieldType::Slot => {
            let prose = field.ty != FieldType::Slot;
            let mut default_expected = match field.ty {
                FieldType::Slot => vec![field.accept.clone().unwrap_or_else(|| "file".into())],
                FieldType::Words => vec![TEXT.to_owned()],
                _ => {
                    let mut kinds = field.takes.clone().unwrap_or_else(|| vec!["file".into()]);
                    if !kinds.iter().any(|k| k == TEXT) {
                        kinds.push(TEXT.into());
                    }
                    kinds
                }
            };
            // Words may name what the tool works on, which its own field holds.
            if prose {
                let works_on = tool_fields.iter().filter(|f| f.ty == FieldType::Slot && f.required);
                default_expected.extend(works_on.filter_map(|f| f.accept.clone()));
            }
            for raw in graph::mentions(value.as_str().unwrap_or_default()) {
                let slot_expected = if field.ty == FieldType::Prompt
                    && let Some(read) = graph::mention(raw)
                    && let graph::MentionRole::Slot(raw_prefix) = read.role
                {
                    let slot_key = graph::slot_field_key(raw_prefix);
                    tool_fields
                        .iter()
                        .find(|f| {
                            f.ty == FieldType::Slot
                                && graph::slot_field_key(&f.field) == slot_key
                        })
                        .map(|slot| vec![slot.accept.clone().unwrap_or_else(|| "file".into())])
                } else {
                    None
                };
                let is_slot_mention = slot_expected.is_some();
                let expected = slot_expected.unwrap_or_else(|| default_expected.clone());
                add(path, raw, expected, prose && !is_slot_mention);
            }
        }
        FieldType::Group => {
            for member in &field.members {
                if let Some(item) = value.get(&member.field) {
                    collect(
                        owner,
                        &format!("{path}.{}", member.field),
                        item,
                        member,
                        tool_fields,
                        inputs,
                    );
                }
            }
        }
        FieldType::Timeline => {
            for (i, track) in value["tracks"].as_array().into_iter().flatten().enumerate() {
                for (j, clip) in track["clips"].as_array().into_iter().flatten().enumerate() {
                    let expected = if !clip["frames"].is_null() {
                        vec!["image".into()]
                    } else if !clip["in"].is_null() || !clip["out"].is_null() {
                        vec!["video".into()]
                    } else {
                        vec!["video".into(), "image".into()]
                    };
                    if let Some(raw) = clip["clip"]
                        .as_str()
                        .and_then(|text| graph::mentions(text).first().copied())
                    {
                        add(
                            &format!("{path}.tracks.{i}.clips.{j}.clip"),
                            raw,
                            expected,
                            false,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Use the *merged* values, not the file's stale text and not the pre-merge
/// project. An edit to another field leaves a pre-existing broken reference alone.
pub(super) struct Checks {
    inputs: Vec<Input>,
}

impl Checks {
    pub(super) fn new(
        planned: &[Planned],
        tools: &HashMap<String, Result<Tool, api::error::Error>>,
        told: &mut Told,
    ) -> Self {
        let mut inputs = vec![];
        for item in planned {
            let Some(write) = &item.write else { continue };
            let (tool, fields) = match write {
                Write::New { ask, .. } => (Some(ask.tool.as_str()), &ask.fields),
                Write::Edit { ask, .. } => (
                    ask.tool
                        .as_deref()
                        .or_else(|| item.on.as_ref()?.get("tool")?.as_str()),
                    &ask.fields,
                ),
            };
            let name = &item.name;
            if tool.is_none_or(str::is_empty)
                && let Some(text) = fields.get(TEXT).and_then(Value::as_str)
            {
                for raw in graph::mentions(text) {
                    inputs.push(Input {
                        owner: name.clone(),
                        path: format!("{name}.text"),
                        raw: raw.into(),
                        expected: vec!["file".into(), TEXT.into()],
                        prose: true,
                    });
                }
            }
            let Some(Ok(tool)) = tool.and_then(|id| tools.get(id)) else {
                continue;
            };
            for field in &tool.fields {
                if let Some(value) = fields.get(&field.field) {
                    let path = format!("{name}.{}", field.field);
                    if field.ty == FieldType::Timeline
                        && !value.is_null()
                        && let Err(errors) = super::super::tools::checked_timeline(value, &path)
                    {
                        told.errors.extend(errors);
                    }
                    collect(name, &path, value, field, &tool.fields, &mut inputs);
                }
            }
        }
        Self { inputs }
    }

    pub(super) fn empty(&self) -> bool {
        self.inputs.is_empty()
    }

    /// Keep the identity of each explicit read through the commit barrier. A
    /// concurrent deletion or replacement of a referenced take need not change
    /// the reader's own CRDT fields.
    pub(super) fn validate(
        &self,
        planned: &[Planned],
        written: &Written,
        lock: &Lock,
        folder: &Folder,
        fields: &HashMap<String, &'static str>,
        told: &mut Told,
    ) -> Vec<(String, String)> {
        if self.inputs.is_empty() {
            return vec![];
        }
        let mut targets = HashMap::new();
        for boxed in &written.boxes {
            targets.insert(name_key(&boxed.name), (Some(boxed), None));
        }
        for item in planned {
            if let Some(write) = &item.write {
                targets.insert(name_key(&item.name), (item.on.as_ref(), Some(write)));
            }
        }
        let mut identities = vec![];
        let mut cached = HashMap::new();
        let mut dependencies = BTreeMap::<String, Vec<(String, Option<&Input>)>>::new();
        for input in &self.inputs {
            let Some(read) = graph::mention(&input.raw) else {
                continue;
            };
            let (_, stripped) = graph::strip_role(&input.raw);
            if stripped.contains('.') && targets.contains_key(&name_key(stripped)) {
                continue; // Existing literal dotted box names have precedence in Binder.
            }
            let name = if name_key(read.name) == graph::SELF && read.version.is_some() {
                input.owner.as_str()
            } else {
                read.name
            };
            let key = name_key(name);
            let Some(&(old, write)) = targets.get(&key) else {
                if read.version.is_some() {
                    let error = input.diagnostic(
                        "reference_node_missing",
                        name,
                        vec![],
                        "names no node in the proposed project",
                    );
                    told.errors.push(error);
                }
                continue; // Unpinned names may be drafts or tool-reserved tags.
            };
            // Repeated mentions of one source share one numbering projection.
            let (kind, projected) = cached.entry(key.clone()).or_insert_with(|| {
                let (kind, files) = match write {
                    Some(Write::New { ask, files, .. }) => (
                        ask.kind
                            .as_deref()
                            .or_else(|| files.first().and_then(|s| fields.get(s).copied())),
                        files.as_slice(),
                    ),
                    Some(Write::Edit { ask, files, .. }) => (
                        ask.fields.get(format::NODE_KIND).and_then(Value::as_str),
                        files.as_slice(),
                    ),
                    None => (None, &[][..]),
                };
                let kind = kind
                    .map(str::to_owned)
                    .or_else(|| old.map(|b| nodes::view(b, lock, folder).kind))
                    .unwrap_or_default();
                let kind = if kind == "edit" { "video" } else { &kind };
                // Project just this target's imports with the real numbering and
                // duplicate-file rules. Never invent takes for failed attempts.
                let mut projected = Lock::default();
                if let Some(held) = old.and_then(|_| lock.asset(name)) {
                    projected.assets.insert(key.clone(), held.clone());
                }
                if projected
                    .asset(name)
                    .is_none_or(|held| held.own_takes().all(folder::Version::is_failed))
                    && let Some(pin) =
                        old.and_then(|b| format::approved_file(b.get("approved"), lock))
                {
                    projected.joined(name, kind, folder::Files::from([(kind.into(), pin)]));
                }
                for source in files {
                    if let Some(&field) = fields.get(source) {
                        projected.joined(
                            name,
                            field,
                            folder::Files::from([(field.to_owned(), source.clone())]),
                        );
                    }
                }
                (kind.to_owned(), projected)
            });
            let kind = kind.as_str();
            let held = projected.asset(name);
            let available = || {
                held.into_iter()
                    .flat_map(folder::Asset::succeeded_versions)
                    .map(|v| v.number)
                    .collect::<Vec<_>>()
            };
            let mut actual = kind;
            if let Some(number) = read.version {
                let Some(version) = held.and_then(|h| h.version(number)).filter(|v| !v.is_failed()) else {
                    told.errors.push(input.diagnostic(
                        "reference_take_missing",
                        name,
                        available(),
                        "names no available take",
                    ));
                    continue;
                };
                let digest = match read.part {
                    Some(part) => version.files.get(part).or_else(|| version.picture(part)),
                    None => version.main(),
                };
                let Some(digest) = digest else {
                    told.errors.push(input.diagnostic(
                        "reference_output_missing",
                        name,
                        available(),
                        "has no such output",
                    ));
                    continue;
                };
                identities.push((
                    old.map(|b| b.id.clone()).unwrap_or_default(),
                    digest.clone(),
                ));
                actual = read
                    .part
                    .map(|part| if version.files.contains_key(part) { part } else { "image" })
                    .or_else(|| version.main_output().map(String::as_str))
                    .unwrap_or(kind);
                if !api::calcifer::tool::MEDIA.contains(&actual)
                    && read.part.is_none()
                    && let Some(media) = lock.files.get(digest).and_then(folder::File::media)
                {
                    actual = media;
                }
            } else if read.part.is_some() {
                continue; // Extra output selected at render time.
            } else if kind != TEXT && held.is_none_or(|h| !h.has_succeeded()) {
                dependencies
                    .entry(name_key(&input.owner))
                    .or_default()
                    .push((key, Some(input)));
            }
            if read.span.is_some_and(graph::Span::is_single_frame) && actual == "video" {
                actual = "image";
            }
            if !actual.is_empty()
                && !input.expected.iter().any(|k| {
                    k == actual || (k == "file" && api::calcifer::tool::MEDIA.contains(&actual))
                })
            {
                let problem = input.diagnostic(
                    "reference_kind_mismatch",
                    name,
                    available(),
                    &format!("is {actual}"),
                );
                // Prompts retain the binder's permissive modality policy.
                if input.prose {
                    told.warnings.push(problem);
                } else {
                    told.errors.push(problem);
                }
            }
        }
        // Add the retained portions of existing draft nodes, so a new edge can
        // close a cycle through previously saved fields. No tool lookup or fetch:
        // the document graph already treats mentions in tool inputs as reads.
        if !dependencies.is_empty() {
            for (owner, &(old, write)) in &targets {
                let Some(old) = old else { continue };
                if !old
                    .get("tool")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !id.is_empty())
                {
                    continue;
                }
                let changed = match write {
                    Some(Write::Edit { ask, .. }) if ask.tool.is_none() => Some(&ask.fields),
                    Some(_) => continue,
                    None => None,
                };
                for (field, value) in &old.fields {
                    if matches!(
                        field.as_str(),
                        "description" | "tool" | "lora" | "models" | "approved"
                    ) || changed.is_some_and(|patch| {
                        patch.contains_key(field)
                            || (field == "tracks" && patch.contains_key("timeline"))
                    }) {
                        continue;
                    }
                    for raw in graph::mentions_in(value) {
                        let Some(read) = graph::mention(&raw) else {
                            continue;
                        };
                        let key = name_key(read.name);
                        if read.version.is_some() || !targets.contains_key(&key) {
                            continue;
                        }
                        let has_take = match targets[&key].1 {
                            Some(Write::New { files, .. }) => !files.is_empty(),
                            Some(Write::Edit { files, .. }) if !files.is_empty() => true,
                            _ => lock
                                .asset(read.name)
                                .is_some_and(folder::Asset::has_succeeded),
                        };
                        if !has_take {
                            dependencies
                                .entry(owner.clone())
                                .or_default()
                                .push((key, None));
                        }
                    }
                }
            }
        }
        // A pinned or already materialized input ends the walk. An unfinished
        // cycle is a warning so users can still save the draft and break it.
        for (owner, reads) in &dependencies {
            for (target, input) in reads {
                let Some(input) = input else { continue };
                let mut stack = vec![target];
                let mut visited = BTreeSet::new();
                while let Some(key) = stack.pop() {
                    if key == owner {
                        told.warnings.push(Said {
                            code: "reference_cycle".into(),
                            remedy: "Supply a rendered take for one input or remove the circular reference.".into(),
                            next: format!("cozy get {}", input.owner),
                            ..Said::new(
                                &input.path,
                                format!(
                                    "<{}> needs an output from a circular chain of unfinished nodes",
                                    input.raw
                                ),
                            )
                        });
                        break;
                    }
                    if visited.insert(key)
                        && let Some(more) = dependencies.get(key)
                    {
                        stack.extend(more.iter().map(|(next, _)| next));
                    }
                }
            }
        }
        identities
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Boxed, empty_ask};
    use super::*;
    use serde_json::json;

    fn new(name: &str, kind: &str, fields: Value, imports: &[&str]) -> Planned {
        let mut ask = empty_ask();
        ask.kind = Some(kind.into());
        ask.tool = "test/tool".into();
        ask.fields = fields.as_object().unwrap().clone();
        Planned {
            name: name.into(),
            did: "created",
            changed: vec![],
            on: None,
            write: Some(Write::New {
                ask,
                element: false,
                approved: None,
                files: imports.iter().map(|i| i.to_string()).collect(),
            }),
        }
    }

    fn check(planned: &[Planned], written: &Written, lock: &Lock) -> (Told, Vec<(String, String)>) {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let tool: Tool = serde_json::from_value(json!({
            "id": "test/tool", "package": "test", "function": "tool",
            "release": "1", "label": "Tool", "makes": "video",
            "fields": [
                {"field":"prompt","type":"prompt","label":"Prompt","takes":["image"]},
                {"field":"first_frame","type":"slot","label":"First","accept":"image"},
                {"field":"plate","type":"slot","label":"Plate","accept":"video"},
                {"field":"sections","type":"group","label":"Sections","list":true,"members":[
                    {"field":"description","type":"prompt","label":"Description","takes":["image"]}
                ]},
                {"field":"timeline","type":"timeline","label":"Timeline"}
            ]
        }))
        .unwrap();
        let tools = HashMap::from([("test/tool".into(), Ok(tool))]);
        let mut told = Told::default();
        let checks = Checks::new(planned, &tools, &mut told);
        let fields = HashMap::from([("foo".into(), "image"), ("bar".into(), "video")]);
        let identities = checks.validate(planned, written, lock, &folder, &fields, &mut told);
        (told, identities)
    }

    #[test]
    fn proposed_pins_are_checked_across_fields_and_forward_imports() {
        let proposed = [
            new(
                "shot",
                "video",
                json!({
                    "prompt":"<edit:Tide-Key.7> jumps",
                    "first_frame":"<Tide_Key.8>",
                    "sections":[{"description":"paint <tide_key.2>"}],
                    "timeline":{"tracks":[{"clips":[{"clip":"<tide_key.9>"}]}]}
                }),
                &[],
            ),
            new("tide_key", "image", json!({}), &["foo", "foo"]),
        ];
        let (told, _) = check(&proposed, &Written::default(), &Lock::default());
        assert_eq!(told.errors.len(), 4, "{:?}", told.errors);
        for path in [
            "shot.prompt",
            "shot.first_frame",
            "shot.sections.0.description",
            "shot.timeline.tracks.0.clips.0.clip",
        ] {
            let reason = told.errors.iter().find(|r| r.path == path).unwrap();
            assert_eq!(reason.code, "reference_take_missing");
            assert_eq!(reason.available_takes, Some(vec![1]));
            assert!(
                !reason.remedy.is_empty() && !reason.expected.is_empty() && !reason.next.is_empty()
            );
        }
        let valid = [
            new(
                "shot",
                "video",
                json!({"prompt":"<tide-key.1> with <draft>","first_frame":"<draft>"}),
                &[],
            ),
            new("draft", "image", json!({}), &[]),
            new("tide_key", "image", json!({}), &["foo"]),
        ];
        let (told, pins) = check(&valid, &Written::default(), &Lock::default());
        assert!(told.errors.is_empty(), "{:?}", told.errors);
        assert_eq!(pins, vec![(String::new(), "foo".to_owned())]);
    }

    #[test]
    fn unlisted_take_and_replacement_are_visible_at_commit() {
        let written = Written {
            boxes: vec![
                Boxed {
                    name: "key".into(),
                    id: "key-id".into(),
                    fields: vec![(format::NODE_KIND.into(), json!("image"))],
                    ..Default::default()
                },
                Boxed {
                    name: "other".into(),
                    fields: vec![("prompt".into(), json!("<missing.9>"))],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut lock = Lock::default();
        lock.asset_mut("key", "image").numbered = 2;
        lock.joined(
            "key",
            "image",
            folder::Files::from([("image".into(), "a".into())]),
        );
        let bad = [new("shot", "video", json!({"first_frame":"<key.1>"}), &[])];
        assert_eq!(
            check(&bad, &written, &lock).0.errors[0].available_takes,
            Some(vec![3])
        );
        let proposed = [new("shot", "video", json!({"first_frame":"<key.3>"}), &[])];
        let (told, before) = check(&proposed, &written, &lock);
        assert!(told.errors.is_empty());
        let row = lock.asset_existing_mut("key").unwrap();
        row.versions[0].files.insert("image".into(), "b".into());
        assert_ne!(before, check(&proposed, &written, &lock).1);
        let row = lock.asset_existing_mut("key").unwrap();
        row.discarded.append(&mut row.versions);
        let (told, _) = check(&proposed, &written, &lock);
        assert_eq!(told.errors[0].code, "reference_take_missing");
    }

    #[test]
    fn new_reference_to_an_existing_draft_can_close_a_cycle() {
        let written = Written {
            boxes: vec![Boxed {
                name: "first".into(),
                id: "old".into(),
                fields: vec![
                    ("tool".into(), json!("test/tool")),
                    ("prompt".into(), json!("<second>")),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let added = [new("second", "image", json!({"prompt":"<first>"}), &[])];
        let (told, _) = check(&added, &written, &Lock::default());
        assert!(told.errors.is_empty());
        assert_eq!(
            told.warnings
                .iter()
                .filter(|w| w.code == "reference_cycle")
                .count(),
            1
        );
    }

    #[test]
    fn slot_kind_and_cyclic_drafts_are_distinct() {
        let proposed = [
            new(
                "shot",
                "video",
                json!({"first_frame":"<movie.1>","prompt":"<a>"}),
                &[],
            ),
            new("movie", "video", json!({}), &["bar"]),
            new("a", "image", json!({"prompt":"<b>"}), &[]),
            new("b", "image", json!({"prompt":"<a>"}), &[]),
        ];
        let (told, _) = check(&proposed, &Written::default(), &Lock::default());
        assert_eq!(told.errors.len(), 1);
        assert_eq!(told.errors[0].code, "reference_kind_mismatch");
        assert_eq!(
            told.warnings
                .iter()
                .filter(|w| w.code == "reference_cycle")
                .count(),
            2
        );
    }

    #[test]
    fn slot_mention_in_prompt_uses_slot_accept_kind() {
        let proposed = [
            new(
                "shot",
                "video",
                json!({"prompt":"<plate:movie.1> smooth camera pan"}),
                &[],
            ),
            new("movie", "video", json!({}), &["bar"]),
        ];
        let (told, pins) = check(&proposed, &Written::default(), &Lock::default());
        assert!(told.errors.is_empty(), "{:?}", told.errors);
        assert!(
            !told.warnings.iter().any(|w| w.code == "reference_kind_mismatch"),
            "{:?}",
            told.warnings
        );
        assert_eq!(pins, vec![(String::new(), "bar".to_owned())]);

        // Mismatched declared slot mention inside a prompt is rejected as an error, not a warning.
        let mismatched = [
            new(
                "shot",
                "video",
                json!({"prompt":"<first-frame:movie.1> smooth camera pan"}),
                &[],
            ),
            new("movie", "video", json!({}), &["bar"]),
        ];
        let (told, _) = check(&mismatched, &Written::default(), &Lock::default());
        assert_eq!(told.errors.len(), 1, "{:?}", told.errors);
        assert_eq!(told.errors[0].code, "reference_kind_mismatch");
        assert!(told.warnings.is_empty(), "{:?}", told.warnings);

        // Unknown-kind file-only node (import failed kind detection) does not emit a garbled empty-kind error.
        let mut unknown_import = new("broken_still", "image", json!({}), &["unknown_digest"]);
        if let Some(Write::New { ask, .. }) = &mut unknown_import.write {
            ask.kind = None;
        }
        let proposed_unknown = [
            new("shot", "video", json!({"first_frame":"<broken_still>"}), &[]),
            unknown_import,
        ];
        let (told, _) = check(&proposed_unknown, &Written::default(), &Lock::default());
        assert!(
            !told.errors.iter().any(|e| e.code == "reference_kind_mismatch"),
            "{:?}",
            told.errors
        );
    }
}
