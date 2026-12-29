//! Binds `cozy run`'s terms to a callable's interface: the payload, the files it attaches, the
//! model choices and a conversion's destination.
//!
//! Typing is the interface's, never how a token looks: `steps=20` is an int because `steps` is
//! declared int. Types, required fields, declared ranges, and field allowlists are strict: any
//! undeclared field at top level or inside nested objects fails fast with `request_payload_invalid`
//! before weight resolution or GPU dispatch (`Owner decision 2026-12-22 / cr-455 / cl-1453`,
//! superseding `xs-078` silent drop). Retired fields fail loudly first with `option_retired`.
//! File-list limits (`cut_file_lists` / `cut_assets`) still apply to attached files before transfer.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read as _,
    path::{Path, PathBuf},
};

use api::{
    calcifer::{FileTerm, Note, NoteLevel, Sent, StagedInput, path_key, tool::MEDIA},
    contract as describe,
    error::{Error, Kind},
    ids::{ArtifactRef, Digest},
    interface::{AssetsSlot, Callable, Constraints, Field, Interface, Struct, Type, Wire},
    target::written_as_path,
};
use serde_json::{Map, Number, Value};
use sha2::{Digest as _, Sha256};

use super::clip::{Clips, Cut};

/// The request field every callable takes beside its interface: how LoRAs apply.
const LORA_MODE: &str = "lora_mode";

/// Resolver for `artifact:sha256:<hex>` and `run:<id>/<output>` inputs during binding.
#[derive(Default)]
pub(crate) enum ArtifactResolver {
    #[default]
    None,
    Calcifer {
        calcifer: std::sync::Arc<crate::Calcifer>,
        project: Option<String>,
    },
    #[cfg(test)]
    Mock(Vec<crate::artifacts::ResolvedArtifact>),
}

impl std::fmt::Debug for ArtifactResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => f.write_str("ArtifactResolver::None"),
            Self::Calcifer { project, .. } => {
                f.debug_struct("ArtifactResolver::Calcifer").field("project", project).finish()
            }
            #[cfg(test)]
            Self::Mock(items) => f.debug_tuple("ArtifactResolver::Mock").field(&items.len()).finish(),
        }
    }
}

impl ArtifactResolver {
    fn resolve(&self, reference: &ArtifactRef) -> Result<Option<crate::artifacts::ResolvedArtifact>, Error> {
        match self {
            Self::None => Ok(None),
            Self::Calcifer { calcifer, project } => {
                calcifer.resolve_remote_artifact(project.as_deref(), reference)
            }
            #[cfg(test)]
            Self::Mock(items) => Ok(match reference {
                ArtifactRef::Digest(digest) => items.iter().find(|item| &item.digest == digest).cloned(),
                ArtifactRef::RunOutput { run, output, index } => items
                    .iter()
                    .find(|item| {
                        item.run_id.as_ref().is_some_and(|r| r.as_str() == run)
                            && item.output.as_ref().is_some_and(|(o, i)| {
                                o == output && (*i == *index || (*index == 0 && *i == 1))
                            })
                    })
                    .cloned(),
            }),
        }
    }
}

/// What a run's request gave (`RunRequest`).
#[derive(Debug)]
pub(crate) struct Terms {
    /// The payload as an object; the terms override it.
    pub input: Option<Map<String, Value>>,
    /// The terms: `key=value`, `key:=json`, `model.<slot>=<ref>`, positionals.
    pub inputs: Vec<String>,
    /// The whole payload as JSON or YAML text.
    pub input_text: Option<String>,
    /// Attached files: `[field.path|label]` and a file.
    pub assets: Vec<FileTerm>,
    /// `--file-fidelity label-or-index=auto|low|medium|high`.
    pub fidelities: Vec<String>,
    /// `--lora [slot=]ref[,strength]`.
    pub loras: Vec<String>,
    /// The run's idempotency key, which an omitted integer `seed` derives from.
    pub key: String,
    /// The client's files and folders the request names by path, as written there, sent by content.
    pub paths: BTreeMap<String, Sent>,
    /// Where the digests of its project's files are remembered; None reads each every time.
    pub digests: Option<PathBuf>,
    /// Where segments of videos are cut and kept.
    pub clips: Clips,
    /// The run's project, whose files a request may name by hash.
    pub project: Option<crate::project::Holding>,
    /// Resolver for zero-round-trip remote artifact references (`artifact:sha256:...`, `run:<id>/<output>`).
    pub artifacts: ArtifactResolver,
}

impl Terms {
    /// The file Calcifer holds under `digest`.
    fn held(&self, digest: &Digest) -> Option<PathBuf> {
        match crate::private_io::current() {
            Some(scope) => super::files::held_for(&scope.storage.view_root, digest),
            None => super::files::held(digest),
        }
    }

    /// What the client sent under the path `text`.
    fn sent(&self, text: &str) -> Option<Sent> {
        self.paths.get(path_key(text)).copied()
    }

    /// The file the client sent under the path `text`, held here.
    fn sent_file(&self, text: &str) -> Option<PathBuf> {
        match self.sent(text)? {
            Sent::File(digest) => self.held(&digest),
            Sent::Tree(_) => None,
        }
    }

    /// The file `text` names by content or as sent, here now, and its digest, for `field`; none when it names none.
    async fn file(&self, field: &str, text: &str) -> Result<Option<(PathBuf, Digest)>, Error> {
        let held = |digest: Digest| self.held(&digest).map(|path| (path, digest));
        if let Some(found) = text.parse().ok().and_then(held) {
            return Ok(Some(found));
        }
        if let Some(project) = &self.project {
            if let Some(found) = project.sound_file(field, text, self.digests.as_deref()).await? {
                return Ok(Some(found));
            }
            if let Some(found) = project.watched_frame(field, text, &self.clips.home, self.digests.as_deref()).await? {
                return Ok(Some(found));
            }
        }
        Ok(match self.sent(text) {
            Some(Sent::File(digest)) => held(digest),
            _ => None,
        })
    }
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Bound {
    pub payload: Map<String, Value>,
    pub files: Vec<InputFile>,
    pub models: Vec<Choice>,
    /// A conversion's `org/model`, where the machine publishes the weights it writes.
    pub destination: Option<String>,
    /// Undeclared fields that were dropped, as people read their paths.
    pub ignored: Vec<String>,
    /// The files of input trees, sent with the run; their manifests (in `files`) name them.
    pub tree_files: Vec<StagedInput>,
    /// Segments of videos sent in place of their sources.
    pub cuts: Vec<Cut>,
    /// What binding said, in order.
    pub notes: Vec<Note>,
    /// The lists of files over a limit that were cut, as people read them.
    pub cut: Vec<String>,
    /// Each mention its function can't use, left out, as one line.
    pub unused: Vec<String>,
    /// User-explicit fields captured before derived `seed`, normalization, or defaults (`xs-291`).
    pub explicit_fields: BTreeSet<String>,
    /// Raw primary prompt text captured before project/label rendering bakes slot labels (`cl-1851`).
    pub raw_prompt_text: Option<String>,
}

/// A file bound to a payload field, whose value is its digest: `path` holds it here, and `shown` is
/// how people named it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InputFile {
    pub field: String,
    pub path: PathBuf,
    pub shown: String,
    pub digest: Digest,
    pub length: u64,
    pub media_type: String,
    pub order: u32,
    /// Present when this input was resolved from a remote artifact handle (`artifact:sha256:...` or `run:<id>/<output>`).
    pub remote: Option<crate::artifacts::ResolvedArtifact>,
}

pub(crate) use api::choices::Choice;
use api::choices::Choices;

impl Bound {
    /// The warning for the fields that were dropped, if any.
    pub(crate) fn warning(&self, target: &str) -> Option<String> {
        ignored_warning(target, &self.ignored)
    }
}

impl Bound {
    /// The payload's JSON: its fields sorted, whatever order they came in, and each value as it was given. A language model reads
    /// a schema's and a function's properties in their own order, and answers in it.
    pub(crate) fn json(&self) -> api::machine::Json {
        json_object(&self.payload)
    }
}

/// Top-level-sorted JSON for an object map, preserving inner property order.
pub(crate) fn json_object(map: &Map<String, Value>) -> api::machine::Json {
    let mut fields = map.clone();
    fields.sort_keys();
    api::machine::Json::parse(Value::Object(fields).to_string()).expect("a payload is JSON")
}

/// A warm run's model choices: `model.<slot>=`, `--lora` and a conversion's input model. It
/// carries no payload, so any other term is refused.
pub(crate) async fn warm_choices(
    target: &str, release: Option<&str>, interface: &Interface, callable: &Callable,
    terms: &Terms, program: bool, notes: &mut Vec<Note>,
) -> Result<(Vec<Choice>, Option<api::machine::Json>), Error> {
    let mut binder = Binder {
        target: "",
        callable,
        terms,
        document: Map::new(),
        choices: Choices::new("", &callable.name, &callable.models, interface.call_slots(callable)),
        files: Vec::new(),
        named_files: Vec::new(),
        cuts: Vec::new(),
        notes: Vec::new(),
        cut: Vec::new(),
    };
    let mut inputs = terms.inputs.clone();
    let destination = binder.conversion(&mut inputs)?;
    if destination.is_some() {
        return Err(usage("warm_inputs", "warming takes no output destination"));
    }
    let positional = binder.read_terms(&inputs)?;
    binder.loras()?;
    if !positional.is_empty()
        || !binder.document.is_empty()
        || !binder.files.is_empty()
        || !binder.named_files.is_empty()
        || !terms.assets.is_empty()
        || !terms.fidelities.is_empty()
        || terms.input_text.is_some()
        || terms.input.is_some()
    {
        if program {
            if !binder.files.is_empty() || !binder.named_files.is_empty() || !terms.assets.is_empty() || !terms.fidelities.is_empty() {
                return Err(usage("warm_inputs", "GPU program warming takes scalar inputs, not media files"));
            }
            // Warming names no box: nothing it says spells its package.
            let bound = bind(target, release, "", interface, callable, terms).await?;
            if !bound.files.is_empty() || !bound.tree_files.is_empty() || bound.destination.is_some() {
                return Err(usage("warm_inputs", "GPU program warming takes scalar inputs, not files, trees or output destinations"));
            }
            let payload = bound.json();
            return Ok((bound.models, Some(payload)));
        }
        notes.push(Note {
            level: NoteLevel::Warning,
            message: "warming keeps a function ready and takes only model and LoRA choices; other inputs are ignored".into(),
        });
    }
    Ok((binder.choices.into_choices(), None))
}

/// Binds `terms` for `callable`; `target` names it in messages (`org/pkg/fn`), `release` the
/// one its interface is (none for local code), and `summary` (its package's description) spells its package's name.
pub(crate) async fn bind(
    target: &str,
    release: Option<&str>,
    summary: &str,
    interface: &Interface,
    callable: &Callable,
    terms: &Terms,
) -> Result<Bound, Error> {
    let mut binder = Binder {
        target,
        callable,
        terms,
        document: Map::new(),
        choices: Choices::new(target, &callable.name, &callable.models, interface.call_slots(callable)),
        files: Vec::new(),
        named_files: Vec::new(),
        cuts: Vec::new(),
        notes: Vec::new(),
        cut: Vec::new(),
    };
    let mut inputs = terms.inputs.clone();
    let destination = binder.conversion(&mut inputs)?;
    match (&terms.input_text, &terms.input) {
        (Some(text), None) => binder.read(text, "input_text")?,
        (None, Some(input)) => binder.take(input.clone())?,
        (None, None) => {}
        _ => return Err(usage("input_twice", "a request gives its payload as one of input or input_text")),
    }
    let positional = binder.read_terms(&inputs)?;
    binder.primary(positional)?;
    binder.loras()?;
    for field in &callable.request.fields {
        if let Some(value) = binder.document.get_mut(&field.name) {
            needs::labels::each(&field.ty, value, &mut |_, prompt| needs::labels::respell(prompt));
        }
    }
    let mut files = binder.attach().await?;
    binder.fidelities()?;
    let tree_files = binder.trees(&mut files)?;
    let named = api::choices::named(callable, binder.choices.slots_chosen(), &binder.document);
    binder.document.extend(named);
    let explicit_fields = api::param_inference::collect_explicit_fields(&binder.document);
    let mut raw_prompt_text = crate::project::binder::primary_prompt_field(callable).and_then(|field| {
        let val = binder.document.get(field)?;
        val.as_str()
            .or_else(|| val.get("text").and_then(Value::as_str))
            .map(str::to_owned)
    });
    binder.seed();
    let mut unused = vec![];
    if let Some(project) = &terms.project {
        let package = target.rsplit_once('/').map_or(target, |(package, _)| package);
        let inline = binder.inline_references().await?;
        let title = api::calcifer::tool::title(package, summary);
        let (payload, named, said, left, semantic_prompt) = project.bound(target, package, &title, callable, std::mem::take(&mut binder.document), &terms.clips, &inline, &files).await?;
        binder.document = payload;
        raw_prompt_text = semantic_prompt;
        // Each file goes by where the call reads it, as a box's would: a first use of a file is bound as any later one (cl-1183).
        files = named;
        said.into_iter().for_each(|message| binder.warn(message));
        unused = left.iter().map(|one| one.line(target)).collect();
        binder.notes.extend(unused.iter().map(|message| Note { level: api::calcifer::NoteLevel::Info, message: message.clone() }));
    } else if binder.document.contains_key("references")
        && !callable.request.fields.iter().any(|field| field.name == "references")
    {
        return Err(usage("reference_unbound", "A run's own named references require a project.")
            .remedy("Run from a project or send a structured prompt containing its references."));
    }
    let dropped_choices = std::mem::take(&mut binder.choices.dropped);
    let ignored = validate_with_dropped(
        target,
        release,
        callable,
        &mut binder.document,
        &dropped_choices,
    )?;
    validate_staged_files(callable, &binder.document, &files)?;
    let replaced = std::mem::take(&mut binder.choices.replaced);
    binder.notes.extend(replaced.into_iter().map(|message| Note { level: api::calcifer::NoteLevel::Warning, message }));
    Ok(Bound {
        payload: binder.document,
        files,
        models: binder.choices.into_choices(),
        destination,
        ignored,
        tree_files,
        cuts: binder.cuts,
        notes: binder.notes,
        cut: binder.cut,
        unused,
        explicit_fields,
        raw_prompt_text,
    })
}

struct Binder<'a> {
    target: &'a str,
    callable: &'a Callable,
    terms: &'a Terms,
    document: Map<String, Value>,
    /// Its model choices; their `dropped` are warned of with the payload's.
    choices: Choices<'a>,
    /// Positional files, as written, bound to media inputs by kind.
    files: Vec<String>,
    /// `key=value` terms whose field is a file: `--file key=value`.
    named_files: Vec<FileTerm>,
    cuts: Vec<Cut>,
    notes: Vec<Note>,
    cut: Vec<String>,
}

impl Binder<'_> {
    /// The run's own named files, `references: [{name, image|video|audio}]`, when its function reads no `references` of its own:
    /// taken out of the payload and bound by name or in caller order to the primary prompt.
    async fn inline_references(&mut self) -> Result<Vec<(crate::project::Inline, PathBuf)>, Error> {
        if self.callable.request.fields.iter().any(|field| field.name == "references") {
            return Ok(vec![]);
        }
        let Some(written) = self.document.remove("references") else { return Ok(vec![]) };
        let shape = || usage("references_malformed", "a run's own references are [{name, image|video|audio: <file>}]");
        let Value::Array(rows) = written else { return Err(shape()) };
        let mut own = vec![];
        for row in &rows {
            let name = row.get("name").and_then(Value::as_str).map(str::trim).filter(|name| !name.is_empty()).ok_or_else(shape)?;
            let mut media = MEDIA
                .into_iter()
                .filter_map(|kind| row.get(kind).filter(|v| !v.is_null()).map(|value| (kind, value)));
            let (kind, value) = media.next().ok_or_else(shape)?;
            if media.next().is_some() {
                return Err(shape());
            }
            let text = value.as_str().ok_or_else(shape)?;
            let Some((path, digest)) = self.terms.file(&format!("{name}'s {kind}"), text).await? else {
                return Err(usage("reference_file_missing", format!("references: {name}'s {kind}, {text}, isn't a file sent with this run or one Cozy has."))
                    .remedy("A relative path in an --input file starts at that file's folder; one on the command line starts at the working directory."));
            };
            own.push((crate::project::Inline { name: name.to_owned(), kind: kind.to_owned(), file: digest.to_string() }, path));
        }
        Ok(own)
    }

    /// A conversion reads `<input-model> [<org/model>]`: the first is its first slot's choice.
    fn conversion(&mut self, inputs: &mut Vec<String>) -> Result<Option<String>, Error> {
        if !self.callable.is_conversion() {
            return Ok(None);
        }
        let (bare, rest): (Vec<String>, Vec<String>) =
            inputs.drain(..).partition(|term| !term.contains('='));
        *inputs = rest;
        if bare.len() > 2 {
            return Err(usage(
                "conversion_positionals",
                format!(
                    "{} takes <{}> and an optional <org/model> destination; got {} positional values",
                    self.callable.name,
                    self.callable.models[0].param,
                    bare.len()
                ),
            )
            .remedy(describe::usage_line(self.target, self.callable)));
        }
        let mut bare = bare.into_iter();
        if let Some(input) = bare.next() {
            let slot = self.callable.models[0].param.clone();
            self.choices.choose(&slot, input)?;
        }
        bare.next()
            .map(|destination| {
                let mut parts = destination.split('/');
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(org), Some(name), None) if !org.is_empty() && !name.is_empty() => {
                        Ok(destination.to_lowercase())
                    }
                    _ => Err(usage(
                        "destination_malformed",
                        format!("{destination:?} is not an org/model destination"),
                    )),
                }
            })
            .transpose()
    }

    /// A payload as text: JSON, or YAML when it is not JSON.
    fn read(&mut self, text: &str, what: &str) -> Result<(), Error> {
        let loaded: Value = match serde_json::from_str(text) {
            Ok(value) => value,
            _ => api::yaml::to_json(text).map_err(|e| invalid("input_invalid", format!("{what}: {e}")))?,
        };
        let Value::Object(loaded) = loaded else {
            return Err(invalid("input_invalid", format!("{what} does not hold one object")));
        };
        self.take(loaded)
    }

    /// The payload's fields and model choices.
    fn take(&mut self, mut loaded: Map<String, Value>) -> Result<(), Error> {
        self.choices.take(&mut loaded)?;
        for (key, value) in loaded {
            let key = self.fold(&key)?;
            self.document.insert(key, value);
        }
        Ok(())
    }

    /// The argv terms; answers the bare positionals.
    fn read_terms(&mut self, inputs: &[String]) -> Result<Vec<String>, Error> {
        let mut positional = Vec::new();
        for term in inputs {
            if self.positional_file(term)? {
                self.files.push(path_key(term).to_owned());
                continue;
            }
            let colon = term.find(":=");
            let equals = term.find('=');
            let (key, raw, structured) = match (colon, equals) {
                (Some(c), Some(e)) if e == c + 1 => (&term[..c], &term[c + 2..], true),
                (_, Some(e)) => (&term[..e], &term[e + 1..], false),
                _ => {
                    positional.push(term.clone());
                    continue;
                }
            };
            if let Some(slot) = key.strip_prefix("model.") {
                if structured {
                    return Err(usage(
                        "model_choice_malformed",
                        format!("{key} has no structured spelling"),
                    )
                    .remedy(format!("{key}=org/model[@release][/lane]")));
                }
                self.choices.choose(slot, raw.trim().to_owned())?;
                continue;
            }
            let key = self.fold(key)?;
            // Pick up from here: `pickup.take=<shot_1.3>` or a video file, its `pickup.take.latents=`, `pickup.out_frame=240`, each
            // member as its type takes it: a file is attached as any input's is.
            if let Some((head, _)) = key.split_once('.')
                && self.callable.field(head).is_some_and(|field| matches!(field.ty.plain(), Type::Pickup(_)))
            {
                let mention = !crate::project::graph::mentions(raw).is_empty();
                if !structured && !mention && self.names_a_file(&key) {
                    self.named_files.push(FileTerm { name: Some(key), file: raw.strip_prefix('@').unwrap_or(raw).to_owned() });
                    continue;
                }
                let parts: Vec<String> = key.split('.').map(str::to_owned).collect();
                let value = match self.type_at(&parts) {
                    _ if structured => serde_json::from_str(raw).map_err(|_| usage("json_malformed", format!("{key}:=… is not JSON: {raw}")))?,
                    Some(ty) if !mention => scalar(ty, raw).ok_or_else(|| usage("pickup_malformed", format!("{key}={raw} is not {}", describe::phrase(ty))))?,
                    _ => Value::String(raw.to_owned()),
                };
                // A take's mention sits beside the latents written with it, either first, as an attached file does.
                self.place(&parts, value)?;
                continue;
            }
            // Catch a structured JSON prompt object passed with `=` before `mentions(raw)` treats
            // `<a1>` inside the JSON text as a project mention and silently stores it as a string.
            if !structured
                && self
                    .callable
                    .field(&key)
                    .is_some_and(|field| matches!(field.ty.plain(), Type::Prompt(_)))
                && looks_like_structured_prompt_json(raw)
            {
                return Err(usage(
                    "prompt_needs_structured_operator",
                    format!(
                        "`{key}=…` received a JSON prompt object as a plain string; use `{key}:=<json>` so its `text` and `references` are parsed."
                    ),
                )
                .remedy(format!("Rewrite `{key}=…` as `{key}:=…`.")));
            }
            // A mention is the project's box, which its binder fills.
            if !structured && !crate::project::graph::mentions(raw).is_empty() {
                self.document.insert(key, Value::String(raw.to_owned()));
                continue;
            }
            let spelled = self.callable.field(&key).and_then(|field| scalar(&field.ty, raw));
            if !structured && spelled.is_none() && self.names_a_file(&key) {
                self.named_files.push(FileTerm { name: Some(key), file: raw.strip_prefix('@').unwrap_or(raw).to_owned() });
                continue;
            }
            let value = if structured {
                serde_json::from_str(raw).map_err(|_| {
                    usage("json_malformed", format!("{key}:=… is not JSON: {raw}")).remedy(
                        "`key:=<json>` carries a nested value verbatim; `key=value` is the scalar form",
                    )
                })?
            } else {
                match self.callable.field(&key) {
                    Some(field) => self.typed(field, raw)?,
                    None => Value::String(raw.to_owned()),
                }
            };
            self.document.insert(key, value);
        }
        Ok(positional)
    }

    /// One positional value fills the first declared field a text value can fill.
    fn primary(&mut self, positional: Vec<String>) -> Result<(), Error> {
        if positional.is_empty() {
            return Ok(());
        }
        let Some(field) = self
            .callable
            .request
            .fields
            .iter()
            .find(|f| !self.callable.is_assets(&f.name) && f.ty.media().is_none())
        else {
            self.warn(format!("{} has no request field a value fills: {} ignored", self.callable.name, positional.join(" ")));
            return Ok(());
        };
        if positional.len() > 1 {
            let words = positional.len();
            self.warn(format!("{words} values given for {}: read as one (quote it, or `key=value`)", field.name));
        }
        let value = self.typed(field, &positional.join(" "))?;
        self.document.insert(field.name.clone(), value);
        Ok(())
    }

    /// `--lora [slot=]ref[,strength]`, in order. A `://` before the `=` is a source's URL.
    fn loras(&mut self) -> Result<(), Error> {
        for raw in &self.terms.loras {
            let (slot, rest) = match raw.split_once('=') {
                Some((slot, rest)) if !slot.contains("://") => (Some(slot), rest),
                _ => (None, raw.as_str()),
            };
            let (reference, strength) = rest.split_once(',').unwrap_or((rest, ""));
            self.choices.lora(slot, reference, strength, raw)?;
        }
        Ok(())
    }

    /// Folds a field name (or declared field alias) onto its declared spelling; an exact spelling wins.
    fn fold(&self, key: &str) -> Result<String, Error> {
        if self.callable.field(key).is_some() {
            return Ok(key.to_owned());
        }
        let by_name: Vec<&Field> = self
            .callable
            .request
            .fields
            .iter()
            .filter(|f| f.name.eq_ignore_ascii_case(key))
            .collect();
        let matches = if !by_name.is_empty() {
            by_name
        } else {
            self.callable
                .request
                .fields
                .iter()
                .filter(|f| f.aliases().any(|alias| alias.eq_ignore_ascii_case(key)))
                .collect()
        };
        match matches.as_slice() {
            [] => Ok(key.to_owned()),
            [one] => Ok(one.name.clone()),
            _ => Err(invalid(
                "request_field_case_ambiguous",
                format!(
                    "{key:?} folds onto more than one of {}'s fields",
                    self.callable.name
                ),
            )
            .remedy("spell the field exactly")),
        }
    }

    fn warn(&mut self, message: String) {
        self.notes.push(Note { level: NoteLevel::Warning, message });
    }

    /// Whether `key` is an input file, or a list of them (`image`, `pictures.0.image`, `plate.video`).
    fn names_a_file(&self, key: &str) -> bool {
        let key = self.boxed(key);
        let list = self.callable.field(key).is_some_and(|field| field.ty.media().is_some());
        let parts: Vec<String> = key.split('.').map(str::to_owned).collect();
        list || self.accepts(&parts).is_some()
    }

    /// `key` with a box-shaped input's own `file` left off: `video.file`, where the call reads the file `video` holds, names
    /// `video`, bound as a box's file is (cl-1183).
    fn boxed<'k>(&self, key: &'k str) -> &'k str {
        let Some(head) = key.strip_suffix(".file") else { return key };
        let parts: Vec<String> = head.split('.').map(str::to_owned).collect();
        match self.type_at(&parts) {
            Some(Type::Media { .. }) => head,
            _ => key,
        }
    }

    /// The type at `parts` of the request, its first folded onto a declared field.
    fn type_at(&self, parts: &[String]) -> Option<&Type> {
        let field = self.fold(&parts[0]).ok().and_then(|first| self.callable.field(&first))?;
        type_at(&field.ty, &parts[1..])
    }

    /// Writes `value` at `parts`: a file's digest or mention, or a member's value. A box-shaped input written whole (`{file, latents}`)
    /// takes a file as its `file`, and one given a file beside its own (`video=… video.latents=…`) becomes that whole: the file and the
    /// files it's given with.
    fn place(&mut self, parts: &[String], value: Value) -> Result<(), Error> {
        let media = |binder: &Self, at: &[String]| matches!(binder.type_at(at), Some(Type::Media { .. }));
        for n in 1..parts.len() {
            if media(self, &parts[..n])
                && let Some(alone @ Value::String(_)) = node_mut(&mut self.document, &parts[..n])
            {
                *alone = Value::Object(Map::from_iter([("file".to_owned(), alone.take())]));
            }
        }
        let mut parts = parts.to_vec();
        if value.is_string() && media(self, &parts) && node_mut(&mut self.document, &parts).is_some_and(|whole| whole.is_object()) {
            parts.push("file".to_owned());
        }
        set_path(&mut self.document, &parts, value)
    }

    /// A scalar spelled as the field's declared type.
    fn typed(&self, field: &Field, raw: &str) -> Result<Value, Error> {
        scalar(&field.ty, raw).ok_or_else(|| {
            let name = format!("{}.{}", self.callable.name, field.name);
            match &field.ty {
                Type::List(_) | Type::Map(_) | Type::Struct(_) | Type::Model => invalid(
                    "value_not_scalar",
                    format!("{name} is not a scalar and `key=value` cannot spell one"),
                )
                .remedy(format!("carry it as {}:=<json>", field.name)),
                ty => invalid(
                    "value_type",
                    format!(
                        "{name} is declared {} and {raw:?} is not one",
                        describe::phrase(ty)
                    ),
                )
                .remedy(format!("structured values are {}:=<json>", field.name)),
            }
        })
    }

    /// Whether a bare term is a file for a media input: an explicit path (which must have been
    /// sent), or a file sent under it when the callable takes media. Never a `key=value` term.
    fn positional_file(&self, term: &str) -> Result<bool, Error> {
        let explicit = written_as_path(term) && !term.contains(char::is_whitespace);
        if !explicit && term.contains('=') || !self.takes_media() {
            return Ok(false);
        }
        if matches!(self.terms.sent(term), Some(Sent::File(_))) || ArtifactRef::parse(term).is_some() {
            return Ok(true);
        }
        if explicit {
            return Err(not_sent("input file", term));
        }
        Ok(false)
    }

    fn takes_media(&self) -> bool {
        self.callable.assets.is_some()
            || self
                .callable
                .request
                .fields
                .iter()
                .any(|f| f.ty.media().is_some())
    }

    /// Binds every file: those named in the payload, `--file` and positional files. Each value
    /// becomes the file's digest, and the file its InputFile. A range of a video is a mention of
    /// the project's, `<take3@48-336>`, which its binder cuts.
    async fn attach(&mut self) -> Result<Vec<InputFile>, Error> {
        self.cut_file_lists();
        let mut specs: Vec<Spec> = Vec::new();
        for field in &self.callable.request.fields {
            if let Some(value) = self.document.get(&field.name) {
                embedded_files(&field.ty, value, &field.name, self.terms, &mut specs)?;
            }
        }
        let mut alias_consumed: BTreeSet<usize> = BTreeSet::new();
        for (idx, term) in self.terms.assets.iter().enumerate() {
            let Some(name) = term.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            if name.contains('.') {
                continue;
            }
            let folded = self.fold(name).unwrap_or_else(|_| name.to_owned());
            if self.accepts(&[folded]).is_some() {
                continue;
            }
            let mut matched_alias = false;
            for spec in &mut specs {
                if spec.source == name {
                    spec.source = term.file.clone();
                    matched_alias = true;
                }
            }
            if matched_alias {
                alias_consumed.insert(idx);
                continue;
            }
            if let Some(Sent::File(digest)) = self.terms.sent(&term.file) {
                let digest_str = digest.to_string();
                if specs.iter().any(|s| s.source == digest_str) {
                    alias_consumed.insert(idx);
                }
            }
        }
        for (idx, term) in self.terms.assets.iter().enumerate() {
            if alias_consumed.contains(&idx) {
                continue;
            }
            let spec = self.asset_spec(term, &specs);
            specs.push(spec);
        }
        for term in &self.named_files {
            let spec = self.asset_spec(term, &specs);
            specs.push(spec);
        }
        if let Some(assets) = &self.callable.assets {
            self.document
                .entry(assets.parameter.clone())
                .or_insert_with(|| Value::Array(vec![]));
        }
        let positional = std::mem::take(&mut self.files);
        self.bind_positional(&positional, &mut specs)?;
        self.cut_file_specs(&mut specs);
        self.preflight(&specs)?;

        let mut seen = BTreeSet::new();
        let mut files = Vec::new();
        for spec in specs {
            let positional = spec.field.is_none();
            let parts = match spec.field {
                Some(field) => {
                    let mut parts: Vec<String> = field.split('.').map(str::to_owned).collect();
                    if parts.iter().any(|p| p.is_empty()) {
                        return Err(usage(
                            "asset_path_malformed",
                            format!("--file field path {field:?} is malformed"),
                        ));
                    }
                    parts[0] = self.fold(&parts[0])?;
                    parts
                }
                None => {
                    let Some(assets) = &self.callable.assets else {
                        return Err(usage(
                            "assets_undeclared",
                            format!(
                                "{} declares no Files input for {}",
                                self.callable.name,
                                spec.source
                            ),
                        )
                        .remedy("use --file <field-path>=<file> for a named input"));
                    };
                    let list =
                        self.document[&assets.parameter]
                            .as_array_mut()
                            .ok_or_else(|| {
                                invalid(
                                    "assets_not_list",
                                    format!("{} must be a list", assets.parameter),
                                )
                            })?;
                    let mut entry = Map::new();
                    if let Some(label) = &spec.label {
                        entry.insert("label".into(), label.clone().into());
                    }
                    list.push(Value::Object(entry));
                    vec![
                        assets.parameter.clone(),
                        (list.len() - 1).to_string(),
                        "asset".into(),
                    ]
                }
            };
            let field = parts.join(".");
            if !seen.insert(field.clone()) {
                return Err(invalid(
                    "asset_repeated",
                    format!("input file field {field:?} was given more than once"),
                ));
            }
            let Some(accepts) = self.accepts(&parts) else {
                let mut available: Vec<&str> = self
                    .callable
                    .request
                    .fields
                    .iter()
                    .filter(|f| holds_file(&f.ty) || matches!(f.ty.plain(), Type::Prompt(_)))
                    .map(|f| f.name.as_str())
                    .collect();
                if let Some(assets) = &self.callable.assets
                    && !available.contains(&assets.parameter.as_str())
                {
                    available.push(&assets.parameter);
                }
                let remedy = if available.is_empty() {
                    format!("{} does not accept file inputs.", self.callable.name)
                } else {
                    format!(
                        "Declared file/prompt inputs for {}: {}. Use `--file <field>=<path>` or reference it from `prompt:={{\"references\":[{{\"file\":\"NAME\"}}]}}`.",
                        self.callable.name,
                        available.join(", ")
                    )
                };
                return Err(invalid(
                    "file_field_unknown",
                    format!("{} has no file input called `{field}` (from `--file {field}={}`).", self.callable.name, spec.source),
                ).remedy(remedy));
            };
            let named = path_key(&spec.source).to_owned();
            let (path, digest, sniffed, remote) = if let Some(artifact_ref) = ArtifactRef::parse(&named) {
                let Some(resolved) = self.terms.artifacts.resolve(&artifact_ref)? else {
                    return Err(Error::new(
                        Kind::NotFound,
                        "artifact_not_found",
                        format!("{field}: Cozy couldn't find remote artifact {named}."),
                    )
                    .remedy("Ensure the producing run completed with --stays or pass a valid artifact:sha256:<hex> / run:<id>/<output> handle."));
                };
                let sniffed = Sniffed {
                    length: resolved.length,
                    media_type: resolved.media_type.clone(),
                };
                let path = resolved.local_path.clone().unwrap_or_default();
                let digest = resolved.digest;
                let remote = resolved.machine.is_some().then_some(resolved);
                (path, digest, sniffed, remote)
            } else {
                let (path, digest) = match (self.terms.file(&field, &named).await?, self.terms.sent(&named)) {
                    (Some(found), _) => found,
                    (None, Some(Sent::Tree(_))) => return Err(invalid("asset_not_a_file", format!("{field}: {named} is a folder, not a file"))),
                    (None, Some(Sent::File(_))) | (None, None) if named.starts_with("sha256:") || self.terms.sent(&named).is_some() => {
                        return Err(Error::new(Kind::NotFound, "file_not_held", format!("{field}: Cozy doesn't have the file {named}."))
                            .remedy(format!("Attach the file again (--file {field}=<path>), then try again.")));
                    }
                    (None, _) => return Err(not_sent(&field, &named)),
                };
                let sniffed = sniff(&path)?;
                (path, digest, sniffed, None)
            };
            // A file of a modality the field can't use is left out, said once: never refused (cl-944).
            let held = sniffed.media_type.split('/').next().unwrap_or_default();
            let takes = self.modalities(&parts);
            if MEDIA.contains(&held) && !takes.is_empty() && !takes.iter().any(|kind| kind == held || kind == "file") {
                let collection = self.callable.assets.as_ref().map(|assets| assets.parameter.clone()).filter(|_| positional);
                if let Some(list) = collection.and_then(|parameter| self.document.get_mut(&parameter)).and_then(Value::as_array_mut) {
                    list.pop();
                }
                let kinds = match held {
                    "image" => "images",
                    "video" => "videos",
                    other => other,
                };
                self.notes.push(Note { level: NoteLevel::Info, message: format!("{field}: Cozy left out {}, because {} can't use {kinds} there.", spec.source, self.target) });
                continue;
            }
            let (kind_max, kinds) = accepts;
            let max = kinds
                .iter()
                .find(|(types, _)| {
                    types
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case(&sniffed.media_type))
                })
                .or_else(|| kinds.iter().find(|(types, _)| types.is_empty()))
                .map(|(_, max)| max.or(kind_max))
                .ok_or_else(|| {
                    let accepted: Vec<&str> = kinds
                        .iter()
                        .flat_map(|(t, _)| t.iter().map(String::as_str))
                        .collect();
                    invalid(
                        "asset_media_type",
                        format!(
                            "{field} accepts [{}], not {} ({})",
                            accepted.join(", "),
                            sniffed.media_type,
                            spec.source
                        ),
                    )
                })?;
            if let Some(max) = max.filter(|max| sniffed.length > *max) {
                return Err(invalid(
                    "input_asset_bound",
                    format!(
                        "{field} is {} bytes; it accepts at most {max}",
                        sniffed.length
                    ),
                ));
            }
            self.place(&parts, Value::String(digest.to_string()))?;
            let order = parts
                .iter()
                .filter_map(|p| p.parse::<u32>().ok())
                .next_back()
                .unwrap_or(0);
            files.push(InputFile {
                field,
                path,
                shown: spec.source.clone(),
                digest,
                length: sniffed.length,
                media_type: sniffed.media_type,
                order,
                remote,
            });
        }
        self.cut_assets(&mut files);
        files.sort_by(|a, b| a.field.cmp(&b.field));
        Ok(files)
    }

    /// Each folder at a Tree input is its tree document, sent as a file, its files sent too: the field
    /// names the document by its digest, as the machine materializes the tree.
    fn trees(&mut self, files: &mut Vec<InputFile>) -> Result<Vec<StagedInput>, Error> {
        let mut found = vec![];
        for field in &self.callable.request.fields {
            if let Some(value) = self.document.get(&field.name) {
                tree_dirs(&field.ty, value, &field.name, &mut found);
            }
        }
        let mut members = vec![];
        for (field, source) in found {
            let digest = match (self.terms.sent(&source), source.parse::<Digest>()) {
                (Some(Sent::Tree(digest)), _) | (None, Ok(digest)) => digest,
                (Some(Sent::File(_)), _) => return Err(usage("tree_not_a_directory", format!("{field}: {source} is a file, not a folder"))),
                (None, Err(_)) => return Err(not_sent(&field, &source)),
            };
            let not_held = |what: String| {
                Error::new(Kind::NotFound, "file_not_held", format!("{field}: Cozy doesn't have the {what}.")).remedy(format!("Attach the folder again ({field}=./path), then try again."))
            };
            let path = self.terms.held(&digest).ok_or_else(|| not_held(format!("tree document {digest}")))?;
            let document = std::fs::read(&path).map_err(|e| Error::new(Kind::Internal, "tree_unreadable", format!("{field}: {e}")))?;
            let tree = api::tree::parse(&document).map_err(|e| usage("tree_invalid", format!("{field}: {source}: {e}")))?;
            for (name, member) in tree {
                let digest: Digest = format!("sha256:{}", member.sha256).parse().expect("a tree names sha256 hex");
                let held = self.terms.held(&digest).ok_or_else(|| not_held(format!("{name} of {source} ({digest})")))?;
                members.push(StagedInput { path: held, digest, length: member.length });
            }
            let parts: Vec<String> = field.split('.').map(str::to_owned).collect();
            set_path(
                &mut self.document,
                &parts,
                Value::String(digest.to_string()),
            )?;
            files.push(InputFile {
                field,
                path,
                shown: source,
                digest,
                length: document.len() as u64,
                media_type: api::tree::MEDIA.into(),
                order: 0,
                remote: None,
            });
        }
        files.sort_by(|a, b| a.field.cmp(&b.field));
        Ok(members)
    }

    /// `--file-fidelity`: each hint goes on the Files occurrence its label or index names, for
    /// the package to read.
    fn fidelities(&mut self) -> Result<(), Error> {
        if self.terms.fidelities.is_empty() {
            return Ok(());
        }
        let Some(assets) = &self.callable.assets else {
            self.warn(format!("{} declares no Files input: --file-fidelity is ignored", self.callable.name));
            return Ok(());
        };
        let mut none = vec![];
        let list = match self.document.get_mut(&assets.parameter) {
            Some(Value::Array(list)) => list,
            _ => &mut none,
        };
        let (mut given, mut ignored) = (BTreeSet::new(), vec![]);
        for term in &self.terms.fidelities {
            let (key, fidelity) = term.rsplit_once('=').expect("clap checked its form");
            let index = list.iter().position(|e| e["label"] == key).or_else(|| {
                let index = key.parse().ok().filter(|i: &usize| i.to_string() == key)?;
                (index < list.len()).then_some(index)
            });
            let Some(index) = index.filter(|i| list[*i].is_object()) else {
                ignored.push(format!("--file-fidelity {key:?} names no attached file: ignored"));
                continue;
            };
            if !given.insert(index) {
                ignored.push(format!("file {key:?} was given a fidelity more than once: the last stands"));
            }
            list[index]["fidelity"] = fidelity.into();
        }
        ignored.into_iter().for_each(|message| self.warn(message));
        Ok(())
    }

    /// A file named `field.path` goes to that input (a list of files named whole takes its next
    /// slot); one named `label` labels an Assets occurrence; an unnamed one joins the Assets
    /// collection.
    fn asset_spec(&self, term: &FileTerm, specs: &[Spec]) -> Spec {
        let source = term.file.clone();
        let Some(name) = term.name.as_deref() else {
            return Spec { field: None, source, label: None };
        };
        let name = self.boxed(name);
        let parts: Vec<String> = name.split('.').map(str::to_owned).collect();
        let first = self.fold(&parts[0]).ok();
        let list = first.as_deref().filter(|first| {
            let field = self.callable.field(first);
            parts.len() == 1
                && field
                    .and_then(|f| f.ty.media())
                    .is_some_and(|(_, list)| list)
        });
        if let Some(list) = list {
            let held = self
                .document
                .get(list)
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let prefix = format!("{list}.");
            let slot = |s: &Spec| -> Option<usize> {
                let rest = s.field.as_deref()?.strip_prefix(&prefix)?;
                rest.split('.').next()?.parse().ok()
            };
            let next = specs
                .iter()
                .filter_map(slot)
                .map(|i| i + 1)
                .max()
                .unwrap_or(0);
            return Spec {
                field: Some(format!("{list}.{}", held.max(next))),
                source,
                label: None,
            };
        }
        let named = self.callable.assets.is_none()
            || first.is_some_and(|first| {
                self.accepts(&[&[first][..], &parts[1..]].concat())
                    .is_some()
            });
        if named {
            Spec {
                field: Some(name.to_owned()),
                source,
                label: None,
            }
        } else {
            Spec {
                field: None,
                source,
                label: Some(name.to_owned()),
            }
        }
    }

    /// Each positional file fills the one free media input of its kind.
    fn bind_positional(&self, files: &[String], specs: &mut Vec<Spec>) -> Result<(), Error> {
        struct Input<'a> {
            name: &'a str,
            kind: &'a str,
            media_types: &'a [String],
            list: bool,
            assets: bool,
        }
        let mut inputs: Vec<Input> = Vec::new();
        if let Some(assets) = &self.callable.assets {
            for kind in &assets.kinds {
                inputs.push(Input {
                    name: &assets.parameter,
                    kind: &kind.kind,
                    media_types: &kind.media_types,
                    list: true,
                    assets: true,
                });
            }
        }
        for field in &self.callable.request.fields {
            if let (Some((kind, list)), false) =
                (field.ty.media(), self.callable.is_assets(&field.name))
            {
                inputs.push(Input {
                    name: &field.name,
                    kind,
                    media_types: &field.asset_bound.media_types,
                    list,
                    assets: false,
                });
            }
        }
        let mut taken: BTreeSet<String> = BTreeSet::new();
        let mut next: BTreeMap<String, usize> = BTreeMap::new();
        for (name, value) in &self.document {
            match value {
                Value::Array(list) => {
                    next.insert(name.clone(), list.len());
                }
                Value::Null => {}
                Value::String(s) if s.is_empty() => {}
                _ => {
                    taken.insert(name.clone());
                }
            }
        }
        for spec in specs.iter() {
            if let Some(field) = &spec.field {
                let mut parts = field.split('.');
                let first = self
                    .fold(parts.next().unwrap_or_default())
                    .unwrap_or_default();
                if let Some(index) = parts.next().and_then(|p| p.parse::<usize>().ok()) {
                    let at = next.entry(first.clone()).or_default();
                    *at = (*at).max(index + 1);
                }
                taken.insert(first);
            }
        }
        for file in files {
            let media_type = if let Some(artifact_ref) = ArtifactRef::parse(file) {
                let Some(resolved) = self.terms.artifacts.resolve(&artifact_ref)? else {
                    return Err(Error::new(
                        Kind::NotFound,
                        "artifact_not_found",
                        format!("Cozy couldn't find remote artifact {file}."),
                    )
                    .remedy("Ensure the producing run completed with --stays or pass a valid artifact:sha256:<hex> / run:<id>/<output> handle."));
                };
                resolved.media_type
            } else {
                let held = self.terms.sent_file(file).ok_or_else(|| not_sent("input file", file))?;
                sniff(&held)?.media_type
            };
            let category = media_type.split('/').next().unwrap_or_default();
            // An input of its own kind first. An open one takes its kind's whole set, which reads
            // a GIF as video and a video's sound as audio, as the Runtime does.
            let rank = |input: &Input| -> u8 {
                let open = input.media_types.is_empty();
                let listed = input.media_types.iter().any(|t| t.eq_ignore_ascii_case(&media_type));
                let crosses = matches!((input.kind, category), ("file", _) | ("audio", "video"))
                    || (input.kind, media_type.as_str()) == ("video", "image/gif");
                match (open || listed, input.kind == category) {
                    (true, true) => 2,
                    (true, false) if listed || crosses => 1,
                    _ => 0,
                }
            };
            let best = inputs
                .iter()
                .filter(|i| i.list || !taken.contains(i.name))
                .map(rank)
                .max()
                .unwrap_or(0);
            let mut chosen: Vec<&Input> = inputs
                .iter()
                .filter(|i| (i.list || !taken.contains(i.name)) && best > 0 && rank(i) == best)
                .collect();
            chosen.dedup_by_key(|i| i.name);
            let shown = file;
            match chosen.as_slice() {
                [] => {
                    let names: Vec<String> = inputs
                        .iter()
                        .map(|i| format!("{} ({})", i.name, i.kind))
                        .collect();
                    return Err(invalid(
                        "positional_file_unbound",
                        format!(
                            "{shown} is {media_type}, which no free input of {} accepts",
                            self.callable.name
                        ),
                    )
                    .remedy(format!("its media inputs: {}", names.join(", "))));
                }
                [input] => {
                    let field = match (input.assets, input.list) {
                        (true, _) => None,
                        (false, true) => {
                            let at = next.entry(input.name.to_owned()).or_default();
                            *at += 1;
                            Some(format!("{}.{}", input.name, *at - 1))
                        }
                        (false, false) => {
                            taken.insert(input.name.to_owned());
                            Some(input.name.to_owned())
                        }
                    };
                    specs.push(Spec {
                        field,
                        source: file.clone(),
                        label: None,
                    });
                }
                several => {
                    let names: Vec<&str> = several.iter().map(|i| i.name).collect();
                    let choice = |i: &&Input| match i.assets {
                        true => format!("--file {shown} (joins {})", i.name),
                        false => format!("--file {}={shown}", i.name),
                    };
                    let choices: Vec<String> = several.iter().map(choice).collect();
                    return Err(usage(
                        "positional_file_ambiguous",
                        format!(
                            "{shown} is {media_type}, which inputs {} each accept",
                            names.join(" and ")
                        ),
                    )
                    .remedy(format!("name one: {}", choices.join(" or "))));
                }
            }
        }
        Ok(())
    }

    /// A list that holds files, cut to its limit in the payload as it stands, before a file is read.
    fn cut_file_lists(&mut self) {
        for field in &self.callable.request.fields {
            let Some(max) = field.constraints.max_length.filter(|_| holds_file(&field.ty)) else {
                continue;
            };
            let Some(Value::Array(list)) = self.document.get_mut(&field.name) else {
                continue;
            };
            if list.len() as u64 > max {
                let left = list.len() as u64 - max;
                list.truncate(max as usize);
                self.cut.push(cut_list(&self.callable.name, &field.name, max, format!("{left} items")));
            }
        }
    }

    /// The files named for a list past its limit: `pictures.11.image=` with `pictures` holding 10.
    fn cut_file_specs(&mut self, specs: &mut Vec<Spec>) {
        for field in &self.callable.request.fields {
            let Some(max) = field.constraints.max_length.filter(|_| holds_file(&field.ty)) else {
                continue;
            };
            let prefix = format!("{}.", field.name);
            let past = |spec: &Spec| {
                let index = spec.field.as_deref().and_then(|f| f.strip_prefix(&prefix)?.split('.').next());
                index.and_then(|index| index.parse::<u64>().ok()).is_some_and(|index| index >= max)
            };
            let left: Vec<String> = specs.iter().filter(|spec| past(spec)).map(|spec| spec.source.clone()).collect();
            if !left.is_empty() {
                specs.retain(|spec| !past(spec));
                self.cut.push(cut_list(&self.callable.name, &field.name, max, left.join(", ")));
            }
        }
    }

    /// Labels are unique, before any file is read.
    fn preflight(&self, specs: &[Spec]) -> Result<(), Error> {
        let Some(assets) = &self.callable.assets else {
            return Ok(());
        };
        let existing = self.document[&assets.parameter]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let mut labels = BTreeSet::new();
        let labelled = existing
            .iter()
            .filter_map(|e| e["label"].as_str().map(str::to_owned));
        for label in labelled.chain(
            specs
                .iter()
                .filter(|s| s.field.is_none())
                .filter_map(|s| s.label.clone()),
        ) {
            if !labels.insert(label.clone()) {
                return Err(invalid(
                    "asset_label_repeated",
                    format!("file label {label:?} was given more than once"),
                ));
            }
        }
        Ok(())
    }

    /// The Assets collection cut to what it declares, in all and of each kind: the first ones stay
    /// and the rest close up behind them.
    fn cut_assets(&mut self, files: &mut Vec<InputFile>) {
        let Some(assets) = &self.callable.assets else {
            return;
        };
        let prefix = format!("{}.", assets.parameter);
        let index = |file: &InputFile| -> Option<usize> { file.field.strip_prefix(&prefix)?.split('.').next()?.parse().ok() };
        let mut held: Vec<(usize, &InputFile)> = files.iter().filter_map(|file| Some((index(file)?, file))).collect();
        held.sort_by_key(|(at, _)| *at);
        let most = self.callable.field(&assets.parameter).and_then(|f| f.constraints.max_length);
        let (mut kept, mut each) = (0, vec![0; assets.kinds.len()]);
        let (mut gone, mut left) = (BTreeSet::new(), vec![]);
        for (at, file) in held {
            let kind = (assets.kinds.iter())
                .position(|kind| kind.media_types.iter().any(|t| t.eq_ignore_ascii_case(&file.media_type)));
            let over_kind = kind.is_some_and(|k| assets.kinds[k].max_count.is_some_and(|max| each[k] >= max));
            if over_kind || most.is_some_and(|max| kept >= max) {
                gone.insert(at);
                left.push(file.shown.clone());
                continue;
            }
            kept += 1;
            if let Some(k) = kind {
                each[k] += 1;
            }
        }
        if gone.is_empty() {
            return;
        }
        files.retain(|file| !index(file).is_some_and(|at| gone.contains(&at)));
        for file in files.iter_mut() {
            let Some(at) = index(file) else { continue };
            let now = at - gone.range(..at).count();
            file.field = file.field.replacen(&format!("{prefix}{at}"), &format!("{prefix}{now}"), 1);
            file.order = now as u32;
        }
        if let Some(Value::Array(list)) = self.document.get_mut(&assets.parameter) {
            let mut at = 0;
            list.retain(|_| {
                at += 1;
                !gone.contains(&(at - 1))
            });
        }
        self.cut.push(format!("{} takes {kept} of these files, so Cozy left out {}.", assets.parameter, left.join(", ")));
    }

    /// What the input at `parts` accepts: the byte bound it declares, and each media-type set with
    /// its own bound. None: no input file field is there.
    fn accepts(&self, parts: &[String]) -> Option<Accepts> {
        if let Some(AssetsSlot { parameter, kinds }) = &self.callable.assets
            && parts.len() == 3
            && &parts[0] == parameter
            && parts[2] == "asset"
            && parts[1].parse::<u32>().is_ok()
        {
            let kinds = kinds
                .iter()
                .map(|k| (k.media_types.clone(), k.max_bytes))
                .collect();
            return Some((None, kinds));
        }
        let field = self.callable.field(&parts[0])?;
        asset_at(
            &field.ty,
            &parts[1..],
            &field.asset_bound.media_types,
            field.asset_bound.max_bytes,
        )
        .map(|(types, max)| (max, vec![(types, None)]))
    }

    /// The kinds of file an input file field takes: `image`, `video`, `audio` or `file`.
    fn modalities(&self, parts: &[String]) -> Vec<String> {
        if let Some(AssetsSlot { parameter, kinds }) = &self.callable.assets
            && parts.first() == Some(parameter)
        {
            return kinds.iter().map(|kind| kind.kind.clone()).collect();
        }
        self.callable
            .field(&parts[0])
            .map(|field| kinds_at(&field.ty, &parts[1..]))
            .unwrap_or_default()
    }

    /// An omitted integer `seed` comes from the idempotency key, so a retried key rebuilds the
    /// same payload. An `int | None` seed is the package's to choose. A rewrite without one is the same each time, and only made once.
    fn seed(&mut self) {
        if self.target.trim_start_matches("_/").starts_with("prompt-enhancer/") {
            return;
        }
        let declared = self
            .callable
            .field("seed")
            .is_some_and(|f| matches!(f.ty.plain(), Type::Int | Type::Seed));
        if declared && !self.document.contains_key("seed") {
            let digest = Sha256::digest(format!("cozy-seed\0{}", self.terms.key));
            let seed =
                u64::from_be_bytes(digest[..8].try_into().expect("8 bytes")) & ((1 << 53) - 1);
            self.document.insert("seed".into(), seed.into());
        }
    }
}

/// What an input file field accepts: the byte bound it declares, and each set of media types with
/// its own bound.
type Accepts = (Option<u64>, Vec<(Vec<String>, Option<u64>)>);

/// Whether a raw `key=value` scalar looks like a structured JSON prompt object accidentally
/// passed with `=` instead of `:=` (which would send the JSON verbatim as plain prompt text).
fn looks_like_structured_prompt_json(raw: &str) -> bool {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return false;
    }
    serde_json::from_str::<Value>(trimmed).is_ok_and(|v| {
        v.as_object()
            .is_some_and(|obj| obj.contains_key("text") || obj.contains_key("references"))
    })
}

/// Whether a value of `ty` can name an input file.
fn holds_file(ty: &Type) -> bool {
    match ty {
        Type::Asset(_) | Type::Media { .. } | Type::Tree => true,
        Type::Union { branches, .. } => branches.iter().any(holds_file),
        Type::List(item) | Type::Map(item) => holds_file(item),
        Type::Struct(s) | Type::Pickup(s) => s.fields.iter().any(|f| holds_file(&f.ty)),
        _ => false,
    }
}

/// The members `ty` is written as an object of: a struct's fields, a pickup's, and the extras a box-shaped file is given beside its
/// own `file` (H3's take: `latents`).
fn members_of(ty: &Type) -> Option<&[Field]> {
    match ty {
        Type::Struct(members) | Type::Pickup(members) | Type::Media { extras: members, .. } => Some(&members.fields),
        _ => None,
    }
}

/// The value at `parts` of `document`, when it's there.
fn node_mut<'d>(document: &'d mut Map<String, Value>, parts: &[String]) -> Option<&'d mut Value> {
    let (first, rest) = parts.split_first()?;
    let mut node = document.get_mut(first)?;
    for part in rest {
        node = match node {
            Value::Object(object) => object.get_mut(part)?,
            Value::Array(list) => list.get_mut(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(node)
}

/// The warning for a list of files cut to its limit.
fn cut_list(function: &str, list: &str, max: u64, left: String) -> String {
    match max {
        0 => format!("{function} takes no {list}, so Cozy left out {left}."),
        max => format!("{list} takes at most {max}, so Cozy left out {left}."),
    }
}

struct Spec {
    field: Option<String>,
    /// As written: a hash, or a path the client sent.
    source: String,
    label: Option<String>,
}

/// The input-file spec at `parts` below a field of type `ty`: its media types and byte bound.
fn asset_at(
    ty: &Type,
    parts: &[String],
    types: &[String],
    max: Option<u64>,
) -> Option<(Vec<String>, Option<u64>)> {
    match ty {
        Type::Asset(_) | Type::Media { .. } if parts.is_empty() => Some((types.to_vec(), max)),
        // A box-shaped file's own: `video.file`; a file it's given with is bound by its own declaration alone.
        Type::Media { .. } if parts == ["file"] => Some((types.to_vec(), max)),
        Type::Media { extras, .. } if !parts.is_empty() => {
            let field = extras.fields.iter().find(|f| f.name == parts[0])?;
            asset_at(&field.ty, &parts[1..], &field.asset_bound.media_types, field.asset_bound.max_bytes)
        }
        Type::Prompt(_)
            if parts.first().map(String::as_str) == Some("references")
                && parts.get(1).is_some_and(|p| !p.is_empty())
                && (parts.len() == 2
                    || (parts.len() == 3 && matches!(parts[2].as_str(), "file" | "image"))) =>
        {
            Some((Vec::new(), max))
        }
        Type::Union { branches, .. } => {
            branches.iter().find_map(|b| asset_at(b, parts, types, max))
        }
        Type::List(item) if !parts.is_empty() && parts[0].parse::<u32>().is_ok() => {
            asset_at(item, &parts[1..], types, max)
        }
        Type::Struct(members) | Type::Pickup(members) if !parts.is_empty() => {
            let field = members.fields.iter().find(|f| f.name == parts[0])?;
            let (types, max) = if field.asset_bound.media_types.is_empty() {
                (types, field.asset_bound.max_bytes.or(max))
            } else {
                (
                    field.asset_bound.media_types.as_slice(),
                    field.asset_bound.max_bytes.or(max),
                )
            };
            asset_at(&field.ty, &parts[1..], types, max)
        }
        _ => None,
    }
}

/// The type at `parts` under `ty`, as it is when it's there (`T | None` is `T`).
fn type_at<'t>(ty: &'t Type, parts: &[String]) -> Option<&'t Type> {
    let Some((first, rest)) = parts.split_first() else { return Some(ty.plain()) };
    match ty.plain() {
        Type::Union { branches, .. } => branches.iter().find_map(|branch| type_at(branch, parts)),
        Type::List(item) if first.parse::<u32>().is_ok() => type_at(item, rest),
        ty => type_at(&members_of(ty)?.iter().find(|field| field.name == *first)?.ty, rest),
    }
}

/// The kinds of file accepted at `parts` under `ty`.
fn kinds_at(ty: &Type, parts: &[String]) -> Vec<String> {
    match ty {
        Type::Asset(kind) | Type::Media { kind, .. } if parts.is_empty() => vec![kind.clone()],
        Type::Media { kind, .. } if parts == ["file"] => vec![kind.clone()],
        Type::Prompt(spec)
            if parts.first().map(String::as_str) == Some("references")
                && parts.get(1).is_some_and(|p| !p.is_empty())
                && (parts.len() == 2
                    || (parts.len() == 3 && matches!(parts[2].as_str(), "file" | "image"))) =>
        {
            spec.kinds().to_vec()
        }
        Type::Union { branches, .. } => branches
            .iter()
            .find_map(|branch| {
                let found = kinds_at(branch, parts);
                (!found.is_empty()).then_some(found)
            })
            .unwrap_or_default(),
        Type::List(item) if !parts.is_empty() && parts[0].parse::<u32>().is_ok() => {
            kinds_at(item, &parts[1..])
        }
        ty if !parts.is_empty() => members_of(ty)
            .and_then(|fields| fields.iter().find(|field| field.name == parts[0]))
            .map(|field| kinds_at(&field.ty, &parts[1..]))
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Files named inside the payload: any string at an input-file position.
fn embedded_files(ty: &Type, value: &Value, path: &str, terms: &Terms, out: &mut Vec<Spec>) -> Result<(), Error> {
    match (ty, value) {
        (Type::Asset(_) | Type::Media { .. }, Value::String(source)) if !source.is_empty() && crate::project::graph::mentions(source).is_empty() => {
            if source.contains("://") {
                return Err(invalid(
                    "asset_url",
                    format!("{path} needs a local file, not a URL"),
                ));
            }
            out.push(Spec {
                field: Some(path.to_owned()),
                source: source.clone(),
                label: None,
            });
        }
        (Type::Union { branches, .. }, Value::String(_))
            if branches.iter().any(|b| {
                *b == Type::Str || scalar(b, value.as_str().unwrap_or_default()).is_some()
            }) => {}
        (Type::Union { branches, .. }, _) => {
            let before = out.len();
            for branch in branches {
                embedded_files(branch, value, path, terms, out)?;
                if out.len() > before {
                    break;
                }
            }
        }
        (Type::List(item), Value::Array(values)) => {
            for (i, value) in values.iter().enumerate() {
                embedded_files(item, value, &format!("{path}.{i}"), terms, out)?;
            }
        }
        // A box-shaped file written whole: its own `file` and the files it's given with (`{file, latents}`).
        (Type::Media { extras, .. }, Value::Object(object)) => {
            if let Some(file) = object.get("file") {
                embedded_files(ty, file, &format!("{path}.file"), terms, out)?;
            }
            for field in &extras.fields {
                if let Some(value) = object.get(&field.name) {
                    embedded_files(&field.ty, value, &format!("{path}.{}", field.name), terms, out)?;
                }
            }
        }
        (Type::Prompt(_), Value::Object(object)) => {
            if let Some(refs) = object.get("references") {
                embedded_prompt_refs(refs, &format!("{path}.references"), out)?;
            }
        }
        (Type::Struct(s) | Type::Pickup(s), Value::Object(object)) => {
            for field in &s.fields {
                if let Some(value) = object.get(&field.name) {
                    embedded_files(&field.ty, value, &format!("{path}.{}", field.name), terms, out)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Embedded file references inside a structured prompt's `references` array or map (`cl-1421`).
fn embedded_prompt_refs(refs: &Value, path: &str, out: &mut Vec<Spec>) -> Result<(), Error> {
    match refs {
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                embedded_prompt_ref_item(item, &format!("{path}.{i}"), out)?;
            }
        }
        Value::Object(map) => {
            for (k, item) in map {
                embedded_prompt_ref_item(item, &format!("{path}.{k}"), out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn embedded_prompt_ref_item(item: &Value, path: &str, out: &mut Vec<Spec>) -> Result<(), Error> {
    match item {
        Value::String(source)
            if !source.is_empty() && crate::project::graph::mentions(source).is_empty() =>
        {
            if source.contains("://") {
                return Err(invalid(
                    "asset_url",
                    format!("{path} needs a local file, not a URL"),
                ));
            }
            out.push(Spec {
                field: Some(path.to_owned()),
                source: source.clone(),
                label: None,
            });
        }
        Value::Object(obj) => {
            let is_text = obj
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("text"));
            if is_text {
                return Ok(());
            }
            for key in ["file", "image"] {
                if let Some(Value::String(source)) = obj.get(key)
                    && !source.is_empty()
                    && crate::project::graph::mentions(source).is_empty()
                {
                    if source.contains("://") {
                        return Err(invalid(
                            "asset_url",
                            format!("{path}.{key} needs a local file, not a URL"),
                        ));
                    }
                    out.push(Spec {
                        field: Some(format!("{path}.{key}")),
                        source: source.clone(),
                        label: None,
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Local directories at Tree positions: each field's path and the directory as written.
fn tree_dirs(ty: &Type, value: &Value, path: &str, out: &mut Vec<(String, String)>) {
    match (ty, value) {
        (Type::Tree, Value::String(source)) if !source.is_empty() => {
            out.push((path.to_owned(), source.clone()));
        }
        (Type::Union { branches, .. }, value) => {
            for branch in branches {
                tree_dirs(branch, value, path, out);
            }
        }
        (Type::List(item), Value::Array(values)) => {
            for (i, value) in values.iter().enumerate() {
                tree_dirs(item, value, &format!("{path}.{i}"), out);
            }
        }
        (Type::Struct(s), Value::Object(object)) => {
            for field in &s.fields {
                if let Some(value) = object.get(&field.name) {
                    tree_dirs(&field.ty, value, &format!("{path}.{}", field.name), out);
                }
            }
        }
        _ => {}
    }
}

/// Writes `value` at `parts`, creating objects and list slots on the way.
fn set_path(
    document: &mut Map<String, Value>,
    parts: &[String],
    value: Value,
) -> Result<(), Error> {
    let mut node = document.entry(parts[0].clone()).or_insert(Value::Null);
    for part in &parts[1..] {
        if node.is_null() {
            *node = match part.parse::<usize>() {
                Ok(_) => Value::Array(vec![]),
                Err(_) => Value::Object(Map::new()),
            };
        }
        node = match node {
            Value::Array(list) => {
                let index: usize = part.parse().map_err(|_| {
                    invalid(
                        "asset_path_malformed",
                        format!("{part:?} is not a list position in {}", parts.join(".")),
                    )
                })?;
                if list.len() <= index {
                    list.resize(index + 1, Value::Null);
                }
                &mut list[index]
            }
            Value::Object(object) => object.entry(part.clone()).or_insert(Value::Null),
            _ => {
                return Err(invalid(
                    "asset_path_malformed",
                    format!(
                        "{} crosses a value that is not an object or list",
                        parts.join(".")
                    ),
                ));
            }
        };
    }
    *node = value;
    Ok(())
}

/// A scalar spelled for `ty`; None when the type has no such spelling.
pub(super) fn scalar(ty: &Type, raw: &str) -> Option<Value> {
    match ty {
        Type::Str | Type::Tree | Type::Json | Type::Unknown | Type::Prompt(_) | Type::Shape => Some(Value::String(raw.to_owned())),
        Type::Int | Type::Seed => integer(raw),
        Type::Float => raw
            .parse::<f64>()
            .ok()
            .filter(|f| f.is_finite())
            .and_then(Number::from_f64)
            .map(Value::Number),
        Type::Bool => match raw.to_ascii_lowercase().as_str() {
            "true" | "yes" => Some(Value::Bool(true)),
            "false" | "no" => Some(Value::Bool(false)),
            _ => None,
        },
        Type::Null => (raw.eq_ignore_ascii_case("null") || raw.eq_ignore_ascii_case("none")).then_some(Value::Null),
        Type::Literal(members) => {
            let text = Value::String(raw.to_owned());
            if members.contains(&text) {
                return Some(text);
            }
            if let Some(member) = members.iter().find(|m| m.as_str().is_some_and(|m| m.eq_ignore_ascii_case(raw))) {
                return Some(member.clone());
            }
            if tiers(members, raw) {
                return Some(text);
            }
            let parsed: Value = serde_json::from_str(raw).ok()?;
            (members.iter().any(|m| same(m, &parsed)) || numbers(members, &parsed)).then_some(parsed)
        }
        Type::Union { branches, .. } => {
            // Every branch a bare field of its type spells: `16:9` for a shape|null, `7` for a seed|null.
            let scalars = || {
                branches.iter().filter(|b| {
                    matches!(
                        b,
                        Type::Str
                            | Type::Int
                            | Type::Float
                            | Type::Bool
                            | Type::Null
                            | Type::Literal(_)
                            | Type::Shape
                            | Type::Seed
                            | Type::Prompt(_)
                            | Type::Tree
                    )
                })
            };
            let text = |b: &Type| matches!(b, Type::Str | Type::Shape | Type::Prompt(_) | Type::Tree);
            // A branch with an unambiguous JSON spelling wins over a text branch.
            if let Ok(parsed) = serde_json::from_str::<Value>(raw)
                && !parsed.is_string()
                && scalars().any(|b| check(b, &mut parsed.clone(), "").is_empty())
            {
                return Some(match parsed {
                    Value::Number(_) => scalars()
                        .find_map(|b| (!text(b)).then(|| scalar(b, raw)).flatten())
                        .unwrap_or(parsed),
                    other => other,
                });
            }
            // `True` for a bool|null, `20.0` for an int|null: text is text wherever a text branch takes it.
            scalars()
                .filter(|b| text(b) || matches!(b, Type::Literal(_)))
                .find_map(|b| scalar(b, raw).filter(|v| check(b, &mut v.clone(), "").is_empty()))
                .or_else(|| scalars().find_map(|b| scalar(b, raw)))
        }
        Type::List(_) | Type::Map(_) | Type::Struct(_) | Type::Asset(_) | Type::Media { .. } | Type::Pickup(_) | Type::Model => None,
    }
}

fn integer(raw: &str) -> Option<Value> {
    let whole = || raw.parse::<f64>().ok().filter(|f| f.fract() == 0.0 && f.abs() < (1u64 << 53) as f64);
    raw.parse::<i64>()
        .map(Value::from)
        .or_else(|_| raw.parse::<u64>().map(Value::from))
        .ok()
        .or_else(|| whole().map(|f| Value::from(f as i64)))
}

/// A scalar a request file wrote as another spelling of the value `ty` takes: `"20"` or `20.0` for
/// an int, `"true"` for a bool, `Fast` for `fast`, a number for a string.
fn respelled(ty: &Type, value: &Value) -> Option<Value> {
    match (ty, value) {
        (Type::Int | Type::Float | Type::Bool, Value::String(s)) => scalar(ty, s),
        (Type::Int, Value::Number(n)) if !(n.is_i64() || n.is_u64()) => integer(&n.to_string()),
        (Type::Literal(_), Value::String(s)) => scalar(ty, s),
        (Type::Literal(members), Value::Number(n)) if tiers(members, &n.to_string()) => Some(Value::String(n.to_string())),
        (Type::Str, Value::Number(_) | Value::Bool(_)) => Some(Value::String(value.to_string())),
        _ => None,
    }
}

/// Whether `value` is a number for a Literal of numbers: Runtime takes the nearest member.
fn numbers(members: &[Value], value: &Value) -> bool {
    value.is_number() && members.iter().any(Value::is_number)
}

/// Whether `text` is a resolution (`4k`, `720p`, `1080`) for a Literal of them (`768p`, `1080p`, …):
/// Runtime takes the nearest. Any other text a Literal doesn't name stays refused.
fn tiers(members: &[Value], text: &str) -> bool {
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let tier = |member: &Value| member.as_str().and_then(|member| member.strip_suffix('p')).is_some_and(digits);
    let mut named = members.iter().filter(|member| !member.is_null()).peekable();
    let text = text.trim().to_ascii_lowercase();
    named.peek().is_some()
        && named.all(tier)
        && (digits(&text) || text.strip_suffix(['p', 'k']).is_some_and(digits))
}

/// JSON values equal as the interface means them: `1` and `1.0` are one number.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn item_has_edit_role(item: &Value) -> bool {
    item.get("role")
        .and_then(Value::as_str)
        .is_some_and(|role| role.trim().eq_ignore_ascii_case("edit"))
}

fn refs_has_edit_role(refs: &Value) -> bool {
    match refs {
        Value::Array(items) => items.iter().any(item_has_edit_role),
        Value::Object(map) => map.values().any(item_has_edit_role),
        _ => false,
    }
}

fn document_has_edit_role(document: &Map<String, Value>) -> bool {
    for (name, value) in document {
        if matches!(name.as_str(), "references" | "reference_images" | "pictures")
            && refs_has_edit_role(value)
        {
            return true;
        }
        if let Some(refs) = value.as_object().and_then(|obj| obj.get("references"))
            && refs_has_edit_role(refs)
        {
            return true;
        }
    }
    false
}

fn describe_next_command(target: &str, release: Option<&str>) -> String {
    match release {
        Some(release) => format!("cozy run {target}@{release} --describe"),
        None => format!("cozy run {target} --describe"),
    }
}

fn format_unknown_top_level_problems(
    target: &str,
    callable: &Callable,
    unknown: &[String],
) -> Vec<String> {
    let single_image = api::calcifer::tool::is_single_image_result(&callable.result);
    let mut lines = Vec::new();
    let mut other = Vec::new();
    for name in unknown {
        if single_image && matches!(name.as_str(), "num_images" | "batch_size") {
            lines.push(format!(
                "unexpected field `{name}`: {target} outputs a single image and does not accept `{name}` (invoke the operation once per image instead)"
            ));
        } else {
            other.push(name.as_str());
        }
    }
    if !other.is_empty() {
        let valid: Vec<&str> = callable
            .request
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        let unexpected = if other.len() == 1 {
            format!("unexpected field `{}`", other[0])
        } else {
            format!(
                "unexpected fields: {}",
                other
                    .iter()
                    .map(|k| format!("`{k}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let suffix = if valid.is_empty() {
            format!(" ({target} accepts no request fields)")
        } else {
            format!(" (valid fields: {})", valid.join(", "))
        };
        lines.push(format!("{unexpected}{suffix}"));
    }
    lines
}

/// Fail-fast refusal for undeclared top-level fields (`Owner decision 2026-12-22 / cr-455 / cl-1453`).
pub(crate) fn refuse_unknown_fields(
    target: &str,
    release: Option<&str>,
    callable: &Callable,
    unknown: &[String],
) -> Error {
    let package = target
        .rsplit_once('/')
        .map_or(target, |(package, _)| package);
    let problems = format_unknown_top_level_problems(target, callable, unknown);
    let mut lines = vec![match release {
        Some(release) => {
            format!("{target} can't take these inputs (checked against {package} {release}):")
        }
        None => format!("{target} can't take these inputs:"),
    }];
    lines.extend(problems.iter().take(5).map(|p| format!("  {p}")));
    if problems.len() > 5 {
        lines.push(format!("  and {} more", problems.len() - 5));
    }
    invalid("request_payload_invalid", lines.join("\n"))
        .next(describe_next_command(target, release))
}

/// A run's word that a choice doesn't have, as a run outside a project refuses it.
pub(crate) fn refuse_choice(target: &str, path: &str, members: &[Value], value: &Value) -> Error {
    let detail = not_offered(path, members, value);
    invalid("request_payload_invalid", format!("{target} can't take these inputs:\n  {detail}")).next(describe_next_command(target, None))
}

fn not_offered(path: &str, members: &[Value], value: &Value) -> String {
    let offered: Vec<String> = members.iter().map(|m| m.as_str().map_or_else(|| m.to_string(), str::to_owned)).collect();
    format!("{path}: {} is not one of {}", shown(value), offered.join(", "))
}

/// Fail-fast refusal for an undeclared field inside a nested object (`Owner decision 2026-12-22 / cr-455`).
pub(crate) fn refuse_nested_unknown_field(
    target: &str,
    path: &str,
    key: &str,
    valid_fields: &[&str],
) -> Error {
    let detail = if valid_fields.is_empty() {
        format!("{path}.{key}: unexpected field")
    } else {
        format!(
            "{path}.{key}: unexpected field (valid fields: {})",
            valid_fields.join(", ")
        )
    };
    invalid(
        "request_payload_invalid",
        format!("{target} can't take these inputs:\n  {detail}"),
    )
    .next(describe_next_command(target, None))
}

/// Validates the payload strictly against the request schema (`Owner decision 2026-12-22 / cr-455 /
/// cl-1453`). Refuses retired fields first (`option_retired`), validates documented host/runtime
/// envelope controls, and fails fast with `request_payload_invalid` on any undeclared field at
/// top level or inside nested objects, missing required field, or invalid type/range.
fn validate(
    target: &str,
    release: Option<&str>,
    callable: &Callable,
    document: &mut Map<String, Value>,
) -> Result<Vec<String>, Error> {
    validate_with_dropped(target, release, callable, document, &[])
}

fn validate_with_dropped(
    target: &str,
    release: Option<&str>,
    callable: &Callable,
    document: &mut Map<String, Value>,
    extra_unknown: &[String],
) -> Result<Vec<String>, Error> {
    let mut problems = Vec::new();
    let mut missing = Vec::new();
    let mut unknown_top = Vec::new();
    let package = target
        .rsplit_once('/')
        .map_or(target, |(package, _)| package);
    if !callable.supports_instruction_edit() && document_has_edit_role(document) {
        return Err(Error::new(
            Kind::Validation,
            "edit_unsupported",
            format!("{target}: this model does not support instruction-based image editing."),
        )
        .remedy(api::calcifer::tool::INSTRUCTION_EDIT_UNSUPPORTED_REMEDY));
    }
    for name in document.keys() {
        let lower = name.to_ascii_lowercase();
        if let Some(reason) = callable
            .retired_fields
            .get(name)
            .or_else(|| callable.retired_fields.get(&lower))
            .cloned()
            .or_else(|| crate::project::binder::retired_option_reason(package, &lower))
        {
            return Err(
                Error::new(Kind::Usage, "option_retired", format!("{target}: {reason}"))
                    .remedy(api::calcifer::tool::retired_option_remedy(&lower)),
            );
        }
    }
    for (name, value) in document.iter_mut() {
        if callable.field(name).is_some() {
            continue;
        }
        match name.as_str() {
            LORA_MODE => {
                if let Err(msg) = api::calcifer::tool::validate_lora_mode_value(value) {
                    problems.push(msg);
                }
            }
            crate::project::binder::EDIT_FRAME_FIELD => {
                if !value.is_null() {
                    match crate::project::binder::validate_edit_frame_value(target, value) {
                        Ok(normalized) => *value = normalized,
                        Err(err) => problems.push(err.message.clone()),
                    }
                }
            }
            "profile" => {
                if let Err(msg) = api::calcifer::tool::validate_profile_value(value) {
                    problems.push(msg);
                }
            }
            "attention_backend" | "attention_kernel" => {
                if let Err(msg) = api::calcifer::tool::validate_attention_backend_value(name, value)
                {
                    problems.push(msg);
                }
            }
            _ => {
                if !callable.request.open {
                    unknown_top.push(name.clone());
                }
            }
        }
    }
    // The length of what's made in as many goes as it takes.
    let longest = super::goes::longest(callable, document);
    for field in &callable.request.fields {
        match document.get_mut(&field.name) {
            None if field.wire == Wire::Required => missing.push(describe::signature(field)),
            None => {
                if let Type::Prompt(spec) = field.ty.plain()
                    && let Some(err) = spec.min_references_error(&field.name, 0)
                {
                    problems.push(format!("{err}."));
                }
            }
            Some(value) => match longest.filter(|(length, _)| *length == field.name) {
                Some((_, most)) => {
                    let constraints = Constraints { le: Some(most), lt: None, ..field.constraints.clone() };
                    problems.extend(check_field(&Field { constraints, ..field.clone() }, value, &field.name));
                    if let Some(seconds) = value.as_f64().filter(|seconds| super::goes::within(callable, *seconds) < *seconds) {
                        *value = super::goes::within(callable, seconds).into();
                    }
                }
                None => problems.extend(check_field(field, value, &field.name)),
            },
        }
    }
    if problems.is_empty()
        && unknown_top.is_empty()
        && extra_unknown.is_empty()
        && let Some(value) = document.get_mut(crate::project::binder::EDIT_FRAME_FIELD)
        && !value.is_null()
    {
        match crate::project::binder::validate_edit_frame_value(target, value) {
            Ok(normalized) => *value = normalized,
            Err(err) => problems.push(err.message.clone()),
        }
    }
    unknown_top.sort();
    problems.extend(format_unknown_top_level_problems(target, callable, &unknown_top));
    if !extra_unknown.is_empty() {
        let mut extras: Vec<&str> = extra_unknown.iter().map(String::as_str).collect();
        extras.sort_unstable();
        extras.dedup();
        for path in extras {
            problems.push(format!("unexpected field `{path}`"));
        }
    }
    if !missing.is_empty() {
        problems.insert(
            0,
            format!("missing required inputs: {}", missing.join("; ")),
        );
    }
    if problems.is_empty() {
        return Ok(Vec::new());
    }
    let mut lines = vec![match release {
        Some(release) => {
            format!("{target} can't take these inputs (checked against {package} {release}):")
        }
        None => format!("{target} can't take these inputs:"),
    }];
    lines.extend(
        problems
            .iter()
            .take(5)
            .map(|problem| format!("  {problem}")),
    );
    if problems.len() > 5 {
        lines.push(format!("  and {} more", problems.len() - 5));
    }
    let refusal = invalid("request_payload_invalid", lines.join("\n"));
    Err(refusal.next(describe_next_command(target, release)))
}

/// Standard metadata keys permitted inside a `Type::Media` wire object beside its declared `extras`.
const MEDIA_OBJECT_KEYS: &[&str] = &["type", "file", "description", "metadata"];

/// Standard keys permitted inside a `Type::Prompt` object.
const PROMPT_OBJECT_KEYS: &[&str] = &["text", "references"];

/// Standard keys permitted inside a `Type::Prompt` reference item object (matching
/// `cozy-plugin-spec::PromptInput` and `engine::runs::inputs`).
const PROMPT_REF_KEYS: &[&str] = &[
    "key",
    "name",
    "id",
    "label",
    "type",
    "kind",
    "file",
    "image",
    "media",
    "asset",
    "ref",
    "description",
    "role",
    "box",
    "asset_type",
    "use_audio",
    "voice_owner",
    "began_s",
    "metadata",
];

/// Disallowed inline / raw-path locator keys that must never smuggle unstaged paths or payloads
/// inside `Media` or `Prompt` reference objects (mirrors `engine::runs::inputs`).
const DISALLOWED_LOCATOR_KEYS: &[&str] = &[
    "path",
    "url",
    "data_uri",
    "rgb_base64",
    "rgba_base64",
    "base64",
    "image_base64",
    "asset_ref",
    "sha256",
    "digest",
];

pub(crate) fn is_disallowed_locator_key(key: &str) -> bool {
    DISALLOWED_LOCATOR_KEYS.contains(&key)
}

/// Validates every file-typed position in `document` (including structured `Prompt` references)
/// against the run's attached `files` at submit time, before placement (`cl-1421`).
fn validate_staged_files(
    callable: &Callable,
    document: &Map<String, Value>,
    files: &[InputFile],
) -> Result<(), Error> {
    let mut staged = BTreeSet::new();
    for file in files {
        let field = file.field.trim();
        if !field.is_empty() && !field.contains('\0') {
            staged.insert(field.to_owned());
        }
        let digest = file.digest.to_string();
        if !digest.is_empty() {
            if let Some(hex) = digest.strip_prefix("sha256:") {
                staged.insert(hex.to_owned());
            }
            staged.insert(digest);
        }
    }
    for field in &callable.request.fields {
        if let Some(value) = document.get(&field.name) {
            check_staged_value(&field.ty, value, &field.name, &staged)?;
        }
    }
    Ok(())
}

fn not_staged(path: &str) -> Error {
    invalid(
        "input_not_staged",
        format!("{path} names no file sent with this run"),
    )
    .remedy("Attach the file with --file NAME=PATH or --file field.path=PATH, then try again.")
}

fn is_staged_token(raw: &str, staged: &BTreeSet<String>) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    if staged.contains(trimmed) {
        return true;
    }
    if let Some(hex) = trimmed.strip_prefix("sha256:") {
        return staged.contains(hex);
    }
    if trimmed.len() == 64 && trimmed.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return staged.contains(&format!("sha256:{trimmed}"));
    }
    false
}

fn check_staged_str(raw: &str, path: &str, staged: &BTreeSet<String>) -> Result<(), Error> {
    if !is_staged_token(raw, staged) {
        return Err(not_staged(path));
    }
    Ok(())
}

fn type_holds_staged_file(ty: &Type) -> bool {
    match ty {
        Type::Asset(_) | Type::Media { .. } | Type::Prompt(_) | Type::Tree => true,
        Type::Union { branches, .. } => branches.iter().any(type_holds_staged_file),
        Type::List(item) | Type::Map(item) => type_holds_staged_file(item),
        Type::Struct(s) | Type::Pickup(s) => s.fields.iter().any(|f| type_holds_staged_file(&f.ty)),
        _ => false,
    }
}

fn non_file_branch_matches_staged(ty: &Type, value: &Value) -> bool {
    if type_holds_staged_file(ty) {
        return false;
    }
    match (ty, value) {
        (Type::Null, Value::Null) => true,
        (Type::Bool, Value::Bool(_)) => true,
        (Type::Int, Value::Number(n)) => n.is_i64() || n.is_u64(),
        (Type::Seed, Value::Number(n)) => n.is_u64(),
        (Type::Float, Value::Number(_)) => true,
        (Type::Str | Type::Shape, Value::String(_)) => true,
        (Type::Literal(members), value) => members.iter().any(|m| same(m, value)),
        (Type::List(_), Value::Array(_)) => true,
        (Type::Map(_) | Type::Struct(_) | Type::Pickup(_), Value::Object(_)) => true,
        (Type::Model | Type::Json | Type::Unknown, _) => true,
        _ => false,
    }
}

fn check_staged_value(
    ty: &Type,
    value: &Value,
    path: &str,
    staged: &BTreeSet<String>,
) -> Result<(), Error> {
    if value.is_null() {
        return Ok(());
    }
    match ty {
        Type::Asset(_) | Type::Tree => match value {
            Value::String(s) => check_staged_str(s, path, staged),
            _ => Err(not_staged(path)),
        },
        Type::Media { extras, .. } => match value {
            Value::String(s) => check_staged_str(s, path, staged),
            Value::Object(obj) => {
                for key in DISALLOWED_LOCATOR_KEYS {
                    if obj.get(*key).is_some_and(|v| !v.is_null()) {
                        return Err(not_staged(&format!("{path}.{key}")));
                    }
                }
                match obj.get("file") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) => check_staged_str(s, &format!("{path}.file"), staged)?,
                    Some(_) => return Err(not_staged(&format!("{path}.file"))),
                }
                for field in &extras.fields {
                    if let Some(v) = obj.get(&field.name) {
                        check_staged_value(&field.ty, v, &format!("{path}.{}", field.name), staged)?;
                    }
                }
                Ok(())
            }
            _ => Err(not_staged(path)),
        },
        Type::Prompt(_) => match value {
            Value::String(_) => Ok(()),
            Value::Object(obj) => {
                if let Some(refs) = obj.get("references") {
                    check_staged_prompt_refs(refs, &format!("{path}.references"), staged)?;
                }
                Ok(())
            }
            _ => Ok(()),
        },
        Type::Struct(members) | Type::Pickup(members) => {
            let Value::Object(obj) = value else {
                return Ok(());
            };
            for field in &members.fields {
                if let Some(v) = obj.get(&field.name) {
                    check_staged_value(&field.ty, v, &format!("{path}.{}", field.name), staged)?;
                }
            }
            Ok(())
        }
        Type::List(item_ty) => {
            let Value::Array(items) = value else {
                return Ok(());
            };
            for (idx, item) in items.iter().enumerate() {
                check_staged_value(item_ty, item, &format!("{path}.{idx}"), staged)?;
            }
            Ok(())
        }
        Type::Map(val_ty) => {
            let Value::Object(map) = value else {
                return Ok(());
            };
            for (k, v) in map {
                check_staged_value(val_ty, v, &format!("{path}.{k}"), staged)?;
            }
            Ok(())
        }
        Type::Union { branches, tag_field } => {
            if let (Some(tag_key), Value::Object(obj)) = (tag_field.as_deref(), value)
                && let Some(tag_val) = obj.get(tag_key).and_then(Value::as_str)
                && let Some(branch) = branches.iter().find(|b| {
                    matches!(b, Type::Struct(s) | Type::Pickup(s) if s.tag.as_ref().and_then(Value::as_str) == Some(tag_val))
                })
            {
                return check_staged_value(branch, value, path, staged);
            }
            if branches.iter().any(|b| non_file_branch_matches_staged(b, value)) {
                return Ok(());
            }
            let file_branches: Vec<&Type> = branches
                .iter()
                .filter(|b| type_holds_staged_file(b))
                .collect();
            if file_branches.is_empty() {
                return Ok(());
            }
            if file_branches.len() == 1 {
                return check_staged_value(file_branches[0], value, path, staged);
            }
            let mut first_err = None;
            for branch in file_branches {
                match check_staged_value(branch, value, path, staged) {
                    Ok(()) => return Ok(()),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            Err(first_err.unwrap_or_else(|| not_staged(path)))
        }
        Type::Str
        | Type::Int
        | Type::Float
        | Type::Bool
        | Type::Null
        | Type::Literal(_)
        | Type::Shape
        | Type::Seed
        | Type::Model
        | Type::Json
        | Type::Unknown => Ok(()),
    }
}

fn check_staged_prompt_refs(
    refs: &Value,
    path: &str,
    staged: &BTreeSet<String>,
) -> Result<(), Error> {
    match refs {
        Value::Null => Ok(()),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                check_staged_prompt_ref_item(item, &format!("{path}.{i}"), staged)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, item) in map {
                check_staged_prompt_ref_item(item, &format!("{path}.{k}"), staged)?;
            }
            Ok(())
        }
        _ => Err(not_staged(path)),
    }
}

fn check_staged_prompt_ref_item(
    item: &Value,
    path: &str,
    staged: &BTreeSet<String>,
) -> Result<(), Error> {
    match item {
        Value::Null => Ok(()),
        Value::String(s) => check_staged_str(s, path, staged),
        Value::Object(obj) => {
            let is_text = obj
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("text"));
            if !is_text {
                for key in DISALLOWED_LOCATOR_KEYS {
                    if obj.get(*key).is_some_and(|v| !v.is_null()) {
                        return Err(not_staged(&format!("{path}.{key}")));
                    }
                }
                let has_file = obj.get("file").is_some_and(|v| !v.is_null());
                let has_image = obj.get("image").is_some_and(|v| !v.is_null());
                if !has_file && !has_image {
                    return Err(not_staged(&format!("{path}.file")));
                }
                for key in ["file", "image"] {
                    match obj.get(key) {
                        None | Some(Value::Null) => {}
                        Some(Value::String(s)) => {
                            check_staged_str(s, &format!("{path}.{key}"), staged)?;
                        }
                        Some(_) => return Err(not_staged(&format!("{path}.{key}"))),
                    }
                }
            }
            Ok(())
        }
        _ => Err(not_staged(path)),
    }
}

/// The warning for fields the payload named that the interface does not.
fn ignored_warning(target: &str, ignored: &[String]) -> Option<String> {
    let noun = if ignored.len() == 1 {
        "field"
    } else {
        "fields"
    };
    (!ignored.is_empty()).then(|| {
        format!(
            "Cozy ignored the {noun} {}, which {target} doesn't have",
            ignored.join(", ")
        )
    })
}

fn check_field(field: &Field, value: &mut Value, path: &str) -> Vec<String> {
    let problems = check(&field.ty, value, path);
    match problems.is_empty() {
        true => bounds(&field.constraints, value, path)
            .err()
            .into_iter()
            .collect(),
        false => problems,
    }
}

/// Checks `value` against `ty`: each problem at its path, every failing item and member. A union
/// no branch takes answers for its closest branch, the one the value's shape is (then the one
/// with fewest problems), never just that it matched none. Any undeclared nested field is reported
/// as a validation problem (`Owner decision 2026-12-22 / cr-455`).
fn check(ty: &Type, value: &mut Value, path: &str) -> Vec<String> {
    if let Some(spelled) = respelled(ty, value) {
        *value = spelled;
    }
    match (ty, &mut *value) {
        (Type::Json | Type::Unknown | Type::Model, _)
        | (Type::Str, Value::String(_))
        | (Type::Bool, Value::Bool(_))
        | (Type::Null, Value::Null)
        | (Type::Float, Value::Number(_)) => vec![],
        (Type::Int, Value::Number(n)) if n.is_i64() || n.is_u64() => vec![],
        (Type::Asset(_) | Type::Tree, Value::String(s)) if !s.is_empty() => vec![],
        (Type::Shape, Value::String(s)) if ratio(s) => vec![],
        (Type::Shape, value) if value.is_string() => {
            vec![format!("{path}: {} isn't a ratio. Write it as 16:9 or 2.39:1.", shown(value))]
        }
        (Type::Seed, Value::Number(n)) if n.is_u64() => vec![],
        // Structured prompts can also arrive directly, bypassing the project's mention binder.
        (Type::Prompt(spec), Value::Object(prompt)) => {
            let mut problems = Vec::new();
            let mut unknown_keys: Vec<&str> = prompt
                .keys()
                .map(String::as_str)
                .filter(|k| !PROMPT_OBJECT_KEYS.contains(k))
                .collect();
            unknown_keys.sort_unstable();
            for key in unknown_keys {
                problems.push(format!(
                    "{path}.{key}: unexpected field (valid fields: {})",
                    PROMPT_OBJECT_KEYS.join(", ")
                ));
            }
            if let Some(text) = prompt.get("text")
                && !text.is_null()
                && !text.is_string()
            {
                problems.push(format!("{path}.text must be a string."));
            }
            let refs: Vec<(String, &Value)> = match prompt.get("references") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(items)) => items
                    .iter()
                    .enumerate()
                    .map(|(i, item)| (format!("{path}.references.{i}"), item))
                    .collect(),
                Some(Value::Object(items)) => items
                    .iter()
                    .map(|(k, item)| (format!("{path}.references.{k}"), item))
                    .collect(),
                _ => {
                    problems.push(format!(
                        "{path}.references must be a list or a map of attachments."
                    ));
                    return problems;
                }
            };
            if let Some(max) = spec.max && refs.len() > max {
                problems.push(format!("{path} takes at most {max} references, got {}.", refs.len()));
            }
            let mut matching_media = 0usize;
            for (ref_path, item) in refs {
                if item.is_null() {
                    continue;
                }
                if let Some(ref_obj) = item.as_object() {
                    let mut unknown_ref: Vec<&str> = ref_obj
                        .keys()
                        .map(String::as_str)
                        .filter(|k| {
                            !PROMPT_REF_KEYS.contains(k) && !DISALLOWED_LOCATOR_KEYS.contains(k)
                        })
                        .collect();
                    unknown_ref.sort_unstable();
                    for key in unknown_ref {
                        problems.push(format!(
                            "{ref_path}.{key}: unexpected field in prompt reference"
                        ));
                    }
                }
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("image");
                if !spec.kinds().iter().any(|t| t == kind || (t == "file" && MEDIA.contains(&kind))) {
                    problems.push(format!("{path} does not accept {kind} references."));
                    continue;
                }
                if !kind.eq_ignore_ascii_case("text") {
                    matching_media += 1;
                }
            }
            if let Some(err) = spec.min_references_error(path, matching_media) {
                problems.push(format!("{err}."));
            }
            problems
        }
        (Type::Prompt(spec), Value::String(_)) => {
            spec.min_references_error(path, 0)
                .map(|err| vec![format!("{err}.")])
                .unwrap_or_default()
        }
        (Type::Media { extras, .. }, Value::Object(object)) => {
            let mut problems = Vec::new();
            let mut valid: Vec<&str> = MEDIA_OBJECT_KEYS.to_vec();
            for field in &extras.fields {
                if !valid.contains(&field.name.as_str()) {
                    valid.push(field.name.as_str());
                }
            }
            let mut unknown: Vec<&str> = object
                .keys()
                .map(String::as_str)
                .filter(|k| !valid.contains(k) && !DISALLOWED_LOCATOR_KEYS.contains(k))
                .collect();
            unknown.sort_unstable();
            for key in unknown {
                problems.push(format!(
                    "{path}.{key}: unexpected field (valid fields: {})",
                    valid.join(", ")
                ));
            }
            for field in &extras.fields {
                if let Some(v) = object.get_mut(&field.name) {
                    problems.extend(check_field(field, v, &format!("{path}.{}", field.name)));
                }
            }
            problems
        }
        (Type::Pickup(members), Value::Object(object)) => {
            let mut problems = Vec::new();
            let valid: Vec<&str> = members.fields.iter().map(|f| f.name.as_str()).collect();
            let mut unknown: Vec<&str> = object
                .keys()
                .map(String::as_str)
                .filter(|k| !valid.contains(k))
                .collect();
            unknown.sort_unstable();
            for key in unknown {
                problems.push(format!(
                    "{path}.{key}: unexpected field (valid fields: {})",
                    valid.join(", ")
                ));
            }
            for field in &members.fields {
                if let Some(v) = object.get_mut(&field.name) {
                    problems.extend(check_field(field, v, &format!("{path}.{}", field.name)));
                }
            }
            problems
        }
        // A prompt where only words go: the Runtime takes its text and leaves its files out, saying so (cl-944).
        (Type::Str, Value::Object(prompt)) if prompt.get("text").is_some_and(Value::is_string) => {
            let mut problems = Vec::new();
            let mut unknown: Vec<&str> = prompt
                .keys()
                .map(String::as_str)
                .filter(|k| !PROMPT_OBJECT_KEYS.contains(k))
                .collect();
            unknown.sort_unstable();
            for key in unknown {
                problems.push(format!(
                    "{path}.{key}: unexpected field (valid fields: {})",
                    PROMPT_OBJECT_KEYS.join(", ")
                ));
            }
            problems
        }
        (Type::Literal(members), value)
            if members.iter().any(|m| same(m, value))
                || numbers(members, value)
                || value.as_str().is_some_and(|text| tiers(members, text)) =>
        {
            vec![]
        }
        (Type::Literal(members), value) => {
            vec![not_offered(path, members, value)]
        }
        (
            Type::Union {
                branches,
                tag_field,
            },
            value,
        ) => {
            let mut closest: Option<(u8, Vec<String>)> = None;
            // The branch of the value's own kind first: 20 for str|int stays a number.
            let mut branches: Vec<&Type> = branches.iter().collect();
            branches.sort_by_key(|branch| std::cmp::Reverse(shape(branch, value)));
            for branch in branches {
                let branch = match (branch, tag_field) {
                    (Type::Struct(s), Some(tag)) if s.tag_field.is_none() => {
                        Type::Struct(Box::new(Struct {
                            tag_field: Some(tag.clone()),
                            ..(**s).clone()
                        }))
                    }
                    _ => branch.clone(),
                };
                let mut tried = value.clone();
                let problems = check(&branch, &mut tried, path);
                if problems.is_empty() {
                    *value = tried;
                    return vec![];
                }
                let shape = shape(&branch, value);
                let closer = closest.as_ref().is_none_or(|(best, kept)| {
                    shape > *best || shape == *best && problems.len() < kept.len()
                });
                if shape > 0 && closer {
                    closest = Some((shape, problems));
                }
            }
            match closest {
                Some((_, problems)) => problems,
                None => vec![format!(
                    "{path}: {} is not {}",
                    shown(value),
                    describe::phrase(ty)
                )],
            }
        }
        (Type::List(item), Value::Array(values)) => {
            let mut problems = vec![];
            for (i, value) in values.iter_mut().enumerate() {
                problems.extend(check(item, value, &format!("{path}[{i}]")));
            }
            problems
        }
        (Type::Map(item), Value::Object(values)) => {
            let mut problems = vec![];
            for (key, value) in values.iter_mut() {
                problems.extend(check(item, value, &format!("{path}.{key}")));
            }
            problems
        }
        (Type::Struct(s), Value::Object(object)) => {
            if let Some(tag) = &s.tag_field
                && s.tag.is_some()
                && object.get(tag) != s.tag.as_ref()
            {
                return vec![format!("{path} has an absent or other {tag}")];
            }
            let mut problems = vec![];
            let mut allowed: Vec<&str> = s.fields.iter().map(|f| f.name.as_str()).collect();
            if let Some(tag) = s.tag_field.as_deref()
                && !allowed.contains(&tag)
            {
                allowed.push(tag);
            }
            let mut unknown: Vec<&str> = object
                .keys()
                .map(String::as_str)
                .filter(|name| !allowed.contains(name))
                .collect();
            unknown.sort_unstable();
            for name in unknown {
                if allowed.is_empty() {
                    problems.push(format!("{path}.{name}: unexpected field"));
                } else {
                    problems.push(format!(
                        "{path}.{name}: unexpected field (valid fields: {})",
                        allowed.join(", ")
                    ));
                }
            }
            for field in &s.fields {
                match object.get_mut(&field.name) {
                    Some(value) => problems.extend(check_field(
                        field,
                        value,
                        &format!("{path}.{}", field.name),
                    )),
                    None if field.wire == Wire::Required => {
                        problems.push(format!("{path} is missing {}, which is required", field.name));
                    }
                    None => {}
                }
            }
            problems
        }
        _ => vec![format!("{path} isn't {}", describe::phrase(ty))],
    }
}

/// Whether `text` names a ratio as Runtime reads one: `16:9`, `2.39:1`, `4/3`, `1920x1080`, `1.5`.
fn ratio(text: &str) -> bool {
    let side = |s: &str| s.trim().parse::<f64>().ok().filter(|v| v.is_finite());
    match text.split([':', '/', 'x', 'X', '×']).map(side).collect::<Vec<_>>()[..] {
        [Some(w)] => w > 0.0,
        [Some(w), Some(h)] => h != 0.0 && w / h > 0.0,
        _ => false,
    }
}

/// How closely `value`'s shape is `ty`'s: 2 the same kind (a list for a list, an object for a
/// struct whose tag it carries), 1 near (an object for a map), 0 another.
fn shape(ty: &Type, value: &Value) -> u8 {
    match (ty, value) {
        (Type::Union { branches, .. }, value) => {
            branches.iter().map(|b| shape(b, value)).max().unwrap_or(0)
        }
        (Type::Struct(s), Value::Object(object)) => match (&s.tag_field, &s.tag) {
            (Some(tag), Some(expected)) if object.get(tag) != Some(expected) => 0,
            _ => 2,
        },
        (Type::Map(_), Value::Object(_)) => 1,
        (Type::List(_), Value::Array(_))
        | (Type::Null, Value::Null)
        | (Type::Bool, Value::Bool(_))
        | (Type::Str | Type::Prompt(_) | Type::Asset(_) | Type::Tree | Type::Shape, Value::String(_))
        | (Type::Prompt(_) | Type::Media { .. } | Type::Pickup(_), Value::Object(_))
        | (Type::Int | Type::Float | Type::Seed, Value::Number(_)) => 2,
        (Type::Literal(members), value) => {
            let kind = |v: &Value| std::mem::discriminant(v);
            u8::from(members.iter().any(|m| kind(m) == kind(value))) * 2
        }
        _ => 0,
    }
}

/// A value as a refusal quotes it: a scalar as written (a long string cut), else its kind.
fn shown(value: &Value) -> String {
    match value {
        Value::String(s) if s.chars().count() > 40 => {
            format!(
                "{:?}",
                format!("{}…", s.chars().take(39).collect::<String>())
            )
        }
        Value::Array(_) => "a list".into(),
        Value::Object(_) => "an object".into(),
        value => value.to_string(),
    }
}

/// Enforces declared minimum-length and numeric range constraints strictly (`Owner decision
/// 2026-12-22 / cr-455`) before weight resolution or GPU dispatch.
fn bounds(c: &Constraints, value: &Value, path: &str) -> Result<(), String> {
    if let Value::Number(n) = value {
        let Some(v) = n.as_f64() else {
            return Ok(());
        };
        if !v.is_finite() {
            return Err(format!("{path}: {n} must be a finite number"));
        }
        if let Some(gt) = c.gt
            && v <= gt
        {
            return Err(format!("{path}: {n} must be greater than {gt}"));
        }
        if let Some(ge) = c.ge
            && v < ge
        {
            return Err(format!("{path}: {n} must be at least {ge}"));
        }
        if let Some(lt) = c.lt
            && v >= lt
        {
            return Err(format!("{path}: {n} must be less than {lt}"));
        }
        if let Some(le) = c.le
            && v > le
        {
            return Err(format!("{path}: {n} must be at most {le}"));
        }
        return Ok(());
    }
    let (length, unit) = match value {
        Value::String(s) => (s.chars().count() as u64, "characters"),
        Value::Array(a) => (a.len() as u64, "items"),
        Value::Object(o) => (o.len() as u64, "items"),
        _ => return Ok(()),
    };
    match c.min_length.filter(|min| length < *min) {
        Some(min) => Err(format!("{path} has {length} {unit}, and it needs at least {min}")),
        None => Ok(()),
    }
}

pub(crate) struct Sniffed {
    pub length: u64,
    pub media_type: String,
}

/// A file's size and media type, from its first bytes.
pub(crate) fn sniff(path: &Path) -> Result<Sniffed, Error> {
    let unreadable = |e: std::io::Error| {
        Error::new(
            Kind::NotFound,
            "input_file_unreadable",
            format!("input file {}: {e}", path.display()),
        )
    };
    let mut file = File::open(path).map_err(unreadable)?;
    let length = file.metadata().map_err(unreadable)?.len();
    let mut head = Vec::with_capacity(8192);
    file.by_ref()
        .take(8192)
        .read_to_end(&mut head)
        .map_err(unreadable)?;
    let media_type = match infer::get(&head).map(|t| t.mime_type()) {
        Some("audio/x-wav" | "audio/wave") => "audio/wav",
        Some("audio/x-flac") => "audio/flac",
        Some(other) => other,
        None => "application/octet-stream",
    };
    Ok(Sniffed {
        length,
        media_type: media_type.to_owned(),
    })
}

/// `what` names a path the request sent nothing under: Calcifer reads no client's disk.
fn not_sent(what: &str, path: &str) -> Error {
    Error::new(Kind::NotFound, "input_file_absent", format!("{what}: {path} was not attached"))
        .remedy("Check that the path exists, then retry. Attach file inputs with --file <field>=<path>.")
}

/// A slot's or callable's name.
fn usage(code: &str, message: impl Into<String>) -> Error {
    Error::new(Kind::Usage, code, message)
}

fn invalid(code: &str, message: impl Into<String>) -> Error {
    Error::new(Kind::Validation, code, message)
}

#[cfg(test)]
#[path = "bind_tests.rs"]
mod tests;
