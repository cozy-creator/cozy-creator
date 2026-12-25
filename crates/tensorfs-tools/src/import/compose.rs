//! Headers composed by reference. No byte is read: chunks are re-indexed. Each source's chunks
//! that a kept range touches stay in their order (a range continues into the next chunk), others
//! drop, and a header that supplies twice is listed once.
//!
//! - [`compose`] (`cozy model upload <source> --base`, a converted source): a base header whose
//!   components are replaced, or added, by other headers' components. Every entry it keeps is the
//!   base's verbatim (class, config, assets, tensors, the same chunk objects); a replaced component
//!   takes the supplier's tensors under the base's class, config and assets. If those would say another
//!   form of its values ([`Component::gguf_values`]), its config says the right one.
//! - [`inherit`] (`cozy model upload <org/name@…> --base`, a Hub checkpoint): a checkpoint made
//!   complete from its base: whole components it lacks, and the files of components both have.
//!   Its own data always wins.
//!
//! Its `family` is re-verified for the components it holds: each is what the record of the header
//! it came from says.

use std::collections::{BTreeMap, BTreeSet};

use crate::format::{
    invalid, Body, Component, ComponentV2, Header, Metadata, ObjectRef, Result, Value, GGUF_VALUES,
};
use crate::family::{self, Record};

/// `component` of `header` becomes the composition's `name`.
pub(crate) struct Supply<'h> {
    pub name: String,
    pub header: &'h Header,
    pub component: String,
}

/// One component of an assembled header: its declaration (name, class, config, assets) and the
/// component of `sources[source]` whose tensors it takes.
struct Taken<'h> {
    declared: Component,
    source: usize,
    from: &'h Component,
}

/// The chunks and components of `taken`, its tensors re-indexed into one chunk list.
fn assemble(sources: &[&Header], taken: Vec<Taken<'_>>) -> (Vec<ObjectRef>, Vec<Component>) {
    let mut touched = vec![BTreeSet::new(); sources.len()];
    for t in &taken {
        for (_, at) in t.from.tensors.iter().flat_map(|t| t.locations()) {
            touched[t.source].extend(sources[t.source].spans(&at).into_iter().map(|s| s.chunk));
        }
    }
    let (mut chunks, mut index) = (Vec::new(), vec![BTreeMap::new(); sources.len()]);
    for (source, used) in touched.iter().enumerate() {
        for chunk in used {
            index[source].insert(*chunk as u64, chunks.len() as u64);
            chunks.push(sources[source].chunks[*chunk].clone());
        }
    }
    let components = taken
        .into_iter()
        .map(|Taken { declared, source, from }| {
            let mut component = Component { tensors: from.tensors.clone(), ..declared };
            // The rest may be another file's: which form these values have is the tensors' own.
            if component.gguf_values() != from.gguf_values() {
                component.config.insert(GGUF_VALUES.into(), from.gguf_values().into());
            }
            // An empty range touches no chunk; it keeps any index.
            let moved = |chunk: u64| index[source].get(&chunk).copied().unwrap_or_default();
            for tensor in &mut component.tensors {
                match &mut tensor.body {
                    Body::Data(at) => at.chunk = moved(at.chunk),
                    Body::Encoded { parts, .. } => parts.iter_mut().for_each(|p| p.chunk = moved(p.chunk)),
                }
            }
            component
        })
        .collect();
    (chunks, components)
}

/// The chunks and `cozytensors/2` components of `taken`, each component re-indexed into its own
/// disjoint contiguous chunk slice so `Header::new_v2` group invariants hold verbatim.
fn assemble_v2(sources: &[&Header], taken: Vec<Taken<'_>>) -> Result<(Vec<ObjectRef>, Vec<ComponentV2>)> {
    let mut chunks = Vec::new();
    let mut components = Vec::with_capacity(taken.len());
    for Taken { declared, source, from } in taken {
        let v2 = sources[source].component_v2(&from.name).ok_or_else(|| {
            crate::format::Error::Invalid(format!(
                "component {:?}: missing cozytensors/2 metadata",
                from.name
            ))
        })?;
        let mut touched: BTreeSet<usize> = BTreeSet::new();
        for tensor in &from.tensors {
            for span in sources[source].tensor_reserved_spans(tensor)? {
                touched.insert(span.chunk);
            }
        }
        let mut map: BTreeMap<u64, u64> = BTreeMap::new();
        for chunk in touched {
            map.insert(chunk as u64, chunks.len() as u64);
            chunks.push(sources[source].chunks[chunk].clone());
        }
        let mut component = Component { tensors: from.tensors.clone(), ..declared };
        if component.gguf_values() != from.gguf_values() {
            component.config.insert(GGUF_VALUES.into(), from.gguf_values().into());
        }
        let moved = |chunk: u64| map.get(&chunk).copied().unwrap_or_default();
        for tensor in &mut component.tensors {
            match &mut tensor.body {
                Body::Data(at) => at.chunk = moved(at.chunk),
                Body::Encoded { parts, .. } => parts.iter_mut().for_each(|p| p.chunk = moved(p.chunk)),
            }
        }
        components.push(ComponentV2 {
            component,
            arch: v2.arch,
            groups: v2.groups,
            tensor_groups: v2.tensor_groups,
        });
    }
    Ok((chunks, components))
}

/// Canonical `cozytensors/2` architecture tag for a newly added weightless asset-only component.
fn weightless_arch(component: &str) -> &'static str {
    let lower = component.to_ascii_lowercase();
    if lower.contains("tokenizer") {
        "cozy.tokenizer/1"
    } else if lower.contains("scheduler") {
        "cozy.scheduler/1"
    } else if lower.contains("processor") || lower.contains("feature_extractor") {
        "cozy.processor/1"
    } else {
        "cozy.metadata/1"
    }
}

/// `base` with `supplies`, carrying `metadata`.
pub(crate) fn compose(base: &Header, supplies: &[Supply<'_>], mut metadata: Metadata) -> Result<Header> {
    // Sources: the base, then each distinct supplying header.
    let mut sources: Vec<&Header> = vec![base];
    let mut supplied: BTreeMap<&str, (usize, &Component)> = BTreeMap::new();
    for s in supplies {
        let source = match sources.iter().position(|h| std::ptr::eq(*h, s.header)) {
            Some(i) => i,
            None => {
                sources.push(s.header);
                sources.len() - 1
            }
        };
        let Some(component) = s.header.component(&s.component) else {
            return invalid(format!("the supplying header has no component {:?}", s.component));
        };
        if supplied.insert(&s.name, (source, component)).is_some() {
            return invalid(format!("component {:?} is supplied twice", s.name));
        }
    }
    // The base's order, then the added ones.
    let mut taken: Vec<Taken> = Vec::new();
    for own in base.components() {
        taken.push(match supplied.remove(own.name.as_str()) {
            Some((source, from)) => Taken { declared: own.clone(), source, from },
            None => Taken { declared: own.clone(), source: 0, from: own },
        });
    }
    taken.extend(supplied.into_iter().map(|(name, (source, from))| Taken {
        declared: Component { name: name.to_owned(), ..from.clone() },
        source,
        from,
    }));
    let any_v2 = base.is_v2() || taken.iter().any(|t| sources[t.source].is_v2());
    let all_v2 = base.is_v2() && taken.iter().all(|t| sources[t.source].is_v2());
    if any_v2 && !all_v2 {
        return invalid("cannot mix cozytensors/1 and cozytensors/2 headers in compose (run tfs migrate-v2)");
    }
    let own = Record::read(&base.metadata);
    let update_family = |metadata: &mut Metadata, components: &[Component]| {
        match own.clone().or_else(|| supplies.iter().find_map(|s| Record::read(&s.header.metadata))) {
            Some(mut record) => {
                record.components = (components.iter())
                    .map(|c| {
                        let is = match supplies.iter().find(|s| s.name == c.name) {
                            Some(s) => Record::read(&s.header.metadata).map_or(s.component.clone(), |r| r.component(&s.component).to_owned()),
                            None => own.as_ref().map_or(c.name.clone(), |r| r.component(&c.name).to_owned()),
                        };
                        (c.name.clone(), is)
                    })
                    .collect();
                metadata.insert(family::FAMILY.into(), record.value());
            }
            None => {
                metadata.remove(family::FAMILY);
            }
        }
        family::reverify(metadata, components);
    };
    if all_v2 {
        let (chunks, components_v2) = assemble_v2(&sources, taken)?;
        let plain: Vec<Component> = components_v2.iter().map(|c| c.component.clone()).collect();
        update_family(&mut metadata, &plain);
        metadata.remove("native_quantization");
        Header::new_v2(chunks, base.pipeline().cloned(), components_v2, metadata)
    } else {
        let (chunks, components) = assemble(&sources, taken);
        update_family(&mut metadata, &components);
        Header::new(chunks, base.pipeline().cloned(), components, metadata)
    }
}

/// The chunks and components of `header` keeping only `kept`, each `(name, its component)`: the chunks their tensors touch, re-indexed.
pub(crate) fn cut(header: &Header, kept: &[(String, &str)]) -> Result<(Vec<ObjectRef>, Vec<Component>)> {
    let mut taken = Vec::new();
    for (name, from) in kept {
        let Some(component) = header.component(from) else { return invalid(format!("the header has no component {from:?}")) };
        taken.push(Taken { declared: Component { name: name.clone(), ..component.clone() }, source: 0, from: component });
    }
    Ok(assemble(&[header], taken))
}

/// Like [`cut`], preserving `cozytensors/2` `arch`, `groups`, and `tensor_groups`.
pub(crate) fn cut_v2(header: &Header, kept: &[(String, &str)]) -> Result<(Vec<ObjectRef>, Vec<ComponentV2>)> {
    let mut taken = Vec::new();
    for (name, from) in kept {
        let Some(component) = header.component(from) else { return invalid(format!("the header has no component {from:?}")) };
        taken.push(Taken { declared: Component { name: name.clone(), ..component.clone() }, source: 0, from: component });
    }
    assemble_v2(&[header], taken)
}

/// Header metadata: what a checkpoint took from its base when it was made complete ([`inherit`]):
/// `{checkpoint: {sha256, length}, from: [{base: {model, release, lane, header}, components, files}]}`.
pub const INHERITED: &str = "inherited";

/// What one base gave: whole components, and other components' files (`text_encoder/processor/
/// tokenizer.json`, `vae/config.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inherited {
    pub components: Vec<String>,
    pub files: Vec<String>,
}

impl Inherited {
    pub fn is_empty(&self) -> bool {
        self.components.is_empty() && self.files.is_empty()
    }
}

/// Whether two components are one model's: the same class (library and name; versions differ).
fn same_class(a: &Component, b: &Component) -> bool {
    (&a.class.library, &a.class.name) == (&b.class.library, &b.class.name)
}

/// Whether a component is a LoRA's: every tensor a factor, an alpha or one it keeps or carries.
fn adapter(component: &Component) -> bool {
    !component.tensors.is_empty() && family::is_lora(component)
}

/// `child` (whose own header is `checkpoint`) with what it lacks of `base`, recorded as `from`
/// (the base's model, release, lane, header): each component of the base it has not, whole, and
/// for each component both have, each of the base's assets it has not and the base's config when
/// its own is empty. Its own data always wins. None when it lacks nothing of the base. Refused
/// when either is a LoRA (one is applied to a base, never filled from another), or when they are
/// not one model: no component in common, or one in common of another class.
pub fn inherit(child: &Header, checkpoint: &ObjectRef, base: &Header, from: BTreeMap<String, Value>) -> Result<Option<(Header, Inherited)>> {
    if child.components().iter().chain(base.components()).any(adapter) {
        return invalid("a LoRA is applied to a base, never filled from one");
    }
    let shared: Vec<(&Component, &Component)> =
        child.components().iter().filter_map(|c| Some((c, base.component(&c.name)?))).collect();
    if shared.is_empty() {
        return invalid("the base has none of its components: it is another model");
    }
    if let Some((c, b)) = shared.iter().find(|(c, b)| !same_class(c, b)) {
        return invalid(format!("its {} is {}, and the base's is {}: the base is another model", c.name, c.class.name, b.class.name));
    }
    let mut gave = Inherited::default();
    let mut taken: Vec<Taken> = Vec::new();
    for own in child.components() {
        let mut declared = own.clone();
        let (mut source, mut from) = (0, own);
        if let Some(theirs) = base.component(&own.name) {
            // Declared with no tensors where the base has them: the component is the base's.
            if own.tensors.is_empty() && !theirs.tensors.is_empty() {
                (source, from) = (1, theirs);
                gave.components.push(own.name.clone());
            }
            if own.config.is_empty() && !theirs.config.is_empty() && !own.assets.contains_key(theirs.config_name()) {
                declared.config = theirs.config.clone();
                declared.config_file = theirs.config_file.clone();
                gave.files.push(format!("{}/{}", own.name, theirs.config_name()));
            }
            for (name, object) in &theirs.assets {
                if !own.assets.contains_key(name) && declared.config_file.as_deref() != Some(name.as_str()) {
                    declared.assets.insert(name.clone(), object.clone());
                    gave.files.push(format!("{}/{name}", own.name));
                }
            }
        }
        taken.push(Taken { declared, source, from });
    }
    for theirs in base.components().iter().filter(|b| child.component(&b.name).is_none()) {
        taken.push(Taken { declared: theirs.clone(), source: 1, from: theirs });
        gave.components.push(theirs.name.clone());
    }
    if gave.is_empty() {
        return Ok(None);
    }
    let sources = [child, base];
    let any_v2 = child.is_v2() || base.is_v2();
    let all_v2 = child.is_v2() && base.is_v2();
    if any_v2 && !all_v2 {
        return invalid("cannot mix cozytensors/1 and cozytensors/2 headers in inherit (run tfs migrate-v2)");
    }
    let mut metadata = child.metadata.clone();
    let mine = Record::read(&child.metadata);
    let theirs = Record::read(&base.metadata);
    let update_family = |metadata: &mut Metadata, components: &[Component]| {
        if let Some(mut record) = mine.clone().or_else(|| theirs.clone()) {
            record.components = (components.iter())
                .map(|c| {
                    let record = if child.component(&c.name).is_some() { mine.as_ref() } else { theirs.as_ref() };
                    (c.name.clone(), record.map_or(c.name.clone(), |r| r.component(&c.name).to_owned()))
                })
                .collect();
            metadata.insert(family::FAMILY.into(), record.value());
        }
        family::reverify(metadata, components);
    };
    let text = |s: &str| Value::Str(s.to_owned());
    let mut record = match metadata.remove(INHERITED) {
        Some(Value::Map(record)) => record,
        _ => BTreeMap::from([(
            "checkpoint".to_owned(),
            Value::Map(BTreeMap::from([
                ("sha256".to_owned(), text(&checkpoint.sha256)),
                ("length".to_owned(), Value::Int(checkpoint.length.into())),
            ])),
        )]),
    };
    let mut bases = match record.remove("from") {
        Some(Value::List(bases)) => bases,
        _ => vec![],
    };
    bases.push(Value::Map(BTreeMap::from([
        ("base".to_owned(), Value::Map(from)),
        ("components".to_owned(), Value::List(gave.components.iter().map(|c| text(c)).collect())),
        ("files".to_owned(), Value::List(gave.files.iter().map(|f| text(f)).collect())),
    ])));
    record.insert("from".into(), Value::List(bases));
    metadata.insert(INHERITED.into(), Value::Map(record));
    let pipeline = child.pipeline().or(base.pipeline()).cloned();
    if all_v2 {
        let (chunks, components_v2) = assemble_v2(&sources, taken)?;
        let plain: Vec<Component> = components_v2.iter().map(|c| c.component.clone()).collect();
        update_family(&mut metadata, &plain);
        metadata.remove("native_quantization");
        Ok(Some((Header::new_v2(chunks, pipeline, components_v2, metadata)?, gave)))
    } else {
        let (chunks, components) = assemble(&sources, taken);
        update_family(&mut metadata, &components);
        Ok(Some((Header::new(chunks, pipeline, components, metadata)?, gave)))
    }
}

/// Header metadata: the files added to a checkpoint as assets (`cozy model upload --add`), each `<component>/<path>`.
pub const ADDED: &str = "added";

/// `header` with each `(component, path, object)` as that component's asset, in place of one of that path; a component it
/// lacks is added with these files alone (no class, config or tensors). Chunks and tensors stay as they are.
pub fn with_assets(header: &Header, added: &[(String, String, ObjectRef)]) -> Result<Header> {
    let mut metadata = header.metadata.clone();
    let mut listed = match metadata.remove(ADDED) {
        Some(Value::List(listed)) => listed,
        _ => vec![],
    };
    for (component, path, _) in added {
        let file = Value::Str(format!("{component}/{path}"));
        if !listed.contains(&file) {
            listed.push(file);
        }
    }
    metadata.insert(ADDED.into(), Value::List(listed));
    if header.is_v2() {
        let mut components_v2 = header
            .components()
            .iter()
            .map(|c| {
                header.component_v2(&c.name).ok_or_else(|| {
                    crate::format::Error::Invalid(format!(
                        "component {:?}: missing cozytensors/2 metadata",
                        c.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for (component, path, object) in added {
            let at = match components_v2.iter().position(|c| &c.component.name == component) {
                Some(at) => at,
                None => {
                    components_v2.push(ComponentV2 {
                        component: Component { name: component.clone(), ..Component::default() },
                        arch: weightless_arch(component).to_owned(),
                        groups: BTreeMap::new(),
                        tensor_groups: Vec::new(),
                    });
                    components_v2.len() - 1
                }
            };
            components_v2[at].component.assets.insert(path.clone(), object.clone());
        }
        return Header::new_v2(header.chunks.clone(), header.pipeline().cloned(), components_v2, metadata);
    }
    let mut components = header.components().to_vec();
    for (component, path, object) in added {
        let at = match components.iter().position(|c| &c.name == component) {
            Some(at) => at,
            None => {
                components.push(Component { name: component.clone(), ..Component::default() });
                components.len() - 1
            }
        };
        components[at].assets.insert(path.clone(), object.clone());
    }
    Header::new(header.chunks.clone(), header.pipeline().cloned(), components, metadata)
}

#[cfg(test)]
mod v2_preserve_tests {
    use super::*;
    use crate::family::Adapter;
    use crate::format::{ClassRef, Config, Dtype, GroupKind, GroupMeta, Location, Tensor, GROUP_PINNED_SHARED, SLAB_ALIGN};
    use crate::import::base::only;

    fn make_v2_header(comp_name: &str, arch: &str, tensor_key: &str, tag_byte: u8) -> Header {
        let mut blob = vec![tag_byte; 32];
        blob.resize(SLAB_ALIGN as usize, 0);
        let chunk = ObjectRef::of(&blob);
        let comp = ComponentV2 {
            component: Component {
                name: comp_name.into(),
                class: ClassRef::new("cozy", "1", "Toy"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: tensor_key.into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                }],
                ..Component::default()
            },
            arch: arch.into(),
            groups: BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk.length,
                },
            )]),
            tensor_groups: vec![GROUP_PINNED_SHARED],
        };
        Header::new_v2(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
    }

    #[test]
    fn compose_with_assets_only_and_with_adapters_preserve_cozytensors_v2() {
        let base = make_v2_header("transformer", "cozy.minimax_h3.dit/1", "img_in.weight", 0x11);
        let vae = make_v2_header("vae", "cozy.autoencoder_kl.vae/1", "dec.weight", 0x22);

        // compose adds a v2 component onto a v2 base preserving v2 + arch + groups.
        let composed = compose(
            &base,
            &[Supply {
                name: "vae".into(),
                header: &vae,
                component: "vae".into(),
            }],
            Metadata::new(),
        )
        .unwrap();
        assert!(composed.is_v2());
        assert_eq!(composed.component_arch("transformer"), Some("cozy.minimax_h3.dit/1"));
        assert_eq!(composed.component_arch("vae"), Some("cozy.autoencoder_kl.vae/1"));
        assert_eq!(composed.tensor_group_id("vae", "dec.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(Header::from_cbor(&composed.to_cbor().unwrap()).unwrap(), composed);

        // only cuts one v2 component cleanly preserving v2.
        let cut_hdr = only(&composed, &["vae".into()]).unwrap();
        assert!(cut_hdr.is_v2());
        assert_eq!(cut_hdr.components().len(), 1);
        assert_eq!(cut_hdr.component_arch("vae"), Some("cozy.autoencoder_kl.vae/1"));
        assert_eq!(Header::from_cbor(&cut_hdr.to_cbor().unwrap()).unwrap(), cut_hdr);

        // with_assets adds an existing-component asset and a new weightless tokenizer component preserving v2.
        let asset = ObjectRef::of(b"{}");
        let with = with_assets(
            &composed,
            &[
                ("transformer".into(), "extra.json".into(), asset.clone()),
                ("tokenizer".into(), "tokenizer.json".into(), asset),
            ],
        )
        .unwrap();
        assert!(with.is_v2());
        assert_eq!(with.component_arch("tokenizer"), Some("cozy.tokenizer/1"));
        assert_eq!(Header::from_cbor(&with.to_cbor().unwrap()).unwrap(), with);

        // family::with_adapters preserves v2 on a v2 LoRA header.
        let lora = make_v2_header("transformer", "cozy.lora/1", "img_in.lora_A.weight", 0x33);
        let adapted = family::with_adapters(
            &lora,
            &BTreeMap::from([(
                "transformer".into(),
                Adapter {
                    family: "minimax-h3".into(),
                    component: "transformer".into(),
                    trained_on: None,
                },
            )]),
        )
        .unwrap();
        assert!(adapted.is_v2());
        assert_eq!(adapted.component_arch("transformer"), Some("cozy.lora/1"));
        assert_eq!(Header::from_cbor(&adapted.to_cbor().unwrap()).unwrap(), adapted);
    }

    #[test]
    fn inherit_preserves_v2_and_mixed_v1_v2_refuses_loudly() {
        let asset = ObjectRef::of(br#"{"vocab":{}}"#);
        let base_tf = make_v2_header("transformer", "cozy.minimax_h3.dit/1", "img_in.weight", 0x11);
        let base_vae = make_v2_header("vae", "cozy.autoencoder_kl.vae/1", "dec.weight", 0x22);
        let base_v2 = with_assets(
            &compose(
                &base_tf,
                &[Supply {
                    name: "vae".into(),
                    header: &base_vae,
                    component: "vae".into(),
                }],
                Metadata::new(),
            )
            .unwrap(),
            &[("transformer".into(), "extra.json".into(), asset.clone())],
        )
        .unwrap();

        // v2 child missing `vae` and missing `transformer/extra.json` inherits both from v2 base.
        let child_v2 = make_v2_header("transformer", "cozy.minimax_h3.dit/1", "img_in.weight", 0x44);
        let child_ref = ObjectRef::of(&child_v2.to_cbor().unwrap());
        let (inherited, gave) = inherit(&child_v2, &child_ref, &base_v2, BTreeMap::new())
            .unwrap()
            .expect("v2 inherit must take missing vae and extra.json");
        assert!(inherited.is_v2());
        assert_eq!(gave.components, vec!["vae".to_owned()]);
        assert_eq!(gave.files, vec!["transformer/extra.json".to_owned()]);
        assert_eq!(inherited.component_arch("transformer"), Some("cozy.minimax_h3.dit/1"));
        assert_eq!(inherited.component_arch("vae"), Some("cozy.autoencoder_kl.vae/1"));
        assert_eq!(inherited.tensor_group_id("vae", "dec.weight"), Some(GROUP_PINNED_SHARED));
        assert_eq!(Header::from_cbor(&inherited.to_cbor().unwrap()).unwrap(), inherited);

        // Mixed v1 + v2 in compose AND inherit MUST refuse loudly rather than downgrade.
        let v1_chunk = ObjectRef::of(&vec![0x55u8; 32]);
        let v1_hdr = Header::new(
            vec![v1_chunk],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "Toy"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "img_in.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                }],
                ..Component::default()
            }],
            Metadata::new(),
        )
        .unwrap();

        let err = compose(
            &base_v2,
            &[Supply {
                name: "transformer".into(),
                header: &v1_hdr,
                component: "transformer".into(),
            }],
            Metadata::new(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("cannot mix cozytensors/1 and cozytensors/2"), "got: {err}");

        let v1_ref = ObjectRef::of(&v1_hdr.to_cbor().unwrap());
        let err = inherit(&v1_hdr, &v1_ref, &base_v2, BTreeMap::new()).unwrap_err();
        assert!(err.to_string().contains("cannot mix cozytensors/1 and cozytensors/2"), "got: {err}");
    }

    #[test]
    fn assemble_v2_compose_and_only_preserve_ggml_row_tail_spill_chunk() {
        use crate::format::{Encoding, Part};
        use crate::GgmlQuant;

        // Group 1 (StreamedBlock 0): BF16 @ 0 + GGML Q8_0 [2, 256] @ 256 whose 544-byte `blocks`
        // fills chunk 0 to byte 800 and spills its 272-byte 512-elem zeroed row tail into chunk 1 (480 B).
        let mut c0 = vec![0u8; 800];
        c0[..32].fill(0x3f);
        c0[256..800].fill(0x66);
        let c0_ref = ObjectRef::of(&c0);
        let c1_tail_ref = ObjectRef::of(&vec![0u8; 480]);

        let lm_comp = ComponentV2 {
            component: Component {
                name: "language_model".into(),
                class: ClassRef::default(),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "blk.0.norm.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                    },
                    Tensor {
                        key: "blk.0.attn_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![2, 256],
                        body: Body::Encoded {
                            encoding: Encoding::ggml(GgmlQuant::Q8_0),
                            parts: vec![Part {
                                role: "blocks".into(),
                                dtype: Dtype::U8,
                                shape: vec![2, 8, 34],
                                chunk: 0,
                                offset: 256,
                                length: 544,
                            }],
                        },
                    },
                ],
                ..Component::default()
            },
            arch: "cozy.qwen4.lm/1".into(),
            groups: BTreeMap::from([(
                1,
                GroupMeta {
                    kind: GroupKind::StreamedBlock { index: 0 },
                    aligned_bytes: c0_ref.length + c1_tail_ref.length,
                },
            )]),
            tensor_groups: vec![1, 1],
        };
        let lm_hdr = Header::new_v2(
            vec![c0_ref, c1_tail_ref.clone()],
            None,
            vec![lm_comp],
            Metadata::new(),
        )
        .unwrap();

        let base_vae = make_v2_header("vae", "cozy.autoencoder_kl.vae/1", "dec.weight", 0x22);
        let composed = compose(
            &base_vae,
            &[Supply {
                name: "language_model".into(),
                header: &lm_hdr,
                component: "language_model".into(),
            }],
            Metadata::new(),
        )
        .expect("compose must retain GGML row-tail spill chunk");
        assert!(composed.is_v2());
        assert!(composed.chunks.contains(&c1_tail_ref));
        assert_eq!(Header::from_cbor(&composed.to_cbor().unwrap()).unwrap(), composed);

        let cut_hdr = only(&composed, &["language_model".into()])
            .expect("only() must retain GGML row-tail spill chunk");
        assert!(cut_hdr.is_v2());
        assert!(cut_hdr.chunks.contains(&c1_tail_ref));
        assert_eq!(Header::from_cbor(&cut_hdr.to_cbor().unwrap()).unwrap(), cut_hdr);
    }
}
