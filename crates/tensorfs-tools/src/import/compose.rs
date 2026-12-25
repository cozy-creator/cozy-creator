//! Headers composed by reference. No byte is read: chunks are re-indexed. Each source's chunks
//! that a kept range touches stay in their order (a range continues into the next chunk), others
//! drop, and a header that supplies twice is listed once.
//!
//! - [`compose`] (`cozy model upload <source> --base`, a converted source): a base header whose
//!   components are replaced, or added, by other headers' components. Every entry it keeps is the
//!   base's verbatim (class, config, assets, tensors, the same chunk objects); a replaced component
//!   takes the supplier's tensors under the base's class, config and assets. What its config says of the
//!   tensors themselves ([`refit`], [`Component::gguf_values`]) is the supplier's.
//! - [`inherit`] (`cozy model upload <org/name@…> --base`, a Hub checkpoint): a checkpoint made
//!   complete from its base: whole components it lacks, and the files of components both have.
//!   Its own data always wins.
//!
//! Its `family` is re-verified for the components it holds: each is what the record of the header
//! it came from says.

use std::collections::{BTreeMap, BTreeSet};

use crate::canonical::config::synthesize_config_for_arch;
use crate::canonical::detect::files_arch;
use crate::format::{
    components, current, invalid, Body, Component, ComponentV2, Config, Header, Metadata, ObjectRef, Result, Value, GGUF_VALUES,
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

/// The chunks and components of `taken`, each component's groups in chunks of their own.
fn assemble(sources: &[&Header], taken: Vec<Taken<'_>>) -> Result<(Vec<ObjectRef>, Vec<ComponentV2>)> {
    let mut chunks = Vec::new();
    let mut components = Vec::with_capacity(taken.len());
    for Taken { declared, source, from } in taken {
        current(sources[source])?;
        let Some(stored) = sources[source].component_v2(&from.name) else {
            return invalid(format!("component {:?}: no groups", from.name));
        };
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
            arch: stored.arch,
            groups: stored.groups,
            tensor_groups: stored.tensor_groups,
        });
    }
    Ok((chunks, components))
}

/// `own`'s config for the tensors of `from`: what it says of which tensors there are is as those have it, the others are as
/// `own` states them, so that no guess (a model's layers counted, a missing output head taken for a tied one) replaces them.
fn refit(arch: &str, own: &Component, from: &Component) -> Config {
    let mut stated = own.config.clone();
    // Whether FLUX.3 Klein has its target-time embedding, and a language model its draft head: a stated value wins over the tensors.
    for field in ["flow_map", "has_mtp_draft"] {
        stated.remove(field);
    }
    let read = |c: &Component| {
        let c = Component { name: c.name.clone(), config: stated.clone(), tensors: c.tensors.clone(), ..Component::default() };
        synthesize_config_for_arch(arch, &c, &stated).ok()
    };
    let mut config = own.config.clone();
    if let (Some(was), Some(is)) = (read(own), read(from)) {
        for field in was.keys().chain(is.keys()).filter(|field| was.get(*field) != is.get(*field)) {
            match is.get(field) {
                Some(value) => config.insert(field.clone(), value.clone()),
                None => config.remove(field),
            };
        }
    }
    config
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
        let (source, from) = supplied.remove(own.name.as_str()).unwrap_or((0, own));
        // The base's config is one of its architecture.
        if let (Some(is), Some(new)) = (base.component_arch(&own.name), sources[source].component_arch(&from.name)) {
            if is != new && !own.tensors.is_empty() {
                return invalid(format!(
                    "the base's {name} is {is}, and the source's was read as {new}: if it is {is}, import it again with --arch {name}={is}",
                    name = own.name
                ));
            }
        }
        let mut declared = own.clone();
        if let Some(arch) = sources[source].component_arch(&from.name).filter(|_| source != 0) {
            declared.config = refit(arch, own, from);
        }
        taken.push(Taken { declared, source, from });
    }
    taken.extend(supplied.into_iter().map(|(name, (source, from))| Taken {
        declared: Component { name: name.to_owned(), ..from.clone() },
        source,
        from,
    }));
    let (chunks, components) = assemble(&sources, taken)?;
    let own = Record::read(&base.metadata);
    match own.clone().or_else(|| supplies.iter().find_map(|s| Record::read(&s.header.metadata))) {
        Some(mut record) => {
            record.components = (components.iter())
                .map(|ComponentV2 { component: c, .. }| {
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
    family::reverify(&mut metadata, &components);
    Header::new_v2(chunks, base.pipeline().cloned(), components, metadata)
}

/// The chunks and components of `header` keeping only `kept`, each `(name, its component)`: the chunks their tensors touch, re-indexed.
pub(crate) fn cut(header: &Header, kept: &[(String, &str)]) -> Result<(Vec<ObjectRef>, Vec<ComponentV2>)> {
    let mut taken = Vec::new();
    for (name, from) in kept {
        let Some(component) = header.component(from) else { return invalid(format!("the header has no component {from:?}")) };
        taken.push(Taken { declared: Component { name: name.clone(), ..component.clone() }, source: 0, from: component });
    }
    assemble(&[header], taken)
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
    let (chunks, components) = assemble(&sources, taken)?;
    let mut metadata = child.metadata.clone();
    let mine = Record::read(&child.metadata);
    let theirs = Record::read(&base.metadata);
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
    if let Some(mut record) = mine.clone().or_else(|| theirs.clone()) {
        record.components = (components.iter())
            .map(|ComponentV2 { component: c, .. }| {
                let record = if child.component(&c.name).is_some() { mine.as_ref() } else { theirs.as_ref() };
                (c.name.clone(), record.map_or(c.name.clone(), |r| r.component(&c.name).to_owned()))
            })
            .collect();
        metadata.insert(family::FAMILY.into(), record.value());
    }
    family::reverify(&mut metadata, &components);
    Ok(Some((Header::new_v2(chunks, pipeline, components, metadata)?, gave)))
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
    let mut held = components(header)?;
    for (component, path, object) in added {
        let at = match held.iter().position(|c| &c.component.name == component) {
            Some(at) => at,
            None => {
                held.push(ComponentV2 {
                    component: Component { name: component.clone(), ..Component::default() },
                    arch: files_arch(component, "").to_owned(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                });
                held.len() - 1
            }
        };
        held[at].component.assets.insert(path.clone(), object.clone());
    }
    Header::new_v2(header.chunks.clone(), header.pipeline().cloned(), held, metadata)
}

#[cfg(test)]
mod v2_preserve_tests {
    use super::*;
    use serde_json::json;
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

    /// The config of a component of `arch` with the tensors `own`, stating `stated`, once those of `from` replace them.
    fn composed(arch: &str, stated: serde_json::Value, own: &[&str], from: &[&str]) -> Config {
        let model = |keys: &[&str], stated: Config, tag: u8| {
            let mut held = components(&make_v2_header("part", arch, keys[0], tag)).unwrap();
            let first = held[0].component.tensors[0].clone();
            held[0].component.tensors = (keys.iter().enumerate())
                .map(|(i, key)| Tensor {
                    key: (*key).into(),
                    body: Body::Data(Location { chunk: 0, offset: i as u64 * SLAB_ALIGN, length: 32 }),
                    ..first.clone()
                })
                .collect();
            held[0].tensor_groups = vec![GROUP_PINNED_SHARED; keys.len()];
            held[0].groups.get_mut(&GROUP_PINNED_SHARED).unwrap().aligned_bytes = keys.len() as u64 * SLAB_ALIGN;
            held[0].component.config = synthesize_config_for_arch(arch, &Component { config: stated.clone(), ..held[0].component.clone() }, &stated).unwrap();
            let chunk = ObjectRef::of(&vec![tag; keys.len() * SLAB_ALIGN as usize]);
            Header::new_v2(vec![chunk], None, held, Metadata::new()).unwrap()
        };
        let (base, fine_tune) = (model(own, serde_json::from_value(stated).unwrap(), 1), model(from, Config::new(), 2));
        let supply = Supply { name: "part".into(), header: &fine_tune, component: "part".into() };
        compose(&base, &[supply], Metadata::new()).unwrap().component("part").unwrap().config.clone()
    }

    /// FLUX.3 Klein's loader reads `flow_map`, and MiniMax H3's `cozy_h3.modulation`, before they look for the tensors of it: a distilled
    /// Klein on the undistilled base would run without them, and the other way round it would ask for tensors that aren't there.
    #[test]
    fn a_composed_transformers_config_says_what_its_own_tensors_are() {
        const KLEIN: &str = "cozy.flux_3_klein.dit/1";
        let (plain, distilled) = (["x_embedders.image.weight"], ["x_embedders.image.weight", "target_timestep_embedder.linear_1.weight"]);
        for (own, from, flow_map) in [(&plain[..], &distilled[..], true), (&distilled[..], &plain[..], false)] {
            let config = composed(KLEIN, json!({"rope_theta": 1234.0}), own, from);
            // The second is what no tensor says.
            assert_eq!((&config["flow_map"], &config["rope_theta"]), (&json!(flow_map), &json!(1234.0)));
        }
        let (pruned, full) = (["transformer_blocks.0.adaln_proj.table"], ["transformer_blocks.0.adaln_proj.linear.weight"]);
        for (own, was, from, is) in [(pruned, "adaln-pruned", full, "full"), (full, "full", pruned, "adaln-pruned")] {
            let config = composed("cozy.minimax_h3.dit/1", json!({"cozy_h3": {"modulation": was, "variant": "fl2va"}}), &own, &from);
            assert_eq!((&config["modulation"], &config["cozy_h3"]), (&json!(is), &json!({"modulation": is, "variant": "fl2va"})));
        }
    }

    /// A language model without its output head isn't a tied one, or a text encoder would chat nonsense; and the block that holds
    /// a draft head is no layer of the model.
    #[test]
    fn a_composed_language_models_config_keeps_what_its_tensors_only_suggest() {
        const LM: &str = "cozy.qwen3_5.lm/1";
        let trunk = ["token_embd.weight", "blk.0.attn_norm.weight", "blk.1.attn_norm.weight"];
        let head = ["blk.2.attn_norm.weight", "blk.2.nextn.enorm.weight", "blk.2.nextn.eh_proj.weight"];
        let (untied, drafting) = ([&trunk[..], &["output.weight"][..]].concat(), [&trunk[..], &head[..]].concat());
        let stated = json!({"num_hidden_layers": 2, "tie_word_embeddings": false});
        let config = composed(LM, stated.clone(), &untied, &trunk);
        assert_eq!((&config["tie_word_embeddings"], config.get("has_mtp_draft")), (&json!(false), None));
        let config = composed(LM, stated, &untied, &drafting);
        assert_eq!((&config["num_hidden_layers"], &config["has_mtp_draft"]), (&json!(2), &json!(true)));
        let config = composed(LM, json!({"num_hidden_layers": 2}), &drafting, &trunk);
        assert_eq!((&config["num_hidden_layers"], config.get("has_mtp_draft")), (&json!(2), None));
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
        assert!(err.to_string().contains("old format"), "got: {err}");

        let v1_ref = ObjectRef::of(&v1_hdr.to_cbor().unwrap());
        let err = inherit(&v1_hdr, &v1_ref, &base_v2, BTreeMap::new()).unwrap_err();
        assert!(err.to_string().contains("old format"), "got: {err}");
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
