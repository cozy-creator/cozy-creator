//! One small Qwen3.5 gives the same logits however it got here: Hugging Face's own files, llama.cpp's conversion of
//! them (which holds other values) opened or imported, and each of the imports as `cozytensors/2` (cr-526).

use std::future::{Future, IntoFuture};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use serde_json::{Value, json};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::{Engine, HardwareBudget, Result, SmArch, WeightResolver};
use strassen_model::native_llm::{
    LlmArchRegistry, MountedNativeLlm, mount_cozytensors_llm_into_store_with_registry,
    mount_gguf_llm_into_store_with_registry,
};
use tensorfs::store::{Checkpoint, Store, StoreWriter};
use tensorfs_tools::import::base::{Base, on_base};
use tensorfs_tools::import::{self, Access, Request};

mod package {
    use qwen_lm::qwen3_5;
    use strassen::prelude::*;

    pub(super) async fn logits(req: &mut Request<'_>, text: &str, vocab: usize) -> Result<Vec<f32>> {
        let spec = TextEncode::raw(&qwen3_5::MODEL, text)
            .with_taps(Taps::new(vec![Tap::FinalNorm], LayerPack::Concat));
        let encoded = req.encode_text("lm", &spec).await?;
        let logits = req
            .compute(&encoded.hidden, |ops, h| ops.slot("lm")?.linear("output", h, vocab))
            .await?;
        req.readback(&logits).await?.to_f32()
    }
}

const HIDDEN: usize = 16;
const INNER: usize = 24;
const HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const KEY_HEADS: usize = 2;
const VALUE_HEADS: usize = 4;
const DELTA_DIM: usize = 4;
const CONV: usize = 4;

#[derive(Clone)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Values in `middle ± spread`, always the same.
fn values(seed: &mut u64, n: usize, middle: f32, spread: f32) -> Vec<f32> {
    let mut next = || {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..n).map(|_| middle + spread * next()).collect()
}

/// A delta-net layer and a full-attention layer, as Hugging Face stores them.
fn hugging_face(vocab: usize) -> Vec<Tensor> {
    let mut seed = 526;
    let mut out = Vec::new();
    let mut add = |name: &str, shape: &[usize], middle: f32, spread: f32| {
        let data = values(&mut seed, shape.iter().product(), middle, spread);
        out.push(Tensor { name: name.into(), shape: shape.into(), data });
    };
    let (keys, inner) = (KEY_HEADS * DELTA_DIM, VALUE_HEADS * DELTA_DIM);
    let queries = HEADS * HEAD_DIM;
    add("model.language_model.embed_tokens.weight", &[vocab, HIDDEN], 0.0, 1.0);
    add("model.language_model.norm.weight", &[HIDDEN], 0.1, 0.3);
    add("lm_head.weight", &[vocab, HIDDEN], 0.0, 0.5);
    for layer in ["model.language_model.layers.0", "model.language_model.layers.1"] {
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            add(&format!("{layer}.{norm}.weight"), &[HIDDEN], -0.1, 0.3);
        }
        add(&format!("{layer}.mlp.gate_proj.weight"), &[INNER, HIDDEN], 0.0, 0.4);
        add(&format!("{layer}.mlp.up_proj.weight"), &[INNER, HIDDEN], 0.0, 0.4);
        add(&format!("{layer}.mlp.down_proj.weight"), &[HIDDEN, INNER], 0.0, 0.4);
    }
    let delta = "model.language_model.layers.0.linear_attn";
    add(&format!("{delta}.in_proj_qkv.weight"), &[2 * keys + inner, HIDDEN], 0.0, 0.5);
    add(&format!("{delta}.in_proj_z.weight"), &[inner, HIDDEN], 0.0, 0.5);
    add(&format!("{delta}.conv1d.weight"), &[2 * keys + inner, 1, CONV], 0.2, 0.5);
    add(&format!("{delta}.in_proj_b.weight"), &[VALUE_HEADS, HIDDEN], 0.0, 0.5);
    add(&format!("{delta}.in_proj_a.weight"), &[VALUE_HEADS, HIDDEN], 0.0, 0.5);
    add(&format!("{delta}.dt_bias"), &[VALUE_HEADS], -2.0, 1.0);
    add(&format!("{delta}.A_log"), &[VALUE_HEADS], 1.0, 1.0);
    add(&format!("{delta}.norm.weight"), &[DELTA_DIM], 1.0, 0.3);
    add(&format!("{delta}.out_proj.weight"), &[HIDDEN, inner], 0.0, 0.5);
    let full = "model.language_model.layers.1.self_attn";
    add(&format!("{full}.q_proj.weight"), &[2 * queries, HIDDEN], 0.0, 0.5);
    add(&format!("{full}.k_proj.weight"), &[HEAD_DIM, HIDDEN], 0.0, 0.5);
    add(&format!("{full}.v_proj.weight"), &[HEAD_DIM, HIDDEN], 0.0, 0.5);
    add(&format!("{full}.o_proj.weight"), &[HIDDEN, queries], 0.0, 0.5);
    add(&format!("{full}.q_norm.weight"), &[HEAD_DIM], 0.4, 0.2);
    add(&format!("{full}.k_norm.weight"), &[HEAD_DIM], 0.4, 0.2);
    out
}

/// A layer's tensors: Hugging Face's name and llama.cpp's.
const NAMES: [(&str, &str); 20] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "post_attention_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
    ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
    ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
    ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
    ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.norm.weight", "ssm_norm.weight"),
    ("linear_attn.out_proj.weight", "ssm_out.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
];

/// Value heads from Hugging Face's order (grouped by key head) into ggml's (round the key heads); `per` values a head.
fn tile(heads: &[f32], per: usize) -> Vec<f32> {
    let ratio = VALUE_HEADS / KEY_HEADS;
    (0..VALUE_HEADS)
        .map(|h| (h % KEY_HEADS) * ratio + h / KEY_HEADS)
        .flat_map(|h| &heads[h * per..(h + 1) * per])
        .copied()
        .collect()
}

/// What llama.cpp's `conversion/qwen.py` makes of `tensors`; `merged` as it has since b13235.
fn llama_cpp(tensors: &[Tensor], merged: bool) -> Vec<Tensor> {
    let queries_and_keys = 2 * KEY_HEADS * DELTA_DIM;
    let mut out: Vec<Tensor> = (tensors.iter().cloned())
        .map(|mut t| {
            match t.name.rsplit_once("linear_attn.").map(|(_, part)| part) {
                Some("in_proj_qkv.weight") => {
                    let values = t.data.split_off(queries_and_keys * HIDDEN);
                    t.data.extend(tile(&values, DELTA_DIM * HIDDEN));
                }
                Some("conv1d.weight") => {
                    let values = t.data.split_off(queries_and_keys * CONV);
                    t.data.extend(tile(&values, DELTA_DIM * CONV));
                    t.shape.remove(1);
                }
                Some("in_proj_z.weight") => t.data = tile(&t.data, DELTA_DIM * HIDDEN),
                Some("in_proj_b.weight" | "in_proj_a.weight") => t.data = tile(&t.data, HIDDEN),
                Some("dt_bias") => t.data = tile(&t.data, 1),
                Some("A_log") => t.data = tile(&t.data, 1).iter().map(|a| -a.exp()).collect(),
                Some("out_proj.weight") => {
                    t.data = t.data.chunks(VALUE_HEADS * DELTA_DIM).flat_map(|row| tile(row, DELTA_DIM)).collect();
                }
                Some(_) => {}
                None if t.name.ends_with("norm.weight") => t.data.iter_mut().for_each(|w| *w += 1.0),
                None => {}
            }
            t.name = match t.name.strip_prefix("model.language_model.layers.") {
                Some(rest) => {
                    let (layer, part) = rest.split_once('.').unwrap();
                    let (_, name) = NAMES.iter().find(|(theirs, _)| *theirs == part).unwrap();
                    format!("blk.{layer}.{name}")
                }
                None => match t.name.as_str() {
                    "lm_head.weight" => "output.weight",
                    "model.language_model.norm.weight" => "output_norm.weight",
                    _ => "token_embd.weight",
                }
                .into(),
            };
            t
        })
        .collect();
    if merged {
        for (first, second, both) in
            [("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha")]
        {
            let at = |out: &[Tensor], part: &str| {
                out.iter().position(|t| t.name == format!("blk.0.{part}.weight")).unwrap()
            };
            let second = out.remove(at(&out, second));
            let first = at(&out, first);
            let whole = &mut out[first];
            whole.name = format!("blk.0.{both}.weight");
            whole.shape[0] += second.shape[0];
            whole.data.extend(second.data);
        }
    }
    out
}

/// GPT-2's 256 byte symbols and one merge.
fn vocabulary() -> Vec<String> {
    let shown = |b: u32| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let mut hidden = 0x100..;
    (0..0x100)
        .map(|b| if shown(b) { b } else { hidden.next().unwrap() })
        .map(|c| char::from_u32(c).unwrap().to_string())
        .chain(["th".to_owned()])
        .collect()
}

fn write_hugging_face(dir: &Path, tensors: &[Tensor], vocab: &[String]) {
    std::fs::create_dir_all(dir).unwrap();
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    for t in tensors {
        let from = data.len();
        data.extend(t.data.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            t.name.clone(),
            json!({"dtype": "F32", "shape": t.shape, "data_offsets": [from, data.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let file = [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    write_config(dir, vocab);
}

fn write_config(dir: &Path, vocab: &[String]) {
    let config = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": vocab.len(),
            "hidden_size": HIDDEN,
            "intermediate_size": INNER,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": 1,
            "head_dim": HEAD_DIM,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2,
            "linear_num_key_heads": KEY_HEADS,
            "linear_num_value_heads": VALUE_HEADS,
            "linear_key_head_dim": DELTA_DIM,
            "linear_value_head_dim": DELTA_DIM,
            "linear_conv_kernel_dim": CONV,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 100.0,
                "partial_rotary_factor": 0.5,
                "mrope_interleaved": true,
                "mrope_section": [1, 1, 0],
            },
        },
    });
    let ids: serde_json::Map<String, Value> =
        vocab.iter().enumerate().map(|(id, token)| (token.clone(), id.into())).collect();
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": ids, "merges": ["t h"]},
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer).unwrap()).unwrap();
}

fn write_gguf(path: &Path, tensors: &[Tensor], vocab: &[String]) {
    const U32: u32 = 4;
    const I32: u32 = 5;
    const F32: u32 = 6;
    const STRING: u32 = 8;
    const ARRAY: u32 = 9;
    let string = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let array = |kind: u32, items: Vec<Vec<u8>>| {
        [&kind.to_le_bytes()[..], &(items.len() as u64).to_le_bytes(), &items.concat()].concat()
    };
    let strings = |items: &[String]| array(STRING, items.iter().map(|s| string(s)).collect());
    let mut kv: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".into(), STRING, string("qwen35")),
        ("tokenizer.ggml.model".into(), STRING, string("gpt2")),
        ("tokenizer.ggml.pre".into(), STRING, string("qwen35")),
        ("tokenizer.ggml.tokens".into(), ARRAY, strings(vocab)),
        ("tokenizer.ggml.token_type".into(), ARRAY, array(I32, vec![1i32.to_le_bytes().into(); vocab.len()])),
        ("tokenizer.ggml.merges".into(), ARRAY, strings(&["t h".into()])),
        (
            "qwen35.rope.dimension_sections".into(),
            ARRAY,
            array(I32, [1i32, 1, 0, 0].map(|n| n.to_le_bytes().into()).into()),
        ),
        ("qwen35.rope.freq_base".into(), F32, 100f32.to_le_bytes().into()),
        ("qwen35.attention.layer_norm_rms_epsilon".into(), F32, 1e-6f32.to_le_bytes().into()),
    ];
    for (key, value) in [
        ("block_count", 2),
        ("context_length", 512),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", INNER),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", 1),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("rope.dimension_count", HEAD_DIM / 2),
        ("full_attention_interval", 2),
        ("ssm.conv_kernel", CONV),
        ("ssm.state_size", DELTA_DIM),
        ("ssm.group_count", KEY_HEADS),
        ("ssm.time_step_rank", VALUE_HEADS),
        ("ssm.inner_size", VALUE_HEADS * DELTA_DIM),
    ] {
        kv.push((format!("qwen35.{key}"), U32, (value as u32).to_le_bytes().into()));
    }
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((tensors.len() as u64).to_le_bytes());
    file.extend((kv.len() as u64).to_le_bytes());
    for (key, kind, value) in kv {
        file.extend([string(&key), kind.to_le_bytes().into(), value].concat());
    }
    let mut data: Vec<u8> = Vec::new();
    for t in tensors {
        file.extend(string(&t.name));
        file.extend((t.shape.len() as u32).to_le_bytes());
        t.shape.iter().rev().for_each(|n| file.extend((*n as u64).to_le_bytes()));
        file.extend(0u32.to_le_bytes());
        file.extend((data.len() as u64).to_le_bytes());
        data.extend(t.data.iter().flat_map(|v| v.to_le_bytes()));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, file).unwrap();
}

fn open_store(dir: &Path) -> (StoreWriter, Store) {
    let mut writer = StoreWriter::open_exclusive(dir).unwrap();
    writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
    let store = writer.store().clone();
    (writer, store)
}

/// `tfs import`.
fn import(store: &Store, source: &Path, tmp: &Path) -> Arc<Checkpoint> {
    let request = Request {
        sources: &[source.display().to_string()],
        converter: None,
        source_variant: None,
        trained_on: None,
        to_run: false,
        archs: &Default::default(),
        access: &Access::default(),
        tmp,
        progress: &|_, _, _| {},
        stop: None,
    };
    let (header, _) = import::into_store(store, &request, None).unwrap();
    Arc::new(store.checkpoint(&header).unwrap())
}

fn block_on<F: IntoFuture>(future: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut future = pin!(future.into_future());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return value;
        }
        std::thread::park();
    }
}

fn registry() -> LlmArchRegistry {
    let mut registry = LlmArchRegistry::new();
    qwen_lm::arch::register_architectures(&mut registry);
    registry
}

/// The logits of one prompt, every position's, on the processor.
fn logits(mount: impl FnOnce(&CheckpointWeightStore) -> Result<MountedNativeLlm>, vocab: usize) -> Result<Vec<f32>> {
    let weights = Arc::new(CheckpointWeightStore::new());
    let mounted = mount(&weights)?;
    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("qwen-lm", "gguf-values"), budget);
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    session.rebind_weights(Arc::clone(&weights));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(weights.as_ref())
        .with_slot_config_json("lm", mounted.config_json.clone())
        .with_tokenizer("lm", mounted.tokenizer.clone());
    Ok(with_request(&mut host, |req| block_on(package::logits(req, "the lazy dog thinks", vocab))).unwrap())
}

fn mounted(ck: &Arc<Checkpoint>, vocab: usize) -> Result<Vec<f32>> {
    logits(|w| mount_cozytensors_llm_into_store_with_registry(&registry(), w, "lm", ck, None, false), vocab)
}

#[test]
fn one_model_gives_the_same_logits_from_either_form() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let vocab = vocabulary();
    let tensors = hugging_face(vocab.len());

    write_hugging_face(&at("hf"), &tensors, &vocab);
    let ggufs: [(&str, PathBuf, bool); 3] = [
        ("GGUF", at("old/model.gguf"), false),
        ("GGUF with merged matrices", at("new/model.gguf"), true),
        ("GGUF beside its config.json", at("beside/model.gguf"), false),
    ];
    for (_, path, merged) in &ggufs {
        write_gguf(path, &llama_cpp(&tensors, *merged), &vocab);
    }
    write_config(&at("beside"), &vocab);

    let (_writer, store) = open_store(&at("store"));
    let imported = |source: &Path| import(&store, source, &at("tmp"));

    let original = imported(&at("hf"));
    // Verify legacy `cozytensors/1` headers are refused loudly (`tfs-324` Phase 3).
    let v1_hdr = tensorfs::format::Header::new(
        original.header().chunks.clone(),
        None,
        original.header().components().to_vec(),
        tensorfs::format::Metadata::new(),
    )
    .unwrap();
    let v1_ref = store.put_bytes(&v1_hdr.to_cbor().unwrap()).unwrap();
    let v1_ck = Arc::new(store.checkpoint(&v1_ref).unwrap());
    let v1_err = mounted(&v1_ck, vocab.len())
        .expect_err("unmigrated cozytensors/1 checkpoint must be refused")
        .to_string();
    assert!(
        v1_err.contains(tensorfs::format::V2_REQUIRED_ERROR),
        "expected V2_REQUIRED_ERROR, got: {v1_err}"
    );
    let expected = mounted(&original, vocab.len()).unwrap();
    let mut found = vec![];
    for (name, path, _) in &ggufs {
        let opened = logits(
            |w| mount_gguf_llm_into_store_with_registry(&registry(), w, "lm", path, None, false),
            vocab.len(),
        );
        let ck = imported(path.parent().unwrap());
        found.push((format!("{name}, opened"), opened));
        found.push((format!("{name}, imported"), mounted(&ck, vocab.len())));
    }

    // `cozy model upload <one> --base <the other>`: one's tensors under the other's config, tokenizer and record.
    let gguf = imported(&at("old"));
    for (name, base, source) in
        [("a GGUF on Hugging Face's base", &original, &gguf), ("Hugging Face's on a GGUF base", &gguf, &original)]
    {
        let component = base.header().components()[0].name.clone();
        let composed = on_base(&store, base.id(), source.id(), &[component], &Base::default()).unwrap();
        let ck = Arc::new(store.checkpoint(&composed.header).unwrap());
        found.push((name.into(), mounted(&ck, vocab.len())));
    }

    let largest = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(largest > 0.1 && expected.iter().all(|v| v.is_finite()), "{largest}");
    let wrong: Vec<String> = (found.into_iter())
        .filter_map(|(name, logits)| {
            let logits = match logits {
                Ok(logits) => logits,
                Err(e) => return Some(format!("{name}: {e}")),
            };
            assert_eq!(logits.len(), expected.len(), "{name}");
            let off = logits.iter().zip(&expected).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / largest;
            println!("{name}: off by {off:e} of the largest logit");
            (off.is_nan() || off > 1e-4).then(|| format!("{name}: off by {off:e} of the largest logit"))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Someone else's file with Hugging Face's names, llama.cpp's values and no word about it.
#[test]
fn values_that_contradict_the_names_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let vocab = vocabulary();
    let mut tensors = hugging_face(vocab.len());
    for t in tensors.iter_mut().filter(|t| t.name.ends_with("norm.weight") && !t.name.contains("linear_attn")) {
        t.data.iter_mut().for_each(|w| *w += 1.0);
    }
    write_hugging_face(&dir.path().join("hf"), &tensors, &vocab);
    let (_writer, store) = open_store(&dir.path().join("store"));
    let (_v2_writer, v2) = open_store(&dir.path().join("v2"));
    let ck = import(&store, &dir.path().join("hf"), &dir.path().join("tmp"));
    let v2_hdr = migrate_checkpoint(&ck, &v2, &MigrateOptions::default())
        .unwrap()
        .output_header
        .unwrap();
    let v2_ck = Arc::new(v2.checkpoint(&v2_hdr).unwrap());
    let refused = mounted(&v2_ck, vocab.len()).unwrap_err().to_string();
    assert!(refused.contains("blk.1.attn_q_norm.weight averages 1.") && refused.contains("import the original"), "{refused}");
}

/// Its rows are in the order of Hugging Face's value heads: on a GGUF's they would change the wrong ones.
#[test]
fn a_lora_for_the_delta_net_is_refused_on_a_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let vocab = vocabulary();
    let tensors = hugging_face(vocab.len());
    write_hugging_face(&at("hf"), &tensors, &vocab);
    write_gguf(&at("gguf/model.gguf"), &llama_cpp(&tensors, false), &vocab);
    let (_writer, store) = open_store(&at("store"));
    let (_v2_writer, v2) = open_store(&at("v2"));
    // Whether the model has the weight, and whether a LoRA for it is refused.
    let lora = |source: &str, stem: &str| {
        let (weights, ck) = (CheckpointWeightStore::new(), import(&store, &at(source), &at("tmp")));
        let v2_hdr = migrate_checkpoint(&ck, &v2, &MigrateOptions::default())
            .unwrap()
            .output_header
            .unwrap();
        let v2_ck = Arc::new(v2.checkpoint(&v2_hdr).unwrap());
        let lm = mount_cozytensors_llm_into_store_with_registry(&registry(), &weights, "lm", &v2_ck, None, false).unwrap();
        (weights.contains("lm", &format!("{stem}.weight")), lm.spec.refuses_lora(&lm.config_json, stem).is_some())
    };
    for part in ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_out"] {
        let stem = format!("blk.0.{part}");
        assert_eq!((lora("gguf", &stem), lora("hf", &stem)), ((true, true), (true, false)), "{stem}");
    }
    for stem in ["blk.0.ffn_up", "blk.1.attn_q"] {
        assert_eq!(lora("gguf", stem), (true, false), "{stem}");
    }
    // The vision tower's, which this model lacks: it has no such order.
    assert_eq!(lora("gguf", "v.blk.0.attn_qkv"), (false, false));
}
