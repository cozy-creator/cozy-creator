//! Three models and their draft heads. All keep K/V, sparse-attention keys and pools, and two of them
//! rows only this file knows of. Of what the last token left, one keeps an average of its own, put back
//! and read again when tokens are taken back; the others a `history` and a `delta_net`, whose kernels
//! leave a copy after each token on a GPU. Whatever an answer goes through, what a model keeps must be
//! what reading the same tokens once would leave.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::author::facade::{LlmLogitFilter, SessionRequestHost, with_request};
use crate::author::media::ArtifactStore;
use crate::author::pending::block_on;
use crate::author::pipeline::{OperationId, RequestSpec};
use crate::author::sampler::{Grid, PredictionKind, Sampler, SamplerKind};
use crate::author::saved_chats::{drop_saved_chats, forget_saved_chats, saved_chats_bytes};
use crate::author::session::AuthorSession;
use crate::author::tool_calls::Function;
use crate::author::weights::CheckpointWeightStore;
use crate::exec::{ExecBackend, HardwareBudget};
use crate::exec::cuda_backend::attention::{ASKED, READ_ONCE};
use crate::exec::expert_slots::tests::{DIM, insert_mixture, moe};
use crate::exec::graph::NodeId;
use crate::exec::kernels::ExecTarget;
use crate::exec::planner::compile_plan_ladder_prepared;
use crate::{Engine, SmArch};

const VOCAB: usize = 32;
const D: usize = 64;
const POOL: usize = 4;
/// The words of the tokens, in the order the models would say them after an end of text. Not all fit where they come: a
/// call's last tag needs a line of its own, and a number can't be `name`. Whatever is begun can be finished with them.
const SCRIPT: [&str; VOCAB - 1] = [
    "ok",
    "so",
    "arguments",
    CALL,
    "\n",
    "{\"name\": \"",
    "look",
    "\", \"arguments\": {\"",
    "at",
    "\": \"",
    "here",
    "\"}}",
    CALL_END,
    "tags",
    "{",
    "\"name\"",
    ": ",
    "\"",
    "x",
    "b",
    "é",
    "\", ",
    "\"tags\"",
    ": [",
    "1",
    "2",
    ", ",
    "name",
    "[",
    "]",
    "}",
];

thread_local! {
    /// Runs when a step of a new shape is recorded, before it computes.
    static AT_NEW_SHAPE: RefCell<Box<dyn FnMut()>> = RefCell::new(Box::new(|| ()));
}

type Last = for<'g> fn(&Ops<'g>, Value<'g>, &mut Kv<'g>) -> AuthorResult<Value<'g>>;

/// Half the average so far, and this token's `x`.
fn average<'g>(o: &Ops<'g>, x: Value<'g>, kv: &mut Kv<'g>) -> AuthorResult<Value<'g>> {
    let desc = TensorDesc::contiguous([1, D], DType::F32);
    kv.recurrent(o, 0, "average", desc, |mut last| {
        let mut each = Vec::new();
        for i in 0..o.shape(x)?[0] {
            last = o.add(o.scale(last, 0.5)?, o.slice(x, 0, i, 1)?)?;
            each.push(last);
        }
        Ok((last, o.concat(&each, 0)?))
    })
}

/// The token two before, and what `delta_net` recalls for this one.
fn copied<'g>(o: &Ops<'g>, x: Value<'g>, kv: &mut Kv<'g>) -> AuthorResult<Value<'g>> {
    let n = o.shape(x)?[0];
    let before = kv.history(o, 0, "before", o.reshape(x, [1, n, D])?, 2)?;
    let before = o.reshape(o.slice(before, 1, 0, n)?, [n, D])?;
    let heads = |x| o.reshape(x, [1, n, 1, D]);
    let unit = o.scale(
        o.rms_norm("unit", heads(x)?, 1e-6)?,
        1.0 / (D as f32).sqrt(),
    )?;
    let share = o.reshape(o.sigmoid(o.slice(x, 1, 0, 1)?)?, [1, n, 1])?;
    let recalled = kv.delta_net(
        o,
        0,
        &DeltaNet {
            q: unit,
            k: unit,
            v: heads(before)?,
            gate: o.scale(share, -1.0)?,
            beta: share,
        },
    )?;
    o.add(before, o.reshape(recalled, [n, D])?)
}

fn block<'g>(
    o: &Ops<'g>,
    x: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
    last: Last,
    own_rows: bool,
) -> AuthorResult<Value<'g>> {
    AT_NEW_SHAPE.with_borrow_mut(|run| run());
    let x = o.cast(x, DType::F32)?;
    let n = o.shape(x)?.iter().product::<usize>() / D;
    let x = o.reshape(x, [n, D])?;

    let mut before = o.scale(last(o, x, kv)?, 0.3)?;
    if own_rows {
        let seen = kv.rows(o, 0, "seen", x)?;
        let lagged = o.slice_at(o.pad(seen.all, &[(3, 0), (0, 0)])?, 0, seen.start, n)?;
        before = o.add(o.scale(lagged, 0.4)?, before)?;
    }
    let x = o.add(x, before)?;

    let cursor = kv.step_cursor();
    let blocks = if cursor.stateless {
        o.qsa_index_blocks(
            "qsa_blocks",
            o.reshape(x, [1, n, 1, D])?,
            x,
            p.ids(),
            None,
            cursor.valid_q_len,
            None,
            None,
            None,
            "idx_norm.weight",
            1,
            D,
            POOL,
            1,
            0,
            false,
            10_000.0,
            [0; 4],
            1e-6,
            false,
            false,
        )?
        .0
    } else {
        let max_pools = (cursor.kv_cap / POOL).max(1);
        let rows_desc = |r| TensorDesc::contiguous(vec![r, D], DType::F32);
        let kc_in = kv.declare_in_place_rows(0, "qsa_keys", 1, rows_desc(cursor.kv_cap))?;
        let pk_in = kv.declare_in_place_rows(0, "qsa_pools", POOL, rows_desc(max_pools))?;
        let (blocks, updated) = o.qsa_index_blocks(
            "qsa_blocks",
            o.reshape(x, [1, n, 1, D])?,
            x,
            p.ids(),
            cursor.prefix_len,
            cursor.valid_q_len,
            Some(kc_in),
            Some(pk_in),
            cursor.scatter_pos,
            "idx_norm.weight",
            1,
            D,
            POOL,
            1,
            0,
            false,
            10_000.0,
            [0; 4],
            1e-6,
            false,
            cursor.scatter_into_prefix,
        )?;
        if let Some((keys, pools)) = updated.filter(|_| !cursor.scatter_into_prefix) {
            kv.commit_in_place_rows(o, 0, "qsa_keys", keys)?;
            kv.commit_in_place_rows(o, 0, "qsa_pools", pools)?;
        }
        blocks
    };
    // Two query heads, of which one asks for the opposite, share each of two heads of keys and values.
    let (minus, other) = (o.scale(x, -1.0)?, o.scale(x, -0.7)?);
    let heads = |rows: &[Value<'g>]| {
        let all = o.cast(o.concat(rows, 1)?, DType::Bf16)?;
        o.reshape(all, [1, n, rows.len(), D])
    };
    let (q, kv_rows) = (heads(&[x, minus, x, minus])?, heads(&[x, other])?);
    let attn = Attn {
        causal: Causal::BottomRight,
        select: Some(blocks),
        ..Attn::new(4, 2, D)
    };
    let y = kv.attend_with_dense_threshold(
        o,
        0,
        Cache::Full,
        q,
        Some((kv_rows, kv_rows)),
        &attn,
        POOL,
        2 * POOL - 1,
    )?;
    let said = o.reshape(o.cast(y, DType::F32)?, [n, 4 * D])?;
    let mut y = x;
    for (head, weight) in [1.0, 0.1, 0.5, 0.5].into_iter().enumerate() {
        y = o.add(y, o.scale(o.slice(said, 1, head * D, D)?, weight)?)?;
    }
    o.reshape(y, [1, n, D])
}

fn out<'g>(o: &Ops<'g>, h: Value<'g>, p: &Pos<'g>, head: &str) -> AuthorResult<LmOut<'g>> {
    let said = o.gather_rows(h, p.outputs(), 1)?;
    let logits = p
        .needs_logits()
        .then(|| o.linear(head, said, VOCAB))
        .transpose()?;
    Ok(LmOut {
        logits,
        hidden: Some(if p.all_hidden() { h } else { said }),
    })
}

/// A model whose last tokens leave what `$last` keeps, and with `$own_rows` each one a row more.
macro_rules! model {
    ($last:expr, $own_rows:expr) => {
        Lm {
            forward: |o, t, p, kv| {
                let x = t.embed(o, "token_embd", 1.0)?;
                out(o, block(o, x, p, kv, $last, $own_rows)?, p, "lm_head")
            },
            media: Some(MediaModel {
                layout: picture_layout,
                encode: picture_rows,
                positions: None,
            }),
            draft: Some(Draft {
                run: |o, t, target, p, kv| {
                    let e = t.embed(o, "token_embd", 1.0)?;
                    let x = o.add(e, o.scale(o.reshape(target, o.shape(e)?)?, 0.1)?)?;
                    out(o, block(o, x, p, kv, $last, $own_rows)?, p, "draft_head")
                },
                mode: DraftMode::ShiftedOwnKv,
                round_cost: |_| Some(1.86),
            }),
            chat_dialect: None,
        }
    };
}

static AVERAGE: Lm = model!(average, true);
static COPIED: Lm = model!(copied, true);
/// Reads no rows itself, so on a GPU its steps are captured.
static NO_ROWS: Lm = model!(copied, false);

/// Much more than all other weights and activations here, in values and in bytes.
const HEAVY: usize = 8 << 20;
const HEAVY_BYTES: u64 = 4 * HEAVY as u64;

/// Each block of [`STACKED`], and its draft head, reads a weight of so many values.
const LAYER: usize = 2 << 20;
const LAYER_BYTES: u64 = 4 * LAYER as u64;
const LAYERS: usize = 8;

/// `x`, for which all of a large weight of zeros must be there.
fn weighed<'g>(o: &Ops<'g>, x: Value<'g>, weight: &str, values: usize) -> AuthorResult<Value<'g>> {
    let shape = o.shape(x)?;
    let zeros = o.weight_tensor(weight, &[values], DType::F32)?;
    let zeros = o.slice(zeros, 0, 0, shape.iter().product())?;
    o.add(o.cast(x, DType::F32)?, o.reshape(zeros, shape)?)
}

/// A model and a draft head that each read a large weight of their own.
static BOTH_HEAVY: Lm = Lm {
    forward: |o, t, p, kv| {
        let x = weighed(o, t.embed(o, "token_embd", 1.0)?, "heavy", HEAVY)?;
        out(o, block(o, x, p, kv, average, true)?, p, "lm_head")
    },
    media: None,
    draft: Some(Draft {
        run: |o, t, target, p, kv| {
            let e = weighed(o, t.embed(o, "token_embd", 1.0)?, "heavy_head", HEAVY)?;
            let x = o.add(e, o.scale(o.reshape(target, o.shape(e)?)?, 0.1)?)?;
            out(o, block(o, x, p, kv, average, true)?, p, "draft_head")
        },
        mode: DraftMode::ShiftedOwnKv,
        round_cost: |_| Some(1.86),
    }),
    chat_dialect: None,
};

/// A model of several blocks that can be copied in one by one, and a draft head of the size of one.
static STACKED: Lm = Lm {
    forward: |o, t, p, kv| {
        let mut x = t.embed(o, "token_embd", 1.0)?;
        for i in 0..LAYERS {
            x = o.block(i, "layers", |b| weighed(b, x, "heavy", LAYER))?;
        }
        out(o, block(o, x, p, kv, average, true)?, p, "lm_head")
    },
    media: None,
    draft: Some(Draft {
        run: |o, t, target, p, kv| {
            let e = weighed(o, t.embed(o, "token_embd", 1.0)?, "heavy_layer", LAYER)?;
            let x = o.add(e, o.scale(o.reshape(target, o.shape(e)?)?, 0.1)?)?;
            out(o, block(o, x, p, kv, average, true)?, p, "draft_head")
        },
        mode: DraftMode::ShiftedOwnKv,
        round_cost: |_| Some(1.86),
    }),
    chat_dialect: None,
};

/// [`STACKED`] whose state is written anew by each step, so every point of a chat keeps tensors of its own.
static STACKED_ANEW: Lm = Lm {
    forward: |o, t, p, kv| {
        let mut x = t.embed(o, "token_embd", 1.0)?;
        for i in 0..LAYERS {
            x = o.block(i, "layers", |b| weighed(b, x, "heavy", LAYER))?;
        }
        out(o, block(o, x, p, kv, copied, false)?, p, "lm_head")
    },
    media: None,
    draft: None,
    chat_dialect: None,
};

/// The output matrix of [`TOPPED`], in parts as large as a block, so that no step has larger activations than another.
const OUT_PARTS: [&str; 3] = ["heavy_out.0", "heavy_out.1", "heavy_out.2"];

/// What its encoder of pictures reads.
const EYE_PARTS: [&str; 3] = ["heavy_eye.0", "heavy_eye.1", "heavy_eye.2"];

/// [`STACKED`] with a large output matrix, which only a step that returns logits reads, and a large encoder of pictures.
static TOPPED: Lm = Lm {
    forward: |o, t, p, kv| {
        let mut x = t.embed(o, "token_embd", 1.0)?;
        for i in 0..LAYERS {
            x = o.block(i, "layers", |b| weighed(b, x, "heavy", LAYER))?;
        }
        x = block(o, x, p, kv, average, true)?;
        for part in OUT_PARTS.iter().filter(|_| p.needs_logits()) {
            x = weighed(o, x, part, LAYER)?;
        }
        out(o, x, p, "lm_head")
    },
    media: Some(MediaModel {
        layout: picture_layout,
        encode: |o, a| {
            let mut rows = picture_rows(o, a)?;
            for part in EYE_PARTS {
                rows.primary = weighed(o, rows.primary, part, LAYER)?;
            }
            Ok(rows)
        },
        positions: None,
    }),
    draft: None,
    chat_dialect: None,
};

/// Its tokens go through a mixture whose experts can leave a card.
static MIXED: Lm = Lm {
    forward: |o, t, p, kv| {
        let x = o.cast(t.embed(o, "token_embd", 1.0)?, DType::F32)?;
        let n = o.shape(x)?.iter().product::<usize>() / D;
        let x = o.reshape(x, [1, n, D])?;
        let mixed = o.moe("", o.concat(&[x; DIM / D], 2)?, &moe())?;
        let x = o.add(x, o.scale(o.slice(mixed, 2, 0, D)?, 0.01)?)?;
        out(o, block(o, x, p, kv, average, true)?, p, "lm_head")
    },
    media: None,
    draft: None,
    chat_dialect: None,
};

/// Three tokens for a picture of 48 by 16: some of its pixels.
fn picture_layout(_: &SlotFacts, _: &MediaInfo) -> AuthorResult<MediaLayout> {
    let transform = MediaTransform {
        width: 48,
        height: 16,
        mean: [0.0; 3],
        std: [1.0; 3],
        patch_size: 8,
        temporal_patch_size: 2,
        merge_size: 2,
    };
    let positions = MediaPositions {
        dims: [1, 1, 3],
        temporal: vec![0; 3],
        height: vec![0; 3],
        width: vec![0, 1, 2],
    };
    let source = SourceRange {
        start: 0,
        end: 1,
        times: vec![0.0],
    };
    let piece = MediaPiece::Span {
        source,
        transform,
        positions,
        rows: 3,
    };
    Ok(MediaLayout {
        pieces: vec![piece],
    })
}

fn picture_rows<'g>(o: &Ops<'g>, a: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
    let n = o.shape(a.data)?.iter().product::<usize>();
    let first = o.slice(o.reshape(a.data, [3, n / 3])?, 1, 0, D)?;
    let primary = o.cast(first, DType::F32)?;
    Ok(MediaRows {
        primary,
        deepstack: Vec::new(),
    })
}

/// The token both models would say after `id`: from any of them this comes by all the others.
fn next(id: usize) -> usize {
    (id * 5 + 3) % VOCAB
}

/// The token of `SCRIPT[at]`.
fn scripted(at: usize) -> usize {
    (0..=at).fold(1, |id, _| next(id))
}

const BUDGET: HardwareBudget = HardwareBudget {
    usable_vram_bytes: 4 << 30,
    vram_cap_bytes: None,
    pcie_h2d_gbps: 25.0,
    steps: 1,
    block_compute_ms_hint: 1.0,
};

/// The weights of all models here, and the tokenizer's words.
fn weights() -> (Arc<CheckpointWeightStore>, [&'static str; VOCAB]) {
    let store = Arc::new(CheckpointWeightStore::new());
    let table = |seed: usize| -> Vec<f32> {
        (0..VOCAB * D)
            .map(|i| ((i * 7919 + seed) % 1009) as f32 / 1009.0 - 0.5)
            .collect()
    };
    store
        .insert_f32("m", "token_embd.weight", [VOCAB, D], &table(3))
        .unwrap();
    // Each token calls for another, unless what came before weighs more; the head is often right.
    let mut says = vec![0.0; VOCAB * D];
    for (i, row) in table(3).chunks(D).enumerate() {
        says[next(i) * D..][..D].copy_from_slice(row);
    }
    let guesses: Vec<f32> = says
        .iter()
        .zip(table(501))
        .map(|(a, b)| a + 0.5 * b)
        .collect();
    store
        .insert_f32("m", "lm_head.weight", [VOCAB, D], &says)
        .unwrap();
    store
        .insert_f32("m", "draft_head.weight", [VOCAB, D], &guesses)
        .unwrap();
    store
        .insert_f32("m", "idx_norm.weight", [D], &[1.0; D])
        .unwrap();
    let mut names = ["<|endoftext|>"; VOCAB];
    for (i, word) in SCRIPT.into_iter().enumerate() {
        names[scripted(i)] = word;
    }
    (store, names)
}

/// The CPU, and the GPU too in a build for one.
fn engines() -> Vec<Arc<Engine>> {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut engines = vec![Engine::cpu(SmArch::Sm120)];
    #[cfg(feature = "cuda")]
    engines.push(Engine::cuda(crate::EngineConfig::default()).expect("a GPU to test on"));
    engines
}

fn session_with(engine: Arc<Engine>, store: &Arc<CheckpointWeightStore>) -> AuthorSession {
    session_within(engine, store, BUDGET)
}

fn session_within(engine: Arc<Engine>, store: &Arc<CheckpointWeightStore>, budget: HardwareBudget) -> AuthorSession {
    let spec = RequestSpec::new(1, OperationId::new("test", "kept_state"), budget);
    let mut session = AuthorSession::new(engine, spec);
    session.rebind_weights(Arc::clone(store));
    // Both as the app does.
    session.backend_mut().set_retain_pinned_within_budget(true);
    session.backend_mut().config_mut().enable_cuda_graphs = session.backend().engine().is_cuda();
    session.backend_mut().check_followed_graphs = true;
    session
}

fn host_of<'s>(
    session: &'s mut AuthorSession,
    store: &'s CheckpointWeightStore,
    names: &[&str],
) -> SessionRequestHost<'s> {
    SessionRequestHost::new(session)
        .with_resolver(store)
        .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
        .unwrap()
        .with_tokenizer("m", Tokenizer::from_whitespace_vocab(names))
        .with_artifact_store(Arc::default())
}

/// Runs `check` with each model on every engine.
fn everywhere(check: impl Fn(&mut SessionRequestHost<'_>, &'static Lm)) {
    let (store, names) = weights();
    let each = |engine: Arc<Engine>, model| {
        let mut session = session_with(engine, &store);
        check(&mut host_of(&mut session, &store, &names), model);
    };
    for engine in engines() {
        for model in [&AVERAGE, &COPIED, &NO_ROWS] {
            each(Arc::clone(&engine), model);
        }
    }
}

struct Prompt(Tokens);

impl<T: AsRef<[u32]>> From<T> for Prompt {
    fn from(ids: T) -> Self {
        Self(Tokens::from_ids(ids.as_ref()))
    }
}

fn say<'r>(
    model: &'static Lm,
    req: &mut Request<'r>,
    s: &mut Session<'r>,
    prompt: impl Into<Prompt>,
    max_tokens: u32,
    draft: DraftPolicy,
) -> AuthorResult<Generated> {
    let opts = GenerateOptions {
        max_tokens,
        draft,
        ..GenerateOptions::default()
    };
    answer(model, req, s, &prompt.into().0, &opts)
}

fn answer<'r>(
    model: &'static Lm,
    req: &mut Request<'r>,
    s: &mut Session<'r>,
    prompt: &Tokens,
    opts: &GenerateOptions,
) -> AuthorResult<Generated> {
    let mut answer = req.generate(s, prompt, model, opts);
    while answer.step_one() {
        assert_rules_followed(&answer);
    }
    block_on(answer)
}

/// How far the answer got in its rules is what reading it from its start gives, and only its last word is unread.
fn assert_rules_followed(answer: &Generating<'_, '_>) {
    let Some(GeneratePhase::Decoding(st)) = answer.runner.as_ref().map(|runner| &runner.phase)
    else {
        return;
    };
    let legal = |mut held: Held<'_>| {
        let mut logits = vec![0.0; VOCAB];
        held.mask(&st.tok, &mut logits, &st.stream_acc, 0).unwrap();
        (held.read, logits)
    };
    assert_eq!(legal(st.held.clone()), legal(Held::new(st.held.rules)));
    let longest = SCRIPT.iter().map(|word| word.len()).max().unwrap();
    assert!(
        st.held.rules.is_none() || st.stream_acc.written().len() <= st.held.read + longest,
        "it isn't read again at every word"
    );
}

/// An object, and functions, that the script fits.
fn forms() -> (Grammar, Arc<Calls>) {
    let object = |properties: serde_json::Value| {
        let required: Vec<_> = properties.as_object().unwrap().keys().cloned().collect();
        serde_json::json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
    };
    let form = object(serde_json::json!({
        "name": {"type": "string", "maxLength": 4},
        "tags": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 22}, "maxItems": 3},
    }));
    let look = Function {
        name: "look".into(),
        description: String::new(),
        parameters: object(serde_json::json!({"at": {"type": "string", "maxLength": 8}})),
        strict: None,
    };
    let tools = Tools {
        functions: vec![look],
        choice: ToolChoice::Auto,
        allowed: Vec::new(),
        parallel: false,
    };
    let calls = Arc::new(Calls::new(&tools, CallForm::Json).unwrap());
    (Grammar::json_schema(form.to_string()), calls)
}

/// A prompt after which the models say the script from `word` on.
fn before(word: &str, lead: &[u32], calls: Option<Arc<Calls>>) -> Tokens {
    let at = SCRIPT.iter().position(|said| *said == word).unwrap();
    let mut prompt = Tokens::from_ids(lead);
    prompt.push(&[scripted(at - 1) as u32]).unwrap();
    prompt.calls = calls;
    prompt
}

/// Every value kept for the tokens read so far, the draft head's too.
fn kept<'r>(req: &mut Request<'r>, s: &Session<'r>) -> Vec<(StateKey, Vec<f32>)> {
    let mut all = Vec::new();
    let states = [
        Some(&s.state.target),
        s.state.head.as_ref().map(|h| &h.state),
    ];
    for state in states.into_iter().flatten() {
        for (&key, (keep, t)) in &state.kept {
            let mut vals = block_on(req.readback(t)).unwrap().to_f32().unwrap();
            if matches!(keep, Keep::Rows { .. }) {
                let rows = t.shape()[usize::from(t.shape().len() == 4)];
                vals.truncate(vals.len() / rows * (s.consumed * rows / state.cap));
            }
            all.push((key, vals));
        }
    }
    if let Some(head) = &s.state.head {
        all.push((
            (0, "carry"),
            block_on(req.readback(&head.carry))
                .unwrap()
                .to_f32()
                .unwrap(),
        ));
    }
    all
}

/// `s` keeps what a session that read its tokens at once does.
fn assert_as_if_read_once<'r>(
    model: &'static Lm,
    req: &mut Request<'r>,
    s: &Session<'r>,
    what: &str,
) {
    let mut read = s.history.clone();
    read.truncate_preserving_media(s.consumed).unwrap();
    let mut fresh = req.session("m");
    let head = if s.state.head.is_some() {
        DraftPolicy::Force(1)
    } else {
        DraftPolicy::Off
    };
    say(model, req, &mut fresh, Prompt(read), 0, head).unwrap();
    let (got, want) = (kept(req, s), kept(req, &fresh));
    assert!(
        !want.is_empty() && got.len() == want.len(),
        "{what}: {} of {}",
        got.len(),
        want.len()
    );
    for ((key, got), (_, want)) in got.iter().zip(&want) {
        assert_eq!(got.len(), want.len(), "{what}: {key:?}");
        let off = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            off < 1e-2,
            "{what}: {key:?} is off by {off} after {} tokens",
            s.consumed
        );
    }
}

#[test]
fn a_rejected_draft_leaves_nothing_behind() {
    everywhere(|host, model| {
        with_request(host, |req| {
            let (mut drafted, mut kept_drafts) = (0, 0);
            // Prompts that end at every place of a pool's group.
            for len in 5..5 + POOL as u32 {
                let prompt: Vec<u32> = (0..len).map(|i| 2 + (i * 5) % 29).collect();
                let mut plain = req.session("m");
                let want = say(model, req, &mut plain, &prompt, 13, DraftPolicy::Off)
                    .unwrap()
                    .tokens;
                assert_as_if_read_once(model, req, &plain, "undrafted");

                for policy in [
                    DraftPolicy::Force(1),
                    DraftPolicy::Force(3),
                    DraftPolicy::Auto,
                ] {
                    let mut s = req.session("m");
                    let got = say(model, req, &mut s, &prompt, 13, policy).unwrap();
                    assert_eq!(got.tokens, want, "{policy:?} after {len}");
                    drafted += got.usage.drafted;
                    kept_drafts += got.usage.accepted;
                    assert_as_if_read_once(model, req, &s, "drafted");
                }
                // One right and two wrong in each round, with the head reading along.
                let wrong = |i: usize| (want.get(i).unwrap_or(&2) + 1) % 29 + 2;
                let rounds = (1..want.len())
                    .step_by(2)
                    .map(|i| vec![want[i], wrong(i + 1), wrong(i + 2)])
                    .collect();
                let mut s = req.session("m").with_diagnostic_draft_rounds(rounds);
                let got = say(model, req, &mut s, &prompt, 13, DraftPolicy::Force(3)).unwrap();
                assert_eq!(got.tokens, want);
                assert!(0 < got.usage.accepted && got.usage.accepted < got.usage.drafted);
                assert_as_if_read_once(model, req, &s, "partly right drafts");
            }
            assert!(0 < kept_drafts && kept_drafts < drafted);
        });
    });
}

/// A masked prompt is attended to 512 rows at a time.
#[test]
fn a_prompt_of_more_rows_than_a_mask_is_copied_in_is_read_right() {
    everywhere(|host, model| {
        with_request(host, |req| {
            let words: Vec<u32> = (0..700).map(|i| 2 + (i * 5) % 29).collect();
            let mut s = req.session("m");
            for read in [300, 700] {
                say(model, req, &mut s, &words[..read], 0, DraftPolicy::Force(1)).unwrap();
            }
            assert_as_if_read_once(model, req, &s, "300 rows and 400, against 700");
        });
    });
}

#[test]
fn a_held_answer_is_drafted_to_the_same_words() {
    let (schema, calls) = forms();
    let free = Penalties::default();
    let scarce = Penalties {
        presence: 2.0,
        frequency: 2.0,
        ..free
    };
    everywhere(|host, model| {
        with_request(host, |req| {
            let (mut drafted, mut kept_drafts) = (0, 0);
            for lead in [&[2, 9, 4][..], &[15, 10, 7, 6, 22], &[30]] {
                let mut said = Vec::new();
                // An object, and a call after words. Each begins where the script does.
                for (word, grammar, calls, penalties) in [
                    ("{", Some(schema.clone()), None, free),
                    ("so", None, Some(calls.clone()), free),
                    ("{", Some(schema.clone()), None, scarce),
                ] {
                    let prompt = before(word, lead, calls);
                    let greedy = |draft| GenerateOptions {
                        max_tokens: 60,
                        draft,
                        penalties,
                        grammar: grammar.clone(),
                        ..GenerateOptions::default()
                    };
                    let mut plain = req.session("m");
                    let want =
                        answer(model, req, &mut plain, &prompt, &greedy(DraftPolicy::Off)).unwrap();
                    said.push(want.tokens.clone());
                    assert!(
                        want.stop == StopReason::Eos || penalties == scarce,
                        "{:?}",
                        want.text
                    );
                    match &want.parts[..] {
                        _ if penalties == scarce => {}
                        [Part::Text(text)] if grammar.is_some() => {
                            assert!(text.contains("tags"), "{text}")
                        }
                        [Part::Text(_), Part::ToolCall { name, .. }] if grammar.is_none() => {
                            assert_eq!(name, "look")
                        }
                        parts => panic!("{parts:?}"),
                    }

                    for policy in [
                        DraftPolicy::Force(1),
                        DraftPolicy::Force(3),
                        DraftPolicy::Auto,
                    ] {
                        let mut s = req.session("m");
                        let got = answer(model, req, &mut s, &prompt, &greedy(policy)).unwrap();
                        assert_eq!(
                            (&got.tokens, &got.parts, &got.stop),
                            (&want.tokens, &want.parts, &want.stop),
                            "{policy:?}"
                        );
                        drafted += got.usage.drafted;
                        kept_drafts += got.usage.accepted;
                        assert_as_if_read_once(model, req, &s, "held and drafted");
                    }
                    // One right in each round, then an end that comes too early or a word that isn't the model's.
                    let rounds = (1..want.tokens.len())
                        .step_by(2)
                        .map(|i| {
                            vec![
                                want.tokens[i],
                                if i % 4 == 1 { 1 } else { want.tokens[i] },
                                2,
                            ]
                        })
                        .collect();
                    let mut s = req.session("m").with_diagnostic_draft_rounds(rounds);
                    let got = answer(model, req, &mut s, &prompt, &greedy(DraftPolicy::Force(3)))
                        .unwrap();
                    assert_eq!(got.tokens, want.tokens);
                    assert!(0 < got.usage.accepted && got.usage.accepted < got.usage.drafted);
                    assert_as_if_read_once(model, req, &s, "held, with partly right drafts");

                    // `generate` refuses an answer that doesn't fit, or ends partway.
                    for seed in 0..4 {
                        let sampling = Sampling::Sample {
                            temperature: 1.0,
                            top_k: 0,
                            top_p: 1.0,
                            min_p: 0.0,
                            seed,
                        };
                        let mut s = req.session("m");
                        let opts = GenerateOptions {
                            sampling,
                            ..greedy(DraftPolicy::Force(3))
                        };
                        answer(model, req, &mut s, &prompt, &opts).unwrap();
                        assert_as_if_read_once(model, req, &s, "held and sampled");
                    }
                }
                assert_ne!(said[0], said[2], "the penalties count");
            }
            assert!(
                0 < kept_drafts && kept_drafts < drafted,
                "{kept_drafts} of {drafted}"
            );
        });
    });
}

#[test]
fn forks_of_one_prefix_go_their_own_ways() {
    everywhere(|host, model| {
        with_request(host, |req| {
            let start = [2, 9, 4, 11, 6, 13, 8];
            let mut trunk = req.session("m");
            say(model, req, &mut trunk, &start, 0, DraftPolicy::Force(2)).unwrap();
            let before = kept(req, &trunk);
            let mut forks = [trunk.fork().unwrap(), trunk.fork().unwrap()];
            // Turn about, so each writes past the same end while the other holds it.
            let mut texts = [
                [&start[..], &[15, 16]].concat(),
                [&start[..], &[21, 22, 23]].concat(),
            ];
            for turn in 0..3 {
                for (s, ids) in forks.iter_mut().zip(&mut texts) {
                    let got = say(model, req, s, &*ids, 5, DraftPolicy::Force(2)).unwrap();
                    let mut fresh = req.session("m");
                    let want = say(model, req, &mut fresh, &*ids, 5, DraftPolicy::Off).unwrap();
                    assert_eq!(got.tokens, want.tokens);
                    ids.extend(got.tokens);
                    ids.push(24 + turn);
                }
                forks
                    .iter()
                    .for_each(|s| assert_as_if_read_once(model, req, s, "a fork"));
            }
            assert!(
                kept(req, &trunk) == before,
                "the session they came from is as it was"
            );
        });
    });
}

#[test]
fn a_saved_prompt_goes_on_drafted_or_not() {
    use DraftPolicy::{Auto, Off};
    everywhere(|host, model| {
        for (n, (first, second)) in [(Off, Auto), (Auto, Off), (Auto, Auto)]
            .into_iter()
            .enumerate()
        {
            with_request(host, |req| {
                let mut ids = vec![2 + n as u32, 9, 4, 11, 6, 13, 8, 15, 10];
                let policies = [first, second, second, Auto];
                for (turn, policy) in policies.into_iter().enumerate() {
                    let mut plain = req.session("m");
                    let want = say(model, req, &mut plain, &ids, 6, Off).unwrap();
                    // Two answers to the same saved prompt.
                    for _ in 0..2 {
                        let mut s = req.session("m").reusable();
                        let got = say(model, req, &mut s, &ids, 6, policy).unwrap();
                        assert_eq!(got.tokens, want.tokens, "{policy:?} at turn {turn}");
                        assert_eq!(got.usage.drafted > 0, policy == Auto, "at turn {turn}");
                        // A short prompt is read again for the head's sake, if that didn't read it.
                        let known = turn > 0 && (policy == Off || policies[turn - 1] == Auto);
                        assert_eq!(got.usage.cached > 0, known, "{policies:?} at turn {turn}");
                        assert_as_if_read_once(model, req, &s, "after a saved prompt");
                    }
                    ids.extend(want.tokens);
                    ids.push(20 + turn as u32);
                }
            });
        }
    });
}

/// On a card with room for the model but not for the draft head beside it, the head is never loaded,
/// and no weight leaves or is loaded twice. Once there is room, `auto` drafts.
#[test]
fn a_draft_head_without_room_pushes_no_weights_out() {
    let (store, names) = weights();
    for weight in ["heavy", "heavy_head"] {
        store.insert_f32("m", weight, [HEAVY], &vec![0.0; HEAVY]).unwrap();
    }
    let ask = |session: &mut AuthorSession, limit: Option<u64>, prompt: &[u32], policy| {
        session.backend_mut().config_mut().oom_limit_bytes = limit;
        let mut host = host_of(session, &store, &names);
        let mut prompt = Tokens::from_ids(prompt);
        prompt.turn_boundaries = vec![2];
        let answer = with_request(&mut host, |req| {
            let mut s = req.session("m").reusable();
            say(&BOTH_HEAVY, req, &mut s, Prompt(prompt), 12, policy).unwrap()
        });
        let said = executor_api::Frame { adjustments: host.take_warnings().into(), ..Default::default() };
        (answer, said.adjustment_rows().collect::<Result<Vec<_>, _>>().unwrap().len())
    };
    const FORCED: DraftPolicy = DraftPolicy::Force(2);
    let (short, long) = ([2, 9, 4], [2, 9, 4, 11, 6, 13, 8, 15, 10, 17, 12]);
    for engine in engines() {
        let mut session = session_with(Arc::clone(&engine), &store);
        let (drafted, _) = ask(&mut session, None, &long, DraftPolicy::Auto);
        assert!(drafted.usage.drafted > 0);
        // What one of them needs.
        let one = session.peak_plan_vram_bytes() + HEAVY_BYTES / 4;

        for policies in [[(DraftPolicy::Auto, 0), (FORCED, 1)], [(FORCED, 1), (DraftPolicy::Auto, 0)]] {
            let mut session = session_with(Arc::clone(&engine), &store);
            for (turn, prompt) in [&short[..], &long, &short, &long].into_iter().enumerate() {
                let (plain, _) = ask(&mut session, Some(one), prompt, DraftPolicy::Off);
                for (policy, warned) in policies {
                    let (got, warnings) = ask(&mut session, Some(one), prompt, policy);
                    assert_eq!((&got.tokens, got.usage.drafted), (&plain.tokens, 0), "{policy:?}");
                    assert_eq!(warnings, warned, "{policy:?}");
                    if turn > 0 {
                        assert!(got.usage.cached >= 2, "{policy:?} reads the prompt from its start again");
                    }
                    let stats = session.stats();
                    assert_eq!(stats.pinned_weights_evicted_total, 0, "{policy:?}");
                    assert!(stats.pinned_bytes_uploaded_total < 2 * HEAVY_BYTES, "{policy:?}");
                }
            }
            for (policy, _) in policies {
                let (got, warnings) = ask(&mut session, None, &long, policy);
                assert_eq!((&got.tokens, warnings), (&drafted.tokens, 0));
                assert!(got.usage.drafted > 0, "there is room now");
            }
        }
    }
}

/// An answer of twelve words by [`STACKED`] under a limit, whether any were drafted, and how many warnings came with it.
fn stacked() -> (Arc<CheckpointWeightStore>, impl Fn(&mut AuthorSession, Option<u64>, DraftPolicy) -> (Vec<u32>, bool, usize)) {
    let (store, names) = weights();
    let layers = (0..LAYERS).map(|i| format!("layers.{i}.heavy"));
    for weight in layers.chain(["heavy_layer".to_owned()]) {
        store.insert_f32("m", &weight, [LAYER], &vec![0.0; LAYER]).unwrap();
    }
    let ask = {
        let store = Arc::clone(&store);
        move |session: &mut AuthorSession, limit, policy| {
            session.backend_mut().config_mut().oom_limit_bytes = limit;
            let mut host = host_of(session, &store, &names);
            let answer = with_request(&mut host, |req| {
                let mut s = req.session("m");
                say(&STACKED, req, &mut s, [2, 9, 4, 11, 6, 13, 8, 15, 10, 17, 12], 12, policy).unwrap()
            });
            (answer.tokens, answer.usage.drafted > 0, host.take_warnings().len())
        }
    };
    (store, ask)
}

/// Fails if an answer changes where its largest plan finds no room, or if each word tries that plan again.
#[test]
fn only_the_first_word_tries_a_plan_that_finds_no_room() {
    let (store, ask) = stacked();
    for engine in engines() {
        // On a card a step tries again after something idle has left it.
        let most = if engine.is_cuda() { 4 } else { 2 };
        let mut session = session_with(engine, &store);
        let (said, ..) = ask(&mut session, None, DraftPolicy::Off);
        let every_layer = session.peak_plan_vram_bytes() - LAYER_BYTES;
        session.backend_mut().inject_oom_above = Some((every_layer, 99, crate::Memory::Gpu));
        assert_eq!(ask(&mut session, Some(1 << 30), DraftPolicy::Off).0, said);
        // Once for the prompt, which is a step of its own.
        let tried = 99 - session.backend_mut().inject_oom_above.unwrap().1;
        assert!((2..=most).contains(&tried), "{tried} tries");
    }
}

/// Only the last step of a prompt reads the output matrix. Once the one before pushed that out for blocks of its own, and the last
/// one those for the matrix: 1.3 GB for each question to a 27B at 15 GiB. Fails if a question loads anything again.
///
/// A long prompt's earlier pieces have no use for that room: each would copy the blocks in that it could have kept. Fails if they
/// copy more than where the matrix isn't loaded yet.
#[test]
fn a_question_pushes_nothing_out_that_its_answer_reads() {
    let (store, names) = weights();
    let layers = (0..LAYERS).map(|i| format!("layers.{i}.heavy"));
    for weight in layers.chain(OUT_PARTS.map(str::to_owned)).chain(EYE_PARTS.map(str::to_owned)) {
        store.insert_f32("m", &weight, [LAYER], &vec![0.0; LAYER]).unwrap();
    }
    let ask = |session: &mut AuthorSession, limit, prompt: &dyn Fn(&SessionRequestHost<'_>) -> Tokens| {
        session.backend_mut().config_mut().oom_limit_bytes = limit;
        let moved = |session: &AuthorSession| {
            let stats = session.stats();
            [stats.pinned_bytes_uploaded_total, stats.streamed_bytes_h2d_total]
        };
        let before = moved(session);
        let mut host = host_of(session, &store, &names);
        let prompt = prompt(&host);
        let said = with_request(&mut host, |req| {
            let mut s = in_pieces(req, 8);
            say(&TOPPED, req, &mut s, Prompt(prompt), 6, DraftPolicy::Off).unwrap()
        });
        drop(host);
        let [loaded, copied] = moved(session);
        (said.tokens, loaded - before[0], copied - before[1])
    };
    let answer = |session: &mut AuthorSession, limit, ids: &[u32]| ask(session, limit, &|_| Tokens::from_ids(ids));
    let questions: Vec<_> = (2..6).map(|first| [first, 9, 4, 11, 6, 13, 8, 15, 10, 17, 12]).collect();
    let mut whole = session_with(Engine::cpu(SmArch::Sm120), &store);
    let want: Vec<_> = questions.iter().map(|ids| answer(&mut whole, None, ids).0).collect();
    let long = words(43);
    for engine in engines() {
        let mut session = session_with(Arc::clone(&engine), &store);
        let first = [7, 9, 4, 11, 6, 13, 8, 15, 10, 17, 12];
        // What a card holds that isn't counted one by one, such as whole pages, is more than a few of these blocks.
        const LIMIT: u64 = 1 << 30;
        answer(&mut session, Some(LIMIT), &first);
        let beside = LIMIT - session.backend().room_for_model().unwrap();
        let limit = Some(whole.peak_plan_vram_bytes() - 2 * LAYER_BYTES + beside);
        answer(&mut session, limit, &first);
        for (ids, want) in questions.iter().zip(&want) {
            let (said, loaded, _) = answer(&mut session, limit, ids);
            assert_eq!(&said, want);
            assert!(session.stats().streamed_bytes_h2d_last_run > 0, "all blocks have room");
            assert_eq!(loaded, 0, "{} blocks", loaded as f64 / LAYER_BYTES as f64);
        }
        // What encoded a new picture leaves for the blocks before the answer comes.
        let (_, _, copied) = answer(&mut session, limit, &words(9));
        for shade in [3, 5] {
            let about = |host: &SessionRequestHost<'_>| about_a_picture(host, shade);
            let (said, _, with_picture) = ask(&mut session, limit, &about);
            assert_eq!(said, ask(&mut whole, None, &about).0);
            let blocks = [with_picture, copied].map(|bytes| bytes / LAYER_BYTES);
            assert!(with_picture <= copied, "{blocks:?} blocks copied with a picture and without");
        }
        let (said, _, copied) = answer(&mut session, limit, &long);
        if engine.is_cuda() {
            let page_locked = || varena::global_pinned_host_budget().used_bytes();
            let before = page_locked();
            session.backend_mut().drain_for_another_try();
            assert!(before > 0 && page_locked() == before, "{before} bytes to copy through, then {}", page_locked());
        }
        let first = answer(&mut session_with(engine, &store), limit, &long);
        assert_eq!(said, first.0);
        assert!(copied <= first.2, "{} blocks copied, {} at first", copied / LAYER_BYTES, first.2 / LAYER_BYTES);
    }
}

/// Once blocks took all the room, the draft head never got any, and answers went on undrafted. But where all blocks stay
/// without it none leaves for it, also if the answer was to be drafted: copying one for each step costs far more.
#[test]
fn a_draft_head_keeps_its_room_where_that_pays() {
    let (store, ask) = stacked();
    for engine in engines() {
        let mut session = session_with(Arc::clone(&engine), &store);
        let (said, drafted, _) = ask(&mut session, None, DraftPolicy::Auto);
        assert!(drafted);
        // With room for what a chat keeps, but not for the head.
        const LIMIT: u64 = 1 << 30;
        session.backend_mut().config_mut().oom_limit_bytes = Some(LIMIT);
        // What a card holds that isn't counted one by one, such as whole pages, is more than a few of these blocks.
        let beside = LIMIT - session.backend().room_for_model().unwrap();
        let all_blocks = session.peak_plan_vram_bytes() + LAYER_BYTES / 4 + beside;
        for (policy, warnings) in [(DraftPolicy::Auto, 0), (DraftPolicy::Force(2), 1), (DraftPolicy::Force(2), 1)] {
            let before = session.stats().streamed_bytes_h2d_total;
            assert_eq!(ask(&mut session, Some(all_blocks), policy), (said.clone(), false, warnings), "{policy:?}");
            assert_eq!(session.stats().streamed_bytes_h2d_total, before, "every block stays");
        }
        // Most blocks are copied in anyway.
        for _ in 0..2 {
            let few_blocks = all_blocks - 4 * LAYER_BYTES;
            assert_eq!(ask(&mut session, Some(few_blocks), DraftPolicy::Auto), (said.clone(), true, 0));
        }
        assert_eq!(ask(&mut session, None, DraftPolicy::Auto), (said.clone(), true, 0));

        // The rest needs a card for each of several sessions.
        if engine.is_cuda() {
            continue;
        }
        // It gets its room at the same limit whether its weights are on the card or not.
        let least = |loaded: bool| {
            let mut limits = (0..40).map(|n| all_blocks + n * LAYER_BYTES / 8);
            limits.find(|&limit| {
                let mut session = session_with(Arc::clone(&engine), &store);
                assert!(!loaded || ask(&mut session, None, DraftPolicy::Auto).1);
                ask(&mut session, Some(limit), DraftPolicy::Auto).1
            })
        };
        let [loaded, not] = [true, false].map(|loaded| least(loaded).unwrap());
        assert!(all_blocks < loaded && loaded == not, "{all_blocks} {loaded} {not}");

        // Where not even the largest plan keeps them all, blocks are copied without the head too.
        let few_blocks = all_blocks - 4 * LAYER_BYTES;
        let budget = HardwareBudget { usable_vram_bytes: few_blocks, ..BUDGET };
        let mut session = session_within(Arc::clone(&engine), &store, budget);
        session.backend_mut().uncounted = 1;
        for _ in 0..2 {
            let limit = Some(few_blocks + LAYER_BYTES / 8);
            assert_eq!(ask(&mut session, limit, DraftPolicy::Auto), (said.clone(), true, 0));
        }
    }
}

/// A step finds no memory, or the state doesn't when it grows. Fails if that ends the answer, or if the layers are streamed
/// from there to its end.
#[test]
fn experts_come_back_within_an_answer() {
    let (store, names) = weights();
    insert_mixture(&store, "m");
    let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
    session.card_to_fit = Some(2 << 30);
    let prompt = with_request(&mut host_of(&mut session, &store, &names), |req| nearly_full(&MIXED, req));
    let mut ask = |refused, fault| {
        session.backend_mut().inject_oom_above = Some((0, refused, crate::Memory::Gpu));
        let mut host = host_of(&mut session, &store, &names);
        *host.speculative_repair_fault_injector().lock().unwrap() = fault;
        let said = with_request(&mut host, |req| {
            let mut s = req.session("m");
            say(&MIXED, req, &mut s, &prompt, 13, DraftPolicy::Off).unwrap()
        });
        drop(host);
        assert!(session.expert_fit.resident, "{refused} {fault:?}");
        (said.tokens, session.expert_fit.steps)
    };
    let (want, _) = ask(0, None);
    for (refused, fault) in [(2, None), (0, Some("kv_growth_oom"))] {
        let (said, since) = ask(refused, fault);
        assert_eq!(said, want, "{fault:?}");
        assert!(since < 13, "{fault:?}: {since} steps since they came back");
    }
}

/// A prompt is read a token at a time here, as its last piece can be as short. Fails if experts come back from slots before an answer's
/// first word, or not after it.
#[test]
fn experts_come_back_from_slots_only_after_the_first_word() {
    let (store, names) = weights();
    insert_mixture(&store, "m");
    let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
    session.card_to_fit = Some(2 << 30);
    let ask = |session: &mut AuthorSession, prompt: &[u32], max_tokens| {
        with_request(&mut host_of(session, &store, &names), |req| {
            let mut s = in_pieces(req, 1);
            say(&MIXED, req, &mut s, prompt, max_tokens, DraftPolicy::Off).unwrap();
        });
        session.expert_fit.slots
    };
    assert_eq!(ask(&mut session, &[2, 9, 4], 2), None);
    assert!(session.expert_fit.resident && !session.expert_fit.layers.is_empty());
    // For no layer, so that it costs nothing to go back.
    let slots = Some(crate::exec::expert_slots::SlotLayers { layers: 0, slots: 8 });
    session.expert_fit.slots = slots;
    assert_eq!(ask(&mut session, &words(60), 0), slots, "60 steps, and it's due after 16");
    assert_eq!(ask(&mut session, &[2, 9, 4], 4), None);
}

/// An answer goes on from a saved prompt in a copy, and saves that where its own turn starts, before the rest is read in
/// another. Fails if a saved one is counted beside the copy: it can leave the card, so no expert has to.
#[test]
fn a_saved_prompt_takes_no_room_from_the_experts() {
    let (store, names) = weights();
    insert_mixture(&store, "m");
    let ask = |session: &mut AuthorSession, prompt: &[u32], turn| {
        let mut prompt = Tokens::from_ids(prompt);
        prompt.turn_boundaries = vec![turn];
        with_request(&mut host_of(session, &store, &names), |req| {
            let mut s = req.session("m").reusable();
            let said = say(&MIXED, req, &mut s, Prompt(prompt), 4, DraftPolicy::Off).unwrap();
            let state = s.state.target.values().map(|t| t.desc().byte_len().unwrap());
            (said.usage.cached, state.sum::<u64>())
        })
    };
    let (first, second) = ([2, 9, 4], [2, 9, 4, 11, 6, 13, 8]);
    for turn in [2, 5] {
        let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
        session.card_to_fit = Some(2 << 30);
        // Once with room for anything, so that all kinds of steps are counted.
        ask(&mut session, &first, 2);
        ask(&mut session, &second, turn);
        session.clear_llm_prefix_cache();
        let (_, state) = ask(&mut session, &first, 2);

        session.card_to_fit = Some(session.expert_fit.needed() + state * 3 / 2);
        let before = session.expert_fit.steps;
        assert_eq!(ask(&mut session, &second, turn).0, 2);
        let fit = &session.expert_fit;
        assert!(fit.resident && fit.steps > before, "turn at {turn}: they left {} steps ago", fit.steps);
    }
}

#[test]
fn a_step_that_fails_halfway_leaves_no_half() {
    let (schema, calls) = forms();
    let asked = [
        (Tokens::from_ids(&[2, 9, 4, 11, 6, 13]), None, 12),
        (before("{", &[2, 9, 4], None), Some(schema), 60),
        (before("so", &[2, 9, 4], Some(calls)), None, 60),
    ];
    everywhere(|host, model| {
        let fault = host.speculative_repair_fault_injector();
        for (prompt, grammar, max_tokens) in &asked {
            let free = grammar.is_none() && prompt.calls.is_none();
            let opts = |draft| GenerateOptions {
                max_tokens: *max_tokens,
                draft,
                grammar: grammar.clone(),
                ..GenerateOptions::default()
            };
            let want = with_request(host, |req| {
                let mut plain = req.session("m");
                answer(model, req, &mut plain, prompt, &opts(DraftPolicy::Off))
            });
            let want = want.unwrap().tokens;
            // The model says the first word of each round, and no end after it.
            let half_right = (1..want.len()).step_by(2).map(|i| vec![want[i], 1]);
            let half_right: Vec<_> = half_right.collect();
            for stage in [
                "step_halfway",
                "draft_propose",
                "target_verify_oom",
                "recurrent_rollback_oom",
                "draft_repair",
                "draft_propose_oom",
                "draft_repair_oom",
            ] {
                for (policy, drafts) in [
                    (DraftPolicy::Force(2), None),
                    (DraftPolicy::Auto, None),
                    (DraftPolicy::Auto, Some(&half_right)),
                    (DraftPolicy::Off, None),
                ] {
                    for rounds in 1..4 {
                        with_request(host, |req| {
                            let mut s = req.session("m");
                            if let Some(drafts) = drafts {
                                s = s.with_diagnostic_draft_rounds(drafts.clone());
                            }
                            {
                                let opts = opts(policy);
                                let mut answer = req.generate(&mut s, prompt, model, &opts);
                                for _ in 0..=rounds {
                                    answer.step_one();
                                }
                                *fault.lock().unwrap() = Some(stage);
                                while answer.step_one() {
                                    assert_rules_followed(&answer);
                                }
                                *fault.lock().unwrap() = None;
                                match block_on(answer) {
                                    Ok(got) => {
                                        assert_eq!(
                                            got.tokens,
                                            want[..got.tokens.len()],
                                            "{stage} {policy:?}"
                                        );
                                        if drafts.is_some() && stage == "recurrent_rollback_oom" {
                                            let (drafted, kept) =
                                                (got.usage.drafted, got.usage.accepted);
                                            assert_eq!(
                                                drafted,
                                                2 * kept + 2,
                                                "a round that had kept a draft is dropped"
                                            );
                                        }
                                    }
                                    // Without the draft head, an answer stops when memory runs out, and half an
                                    // object is refused with what stopped it. `Auto` goes on without the head,
                                    // `Force` if the head ran out of memory.
                                    Err(err) => {
                                        let said = err.to_string();
                                        let goes_on = policy == DraftPolicy::Auto && stage != "step_halfway"
                                            || matches!(stage, "draft_propose_oom" | "draft_repair_oom");
                                        assert!(
                                            said.contains("injected") && !goes_on,
                                            "{stage} {policy:?}: {said}"
                                        );
                                    }
                                }
                            }
                            if s.consumed > 0 {
                                assert_as_if_read_once(
                                    model,
                                    req,
                                    &s,
                                    &format!("{stage} {policy:?}"),
                                );
                            }
                            // What was said so far still stands, and the rest follows from it.
                            let said = s.tokens().to_vec();
                            let left = (prompt.len() + want.len() - said.len()) as u32;
                            if free && left > 0 {
                                let rest =
                                    say(model, req, &mut s, &said, left, DraftPolicy::Force(2))
                                        .unwrap();
                                assert_eq!(
                                    [&said[prompt.len()..], &rest.tokens].concat(),
                                    want,
                                    "{stage}"
                                );
                            }
                        });
                    }
                }
            }
        }
    });
}

/// Three words, a picture and three more words.
fn about_a_picture(host: &SessionRequestHost<'_>, shade: u8) -> Tokens {
    let rgb = (0..48 * 16 * 3)
        .map(|i| shade.wrapping_mul(i as u8))
        .collect();
    let picture = host
        .artifact_store()
        .lock()
        .unwrap()
        .register_image_rgb8(48, 16, rgb)
        .unwrap();
    let media = Media::Image(picture);
    let facts = SlotFacts::new("m", serde_json::json!({}));
    let layout = picture_layout(&facts, &media_to_info(&media)).unwrap();
    let span = MediaSpan {
        media_index: 0,
        media,
        start: 3,
        len: 3,
        digest: [shade; 32],
    };
    let mut kinds = vec![TokenKind::Text; 9];
    kinds[3..6].fill(TokenKind::Vision);
    Tokens::from_parts(
        vec![2, 9, 4, 11, 11, 11, 6, 13, 8],
        vec![span],
        kinds,
        (0..9).collect(),
        Vec::new(),
        Some("m".into()),
        None,
        None,
        String::new(),
        String::new(),
        0,
    )
    .with_media_mrope(vec![layout], None, 9)
}

#[test]
fn an_answer_about_a_picture_is_drafted() {
    // Fewer rounds than `Auto` needs to stop, as this head guesses nothing right.
    const WORDS: u32 = 5;
    everywhere(|host, model| {
        let about = [3, 5].map(|shade| about_a_picture(host, shade));
        let [one, other] = with_request(host, |req| {
            about.map(|prompt| {
                let mut plain = req.session("m");
                let want = say(
                    model,
                    req,
                    &mut plain,
                    Prompt(prompt.clone()),
                    WORDS,
                    DraftPolicy::Off,
                );
                let mut s = req.session("m");
                let got = say(model, req, &mut s, Prompt(prompt), WORDS, DraftPolicy::Auto).unwrap();
                assert_eq!(got.tokens, want.unwrap().tokens);
                assert!(got.usage.drafted > 0);
                assert_as_if_read_once(model, req, &s, "about a picture");
                let head = &s.state.head.as_ref().unwrap().state.kept;
                let rows = block_on(req.readback(&head[&(0, "qsa_keys")].1)).unwrap();
                rows.to_f32().unwrap()
            })
        });
        assert_eq!(one[..3 * D], other[..3 * D], "the words before the picture");
        assert_ne!(
            one[3 * D..6 * D],
            other[3 * D..6 * D],
            "the head sees the picture too"
        );
    });
}

/// A saved picture that the draft head hasn't seen is no reason to read it again.
#[test]
fn a_saved_picture_is_not_read_again_to_draft() {
    use DraftPolicy::{Auto, Off};
    everywhere(|host, model| {
        for (shade, first) in [(3, Off), (5, Auto)] {
            let mut about = about_a_picture(host, shade);
            about.turn_boundaries = vec![7];
            with_request(host, |req| {
                let [one, two] = [first, Auto].map(|policy| {
                    let mut s = req.session("m").reusable();
                    say(model, req, &mut s, Prompt(about.clone()), 6, policy).unwrap()
                });
                assert_eq!(one.tokens, two.tokens);
                assert!(two.usage.cached >= 7, "after {first:?}");
                assert_eq!(two.usage.drafted > 0, first == Auto);
            });
        }
    });
}

#[test]
fn state_of_ones_own_cannot_take_the_names_of_attends_rows() {
    static TAKEN: Lm = Lm {
        forward: |o, t, p, kv| {
            let x = t.embed(o, "token_embd", 1.0)?;
            out(o, kv.rows(o, 0, "k", x)?.all, p, "lm_head")
        },
        media: None,
        draft: None,
        chat_dialect: None,
    };
    everywhere(|host, _| {
        with_request(host, |req| {
            let mut s = req.session("m");
            let refused = say(&TAKEN, req, &mut s, [2, 9], 1, DraftPolicy::Off).unwrap_err();
            assert!(refused.to_string().contains("`attend`"), "{refused}");
        });
    });
}

/// A session that reads its prompts `piece` tokens at a time.
fn in_pieces<'r>(req: &mut Request<'r>, piece: usize) -> Session<'r> {
    let mut s = req.session("m");
    s.piece = piece;
    s
}

fn words(n: u32) -> Vec<u32> {
    (0..n).map(|i| 2 + (i * 5) % 29).collect()
}

#[test]
fn a_prompt_read_in_pieces_is_the_prompt_read_at_once() {
    use DraftPolicy::{Auto, Force, Off};
    everywhere(|host, model| {
        for prompt in [Tokens::from_ids(&words(23)), about_a_picture(host, 3)] {
            with_request(host, |req| {
                let ask = |req: &mut Request<'_>, piece, draft| {
                    let what = format!("{draft:?} in pieces of {piece}");
                    let mut s = in_pieces(req, piece);
                    let got = say(model, req, &mut s, Prompt(prompt.clone()), 9, draft).unwrap();
                    assert_eq!(got.usage.drafted > 0, draft != Off, "{what}");
                    assert_as_if_read_once(model, req, &s, &what);
                    got.tokens
                };
                let want = ask(req, PROMPT_PIECE, Off);
                for piece in 1..prompt.len() {
                    for draft in [Off, Force(2), Auto] {
                        assert_eq!(ask(req, piece, draft), want, "{draft:?}, {piece} at a time");
                    }
                }
            });
        }
        #[cfg(feature = "cuda")]
        if host.is_cuda_host() && std::ptr::eq(model, &NO_ROWS) {
            assert!(host.session().backend().stats().cuda_graph_replays > 0);
        }
    });
}

#[test]
fn a_piece_ends_at_its_multiples_and_never_inside_a_picture() {
    let mut pictures = ArtifactStore::new();
    let mut picture = |start, len| MediaSpan {
        media_index: 0,
        media: Media::Image(pictures.register_image_rgb8(1, 1, vec![0; 3]).unwrap()),
        start,
        len,
        digest: [0; 32],
    };
    let ends = |prompt: &Tokens, start: usize, end: usize| {
        let next = |&at: &usize| (at < end).then(|| piece_end(prompt, at, end, 8));
        std::iter::successors(Some(start), next)
            .skip(1)
            .collect::<Vec<_>>()
    };
    let mut prompt = Tokens::from_ids(&[2; 40]);
    assert_eq!(ends(&prompt, 0, 8), [8]);
    assert_eq!(ends(&prompt, 0, 21), [8, 16, 21]);
    assert_eq!(ends(&prompt, 5, 21), [8, 16, 21], "after a saved prefix");
    assert_eq!(ends(&prompt, 13, 21), [21], "a short rest is read at once");
    // One across a cut, one longer than a piece, and one right after it.
    prompt.media_spans = vec![picture(6, 4), picture(18, 10), picture(28, 5)];
    assert_eq!(ends(&prompt, 0, 40), [6, 10, 16, 18, 28, 33, 40]);
}

#[test]
fn a_long_prompt_has_few_shapes_and_grows_its_state_once() {
    everywhere(|host, model| {
        with_request(host, |req| {
            let mut s = in_pieces(req, 64);
            say(model, req, &mut s, words(600), 0, DraftPolicy::Off).unwrap();
            let shapes = s.recorded_buckets.keys().map(|k| (k.seq_len, k.kv_cap));
            let shapes = shapes.collect::<std::collections::BTreeSet<_>>();
            assert_eq!(
                shapes.into_iter().collect::<Vec<_>>(),
                [(24, 768), (64, 768)]
            );
        });
        assert_eq!(host.llm_stats().kv_grows, 0);
    });
}

/// A model that attends without a mask, and keeps an average.
static UNMASKED: Lm = Lm {
    forward: |o, t, p, kv| {
        let x = o.cast(t.embed(o, "token_embd", 1.0)?, DType::F32)?;
        let n = o.shape(x)?.iter().product::<usize>() / D;
        let x = o.reshape(x, [n, D])?;
        let x = o.add(x, average(o, x, kv)?)?;
        let q = o.reshape(o.cast(x, DType::Bf16)?, [1, n, 1, D])?;
        let attn = Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, D)
        };
        let y = kv.attend(o, 0, Cache::Full, q, Some((q, q)), &attn)?;
        out(
            o,
            o.reshape(o.cast(y, DType::F32)?, [1, n, D])?,
            p,
            "lm_head",
        )
    },
    media: None,
    draft: None,
    chat_dialect: None,
};

#[test]
fn the_plans_built_ahead_are_those_of_the_next_piece() {
    everywhere(|host, _| {
        with_request(host, |req| {
            let mut prompt = Tokens::from_ids(&words(300));
            prompt.turn_boundaries = vec![100];
            let mut s = in_pieces(req, 64).reusable();
            ASKED.take();
            say(&UNMASKED, req, &mut s, Prompt(prompt), 0, DraftPolicy::Off).unwrap();
            // It ends at 64, 100, 128, 192, 256 and 300.
            let asked = ASKED.take();
            assert_eq!(asked.len(), 6);
            for (n, two) in asked.windows(2).enumerate() {
                let ([_, ahead], [own, _]) = (&two[0], &two[1]);
                assert!(
                    !own.is_empty() && ahead == own,
                    "piece {n}: {ahead:?}, then {own:?}"
                );
            }
            assert!(asked[5][1].is_empty());
        });
    });
}

/// [`COPIED`]'s block, for a text encoder.
static TAPPED: Lm = Lm {
    forward: |o, t, p, kv| {
        let x = t.embed(o, "token_embd", 1.0)?;
        let x = o.tap_layer("result_pre_norm", None, block(o, x, p, kv, copied, true)?);
        out(o, x, p, "lm_head")
    },
    media: None,
    draft: None,
    chat_dialect: None,
};

/// An encoder merges no steps (`cr-699`). A chat isn't taken for one: not its first prompt, read whole or in pieces, nor a
/// word, drafted or not.
#[test]
fn only_an_encoder_reads_a_text_once() {
    everywhere(|host, model| {
        with_request(host, |req| {
            for (piece, draft) in [(64, DraftPolicy::Off), (3, DraftPolicy::Off), (3, DraftPolicy::Auto)] {
                READ_ONCE.take();
                let mut s = in_pieces(req, piece);
                for prompt in [words(9), words(23)] {
                    say(model, req, &mut s, &prompt, 4, draft).unwrap();
                }
                let chat = READ_ONCE.take();
                assert!(!chat.is_empty() && !chat.contains(&true), "{chat:?}");
            }
            let text = SCRIPT[..9].join(" ");
            let spec = TextEncode::raw(&TAPPED, &text).with_taps(crate::author::text::Taps::single(Tap::PreFinalNorm));
            block_on(req.encode_text("m", &spec)).unwrap();
            assert_eq!(READ_ONCE.take(), [true]);
        });
    });
}

#[test]
fn a_prompt_read_in_pieces_is_saved_where_a_turn_starts() {
    everywhere(|host, model| {
        for (n, draft) in [DraftPolicy::Off, DraftPolicy::Auto]
            .into_iter()
            .enumerate()
        {
            for piece in 1..6 {
                with_request(host, |req| {
                    let mut ids = [&[2 + n as u32, 20 + piece as u32], &words(9)[..]].concat();
                    let mut saved = 0;
                    for turn in 0..3 {
                        let mut prompt = Tokens::from_ids(&ids);
                        let start = ids.len() - 2;
                        prompt.turn_boundaries = vec![start];
                        let mut plain = req.session("m");
                        let want = say(model, req, &mut plain, &ids, 6, DraftPolicy::Off).unwrap();
                        let mut s = in_pieces(req, piece).reusable();
                        let got = say(model, req, &mut s, Prompt(prompt), 6, draft).unwrap();
                        let what = format!("{draft:?} in pieces of {piece}, turn {turn}");
                        assert_eq!(got.tokens, want.tokens, "{what}");
                        assert_eq!(got.usage.cached as usize, saved, "{what}");
                        assert_as_if_read_once(model, req, &s, &what);
                        // The next turn is another one from here on.
                        ids.truncate(start);
                        ids.extend([25 + turn, 7, 3, 12, 19, 5, 14]);
                        saved = start;
                    }
                });
            }
        }
    });
}

#[test]
fn a_prompt_that_ends_halfway_leaves_the_session_as_it_was() {
    for draft in [DraftPolicy::Off, DraftPolicy::Force(2)] {
        for cancels in [true, false] {
            everywhere(|host, model| {
                let fault = host.speculative_repair_fault_injector();
                with_request(host, |req| {
                    let mut s = in_pieces(req, 4);
                    say(model, req, &mut s, words(3), 0, draft).unwrap();
                    let before = kept(req, &s);
                    // Cancelled during the first piece, or failed during a later one.
                    let (stop, mut shapes) = (req.cancel_token(), 0);
                    AT_NEW_SHAPE.set(Box::new(move || {
                        shapes += 1;
                        match cancels {
                            true => stop.cancel(),
                            false if shapes == 3 => *fault.lock().unwrap() = Some("step_halfway"),
                            false => {}
                        }
                    }));
                    let got = say(model, req, &mut s, words(18), 5, draft);
                    AT_NEW_SHAPE.set(Box::new(|| ()));
                    let cancelled = matches!(got, Err(AuthorError::Cancelled));
                    assert!(got.is_err() && cancelled == cancels, "{got:?}");
                    assert_eq!((s.consumed, s.tokens()), (3, &words(3)[..]));
                    if !cancels {
                        assert!(kept(req, &s) == before);
                        let got = say(model, req, &mut s, words(18), 5, draft).unwrap();
                        let mut fresh = req.session("m");
                        let want = say(model, req, &mut fresh, words(18), 5, DraftPolicy::Off);
                        assert_eq!(got.tokens, want.unwrap().tokens);
                    }
                });
            });
        }
    }
}

#[test]
fn a_step_on_a_gpu_has_no_second_room_for_what_it_keeps() {
    everywhere(|host, model| {
        let mut sizes = |cap: usize| {
            let mut s = Session::new("m", 0, 0);
            let step = Step {
                ids: &[2],
                positions: &[0],
                out_rows: &[0],
                logits: true,
                ..Step::default()
            };
            let step = record_step(host, &mut s, model, &step, cap, true, true).unwrap();
            let kept = step.kept.iter().map(|k| k.with_room(cap).byte_len().unwrap());
            let ladder =
                compile_plan_ladder_prepared(&step.graph, ExecTarget::Sm120, &BUDGET, |_, _| Ok(0))
                    .unwrap();
            let plan = ladder.primary().unwrap();
            plan.verify(&step.graph).unwrap();
            (kept.sum::<u64>(), plan.arena.total_arena_bytes)
        };
        let ((few, small), (many, large)) = (sizes(256), sizes(8192));
        // A model writes its own rows out (`Kv::rows`) and pads them. Nothing else grows.
        let own = 2 * (8192 - 256) * (D * 4) as u64;
        assert!(own < many - few);
        assert!(large - small <= own, "{small} {large}, of {few} {many}");
    });
}

/// As a picture's references are read: a pass makes keys, and every step reads them all, each in a block of its own. Outside of
/// blocks they'd be copied into the plan. Only a card runs this.
#[test]
fn large_keys_are_held_once_and_read_where_they_lie() {
    const ROWS: usize = 5 << 16;
    const LAYERS: usize = 8;
    const NEW: usize = 1024;
    /// Small whole numbers, so that every sum is exact.
    fn row(at: usize) -> f32 {
        (at % 97) as f32
    }
    fn keys_of<'r>(req: &mut Request<'r>, times: f32) -> AuthorResult<Vec<Tensor<'r>>> {
        let x: Vec<f32> = (0..ROWS * D).map(|at| times * row(at)).collect();
        let x = block_on(req.import(HostTensor::from_f32(&x, [ROWS, D])?))?;
        let mut keys = block_on(req.compute_many(&x, |o, x| {
            let (o, mut h, mut keys) = (o.slot("m")?, x, Vec::new());
            for i in 0..LAYERS {
                h = o.block(i, "layers", |o| {
                    let key = o.reshape(o.linear("same", h, D)?, [1, ROWS, D])?;
                    keys.push(key);
                    o.add(o.reshape(key, [ROWS, D])?, x)
                })?;
            }
            keys.push(h);
            Ok(keys)
        }))?;
        keys.pop();
        Ok(keys)
    }
    let (store, names) = weights();
    let same: Vec<f32> = (0..D * D).map(|i| (i % (D + 1) == 0) as u8 as f32).collect();
    for i in 0..LAYERS {
        store.insert_f32("m", format!("layers.{i}.same.weight"), [D, D], &same).unwrap();
    }
    // As it is, with each captured graph that moved compared to a new one, and with a first pass that lacks memory
    // halfway, so that a lower plan makes the keys.
    let ways = [(false, None), (true, None), (false, Some(NodeId(9)))];
    for engine in engines().into_iter().filter(|engine| engine.is_cuda()) {
        let drains = ways.map(|(check, lacks)| {
            let mut session = session_with(Arc::clone(&engine), &store);
            session.backend_mut().check_followed_graphs = check;
            let mut host = host_of(&mut session, &store, &names);
            host.session_mut().backend_mut().inject_oom_once_at_node = lacks;
            let grid = Grid::Times { t: vec![0.0, 0.25, 0.5, 0.75, 1.0], increasing: true };
            let sampler = Sampler::new(SamplerKind::Euler, grid, PredictionKind::Velocity).unwrap();
            with_request(&mut host, |req| {
                // Both at once, so that the second picture's are in other places.
                let keys = [keys_of(req, 1.0)?, keys_of(req, 2.0)?];
                for (i, key) in keys.iter().flatten().enumerate() {
                    let got = block_on(req.readback(key))?.to_f32()?;
                    let of = ((i / LAYERS + 1) * (i % LAYERS + 1)) as f32;
                    assert!(got.iter().enumerate().all(|(at, &v)| v == of * row(at)), "key {i}");
                }
                for (times, keys) in [(1.0, &keys[0]), (2.0, &keys[1]), (1.0, &keys[0])] {
                    let x = req.zeros(TensorDesc::contiguous([1, NEW, D], DType::F32))?;
                    let done = block_on(req.sample(x, &sampler, keys, |o, x, _, keys| {
                        let mut sum = x;
                        for (i, key) in keys.into_iter().enumerate() {
                            sum = o.block(i, "layers", |o| {
                                let all = o.concat(&[key, sum], 1)?;
                                o.add(o.slice(all, 1, ROWS - NEW, NEW)?, o.slice(all, 1, ROWS, NEW)?)
                            })?;
                        }
                        o.add(sum, o.scale(x, -1.0)?)
                    }))?;
                    let got = block_on(req.readback(&done))?.to_f32()?;
                    let of = times * (LAYERS * (LAYERS + 1) / 2) as f32;
                    let first = (ROWS - NEW) * D;
                    assert!(got.iter().enumerate().all(|(at, &v)| v == of * row(first + at)), "the sum of picture {times}");
                }
                AuthorResult::Ok(())
            })
            .unwrap();
            let keys = (LAYERS * ROWS * D * 4) as u64;
            assert!(host.session().peak_plan_vram_bytes() < keys, "a plan has room for all keys");
            host.session().backend().stats().drain_count
        });
        assert!(drains[2] > drains[0], "the pass didn't lack memory: {drains:?}");
    }
}

#[test]
fn a_chat_that_grows_keeps_its_plan() {
    everywhere(|host, model| {
        let mut record = |cap| {
            let step = Step {
                ids: &[2],
                positions: &[0],
                out_rows: &[0],
                logits: true,
                ..Step::default()
            };
            let mut s = Session::new("m", 0, 0);
            record_step(host, &mut s, model, &step, cap, true, true).unwrap()
        };
        let (short, long, longer) = (record(512), record(32_768), record(33_024));
        // With `Kv::rows` a model gets all the rows there are, and may do anything with them.
        assert_eq!(short.any_room, std::ptr::eq(model, &NO_ROWS));
        assert_eq!(short.graph.fingerprint == long.graph.fingerprint, short.any_room);
        assert_ne!(long.graph.fingerprint, longer.graph.fingerprint);
        if !short.any_room {
            return;
        }
        let graph = &short.graph;
        let bound = |(&input, &axis): (&_, &usize)| {
            let mut desc = graph.value_desc(input).unwrap().clone();
            desc.shape[axis] /= 32_768 / 512;
            (input, desc)
        };
        let bound: BTreeMap<_, _> = graph.growing.iter().map(bound).collect();
        assert_eq!(bound.len(), 4, "keys, values, and the sparse attention's keys and pools");
        let mut live = graph.live_descs(|input| bound.get(&input));
        for (input, desc) in &bound {
            assert_eq!(live.remove(input).as_ref(), Some(desc));
        }
        assert!(live.is_empty(), "compact QsaIndexBlocks output has fixed [seq_q, top_k + 2] shape");
    });
}

/// So long that a short answer needs more room, which `model` doesn't end before.
fn nearly_full<'r>(model: &'static Lm, req: &mut Request<'r>) -> Vec<u32> {
    nearly_full_of(256, model, req)
}

fn nearly_full_of<'r>(room: u32, model: &'static Lm, req: &mut Request<'r>) -> Vec<u32> {
    let mut prompts = (3..29).map(|k| (0..room - 6).map(|i| 2 + (i * k) % 29).collect::<Vec<u32>>());
    let goes_on = |ids: &Vec<u32>| {
        let mut s = req.session("m");
        say(model, req, &mut s, ids, 13, DraftPolicy::Off).unwrap().stop == StopReason::MaxTokens
    };
    prompts.find(goes_on).expect("a prompt with a long answer")
}

#[test]
fn an_answer_goes_on_while_its_state_grows() {
    everywhere(|host, model| {
        with_request(host, |req| {
            let prompt = nearly_full(model, req);
            let mut answers = [DraftPolicy::Off, DraftPolicy::Force(3)].map(|policy| {
                let mut s = req.session("m");
                let got = say(model, req, &mut s, &prompt, 13, policy).unwrap();
                assert_eq!(s.state.target.cap, 512);
                assert_as_if_read_once(model, req, &s, "grown");
                (s, [&prompt[..], &got.tokens].concat())
            });
            assert_eq!(answers[0].1, answers[1].1);
            for said in 254..260 {
                let mut s = req.session("m");
                let read = &answers[0].1[..said];
                let next = say(model, req, &mut s, read, 1, DraftPolicy::Off).unwrap();
                assert_eq!(next.tokens, answers[0].1[said..=said]);
            }
            // Both go on in turns.
            for turn in 0..3 {
                let [a, b] = answers.each_mut().map(|(s, ids)| {
                    ids.push(20 + turn);
                    let got = say(model, req, s, &*ids, 3, DraftPolicy::Off).unwrap();
                    ids.extend(&got.tokens);
                    got.tokens
                });
                assert_eq!(a, b);
            }
        });
        if host.is_cuda_host() && std::ptr::eq(model, &NO_ROWS) {
            assert!(host.session().backend().stats().cuda_graph_follows > 0);
        }
    });
}

/// An answer needs more room than the saved rows it goes on from have. On a GPU they grow where they are, and the saved prompt has the
/// longer buffer then: fails if they're copied, or if the prompt can't be read any more. Asked again, the question starts before what was
/// saved last, so it copies them.
#[test]
fn rows_that_a_saved_prompt_has_too_grow_where_they_are() {
    everywhere(|host, model| {
        // On a card only what takes more than 1 MiB has pages of its own, and can grow. This is past where a longer plan begins.
        let room = if host.is_cuda_host() { 32_768 } else { 256 };
        let ids = with_request(host, |req| nearly_full_of(room, model, req));
        let start = ids.len() - 50;
        for draft in [DraftPolicy::Off, DraftPolicy::Force(3)] {
            host.session_mut().clear_llm_prefix_cache();
            save(host, model, &ids[..start]);
            let before = saved_bytes(host.session_mut());
            let want = with_request(host, |req| ask(model, req, &ids, 13, DraftPolicy::Off, false).tokens);
            let answer = |host: &mut SessionRequestHost<'_>| {
                let got = with_request(host, |req| ask(model, req, &ids, 13, draft, true));
                assert_eq!((got.tokens, got.usage.cached as usize >= start), (want.clone(), true), "{draft:?}");
            };
            answer(host);
            let after = saved_bytes(host.session_mut());
            assert!(before.iter().all(|(key, bytes)| after.get(key).is_none_or(|now| now == bytes)), "{draft:?}");
            if host.is_cuda_host() {
                let rows = saved(host.session()).into_iter().flat_map(|(_, values)| values);
                let rows = rows.filter(|(.., keep, _)| matches!(keep, Keep::Rows { tokens: 1, .. }));
                let mut buffers: BTreeMap<(bool, StateKey), BTreeSet<u64>> = BTreeMap::new();
                for (head, key, _, t) in rows {
                    buffers.entry((head, key)).or_default().insert(t.id());
                }
                assert!(buffers.len() >= 2 && buffers.values().all(|ids| ids.len() == 1), "{draft:?}: {buffers:?}");
            }
            answer(host);
        }
    });
}

#[test]
fn chats_that_take_turns_share_a_graph() {
    const TOKENS: usize = 24;
    everywhere(|host, model| {
        // Without the check, which captures.
        host.session_mut().backend_mut().check_followed_graphs = false;
        // The second one has room for 512 tokens.
        let prompts = [5, 300].map(|len| (0..len).map(|i| i * 7 % 29 + 2).collect::<Vec<u32>>());
        let answer = |host: &mut SessionRequestHost<'_>, draft: DraftPolicy, tokens: usize| {
            let before = host.session().backend().stats().clone();
            let said = with_request(host, |req| {
                let mut chats = prompts.clone().map(|ids| (req.session("m"), ids));
                for _ in 0..TOKENS / tokens {
                    for (s, ids) in &mut chats {
                        let got = say(model, req, s, &*ids, tokens as u32, draft);
                        ids.extend(got.unwrap().tokens);
                    }
                }
                chats.map(|(_, ids)| ids)
            });
            let now = host.session().backend().stats();
            let captured = now.cuda_graph_captures - before.cuda_graph_captures;
            (said, captured, now.cuda_graph_follows - before.cuda_graph_follows)
        };
        let (alone, ..) = answer(host, DraftPolicy::Off, TOKENS);
        for (draft, tokens) in [(DraftPolicy::Off, 1), (DraftPolicy::Auto, 4)] {
            let (in_turns, captured, followed) = answer(host, draft, tokens);
            assert_eq!(in_turns, alone);
            // Steps that read rows of their own aren't captured.
            if host.is_cuda_host() && std::ptr::eq(model, &NO_ROWS) {
                assert!(followed > captured, "{captured} captures, {followed} changes");
            }
        }
    });
}

/// A text of a state's size, another for each `seed`. A card holds its limit against the tensors alone, and against what a step plans by
/// itself, which takes whole pages: so a state is larger there.
fn text(host: &SessionRequestHost<'_>, seed: u32, tokens: u32) -> Vec<u32> {
    (0..if host.is_cuda_host() { 1_000 * tokens } else { tokens }).map(|i| (i * 5 + seed) % 29 + 2).collect()
}

/// What a limit has to hold beside a model: the workspace that all matrix products share, on a card.
fn bytes_beside(session: &mut AuthorSession) -> u64 {
    const LIMIT: u64 = 1 << 30;
    let before = session.backend_mut().config_mut().oom_limit_bytes.replace(LIMIT);
    let beside = LIMIT - session.backend().room_for_model().unwrap();
    session.backend_mut().config_mut().oom_limit_bytes = before;
    beside
}

/// What `run` says of the first limit under which an eighth of `states` leaves the card, so rows of a state too, from room for all of them
/// down to half. It returns how many bytes left last.
fn first_to_leave<T>(host: &mut SessionRequestHost<'_>, states: u64, mut run: impl FnMut(&mut SessionRequestHost<'_>, Option<u64>) -> (T, u64)) -> (T, u64) {
    let steps = if host.is_cuda_host() { bytes_beside(host.session_mut()) } else { host.session().peak_plan_vram_bytes() };
    let mut lower = (4..=8).rev().map(|n| run(host, Some(steps + states * n / 8)));
    lower.find(|(_, left)| *left >= states / 8).expect("nothing had to leave")
}

/// Three saved chats, of which one is being answered and another is asked, on a card without room for all. Fails if that pushes the state of
/// either off the card: its rows would cross the bus at every step from then on. The idle one was read last, so it's the last to go if
/// nothing else decided.
#[test]
fn a_saved_chat_leaves_the_card_before_one_being_written() {
    everywhere(|host, model| {
        let [written, asked, idle] = [1, 2, 3].map(|seed| text(host, seed, 8));
        let states = Cell::new(0);
        // Tensors leave before a step that prepares. One that replays a captured graph doesn't.
        host.session_mut().backend_mut().config_mut().enable_cuda_graphs = false;
        let mut run = |host: &mut SessionRequestHost<'_>, limit: Option<u64>| {
            host.session_mut().backend_mut().config_mut().oom_limit_bytes = None;
            host.session_mut().clear_llm_prefix_cache();
            [&written, &asked, &idle].map(|ids| save(host, model, ids));
            states.set(saved_size(host.session()));
            host.session_mut().backend_mut().config_mut().oom_limit_bytes = limit;
            host.session_mut().clear_peak_plan_vram_bytes();
            let before = host.session().stats().host_ram_evicted_bytes_total;
            let said = with_request(host, |req| {
                let (mut s, prompt) = (req.session("m").reusable(), Tokens::from_ids(&[&written[..], &[9]].concat()));
                let opts = GenerateOptions { max_tokens: 6, draft: DraftPolicy::Off, ..GenerateOptions::default() };
                let mut writes = req.generate(&mut s, &prompt, model, &opts);
                (0..3).for_each(|_| _ = writes.step_one());
                let others = [(&idle, 7), (&asked, 11)].map(|(ids, next)| {
                    let answer = ask(model, req, &[&ids[..], &[next]].concat(), 4, DraftPolicy::Off, true);
                    assert_eq!(answer.usage.cached as usize, ids.len());
                    answer.tokens
                });
                (block_on(writes).unwrap().tokens, others)
            });
            let stats = host.session().stats();
            ((said, stats.host_to_device_input_bytes_last_run), stats.host_ram_evicted_bytes_total - before)
        };
        let (want, left) = run(host, None);
        assert_eq!(left, 0);
        let (got, left) = first_to_leave(host, states.get(), &mut run);
        assert_eq!(got, want, "{left} B of {} B left", states.get());
    });
}

/// What the saved prompts keep: how many tokens each has, and of every value whether it's the draft head's, its key, how it's kept and
/// its tensor.
fn saved(session: &AuthorSession) -> Vec<(usize, Vec<(bool, StateKey, Keep, DeviceTensorId)>)> {
    let entries = session.llm_prefix_cache.entries.iter();
    let values = |state: &ModelState<DeviceTensorId>| {
        let states = [(false, Some(&state.target)), (true, state.head.as_ref().map(|head| &head.state))];
        let all = states.into_iter().filter_map(|(head, state)| Some((head, state?)));
        all.flat_map(|(head, state)| state.kept.iter().map(move |(key, (keep, t))| (head, *key, *keep, t.clone()))).collect()
    };
    entries.map(|entry| (entry.consumed, values(&entry.state))).collect()
}

/// The same as bytes, of rows only those of its tokens.
fn saved_bytes(session: &mut AuthorSession) -> BTreeMap<(usize, bool, StateKey), Vec<u8>> {
    let mut all = BTreeMap::new();
    for (consumed, values) in saved(session) {
        for (head, key, keep, t) in values {
            let mut bytes = session.readback_tensor(&t).unwrap();
            if let Keep::Rows { axis, tokens } = keep {
                assert!(t.desc().shape[..axis].iter().all(|&n| n == 1), "{key:?}: {:?}", t.desc().shape);
                bytes.truncate(bytes.len() / t.desc().shape[axis] * consumed.div_ceil(tokens));
            }
            all.insert((consumed, head, key), bytes);
        }
    }
    all
}

/// How much that takes.
fn saved_size(session: &AuthorSession) -> u64 {
    saved(session).iter().flat_map(|(_, values)| values).map(|(.., t)| t.byte_len()).sum()
}

/// `ids` answered in a chat of its own, or in one that goes on from a saved prompt and is `saved`.
fn ask<'r>(model: &'static Lm, req: &mut Request<'r>, ids: &[u32], max_tokens: u32, draft: DraftPolicy, saved: bool) -> Generated {
    let mut s = req.session("m");
    if saved {
        s = s.reusable();
    }
    say(model, req, &mut s, ids, max_tokens, draft).unwrap()
}

/// Saves `ids`, with what the draft head keeps of them.
fn save(host: &mut SessionRequestHost<'_>, model: &'static Lm, ids: &[u32]) {
    with_request(host, |req| ask(model, req, ids, 0, DraftPolicy::Force(2), true));
}

/// A question in a saved chat writes on behind the rows that are saved, also once it's saved itself, before its answer. So does the
/// next. Fails if one of them copies its rows into another buffer.
#[test]
fn a_question_writes_on_behind_the_saved_rows() {
    everywhere(|host, model| {
        // With turns only where the last one starts is saved, else the answer's end.
        for (draft, turns) in [(DraftPolicy::Off, true), (DraftPolicy::Auto, true), (DraftPolicy::Off, false), (DraftPolicy::Auto, false)] {
            host.session_mut().clear_llm_prefix_cache();
            let (mut ids, mut buffers) = (vec![2, 9, 4, 11, 6, 13, 8], None);
            for turn in 0..4 {
                let mut prompt = Tokens::from_ids(&ids);
                if turns {
                    prompt.turn_boundaries = vec![ids.len() - 2];
                }
                let what = format!("{draft:?}, turns: {turns}, turn {turn}");
                let said = with_request(host, |req| {
                    let want = ask(model, req, &ids, 5, DraftPolicy::Off, false).tokens;
                    let mut s = req.session("m").reusable();
                    let got = say(model, req, &mut s, Prompt(prompt), 5, draft).unwrap();
                    assert_eq!((&got.tokens, got.usage.cached > 0), (&want, turn > 0), "{what}");
                    assert_as_if_read_once(model, req, &s, &what);
                    want
                });
                let mut now: BTreeMap<(bool, StateKey), BTreeSet<u64>> = BTreeMap::new();
                for (head, key, keep, t) in saved(host.session()).into_iter().flat_map(|(_, values)| values) {
                    // Without a GPU a step returns these whole.
                    if matches!(keep, Keep::Rows { tokens: 1, .. }) && (host.is_cuda_host() || key.1 != "qsa_keys") {
                        now.entry((head, key)).or_default().insert(t.id());
                    }
                }
                assert!(now.len() >= 2 && now.values().all(|ids| ids.len() == 1), "{what}: {now:?}");
                assert_eq!(*buffers.get_or_insert_with(|| now.clone()), now, "{what}");
                ids.extend(said);
                ids.extend([20 + turn as u32, 9]);
            }
        }
    });
}

/// Two chats that go on from one saved prompt, a word each in turn, as a question and a summary made beside it do, or one question asked
/// twice. Each says what it says alone, and so does a third after them. Fails if two write behind the same rows, or if the second writes
/// where the first one's are.
#[test]
fn only_one_chat_writes_behind_the_same_saved_rows() {
    let start = [2, 9, 4, 11, 6, 13, 8];
    everywhere(|host, model| {
        for (first, second) in [([15, 16], [21, 22]), ([15, 16], [15, 16])] {
            for draft in [DraftPolicy::Off, DraftPolicy::Auto] {
                host.session_mut().clear_llm_prefix_cache();
                save(host, model, &start);
                let before = saved_bytes(host.session_mut());
                with_request(host, |req| {
                    let texts = [first, second].map(|more| [&start[..], &more].concat());
                    let want = texts.clone().map(|ids| ask(model, req, &ids, 9, DraftPolicy::Off, false).tokens);
                    let prompts = texts.clone().map(|ids| Tokens::from_ids(&ids));
                    let opts = GenerateOptions { max_tokens: 9, draft, ..GenerateOptions::default() };
                    let mut chats = [req.session("m").reusable(), req.session("m").reusable()];
                    let [a, b] = &mut chats;
                    let mut answers = [req.generate(a, &prompts[0], model, &opts), req.generate(b, &prompts[1], model, &opts)];
                    while answers.iter_mut().fold(false, |any, answer| answer.step_one() || any) {}
                    for (answer, want) in answers.into_iter().zip(&want) {
                        let got = block_on(answer).unwrap();
                        assert_eq!((&got.tokens, got.usage.cached), (want, start.len() as u32), "{draft:?}");
                    }
                    let mut third = req.session("m").reusable();
                    let opts = GenerateOptions { draft: DraftPolicy::Off, ..opts };
                    let other = [&start[..], &[24, 25]].concat();
                    let got = answer(model, req, &mut third, &Tokens::from_ids(&other), &opts).unwrap();
                    let alone = ask(model, req, &other, 9, DraftPolicy::Off, false);
                    assert_eq!((got.tokens, got.usage.cached), (alone.tokens, start.len() as u32));
                    for s in chats.iter().chain([&third]) {
                        assert_as_if_read_once(model, req, s, "beside another");
                    }
                });
                let after = saved_bytes(host.session_mut());
                assert!(before.iter().all(|(key, bytes)| after.get(key).is_none_or(|now| now == bytes)), "{draft:?}");
            }
        }
    });
}

/// What's saved stays bit for bit what it was, whatever becomes of an answer that writes behind it: stopped after any word, failed halfway
/// through a step, or with its drafts taken back, and also when another begins at an older one. The same question gets the same words after
/// that. The prompt ends within a pool's group, whose row an answer goes on writing.
#[test]
fn saved_rows_stay_what_they_were() {
    let start = [2, 9, 4, 11, 6, 13, 8, 15, 10, 5];
    everywhere(|host, model| {
        let ids = [&start[..], &[17, 18, 19]].concat();
        let prompt = Tokens::from_ids(&ids);
        let opts = |draft| GenerateOptions { max_tokens: 16, draft, ..GenerateOptions::default() };
        let want = with_request(host, |req| ask(model, req, &ids, 16, DraftPolicy::Off, false).tokens);
        assert_eq!(want.len(), 16);
        host.session_mut().clear_llm_prefix_cache();
        save(host, model, &start);
        let before = saved_bytes(host.session_mut());
        assert!(before.keys().all(|&(consumed, ..)| consumed == start.len()) && before.len() > 6);

        let fault = host.speculative_repair_fault_injector();
        for draft in [DraftPolicy::Off, DraftPolicy::Force(3)] {
            for steps in 1..4 {
                for stage in [None, Some("step_halfway")] {
                    with_request(host, |req| {
                        let (mut s, opts) = (req.session("m").reusable(), opts(draft));
                        let mut answer = req.generate(&mut s, &prompt, model, &opts);
                        (0..steps).for_each(|_| _ = answer.step_one());
                        *fault.lock().unwrap() = stage;
                        if stage.is_some() {
                            while answer.step_one() {}
                            assert!(block_on(answer).is_err());
                        }
                        *fault.lock().unwrap() = None;
                    });
                    assert!(saved_bytes(host.session_mut()) == before, "{draft:?}, {stage:?} after {steps} steps");
                }
            }
        }
        let wrong = |i: usize| (want.get(i).unwrap_or(&2) + 1) % 29 + 2;
        let rounds = (1..want.len()).step_by(2).map(|i| vec![want[i], wrong(i + 1), wrong(i + 2)]).collect();
        let got = with_request(host, |req| {
            let mut s = req.session("m").reusable().with_diagnostic_draft_rounds(rounds);
            let got = answer(model, req, &mut s, &prompt, &opts(DraftPolicy::Force(3))).unwrap();
            assert_as_if_read_once(model, req, &s, "drafts taken back");
            got
        });
        assert!(got.usage.cached as usize == start.len() && got.usage.accepted < got.usage.drafted);
        let after = saved_bytes(host.session_mut());
        assert!(before.iter().all(|(key, bytes)| after.get(key) == Some(bytes)), "after drafts that were taken back");
        // Another question from the older of the two, whose rows lie before the newer one's.
        let newest = after.keys().map(|&(consumed, ..)| consumed).max().unwrap();
        assert!(newest > ids.len());
        with_request(host, |req| ask(model, req, &[&start[..], &[24, 25, 26, 27]].concat(), 5, DraftPolicy::Off, true));
        let now = saved_bytes(host.session_mut());
        assert!(now.keys().any(|&(consumed, ..)| consumed == newest));
        assert!(after.iter().all(|(key, bytes)| now.get(key).is_none_or(|now| now == bytes)), "after a question from an older one");
        for draft in [DraftPolicy::Off, DraftPolicy::Auto] {
            let again = with_request(host, |req| ask(model, req, &ids, 16, draft, true));
            assert_eq!((again.tokens, again.usage.cached > 0), (want.clone(), true), "{draft:?}");
        }
    });
}

/// The system turn is saved by itself, for other conversations to begin with. Fails if the first one writes on behind it: its buffer grows
/// with that chat, and each new one would get as much room, or keep the whole buffer on the card after the chat is gone.
#[test]
fn no_chat_writes_behind_the_system_turn() {
    everywhere(|host, model| {
        host.session_mut().clear_llm_prefix_cache();
        let system: Vec<u32> = (0..64).map(|i| i * 7 % 29 + 2).collect();
        let mut buffers: Vec<BTreeSet<u64>> = Vec::new();
        for chat in 0..2 {
            let mut prompt = Tokens::from_ids(&[&system[..], &[15 + chat, 16, 17, 18]].concat());
            (prompt.system_prefix_len, prompt.turn_boundaries) = (system.len(), vec![system.len(), system.len() + 2]);
            let cached = with_request(host, |req| {
                let mut s = req.session("m").reusable();
                say(model, req, &mut s, Prompt(prompt), 5, DraftPolicy::Off).unwrap().usage.cached
            });
            assert_eq!(cached as usize, if chat == 0 { 0 } else { system.len() });
        }
        for (_, values) in saved(host.session()) {
            buffers.push(values.iter().map(|(.., t)| t.id()).collect());
        }
        assert_eq!(buffers.len(), 3, "the system turn, and a turn of each chat");
        assert!((1..3).all(|n| buffers[..n].iter().all(|others| others.is_disjoint(&buffers[n]))));
    });
}

/// Two saved chats on a card without room for both. A question in the one that was read longest ago writes on behind its rows, so they're a
/// running chat's, though a saved prompt has them too: the other's leave the card. Fails if its own do, as they'd cross the bus at every
/// step from then on.
#[test]
fn rows_written_behind_stay_on_the_card() {
    everywhere(|host, model| {
        let (start, other) = (text(host, 1, 8), text(host, 2, 12));
        let states = Cell::new(0);
        // Tensors leave before a step that prepares. One that replays a captured graph doesn't.
        host.session_mut().backend_mut().config_mut().enable_cuda_graphs = false;
        let mut run = |host: &mut SessionRequestHost<'_>, limit: Option<u64>| {
            host.session_mut().backend_mut().config_mut().oom_limit_bytes = None;
            host.session_mut().clear_llm_prefix_cache();
            [&start, &other].map(|ids| save(host, model, ids));
            states.set(saved_size(host.session()));
            host.session_mut().backend_mut().config_mut().oom_limit_bytes = limit;
            host.session_mut().clear_peak_plan_vram_bytes();
            let before = host.session().stats().host_ram_evicted_bytes_total;
            let said = with_request(host, |req| ask(model, req, &[&start[..], &[15, 16]].concat(), 6, DraftPolicy::Off, true));
            assert_eq!(said.usage.cached as usize, start.len());
            let stats = host.session().stats();
            ((said.tokens, stats.host_to_device_input_bytes_last_run), stats.host_ram_evicted_bytes_total - before)
        };
        let (want, left) = run(host, None);
        assert_eq!(left, 0);
        let (got, left) = first_to_leave(host, states.get(), &mut run);
        assert_eq!(got, want, "{left} B of {} B left", states.get());
    });
}

/// Two chats fill a card, and the one whose turn it is grows. Fails if its own rows leave the card first, read longest ago,
/// and not the other's.
#[test]
fn a_chat_that_grows_stays_on_the_card() {
    let (store, names) = weights();
    let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
    let host = &mut host_of(&mut session, &store, &names);
    let dropped = host.drop_queue();
    let wrap = |rec: HandleRecord, digest: Option<[u8; 32]>| Request::wrap_tensor_raw(0, 0, &dropped, rec, digest);
    let step = Step { ids: &[2], positions: &[0], out_rows: &[0], logits: true, ..Step::default() };
    // Of two sizes, to tell whose left.
    let mut chats = [256, 512].map(|room| {
        let mut s = Session::new("m", 0, 0);
        run_step(host, &mut s, &AVERAGE, &Step { room, ..step }, &wrap).unwrap();
        s
    });
    let next = Step { positions: &[1], cursor: 1, ..step };
    let recorded = record_step(host, &mut chats[0], &AVERAGE, &next, 512, false, false).unwrap();
    fit_experts(host, &mut chats[0], &AVERAGE, &next, &recorded, 512, false, &wrap).unwrap();
    // On a CPU the state is new after each step, so only a part of it would count as a running chat's.
    host.session_mut().backend_mut().running.clear();
    let mut more = |bytes: u64, limit: Option<u64>| {
        host.session_mut().backend_mut().config_mut().oom_limit_bytes = limit;
        let (zeros, ..) = host.create_zeros(TensorDesc::contiguous([bytes as usize / 4], DType::F32)).unwrap();
        let left = host.session().stats().host_ram_tier_bytes;
        host.release_handle(zeros);
        let card = host.session().backend();
        let working = card.resident_pinned_bytes() + card.allocated_arena_bytes() as u64;
        (left, card.tensor_store().resident_tensor_bytes() + working)
    };
    let other = chats[1].state.target.values().map(|t| t.desc().byte_len().unwrap()).sum::<u64>();
    // The first time, what the steps dropped goes.
    let (_, full) = more(4, None);
    assert_eq!(more(other, Some(full)).0, other);
}

#[test]
#[cfg(feature = "cuda")]
fn a_node_that_stays_as_it_was_is_noticed() {
    everywhere(|host, model| {
        if !host.is_cuda_host() || !std::ptr::eq(model, &NO_ROWS) {
            return;
        }
        let prompt = with_request(host, |req| nearly_full(model, req));
        host.session_mut().backend_mut().inject_node_left_as_it_was = true;
        with_request(host, |req| {
            let mut s = req.session("m");
            let noticed = say(model, req, &mut s, &prompt, 13, DraftPolicy::Off);
            let noticed = noticed.unwrap_err().to_string();
            assert!(noticed.contains("isn't what a new capture gives"), "{noticed}");
        });
    });
}

#[test]
#[cfg(feature = "cuda")]
fn kept_graphs_leave_before_weights_do() {
    everywhere(|host, model| {
        if !host.is_cuda_host() || !std::ptr::eq(model, &NO_ROWS) {
            return;
        }
        let prompt: Vec<u32> = (0..20).map(|i| i * 7 % 29 + 2).collect();
        let answer = |host: &mut SessionRequestHost<'_>| {
            let said = with_request(host, |req| {
                let mut s = req.session("m");
                say(model, req, &mut s, &prompt, 6, DraftPolicy::Off).unwrap().tokens
            });
            (said, host.session().backend().stats().clone())
        };
        let (want, before) = answer(host);
        assert!(before.captured_graph_count > 0);
        // The prompt, which has no graph of its own, lacks memory.
        let first = NodeId(0);
        host.session_mut().backend_mut().inject_oom_once_at_node = Some(first);
        let (said, after) = answer(host);
        assert_eq!(said, want);
        assert!(after.cuda_graph_captures > before.cuda_graph_captures);
        // Weights that had left would have been loaded again.
        assert_eq!(after.pinned_bytes_uploaded_total, before.pinned_bytes_uploaded_total);
    });
}

#[test]
fn failed_reusable_prefill_publishes_no_prefix_and_disjoint_replacement_restores_state() {
    let (store, names) = weights();
    let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
    let mut host = host_of(&mut session, &store, &names);

    with_request(&mut host, |req| {
        let a = Tokens::from_ids(&[2, 9, 4]);
        let b = Tokens::from_ids(&[7, 13, 8]);
        let invalid = GenerateOptions {
            max_tokens: 0,
            grammar: Some(Grammar::json_schema(r#"{"type":"object"}"#)),
            ..GenerateOptions::default()
        };

        // 1. Failed `.reusable()` prefill must publish ZERO entries to `LlmPrefixCache`.
        let mut s_fail = req.session("m").reusable();
        let err = block_on(req.generate(&mut s_fail, &a, &AVERAGE, &invalid)).unwrap_err();
        assert!(err.to_string().contains("not valid complete JSON"), "{err}");
        assert_eq!(block_on(s_fail.snapshot()).unwrap().layer_count(), 0);

        let mut a_ext = a.clone();
        a_ext.push(&[11]).unwrap();
        let mut s_after = req.session("m").reusable();
        let out_after = say(&AVERAGE, req, &mut s_after, Prompt(a_ext.clone()), 0, DraftPolicy::Off).unwrap();
        assert_eq!(out_after.usage.cached, 0, "failed prefill published a cache entry");

        // Positive control: succeeding prefill of `a` publishes `consumed == 3`, hit by `a_ext`.
        let mut s_ok = req.session("m").reusable();
        say(&AVERAGE, req, &mut s_ok, Prompt(a.clone()), 0, DraftPolicy::Off).unwrap();
        let mut s_hit = req.session("m").reusable();
        let out_hit = say(&AVERAGE, req, &mut s_hit, Prompt(a_ext.clone()), 0, DraftPolicy::Off).unwrap();
        assert_eq!(out_hit.usage.cached, 3);

        // 2. Disjoint (`read == 0`) replacement failure restores target + draft bytes & continuation.
        let mut s = req.session("m");
        say(&AVERAGE, req, &mut s, Prompt(a.clone()), 0, DraftPolicy::Force(2)).unwrap();
        let expected = kept(req, &s);
        let rep_err = block_on(req.generate(&mut s, &b, &AVERAGE, &invalid)).unwrap_err();
        assert!(rep_err.to_string().contains("not valid complete JSON"), "{rep_err}");
        assert_eq!((s.tokens(), s.consumed, s.draft_consumed()), (a.ids(), 3, 3));
        assert!(kept(req, &s) == expected, "disjoint replacement rollback must restore target + draft bytes");

        let resumed = say(&AVERAGE, req, &mut s, Prompt(a_ext.clone()), 4, DraftPolicy::Force(2)).unwrap();
        let mut fresh = req.session("m");
        let isolated = say(&AVERAGE, req, &mut fresh, Prompt(a_ext), 4, DraftPolicy::Force(2)).unwrap();
        assert_eq!(resumed.usage.cached, 3);
        assert_eq!(resumed.tokens, isolated.tokens);
    });
}

#[test]
fn speculative_repair_fault_filter_lockstep_and_cancel_boundaries_emit_exact_deltas() {
    let (store, names) = weights();
    let prompt = Tokens::from_ids(&[2, 9, 4, 11, 6, 13]);
    let want = {
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names);
        with_request(&mut host, |req| {
            let mut s = req.session("m");
            say(&AVERAGE, req, &mut s, Prompt(prompt.clone()), 4, DraftPolicy::Off).unwrap().tokens
        })
    };
    assert_eq!(want.len(), 4);
    let wrong_2 = (want[2] + 1) % 29 + 2;

    // 1. Speculative repair failure (`recurrent_rollback`) emits zero uncommitted TextDeltas or advances.
    {
        let deltas = Arc::new(Mutex::new(Vec::<String>::new()));
        let deltas_cb = Arc::clone(&deltas);
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names)
            .with_text_delta_cb(move |d| {
                if let Part::Text(t) = &d.part {
                    deltas_cb.lock().unwrap().push(t.clone());
                }
            })
            .with_speculative_repair_fault("recurrent_rollback");
        let opts = GenerateOptions {
            max_tokens: 4,
            stream: Stream::Parts,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (res, len, consumed) = with_request(&mut host, |req| {
            let mut s = req.session("m").with_diagnostic_draft_rounds(vec![vec![want[1], wrong_2]]);
            let r = block_on(req.generate(&mut s, &prompt, &AVERAGE, &opts));
            (r, s.tokens().len(), s.consumed)
        });
        assert!(matches!(res, Err(AuthorError::InvalidOp { ref op, .. }) if op.contains("speculative_repair")), "{res:?}");
        assert_eq!(deltas.lock().unwrap().len(), 1, "zero deltas for uncommitted draft token");
        assert_eq!((len, consumed), (prompt.len() + 1, prompt.len()));
    }

    // 2. `LlmLogitFilter` forces lockstep under `Force(2)` + `grammar == None`, and failing
    //    `commit_token` on token #2 emits zero delta for token #2.
    {
        struct Filter {
            committed: Arc<Mutex<Vec<u32>>>,
            fail_on_second: bool,
        }
        impl LlmLogitFilter for Filter {
            fn mask_logits(&mut self, _: &mut [f32]) -> AuthorResult<()> {
                Ok(())
            }
            fn commit_token(&mut self, id: u32) -> AuthorResult<()> {
                let mut g = self.committed.lock().unwrap();
                if self.fail_on_second && g.len() == 1 {
                    return Err(AuthorError::InvalidOp { op: "filter::commit".into(), detail: "fail #2".into() });
                }
                g.push(id);
                Ok(())
            }
        }
        let committed = Arc::new(Mutex::new(Vec::new()));
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names).with_logit_filter(Filter {
            committed: Arc::clone(&committed),
            fail_on_second: false,
        });
        let lock_out = with_request(&mut host, |req| {
            let mut s = req.session("m");
            say(&AVERAGE, req, &mut s, Prompt(prompt.clone()), 4, DraftPolicy::Force(2)).unwrap()
        });
        assert_eq!(lock_out.usage.drafted, 0, "host filter must force lockstep");
        assert_eq!(lock_out.tokens, want);
        assert_eq!(*committed.lock().unwrap(), want);

        committed.lock().unwrap().clear();
        let deltas = Arc::new(AtomicUsize::new(0));
        let deltas_cb = Arc::clone(&deltas);
        let mut sess2 = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host2 = host_of(&mut sess2, &store, &names)
            .with_text_delta_cb(move |_| { deltas_cb.fetch_add(1, Ordering::SeqCst); })
            .with_logit_filter(Filter { committed: Arc::clone(&committed), fail_on_second: true });
        let opts = GenerateOptions {
            max_tokens: 4,
            stream: Stream::Parts,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let fail_res = with_request(&mut host2, |req| {
            let mut s = req.session("m");
            block_on(req.generate(&mut s, &prompt, &AVERAGE, &opts))
        });
        assert!(fail_res.is_err());
        assert_eq!(committed.lock().unwrap().as_slice(), &[want[0]]);
        assert_eq!(deltas.load(Ordering::SeqCst), 1, "failed commit_token must emit zero delta for token #2");
    }

    // 3. Cancel during `mask_logits` discards uncommitted token vs cancel inside callback preserves it.
    {
        struct CancelInMask(crate::author::CancelToken);
        impl LlmLogitFilter for CancelInMask {
            fn mask_logits(&mut self, _: &mut [f32]) -> AuthorResult<()> {
                self.0.cancel();
                Ok(())
            }
            fn commit_token(&mut self, _: u32) -> AuthorResult<()> {
                panic!("commit_token must not be called after cancel in mask_logits");
            }
        }
        let deltas = Arc::new(AtomicUsize::new(0));
        let deltas_cb = Arc::clone(&deltas);
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let host = host_of(&mut sess, &store, &names)
            .with_text_delta_cb(move |_| { deltas_cb.fetch_add(1, Ordering::SeqCst); });
        let cancel = host.cancel_token();
        let mut host = host.with_logit_filter(CancelInMask(cancel));
        let opts = GenerateOptions { max_tokens: 4, stream: Stream::Parts, ..GenerateOptions::default() };
        let out = with_request(&mut host, |req| {
            let mut s = req.session("m");
            block_on(req.generate(&mut s, &prompt, &AVERAGE, &opts)).unwrap()
        });
        assert_eq!((out.stop, out.tokens.len(), deltas.load(Ordering::SeqCst)), (StopReason::Cancelled, 0, 0));

        let mut sess2 = session_with(Engine::cpu(SmArch::Sm120), &store);
        let host2 = host_of(&mut sess2, &store, &names);
        let cancel2 = host2.cancel_token();
        let mut host2 = host2.with_text_delta_cb(move |_| cancel2.cancel());
        let out2 = with_request(&mut host2, |req| {
            let mut s = req.session("m");
            block_on(req.generate(&mut s, &prompt, &AVERAGE, &opts)).unwrap()
        });
        assert_eq!((out2.stop, out2.tokens.len()), (StopReason::Cancelled, 1));
    }
}

#[test]
fn multimodal_aba_rebind_weights_and_authority_scope_invalidate_cached_state() {
    let (store, names) = weights();
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
    };

    // 1. Same-session multimodal `A -> B -> A` invalidates changed media digest despite identical
    //    token IDs, positions, and kinds (and `max_tokens = 1` keeps `consumed == prompt.len()`).
    let artifacts: Arc<Mutex<ArtifactStore>> = Arc::default();
    let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
    let toks_a = {
        let mut host = host_of(&mut sess, &store, &names)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_capture_prefill_logits(true);
        let mut toks_a = about_a_picture(&host, 3);
        let toks_b = about_a_picture(&host, 200);
        assert_eq!(
            (toks_a.ids(), toks_a.positions(), toks_a.kinds()),
            (toks_b.ids(), toks_b.positions(), toks_b.kinds())
        );

        let run_fresh = |host: &mut SessionRequestHost<'_>, t: &Tokens| -> (Vec<f32>, Vec<u32>) {
            host.clear_last_prefill_logits();
            let out = with_request(host, |req| {
                let mut s = req.session("m");
                say(&AVERAGE, req, &mut s, Prompt(t.clone()), 1, DraftPolicy::Off).unwrap()
            });
            (host.last_prefill_logits().unwrap().to_vec(), out.tokens)
        };
        let (fresh_a_logits, fresh_a_toks) = run_fresh(&mut host, &toks_a);
        let (fresh_b_logits, fresh_b_toks) = run_fresh(&mut host, &toks_b);
        assert!(max_diff(&fresh_a_logits, &fresh_b_logits) > 1e-4, "distinct images must yield distinct logits");

        let (o1, o2, o3) = with_request(&mut host, |req| {
            let mut same = req.session("m");
            let o1 = say(&AVERAGE, req, &mut same, Prompt(toks_a.clone()), 1, DraftPolicy::Off).unwrap();
            let o2 = say(&AVERAGE, req, &mut same, Prompt(toks_b.clone()), 1, DraftPolicy::Off).unwrap();
            let o3 = say(&AVERAGE, req, &mut same, Prompt(toks_a.clone()), 1, DraftPolicy::Off).unwrap();
            (o1, o2, o3)
        });
        assert_eq!((&o1.tokens, &o2.tokens, &o3.tokens), (&fresh_a_toks, &fresh_b_toks, &fresh_a_toks));
        assert!(max_diff(host.last_prefill_logits().unwrap(), &fresh_a_logits) < 1e-5);

        host.clear_last_prefill_logits();
        with_request(&mut host, |req| {
            let mut same = req.session("m");
            say(&AVERAGE, req, &mut same, Prompt(toks_a.clone()), 1, DraftPolicy::Off).unwrap();
            say(&AVERAGE, req, &mut same, Prompt(toks_b.clone()), 1, DraftPolicy::Off).unwrap();
        });
        assert!(max_diff(host.last_prefill_logits().unwrap(), &fresh_b_logits) < 1e-5);

        // 2. `rebind_weights` bumps weights_revision and invalidates `LlmPrefixCache`.
        toks_a.turn_boundaries = vec![7];
        let hit_before = with_request(&mut host, |req| {
            let mut s1 = req.session("m").reusable();
            assert_eq!(say(&AVERAGE, req, &mut s1, Prompt(toks_a.clone()), 2, DraftPolicy::Off).unwrap().usage.cached, 0);
            let mut s2 = req.session("m").reusable();
            say(&AVERAGE, req, &mut s2, Prompt(toks_a.clone()), 2, DraftPolicy::Off).unwrap().usage.cached
        });
        assert!(hit_before >= 7);
        toks_a
    };
    let (store2, _) = weights();
    sess.rebind_weights(Arc::clone(&store2));
    {
        let mut host2 = host_of(&mut sess, &store2, &names).with_artifact_store(artifacts);
        let after_rebind = with_request(&mut host2, |req| {
            let mut s = req.session("m").reusable();
            say(&AVERAGE, req, &mut s, Prompt(toks_a), 2, DraftPolicy::Off).unwrap().usage.cached
        });
        assert_eq!(after_rebind, 0, "rebind_weights must invalidate LlmPrefixCache");
    }

    // 3. Authority-scoped `LlmPrefixCache` isolates `proj-a` -> `proj-b` (`cached == 0`) & forgets cleanly.
    let mut sess_scope = session_with(Engine::cpu(SmArch::Sm120), &store);
    let mut prompt = Tokens::from_ids(&[2, 9, 4, 11, 6, 13, 8, 15, 10]);
    prompt.turn_boundaries = vec![7];
    let run_scoped = |sess: &mut AuthorSession, scope: &str| -> u32 {
        let mut h = host_of(sess, &store, &names).with_authority_scope(Some(scope.to_owned()));
        with_request(&mut h, |req| {
            let mut s = req.session("m").reusable();
            say(&AVERAGE, req, &mut s, Prompt(prompt.clone()), 2, DraftPolicy::Off).unwrap().usage.cached
        })
    };
    assert_eq!(run_scoped(&mut sess_scope, "proj-a"), 0);
    assert!(run_scoped(&mut sess_scope, "proj-a") >= 7);
    assert_eq!(run_scoped(&mut sess_scope, "proj-b"), 0, "proj-b must not reuse proj-a prefix");
    assert!(sess_scope.forget_llm_prefix_scope("proj-a") >= 1);
    assert!(run_scoped(&mut sess_scope, "proj-b") >= 7, "forgetting proj-a preserves proj-b");
    assert_eq!(run_scoped(&mut sess_scope, "proj-a"), 0, "proj-a misses after forget");
}

/// [`weights`] as they're loaded from a file, `last` in one place of the last tensor.
fn loaded(dir: &std::path::Path, last: f32) -> Arc<CheckpointWeightStore> {
    use crate::exec::cuda_backend::WeightByteSource as _;
    use tensorfs::format::{ALIGN, Body, Component, ComponentV2, Dtype as Stored, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, Tensor};

    let files = tensorfs::store::Store::shared(dir).unwrap();
    let (inline, _) = weights();
    let mut bytes: Vec<u8> = vec![];
    let tensors: Vec<Tensor> = [("token_embd.weight", VOCAB), ("lm_head.weight", VOCAB), ("draft_head.weight", VOCAB), ("idx_norm.weight", 1)]
        .into_iter()
        .map(|(key, rows)| {
            let shape: Vec<u64> = if rows == 1 { vec![D as u64] } else { vec![rows as u64, D as u64] };
            let offset = bytes.len().next_multiple_of(ALIGN as usize);
            bytes.resize(offset, 0);
            bytes.extend(inline.load_weight_bytes("m", key).unwrap());
            let data = Location { chunk: 0, offset: offset as u64, length: (bytes.len() - offset) as u64 };
            Tensor { key: key.into(), dtype: Stored::F32, shape, body: Body::Data(data) }
        })
        .collect();
    let end = bytes.len() - 4;
    bytes[end..].copy_from_slice(&last.to_le_bytes());
    let chunk = files.put_bytes(&bytes).unwrap();
    let groups = BTreeMap::from([(GROUP_PINNED_SHARED, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: chunk.length })]);
    let tensor_groups = vec![GROUP_PINNED_SHARED; tensors.len()];
    let component = Component { name: "m".into(), tensors, ..Default::default() };
    let component = ComponentV2 { component, arch: "cozy.test.lm/1".into(), groups, tensor_groups };
    let header = Header::new_v2(vec![chunk], None, vec![component], Metadata::new()).unwrap();
    let header = files.put_bytes(&header.to_cbor().unwrap()).unwrap();
    let checkpoint = Arc::new(files.checkpoint(&header).unwrap());
    Arc::new(CheckpointWeightStore::from_checkpoint("m", checkpoint, "m").unwrap())
}

/// Chats without their model are the whole process's.
static LEAVES_CHATS: Mutex<()> = Mutex::new(());

/// Of the chats in RAM the one used longest ago goes first, also once it was back with its model.
#[test]
fn a_chat_that_came_back_is_no_newer_than_it_was() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let store = loaded(dir.path(), 3.0);
    // The next question of a chat. How much of it was known.
    let asks = |session: &mut AuthorSession, ids: &mut Vec<u32>| {
        let mut prompt = Tokens::from_ids(ids);
        prompt.turn_boundaries = vec![ids.len() - 2];
        let mut host = host_of(session, &store, &names).with_authority_scope(Some("project:order:chat".into()));
        let said = with_request(&mut host, |req| {
            let mut chat = req.session("m").reusable();
            say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 2, DraftPolicy::Off).unwrap()
        });
        ids.extend(said.tokens);
        ids.extend([7, 3]);
        said.usage.cached
    };
    for engine in engines() {
        let mut session = session_with(Arc::clone(&engine), &store);
        let [mut oldest, mut older, mut last] = [2, 3, 5].map(|first| vec![first, 9, 4, 11, 6, 13, 8, 15, 10]);
        for chat in [&mut oldest, &mut older, &mut last] {
            assert_eq!(asks(&mut session, chat), 0);
        }
        // Another model needs a byte more than there is.
        let some_leave = |session: &mut AuthorSession| {
            session.reclaim_idle_storage(session.backend().idle_scratch_bytes() + 1);
            assert!(saved_chats_bytes() > 0);
        };
        some_leave(&mut session);
        assert!(asks(&mut session, &mut last) >= 7);
        assert_eq!(saved_chats_bytes(), 0, "all are back");
        some_leave(&mut session);
        assert!(drop_saved_chats(1) > 0);
        assert_eq!([&mut older, &mut oldest].map(|chat| asks(&mut session, chat) >= 7), [true, false]);
        drop(session);
        forget_saved_chats("order");
    }
}

/// A model leaves with the copies made ahead of its chats, but not with one that's older than what the chat went on to say. They go first
/// when RAM is short, and with their project.
#[test]
fn a_copy_made_ahead_is_worth_what_the_card_has() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let store = loaded(dir.path(), 4.0);
    let copies = |session: &mut AuthorSession| while session.copy_chats_ahead() {};
    for engine in engines() {
        // Each question goes on from all that was said before it.
        let talks = |copied_after: &[usize]| {
            let mut session = session_with(Arc::clone(&engine), &store);
            let (mut ids, mut known) = (vec![2, 9, 4, 11, 6, 13, 8, 15, 10], 0);
            for turn in 0..4 {
                if turn == 3 {
                    session = session_with(Arc::clone(&engine), &store);
                }
                let mut prompt = Tokens::from_ids(&ids);
                prompt.turn_boundaries = vec![ids.len() - 2];
                let said = {
                    let mut host = host_of(&mut session, &store, &names).with_authority_scope(Some("project:copied:chat".into()));
                    with_request(&mut host, |req| {
                        let mut chat = req.session("m").reusable();
                        say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 6, DraftPolicy::Off).unwrap()
                    })
                };
                assert!(said.usage.cached as usize >= known, "{turn}: {} of {known}", said.usage.cached);
                known = ids.len() - 2;
                ids.extend(said.tokens);
                ids.extend([7, 3 + turn]);
                if copied_after.contains(&(turn as usize)) {
                    copies(&mut session);
                    assert!(saved_chats_bytes() > 0);
                }
            }
            drop(session);
            forget_saved_chats("copied");
            assert_eq!(saved_chats_bytes(), 0);
            ids
        };
        let plain = talks(&[]);
        assert_eq!(talks(&[0, 1, 2]), plain, "each time anew");
        assert_eq!(talks(&[0]), plain, "the copy is older than the chat");

        let mut session = session_with(Arc::clone(&engine), &store);
        {
            let mut host = host_of(&mut session, &store, &names).with_authority_scope(Some("project:copied:chat".into()));
            with_request(&mut host, |req| {
                let mut chat = req.session("m").reusable();
                say(&AVERAGE, req, &mut chat, Prompt(Tokens::from_ids(&[2, 9, 4])), 2, DraftPolicy::Off).unwrap();
            });
        }
        copies(&mut session);
        assert!(drop_saved_chats(1) > 0);
        copies(&mut session);
        // Locked: there's nothing to copy any more.
        forget_saved_chats("copied");
        copies(&mut session);
        assert_eq!(saved_chats_bytes(), 0);
        drop(session);
        assert_eq!(saved_chats_bytes(), 0);
    }
}

/// A chat that grows gets tensors of its new size. The copies of the old ones go first, so there's room for the new ones: half as much again
/// as the chat takes is enough.
#[test]
fn copies_of_a_chat_that_grew_make_way_for_the_new_ones() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let store = loaded(dir.path(), 5.0);
    let asks = |session: &mut AuthorSession, tokens: usize| {
        let ids: Vec<u32> = (0..tokens).map(|n| 2 + (n * 7 % 13) as u32).collect();
        let mut prompt = Tokens::from_ids(&ids);
        prompt.turn_boundaries = vec![tokens - 2];
        {
            let mut host = host_of(session, &store, &names).with_authority_scope(Some("project:grows:chat".into()));
            with_request(&mut host, |req| {
                let mut chat = req.session("m").reusable();
                say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 2, DraftPolicy::Off).unwrap();
            });
        }
        while session.copy_chats_ahead() {}
        // What copies are for: the state of the chat's last point, each tensor once.
        let earlier = session.llm_prefix_cache.only_in_earlier_points(&[]);
        let states = session.llm_prefix_cache.latest_first().into_iter().flat_map(|entry| entry.state.values());
        states.filter(|tensor| !earlier.contains(&tensor.id())).map(|tensor| (tensor.id(), tensor.byte_len())).collect::<BTreeMap<_, _>>()
    };
    for engine in engines() {
        let size = |state: &BTreeMap<u64, u64>| state.values().sum::<u64>();
        let last = {
            let mut session = session_with(Arc::clone(&engine), &store);
            let first = asks(&mut session, 40);
            assert_eq!(saved_chats_bytes(), size(&first));
            let last = asks(&mut session, 900);
            assert!(first.keys().all(|id| !last.contains_key(id)), "it didn't grow");
            assert_eq!(saved_chats_bytes(), size(&last), "none of the old ones is left");
            size(&last)
        };
        forget_saved_chats("grows");

        let mut session = session_with(Arc::clone(&engine), &store);
        session.backend_mut().set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit((last * 3 / 2) as usize));
        asks(&mut session, 40);
        asks(&mut session, 900);
        assert_eq!(saved_chats_bytes(), last);
        drop(session);
        forget_saved_chats("grows");
    }
}

/// A chat that came back with its model goes on from what lies in RAM. Once later points replace that, its RAM is kept for the next copy, as
/// unlocking it holds up the question that is being read.
#[test]
fn the_ram_of_a_replaced_point_goes_to_the_next_copy() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let store = loaded(dir.path(), 7.0);
    let asks = |session: &mut AuthorSession, ids: &mut Vec<u32>| {
        let mut prompt = Tokens::from_ids(ids);
        prompt.turn_boundaries = vec![ids.len() - 2];
        let mut host = host_of(session, &store, &names).with_authority_scope(Some("project:replaced:chat".into()));
        let said = with_request(&mut host, |req| {
            let mut chat = req.session("m").reusable();
            say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 2, DraftPolicy::Off).unwrap()
        });
        ids.extend(said.tokens);
        ids.extend([7, 3]);
        said.usage.cached
    };
    for engine in engines() {
        let mut ids = vec![2, 9, 4, 11, 6, 13, 8, 15, 10];
        asks(&mut session_with(Arc::clone(&engine), &store), &mut ids);
        assert!(saved_chats_bytes() > 0);
        let mut session = session_with(Arc::clone(&engine), &store);
        assert!(asks(&mut session, &mut ids) >= 7);
        assert_eq!(saved_chats_bytes(), 0, "all are back");
        assert!(asks(&mut session, &mut ids) >= 7);
        assert!(saved_chats_bytes() > 0, "the first point is replaced");
        while session.copy_chats_ahead() {}
        let earlier = session.llm_prefix_cache.only_in_earlier_points(&[]);
        let states = session.llm_prefix_cache.latest_first().into_iter().flat_map(|entry| entry.state.values());
        let on_device = |tensor: &DeviceTensorId| session.tensor_store().idle_bytes_on_device(tensor).expect("only the saved chat has it");
        let latest: BTreeMap<_, _> = states.filter(|tensor| !earlier.contains(&tensor.id())).map(|tensor| (tensor.id(), on_device(tensor))).collect();
        assert!(latest.values().any(|&bytes| bytes > 0));
        assert_eq!(saved_chats_bytes(), latest.values().sum::<u64>(), "each has its copy, and nothing of an old one is left");
        session.forget_llm_prefix_scope("replaced");
        assert_eq!(saved_chats_bytes(), 0);
        drop(session);
        forget_saved_chats("replaced");
    }
}

/// Where blocks are copied in, what a chat's earlier points keep had to leave the card before the next answer began, nearly 2 ms for each
/// tensor. Fails if any of it is still there once the model had time, if the last point leaves too, or if an answer changes. While
/// everything has room nothing leaves.
#[test]
fn earlier_points_leave_the_card_while_nothing_waits() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let (store, names) = weights();
    for i in 0..LAYERS {
        store.insert_f32("m", &format!("layers.{i}.heavy"), [LAYER], &vec![0.0; LAYER]).unwrap();
    }
    let talk = |session: &mut AuthorSession, limit: Option<u64>| {
        session.backend_mut().config_mut().oom_limit_bytes = limit;
        let mut ids = vec![2, 9, 4, 11, 6, 13, 8, 15, 10];
        for turn in 0..3 {
            let mut prompt = Tokens::from_ids(&ids);
            prompt.turn_boundaries = vec![ids.len() - 2];
            let said = {
                let mut host = host_of(session, &store, &names).with_authority_scope(Some("project:ahead:chat".into()));
                with_request(&mut host, |req| {
                    let mut chat = req.session("m").reusable();
                    say(&STACKED_ANEW, req, &mut chat, Prompt(prompt), 4, DraftPolicy::Off).unwrap()
                })
            };
            assert_eq!(said.usage.cached > 0, turn > 0);
            ids.extend(said.tokens);
            ids.extend([7, 3]);
            session.settle_request_keep_warm(true);
            while session.copy_chats_ahead() {}
            let store = session.tensor_store();
            assert_eq!(store.earlier_point_on_device().is_some(), limit.is_none(), "{turn}");
            let last = session.llm_prefix_cache.latest_first()[0];
            assert!(last.state.values().all(|tensor| !store.is_in_host_ram_tier(tensor).unwrap()), "{turn}");
        }
        ids
    };
    for engine in engines() {
        let mut whole = session_with(Arc::clone(&engine), &store);
        let said = talk(&mut whole, None);
        let limit = whole.peak_plan_vram_bytes() - 2 * LAYER_BYTES + bytes_beside(&mut whole);
        drop(whole);
        forget_saved_chats("ahead");
        let mut session = session_with(engine, &store);
        assert_eq!(talk(&mut session, Some(limit)), said);
        assert!(session.stats().streamed_bytes_h2d_total > 0, "all blocks have room");
        drop(session);
        forget_saved_chats("ahead");
    }
}

/// A message was stopped while it was read, so the point it went on from is still the chat's last: its copy stays, and it leaves as one.
#[test]
fn a_stopped_message_leaves_no_earlier_point() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let store = loaded(dir.path(), 6.0);
    for engine in engines() {
        for copied in [true, false] {
            let mut session = session_with(Arc::clone(&engine), &store);
            {
                let mut host = host_of(&mut session, &store, &names).with_authority_scope(Some("project:stopped:chat".into()));
                with_request(&mut host, |req| {
                    let mut chat = req.session("m").reusable();
                    say(&AVERAGE, req, &mut chat, Prompt(Tokens::from_ids(&[2, 9, 4])), 2, DraftPolicy::Off).unwrap();
                });
            }
            while copied && session.copy_chats_ahead() {}
            let copies = saved_chats_bytes();
            assert_eq!(copies > 0, copied);

            let saved = session.llm_prefix_cache.latest_first()[0].clone();
            let tensors: Vec<u64> = saved.state.values().map(DeviceTensorId::id).collect();
            let end = saved.consumed + 1;
            let message = LlmPrefixQuery {
                authority_scope: saved.authority_scope,
                role: saved.role,
                model_ptr: saved.model_ptr,
                config_digest: saved.config_digest,
                weights_revision: saved.weights_revision,
                adapter_digest: saved.adapter_digest,
                template_id: saved.template_id,
                tokens: [&saved.tokens[..], &[7, 3]].concat(),
                positions: [&saved.positions[..], &[end as i32 - 1, end as i32]].concat(),
                mrope_positions: None,
                kinds: [&saved.kinds[..], &[TokenKind::Text; 2]].concat(),
                media_spans: Vec::new(),
                drafts: DraftPolicy::Off,
            };
            let reads = session.will_be_saved(message, end);
            assert!(tensors.iter().all(|&tensor| session.tensor_store().is_earlier_point(tensor)));
            drop(reads);
            while copied && session.copy_chats_ahead() {}
            assert_eq!(saved_chats_bytes(), copies);
            drop(session);
            let left = crate::author::saved_chats::take(&store.content().unwrap());
            let earlier: Vec<bool> = left.iter().flat_map(|left| &left.chats).map(|chat| chat.earlier).collect();
            assert_eq!(earlier, [false], "copied before: {copied}");
        }
    }
}

/// What a model had read of a chat is there again after another model had the card (cr-663), also when it's loaded anew then: for that
/// chat's project and those weights, until that project is locked or RAM is short.
#[test]
fn a_saved_chat_outlives_its_model() {
    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let mut prompt = Tokens::from_ids(&[2, 9, 4, 11, 6, 13, 8, 15, 10]);
    prompt.turn_boundaries = vec![7];
    let asks = |session: &mut AuthorSession, store: &Arc<CheckpointWeightStore>, project: &str| {
        let mut host = host_of(session, store, &names).with_authority_scope(Some(format!("project:{project}:chat")));
        let said = with_request(&mut host, |req| {
            let mut chat = req.session("m").reusable();
            say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 6, DraftPolicy::Off).unwrap()
        });
        (said.tokens, said.usage.cached)
    };
    for engine in engines() {
        // The model is loaded anew for each question, and nothing of it is left after.
        let anew = |last: f32, project: &str| {
            let store = loaded(dir.path(), last);
            asks(&mut session_with(Arc::clone(&engine), &store), &store, project)
        };
        let (first, read) = anew(1.0, "mine");
        assert_eq!(read, 0);
        for _ in 0..2 {
            let (again, read) = anew(1.0, "mine");
            assert_eq!(again, first);
            assert!(read >= 7, "{read}");
        }
        assert_eq!((anew(2.0, "mine").1, anew(1.0, "other").1), (0, 0));

        assert!(forget_saved_chats("mine") > 0);
        assert_eq!(anew(1.0, "mine").1, 0);
        assert!(anew(1.0, "other").1 >= 7);
        assert!(saved_chats_bytes() > 0);
        drop_saved_chats(usize::MAX);
        assert_eq!((anew(1.0, "mine").1, anew(1.0, "other").1), (0, 0));

        let store = loaded(dir.path(), 1.0);
        let mut session = session_with(Arc::clone(&engine), &store);
        assert!(asks(&mut session, &store, "mine").1 >= 7);
        // Another model needs a byte more than there is, then all it can get.
        for needs in [session.backend().idle_scratch_bytes() + 1, usize::MAX] {
            assert_eq!(saved_chats_bytes(), 0, "all are with their model");
            session.reclaim_idle_storage(needs);
            assert!(saved_chats_bytes() > 0);
            let (again, read) = asks(&mut session, &store, "mine");
            assert_eq!(again, first);
            assert!(read >= 7, "{read}");
        }
        // Locked while its model answers another project, which can't hear of it then.
        forget_saved_chats("mine");
        assert!(asks(&mut session, &store, "other").1 >= 7);
        session.settle_request_keep_warm(true);
        assert_eq!(asks(&mut session, &store, "mine").1, 0);
        drop(session);
        for project in ["mine", "other"] {
            forget_saved_chats(project);
        }
    }
}

/// With and without a LoRA a model has one session. What it read of a chat with the LoRA is for the LoRA alone, on the card and in RAM.
#[test]
fn a_saved_chat_is_for_the_lora_it_was_read_with() {
    use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use crate::author::weights::AdapterOverlay;

    let _alone = LEAVES_CHATS.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let (_, names) = weights();
    let mut prompt = Tokens::from_ids(&[2, 9, 4, 11, 6, 13, 8, 15, 10]);
    prompt.turn_boundaries = vec![7];
    // Every token's row in the table, so what is kept of a chat is another too.
    let up: Vec<f32> = (0..VOCAB).map(|i| (i * 31 % 17) as f32 - 8.0).collect();
    let layer = LoraLayerDelta::new("token_embd", D, VOCAB, 1, 1.0, vec![0.5; D], up, None, LoraFormat::StandardLora).unwrap();
    let lora = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers("lora", LoraFormat::StandardLora, 1.0, vec![layer])));
    let binds = |session: &mut AuthorSession, with: bool| {
        let stack = with.then(|| ("lora".to_owned(), AdapterOverlay::from_lora_set(Arc::clone(&lora))));
        session.set_adapter_stack(stack.into_iter().collect()).unwrap();
    };
    let asks = |session: &mut AuthorSession, store: &CheckpointWeightStore, project: &str| {
        let mut host = host_of(session, store, &names).with_authority_scope(Some(format!("project:{project}:chat")));
        let said = with_request(&mut host, |req| {
            let mut chat = req.session("m").reusable();
            say(&AVERAGE, req, &mut chat, Prompt(prompt.clone()), 6, DraftPolicy::Off).unwrap()
        });
        (said.tokens, said.usage.cached)
    };
    for engine in engines() {
        let fresh = [false, true].map(|with| {
            let store = loaded(dir.path(), 1.0);
            let mut session = session_with(Arc::clone(&engine), &store);
            binds(&mut session, with);
            asks(&mut session, &store, "fresh").0
        });
        forget_saved_chats("fresh");
        assert_ne!(fresh[0], fresh[1], "the LoRA changes nothing here");

        // Its chats stay on the card, or leave it at every change.
        for leaves in [false, true] {
            let store = loaded(dir.path(), 1.0);
            let mut session = session_with(Arc::clone(&engine), &store);
            for (turn, with) in [true, false, true, false].into_iter().enumerate() {
                binds(&mut session, with);
                let (said, read) = asks(&mut session, &store, "turns");
                assert_eq!(said, fresh[usize::from(with)], "turn {turn}, chats leave: {leaves}");
                // Those in RAM are there again once their LoRA is.
                assert_eq!(read >= 7, leaves && turn >= 2, "turn {turn}, chats leave: {leaves}: {read}");
                assert!(asks(&mut session, &store, "turns").1 >= 7);
                if leaves {
                    session.reclaim_idle_storage(usize::MAX);
                }
            }
            drop(session);
            forget_saved_chats("turns");
        }

        // The LoRA goes, and before the session hears of it, its model has to leave the card.
        let store = loaded(dir.path(), 1.0);
        let mut session = session_with(Arc::clone(&engine), &store);
        binds(&mut session, true);
        asks(&mut session, &store, "between");
        store.clear_adapters();
        session.reclaim_idle_storage(usize::MAX);
        assert_eq!(saved_chats_bytes(), 0, "nothing says whose they are");
        binds(&mut session, false);
        assert_eq!(asks(&mut session, &store, "between"), (fresh[0].clone(), 0));
        drop(session);
        forget_saved_chats("between");
    }
}

#[test]
fn upfront_unsupported_grammar_midflight_streaming_and_unconstrained_capacity_stop() {
    let (store, names) = weights();
    let prompt = Tokens::from_ids(&[2, 9, 4, 11, 6, 13]);

    // 1. Upfront refusal of `Grammar::Regex` / `Grammar::Lark` before prefill (zero recordings).
    for bad in [Grammar::Regex("[0-9]+".into()), Grammar::Lark("start: /[a-z]+/".into())] {
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names);
        let opts = GenerateOptions { max_tokens: 4, grammar: Some(bad), ..GenerateOptions::default() };
        let (res, consumed) = with_request(&mut host, |req| {
            let mut s = req.session("m");
            let r = block_on(req.generate(&mut s, &prompt, &AVERAGE, &opts));
            (r, s.consumed)
        });
        assert!(matches!(res, Err(AuthorError::Unsupported { .. })), "{res:?}");
        assert_eq!((consumed, host.llm_stats().graph_recordings), (0, 0));
    }

    // 2. `Generating::next_event()` delivers committed visible first delta before completion.
    {
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names);
        let opts = GenerateOptions {
            max_tokens: 6,
            stream: Stream::Parts,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let (first, unfinished, out) = with_request(&mut host, |req| {
            let cancel = req.cancel_token();
            let mut s = req.session("m");
            let mut generating = req.generate(&mut s, &prompt, &AVERAGE, &opts);
            let first = generating.next_event().expect("first committed visible delta");
            let unfinished = !generating.is_finished();
            cancel.cancel();
            (first, unfinished, block_on(generating).unwrap())
        });
        assert!(matches!(&first.part, Part::Text(t) if !t.is_empty()), "{first:?}");
        assert!(unfinished, "generation must still be in flight when first delta arrives");
        assert_eq!((out.stop, out.tokens.len()), (StopReason::Cancelled, 1));
    }

    // 3. Unconstrained `kv_growth_oom` returns `StopReason::Capacity { retryable: true }` preserving partial tokens.
    {
        struct SuppressEos;
        impl LlmLogitFilter for SuppressEos {
            fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
                logits[1] = f32::NEG_INFINITY;
                Ok(())
            }
            fn commit_token(&mut self, _: u32) -> AuthorResult<()> {
                Ok(())
            }
        }
        let mut sess = session_with(Engine::cpu(SmArch::Sm120), &store);
        let mut host = host_of(&mut sess, &store, &names)
            .with_logit_filter(SuppressEos)
            .with_speculative_repair_fault("kv_growth_oom");
        let long_prompt = Tokens::from_ids(&words(253));
        let out = with_request(&mut host, |req| {
            let mut s = req.session("m");
            say(&AVERAGE, req, &mut s, Prompt(long_prompt), 16, DraftPolicy::Off).unwrap()
        });
        assert!(matches!(out.stop, StopReason::Capacity { retryable: true, .. }), "{:?}", out.stop);
        assert!(!out.tokens.is_empty() && out.tokens.len() < 16, "got {} tokens", out.tokens.len());
    }
}

/// Two chats of a model that can't cut its state back, so each has two points, in turns. While one is answered, RAM is asked for all
/// that didn't lie there before. What goes is the older point of a chat, not the only one of the other, from RAM or still on the device.
/// Where the device has room for little more than one, RAM is asked as a question begins: then the point goes that it went on from.
/// Or RAM has room for one and isn't asked: what leaves the device then takes only the places it lacks.
#[test]
fn two_chats_in_turns_both_stay() {
    #[derive(Clone, Copy, PartialEq)]
    enum Asked {
        Within,
        First,
        Never,
    }
    use Asked::*;
    let (store, names) = weights();
    for (eighths_on_device, eighths_in_ram, when) in
        [(18, 99, Within), (20, 99, Within), (22, 99, Within), (12, 99, First), (13, 8, Never), (14, 8, Never)]
    {
        let mut session = session_with(Engine::cpu(SmArch::Sm120), &store);
        let ram = varena::PinnedHostBudget::with_limit(1 << 30);
        session.backend_mut().set_host_ram_tier_budget(Arc::clone(&ram));
        let host = &mut host_of(&mut session, &store, &names);
        let mut chats = [1, 2].map(|seed| text(host, seed, 64));
        let turn = |host: &mut SessionRequestHost<'_>, ids: &mut Vec<u32>, room: usize, owed: usize| {
            let mut prompt = Tokens::from_ids(ids);
            prompt.turn_boundaries = vec![ids.len() - 2];
            let mut asked = usize::from(owed > 0);
            ram.owe(owed, 0);
            let said = with_request(host, |req| {
                let mut s = req.session("m").reusable();
                let opts = GenerateOptions { max_tokens: 6, draft: DraftPolicy::Off, ..GenerateOptions::default() };
                let mut writes = req.generate(&mut s, &prompt, &AVERAGE, &opts);
                while writes.step_one() {
                    let over = ram.used_bytes().saturating_sub(room);
                    if over > 0 {
                        ram.owe(over, 0);
                        asked += 1;
                    }
                }
                block_on(writes).unwrap()
            });
            ids.extend(&said.tokens);
            ids.extend([20, 9]);
            (said.usage.cached, asked)
        };
        turn(host, &mut chats[0], usize::MAX, 0);
        let chat = saved_size(host.session());
        let steps = host.session().peak_plan_vram_bytes();
        host.session_mut().backend_mut().config_mut().oom_limit_bytes = Some(steps + chat * eighths_on_device / 8);
        ram.set_limit_bytes((chat * eighths_in_ram / 8) as usize);
        turn(host, &mut chats[1], usize::MAX, 0);
        let (room, owed) = (if when == Within { ram.used_bytes() } else { usize::MAX }, usize::from(when == First));
        let mut asked = 0;
        for question in 0..6 {
            // The point saved last is before the last two words of the message then.
            let saved = chats[question % 2].len() - 10;
            let (cached, times) = turn(host, &mut chats[question % 2], room, owed);
            assert_eq!(cached as usize, saved, "question {question}, {eighths_on_device}/8 of a chat on the device, {eighths_in_ram}/8 in RAM");
            asked += times;
        }
        assert!(when == Never || asked >= 5, "RAM was asked {asked} times");
    }
}

/// Two answers go on from the same point of a chat. It's an earlier one until neither is left, saved or not. While they read it, it
/// counts as given back, and another chat's only point stays, unless others have to have the RAM. Not if one writes on behind it.
#[test]
fn a_point_is_an_earlier_one_while_a_message_will_be_saved_behind_it() {
    let mut session = session_with(Engine::cpu(SmArch::Sm120), &weights().0);
    let point = session.import_tensor(TensorDesc::contiguous([1], DType::F32), &[0; 4]).unwrap();
    session.retain_saved(&point, 2).unwrap();
    session.release_tensor(&point).unwrap();
    let kept = BTreeMap::from([((0, "average"), (Keep::Latest, point.clone()))]);
    let kinds = vec![TokenKind::Text; 4];
    session.store_llm_prefix(CachedPrefixEntry {
        consumed: 2,
        next_turn_at: 2,
        tokens: vec![1, 2],
        positions: vec![0, 1],
        kinds: kinds[..2].to_vec(),
        state: ModelState { target: State { cap: 0, kept }, head: None },
        ..Default::default()
    });
    let message = LlmPrefixQuery {
        authority_scope: None,
        role: String::new(),
        model_ptr: 0,
        config_digest: [0; 32],
        weights_revision: 0,
        adapter_digest: 0,
        template_id: None,
        tokens: vec![1, 2, 3, 4],
        positions: vec![0, 1, 2, 3],
        mrope_positions: None,
        kinds,
        media_spans: Vec::new(),
        drafts: DraftPolicy::Off,
    };
    let mut answers = Vec::from([(); 2].map(|()| session.will_be_saved(message.clone(), 3)));

    let ram = varena::PinnedHostBudget::with_limit(8);
    session.backend_mut().set_host_ram_tier_budget(Arc::clone(&ram));
    session.retain_tensor(&point).unwrap();
    session.backend_mut().tensor_store_and_engine_mut().0.evict_to_host_ram_cpu(&point).unwrap();
    let another_chat = |session: &mut AuthorSession| {
        let other = session.import_tensor(TensorDesc::contiguous([1], DType::F32), &[0; 4]).unwrap();
        session.retain_saved(&other, 2).unwrap();
        session.release_tensor(&other).unwrap();
        session.backend_mut().tensor_store_and_engine_mut().0.evict_to_host_ram_cpu(&other).unwrap();
        other
    };
    let mut other = another_chat(&mut session);
    for (needed, writes_behind, stays) in [(0, false, true), (1, false, false), (0, true, false)] {
        if !session.tensor_store().has(&other) {
            other = another_chat(&mut session);
        }
        assert!(!writes_behind || session.backend_mut().write_behind(&point, (1, 1), 2));
        ram.owe(1, needed);
        session.give_back_idle();
        assert_eq!((session.tensor_store().has(&other), ram.owed_bytes()), (stays, (0, 0)), "{needed} B can't wait, writes: {writes_behind}");
        assert!(session.tensor_store().has(&point));
    }
    for left in [2, 1, 0] {
        answers.truncate(left);
        session.give_back_idle();
        assert_eq!(session.tensor_store().is_earlier_point(point.id()), left > 0, "{left} answers");
    }
}
