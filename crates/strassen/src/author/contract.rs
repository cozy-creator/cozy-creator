//! Auto-derived weight contracts from recorded [`OpGraph`]s and authoritative checkpoint/LoRA
//! fit checks (`cr-439` / `xs-283`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use cozytensors::format::decode::{PartMetadata, check_metadata};
use cozytensors::ExecLayout;
use serde::{Deserialize, Serialize};
use tensorfs::format::{Body, Dtype as CozyDtype, Header, Tensor};

use crate::author::net::{AuthorError, AuthorResult};
use crate::exec::graph::{
    OpGraph, OpKind, OpNode, WeightEncoding as Enc, WeightFidelity, WeightFidelityMask, WeightRef,
};

/// Current serialized schema version of [`WeightContract`].
pub const WEIGHT_CONTRACT_SCHEMA_VERSION: u32 = 1;

const EXACT_ENCS: &[Enc] = &[Enc::Bf16, Enc::F16, Enc::F32];

/// One logical weight requirement derived from recorded [`OpGraph`] paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractWeight {
    pub slot: String,
    pub key: String,
    pub shape: Vec<usize>,
    pub allowed_encodings: Vec<Enc>,
    pub required: bool,
    pub optional_for_ops: Vec<String>,
    pub tied_to: Option<String>,
    pub quantizable: bool,
}

/// Canonical weight contract emitted strictly in deterministic first-use order (`xs-283`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightContract {
    pub schema_version: u32,
    pub variant: String,
    pub operations: Vec<String>,
    pub weights: Vec<ContractWeight>,
}

impl WeightContract {
    pub fn weight(&self, slot: &str, key: &str) -> Option<&ContractWeight> {
        self.weights.iter().find(|w| w.slot == slot && w.key == key)
    }
    pub fn weights_for_slot<'a>(
        &'a self,
        slot: &'a str,
    ) -> impl Iterator<Item = &'a ContractWeight> {
        self.weights.iter().filter(move |w| w.slot == slot)
    }
}

/// Concrete mismatch found while checking a checkpoint header or LoRA adapter against a contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitMismatch {
    pub slot: String,
    pub key: String,
    pub expected: String,
    pub actual: String,
    pub reason: String,
}

/// Authoritative compatibility report returned by [`check_header_fit`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitReport {
    pub fits: bool,
    pub enabled_operations: Vec<String>,
    pub mismatches: Vec<FitMismatch>,
    pub unused_checkpoint_extras: Vec<String>,
}

impl FitReport {
    pub fn fits_operation(&self, op: &str) -> bool {
        self.enabled_operations.iter().any(|o| o == op)
    }
}

/// Default quantizability predicate: rank >= 2 non-bias, non-norm projection/conv weights.
pub fn default_quantizable(_slot: &str, key: &str, shape: &[usize]) -> bool {
    shape.len() >= 2 && !key.ends_with(".bias") && !key.contains("norm")
}

/// Deterministic first-use [`WeightContract`] builder (`Vec` order + `BTreeMap` lookup; zero `HashMap`).
#[derive(Default)]
pub struct ContractBuilder {
    variant: String,
    operations: Vec<String>,
    op_cases: BTreeMap<String, usize>,
    entries: Vec<(ContractWeight, BTreeMap<String, usize>)>,
    index: BTreeMap<(String, String), usize>,
}

impl ContractBuilder {
    pub fn new(variant: impl Into<String>) -> Self {
        Self {
            variant: variant.into(),
            ..Self::default()
        }
    }

    pub fn add_operation<F>(&mut self, op: &str, g: &OpGraph, pred: &F) -> AuthorResult<&mut Self>
    where
        F: Fn(&str, &str, &[usize]) -> bool,
    {
        if op.is_empty() {
            return Err(inv_op("weight_contract", "empty operation name"));
        }
        let op_s = op.to_owned();
        if !self.op_cases.contains_key(&op_s) {
            self.operations.push(op_s.clone());
        }
        *self.op_cases.entry(op_s.clone()).or_insert(0) += 1;

        let mut seen = BTreeSet::new();
        for node in &g.nodes {
            for (w, shape, proj, f32_only) in node_weights(g, node)? {
                let det = node.precision.require_deterministic;
                let q = proj && !det && pred(&w.slot, &w.key, &shape);
                let allowed = allowed_encs(node, w, proj && q, f32_only)?;
                let key = (w.slot.clone(), w.key.clone());
                let idx = if let Some(&i) = self.index.get(&key) {
                    let cur = &mut self.entries[i].0;
                    if cur.shape != shape {
                        let expected = cur.shape.clone();
                        return Err(AuthorError::WeightShapeMismatch {
                            slot: key.0,
                            key: key.1,
                            expected,
                            actual: shape,
                        });
                    }
                    cur.allowed_encodings.retain(|e| allowed.contains(e));
                    if cur.allowed_encodings.is_empty() {
                        let m = format!("disjoint {}:{}", key.0, key.1);
                        return Err(inv_op("weight_contract", m));
                    }
                    cur.quantizable &= q;
                    i
                } else {
                    let i = self.entries.len();
                    let (slot, k) = key.clone();
                    let cw = ContractWeight {
                        slot,
                        key: k,
                        shape,
                        allowed_encodings: allowed,
                        required: false,
                        optional_for_ops: vec![],
                        tied_to: None,
                        quantizable: q,
                    };
                    self.entries.push((cw, BTreeMap::new()));
                    self.index.insert(key, i);
                    i
                };
                if seen.insert(idx) {
                    *self.entries[idx].1.entry(op_s.clone()).or_insert(0) += 1;
                }
            }
        }
        Ok(self)
    }

    pub fn build(self) -> AuthorResult<WeightContract> {
        if self.variant.is_empty() || self.operations.is_empty() {
            return Err(inv_op("weight_contract", "variant and >= 1 op required"));
        }
        let (ops, cases) = (&self.operations, &self.op_cases);
        let mut weights = Vec::with_capacity(self.entries.len());
        for (mut w, hits) in self.entries {
            let req: Vec<_> = ops
                .iter()
                .filter(|o| hits.get(*o) == Some(&cases[*o]))
                .cloned()
                .collect();
            w.required = req.len() == ops.len();
            if !w.required {
                w.optional_for_ops = req;
            }
            weights.push(w);
        }
        Ok(WeightContract {
            schema_version: WEIGHT_CONTRACT_SCHEMA_VERSION,
            variant: self.variant,
            operations: self.operations,
            weights,
        })
    }
}

/// Derive a canonical first-use [`WeightContract`] across ordered `(operation, &OpGraph)` inputs.
pub fn derive_weight_contract_from_graphs<F: Fn(&str, &str, &[usize]) -> bool>(
    variant: impl Into<String>,
    op_graphs: &[(&str, &OpGraph)],
    quantizable_pred: F,
) -> AuthorResult<WeightContract> {
    let mut b = ContractBuilder::new(variant);
    for &(op, g) in op_graphs {
        b.add_operation(op, g, &quantizable_pred)?;
    }
    b.build()
}

struct Mms<'a>(&'a str, Vec<FitMismatch>);
impl<'a> Mms<'a> {
    fn push(&mut self, k: &str, e: &str, a: &str, r: &str) {
        self.1.push(FitMismatch {
            slot: self.0.into(),
            key: k.into(),
            expected: e.into(),
            actual: a.into(),
            reason: r.into(),
        });
    }
    fn fail(self) -> FitReport {
        FitReport {
            mismatches: self.1,
            ..Default::default()
        }
    }
}

/// Authoritative fit check validating a `cozytensors/2` [`Header`] against `contract` for `slot`.
pub fn check_header_fit(contract: &WeightContract, slot: &str, header: &Header) -> FitReport {
    let slot_ws: Vec<_> = contract.weights_for_slot(slot).collect();
    let mut mms = Mms(slot, Vec::new());
    if slot_ws.is_empty() && !contract.weights.is_empty() {
        mms.push("", "declared slot", slot, "no weights for slot");
        return mms.fail();
    }
    let single = (header.components().len() == 1).then(|| &header.components()[0]);
    let Some(comp) = header.component(slot).or(single) else {
        mms.push("", slot, "missing", "missing component");
        return mms.fail();
    };

    let by_key: BTreeMap<_, _> = comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();
    let (mut exp_keys, mut dis_ops, mut dis_all) = (BTreeSet::new(), BTreeSet::new(), false);

    for cw in &slot_ws {
        exp_keys.insert(cw.key.as_str());
        exp_keys.extend(cw.tied_to.as_deref());
        let tied = cw.tied_to.as_deref().and_then(|k| by_key.get(k).copied());
        let Some(t) = by_key.get(cw.key.as_str()).copied().or(tied) else {
            let e = format!("{:?}", cw.shape);
            if cw.required {
                dis_all = true;
                mms.push(&cw.key, &e, "missing", "missing required weight");
            } else if !cw.optional_for_ops.is_empty() {
                dis_ops.extend(cw.optional_for_ops.iter().cloned());
                let r = format!("missing for {}", cw.optional_for_ops.join(", "));
                mms.push(&cw.key, &e, "missing", &r);
            }
            continue;
        };
        let exp_s: Vec<u64> = cw.shape.iter().map(|&d| d as u64).collect();
        let mut bad = t.shape != exp_s;
        if bad {
            let (e, a) = (format!("{exp_s:?}"), format!("{:?}", t.shape));
            mms.push(&cw.key, &e, &a, "shape mismatch");
        }
        let encs = format!("{:?}", cw.allowed_encodings);
        match validate_tensor_encoding(t) {
            Ok(enc) if !cw.allowed_encodings.contains(&enc) => {
                bad = true;
                mms.push(&cw.key, &encs, enc.as_str(), "disallowed encoding");
            }
            Err(why) => {
                bad = true;
                let a = match &t.body {
                    Body::Data(_) => format!("plain {}", t.dtype),
                    Body::Encoded { encoding, .. } => encoding.scheme.clone(),
                };
                mms.push(&cw.key, &encs, &a, &why);
            }
            Ok(_) => {}
        }
        if bad && (cw.required || cw.optional_for_ops.is_empty()) {
            dis_all = true;
        } else if bad {
            dis_ops.extend(cw.optional_for_ops.iter().cloned());
        }
    }
    let extras = comp
        .tensors
        .iter()
        .filter(|t| !exp_keys.contains(t.key.as_str()));
    let unused_checkpoint_extras = extras.map(|t| t.key.clone()).collect();
    let ops = contract
        .operations
        .iter()
        .filter(|o| !dis_all && !dis_ops.contains(o.as_str()));
    let enabled_operations: Vec<_> = ops.cloned().collect();
    let fits = if contract.operations.is_empty() {
        mms.1.is_empty()
    } else {
        !enabled_operations.is_empty()
    };
    FitReport {
        fits,
        enabled_operations,
        mismatches: mms.1,
        unused_checkpoint_extras,
    }
}

/// Authoritatively validate LoRA targets `(target_key, in_features, out_features, rank)`.
/// Rejects partial attachment: every target must exist with matching dims and `rank > 0`.
pub fn check_lora_fit(
    contract: &WeightContract,
    slot: &str,
    lora_targets: &[(String, usize, usize, usize)],
) -> Result<(), Vec<FitMismatch>> {
    let by_key: BTreeMap<_, _> = contract
        .weights_for_slot(slot)
        .map(|w| (w.key.as_str(), w))
        .collect();
    let mut mms = Mms(slot, Vec::new());
    for (k, in_f, out_f, rank) in lora_targets {
        if *rank == 0 {
            mms.push(k, "rank > 0", "0", "LoRA rank must be positive");
        }
        if *in_f == 0 || *out_f == 0 {
            let a = format!("({in_f},{out_f})");
            mms.push(k, "in,out > 0", &a, "zero dim");
        }
        let stem = (!k.ends_with(".weight")).then(|| format!("{k}.weight"));
        let by_stem = stem.as_deref().and_then(|s| by_key.get(s).copied());
        let Some(base) = by_key.get(k.as_str()).copied().or(by_stem) else {
            mms.push(k, "base weight", "missing", "LoRA target missing");
            continue;
        };
        let b_in = base.shape.get(1..).map(|s| s.iter().product::<usize>());
        if base.shape.len() < 2 || base.shape[0] != *out_f || b_in != Some(*in_f) {
            let (e, a) = (format!("{:?}", base.shape), format!("[{out_f},{in_f}]"));
            mms.push(k, &e, &a, "LoRA dim mismatch");
        }
    }
    if mms.1.is_empty() { Ok(()) } else { Err(mms.1) }
}

fn validate_tensor_encoding(tensor: &Tensor) -> Result<Enc, String> {
    let Body::Encoded { encoding, parts } = &tensor.body else {
        return match &tensor.dtype {
            CozyDtype::BF16 => Ok(Enc::Bf16),
            CozyDtype::F16 => Ok(Enc::F16),
            CozyDtype::F32 => Ok(Enc::F32),
            CozyDtype::F8_E4M3 | CozyDtype::F8_E5M2 => Err("plain fp8 missing scale".into()),
            other => Err(format!("unsupported plain dtype {other}")),
        };
    };
    let meta: Vec<_> = parts
        .iter()
        .map(|p| {
            let len = usize::try_from(p.length).unwrap_or(usize::MAX);
            PartMetadata {
                role: &p.role,
                dtype: &p.dtype,
                shape: &p.shape,
                len,
            }
        })
        .collect();
    check_metadata(&tensor.dtype, &tensor.shape, encoding, &meta).map_err(|e| e.to_string())?;
    let cols = tensor.shape.last().copied().unwrap_or(0);
    let rot = encoding
        .params
        .get("rotation_size")
        .and_then(|v| v.as_u64());
    if matches!(encoding.scheme.as_str(), "int8.convrot" | "w4a8.convrot")
        && rot.is_some_and(|r| r == 0 || !cols.is_multiple_of(r))
    {
        return Err("cols not divisible by rotation_size".into());
    }
    match encoding.scheme.as_str() {
        "int8.rowwise" | "int8.tensorwise" => Ok(Enc::Int8),
        _ => match ExecLayout::validate_canonical(tensor).map_err(|e| e.to_string())? {
            ExecLayout::Fp8Rowwise | ExecLayout::Fp8Tensorwise => Ok(Enc::Fp8),
            ExecLayout::Int8ConvRot => Ok(Enc::Int8),
            ExecLayout::W4a8ConvRot => Ok(Enc::W4a8),
            ExecLayout::Nvfp4 | ExecLayout::SvdqNvfp4 => Ok(Enc::NvFp4),
            ExecLayout::Ggml(quant) => Ok(quant.into()),
            ExecLayout::Plain(_) => Err("unexpected plain layout".into()),
        },
    }
}

fn allowed_encs(n: &OpNode, w: &WeightRef, quant_ok: bool, f32: bool) -> AuthorResult<Vec<Enc>> {
    let m = n.precision.allowed_weight_fidelity;
    let src = if f32 {
        &[Enc::F32][..]
    } else if !quant_ok {
        EXACT_ENCS
    } else if w.encoding.fidelity() == WeightFidelity::Exact && m == WeightFidelityMask::EXACT {
        return Ok(Enc::ALL.to_vec());
    } else {
        Enc::ALL
    };
    let out: Vec<_> = src
        .iter()
        .copied()
        .filter(|e| m.contains(e.fidelity()))
        .collect();
    if out.is_empty() || (f32 && w.encoding != Enc::F32) {
        return Err(inv_op(
            "weight_contract",
            format!("no legal encoding {}:{}", w.slot, w.key),
        ));
    }
    Ok(out)
}

fn inv_op(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: detail.into(),
    }
}

fn in_dim(g: &OpGraph, n: &OpNode, ax: Option<usize>) -> AuthorResult<usize> {
    let desc = n.inputs.first().and_then(|&id| g.value_desc(id));
    let s = &desc.ok_or_else(|| inv_op(&n.name, "bad input"))?.shape;
    let d = ax.map_or_else(|| s.last(), |i| s.get(i));
    d.copied().ok_or_else(|| inv_op(&n.name, "bad rank"))
}

type NodeWeight<'a> = (&'a WeightRef, Vec<usize>, bool, bool);

fn proj_w<'a>(refs: Vec<&'a WeightRef>, shape: Vec<usize>, out_dim: usize) -> Vec<NodeWeight<'a>> {
    let mut out = vec![(refs[0], shape, true, false)];
    out.extend(refs.get(1).map(|&b| (b, vec![out_dim], false, false)));
    out
}

fn conv_w<'a>(
    n: &OpNode,
    refs: Vec<&'a WeightRef>,
    (ic, oc, gr): (usize, usize, usize),
    k: &[usize],
) -> AuthorResult<Vec<NodeWeight<'a>>> {
    if gr == 0 || !ic.is_multiple_of(gr) {
        return Err(inv_op(&n.name, format!("invalid conv groups={gr}")));
    }
    let mut s = vec![oc, ic / gr];
    s.extend_from_slice(k);
    Ok(proj_w(refs, s, oc))
}

fn node_weights<'a>(g: &OpGraph, n: &'a OpNode) -> AuthorResult<Vec<NodeWeight<'a>>> {
    use OpKind::*;
    let refs = n.op.weight_refs();
    if refs.is_empty() || matches!(n.op, WeightH2D { .. }) {
        return Ok(vec![]);
    }
    let out = match &n.op {
        RmsNorm { .. }
        | LayerNorm { .. }
        | GroupNorm { .. }
        | BatchNorm2d { .. }
        | Modulate { .. }
        | QkNormRope { .. } => {
            let d = match &n.op {
                QkNormRope { head_dim, .. } => *head_dim,
                GroupNorm { .. } | BatchNorm2d { .. } => in_dim(g, n, Some(1))?,
                RmsNorm { streams, .. } => in_dim(g, n, None)? * streams,
                _ => in_dim(g, n, None)?,
            };
            refs.into_iter()
                .map(|w| (w, vec![d], false, false))
                .collect()
        }
        Linear {
            in_features: i,
            out_features: o,
            ..
        } => proj_w(refs, vec![*o, *i], *o),
        ModulateLinear {
            in_features: i,
            out_features: o,
            norm_weight,
            weight,
            bias,
            ..
        } => {
            let mut out = Vec::with_capacity(3);
            if let Some(nw) = norm_weight {
                out.push((nw, vec![*i], false, false));
            }
            out.push((weight, vec![*o, *i], true, false));
            if let Some(b) = bias {
                out.push((b, vec![*o], false, false));
            }
            out
        }
        Conv2d {
            in_channels: i,
            out_channels: o,
            kernel: k,
            groups: gr,
            ..
        }
        | DeformConv2d {
            in_channels: i,
            out_channels: o,
            kernel: k,
            groups: gr,
            ..
        } => conv_w(n, refs, (*i, *o, *gr), k)?,
        Conv3d {
            in_channels: i,
            out_channels: o,
            kernel: k,
            groups: gr,
            ..
        } => conv_w(n, refs, (*i, *o, *gr), k)?,
        CausalConv3d { in_channels: i, out_channels: o, kernel: k, norm, weight, bias, .. } => {
            let mut out: Vec<NodeWeight<'a>> =
                norm.iter().flat_map(|norm| [&norm.weight, &norm.bias]).map(|w| (w, vec![*i], false, false)).collect();
            out.extend(conv_w(n, std::iter::once(weight).chain(bias).collect(), (*i, *o, 1), k)?);
            out
        }
        ScaleSoftmaxRows { .. } => vec![(refs[0], vec![in_dim(g, n, Some(1))?, 1, 1], false, true)],
        WeightConst { .. } => {
            let d = n.outputs.first().and_then(|&id| g.value_desc(id));
            let s = d.ok_or_else(|| inv_op(&n.name, "bad out"))?.shape.clone();
            vec![(refs[0], s, true, false)]
        }
        Embedding {
            vocab_size,
            embed_dim,
            weight,
        } => vec![(weight, vec![*vocab_size, *embed_dim], false, false)],
        Moe {
            experts,
            in_features,
            hidden,
            router_weight,
            router_bias,
            pick_bias,
            expert_weights,
            shared_weights,
            ..
        } => {
            let mut out = Vec::new();
            out.push((router_weight, vec![*experts, *in_features], false, false));
            out.extend(router_bias.iter().chain(pick_bias).map(|b| (b, vec![*experts], false, false)));
            for ew in expert_weights.iter().chain(shared_weights.iter()) {
                if let Some(g) = &ew.gate_proj {
                    out.push((g, vec![*hidden, *in_features], true, false));
                }
                out.push((&ew.up_proj, vec![*hidden, *in_features], true, false));
                out.push((&ew.down_proj, vec![*in_features, *hidden], true, false));
            }
            out
        }
        other => return Err(inv_op(&n.name, format!("unhandled {}", other.tag()))),
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::net::{MemoryWeightResolver as Mwr, Net};
    use crate::exec::graph::{DType, TensorDesc};
    use tensorfs::format::{ALIGN, Component, Encoding, Metadata, ObjectRef, Part, Value as V};

    type Spec<'a> = (&'a str, &'a [u64], Option<Option<&'a [u64]>>);

    fn derive(ops: &[(&str, &OpGraph)]) -> AuthorResult<WeightContract> {
        derive_weight_contract_from_graphs("v1", ops, default_quantizable)
    }

    fn mk_res(ws: &[(&str, &str, &[usize], Enc)]) -> Mwr {
        let mut r = Mwr::new();
        for &(sl, k, s, e) in ws {
            r.insert_shaped(sl, k, s, e).unwrap();
        }
        r
    }

    fn hdr(specs: &[Spec<'_>], meta: Metadata) -> Header {
        let (mut cur, mut tensors) = (0u64, Vec::new());
        let mut pt = |role: &str, dtype: CozyDtype, s: &[u64]| {
            let (length, offset) = (dtype.byte_len(s).unwrap(), cur);
            cur = (cur + length).next_multiple_of(ALIGN);
            Part {
                role: role.into(),
                dtype,
                shape: s.into(),
                chunk: 0,
                offset,
                length,
            }
        };
        for &(k, s, enc) in specs {
            let body = match enc {
                None => Body::Data(pt("", CozyDtype::BF16, s).at()),
                Some(sc) => {
                    let mut parts = vec![pt("weight", CozyDtype::F8_E4M3, s)];
                    parts.extend(sc.map(|sc_s| pt("scale", CozyDtype::F32, sc_s)));
                    Body::Encoded {
                        encoding: Encoding::fp8_rowwise(),
                        parts,
                    }
                }
            };
            tensors.push(Tensor {
                key: k.into(),
                dtype: CozyDtype::BF16,
                shape: s.into(),
                body,
            });
        }
        let chunk = ObjectRef::new("0".repeat(64), cur.max(ALIGN)).unwrap();
        let comp = Component {
            name: "model".into(),
            tensors,
            ..Default::default()
        };
        Header::new(vec![chunk], None, vec![comp], meta).unwrap()
    }

    #[test]
    fn first_use_order_conditional_ops_and_incompatible_uses() {
        let r = mk_res(&[
            ("model", "z.weight", &[8, 8], Enc::Bf16),
            ("model", "z.bias", &[8], Enc::Bf16),
            ("model", "a.weight", &[8, 8], Enc::Bf16),
            ("model", "b.weight", &[8, 8], Enc::Bf16),
            ("control", "a.weight", &[8, 8], Enc::Bf16),
        ]);
        let x = TensorDesc::contiguous(vec![2, 8], DType::Bf16);
        let g1 = Net::record(&[("x", x.clone())], &r, |n, xs| {
            let h = n.linear_opt_bias("z", xs[0], 8)?;
            let h = n.linear_opt_bias("z", n.linear("a", h, 8)?, 8)?;
            n.add(h, n.slot("control")?.linear("a", h, 8)?)
        })
        .unwrap();
        let g2 = Net::record(&[("x", x.clone())], &r, |n, xs| {
            n.linear("b", n.linear_opt_bias("z", xs[0], 8)?, 8)
        })
        .unwrap();
        let c = derive(&[("gen", &g1), ("edit", &g2)]).unwrap();
        let keys: Vec<_> = c
            .weights_for_slot("model")
            .map(|w| w.key.as_str())
            .collect();
        assert_eq!(keys, ["z.weight", "z.bias", "a.weight", "b.weight"]);
        let w = |k| c.weight("model", k).unwrap();
        assert!(w("z.weight").required && !w("z.bias").quantizable);
        assert!(c.weight("control", "a.weight").is_some());
        assert_eq!(w("a.weight").optional_for_ops, ["gen"]);
        assert_eq!(w("b.weight").optional_for_ops, ["edit"]);

        let rec = |s: &[usize], e: Enc, out: usize| {
            let mr = mk_res(&[("model", "z.weight", s, e)]);
            Net::record(&[("x", x.clone())], &mr, |n, xs| n.linear("z", xs[0], out)).unwrap()
        };
        let (gb, gf, gi) = (
            rec(&[4, 8], Enc::Bf16, 4),
            rec(&[8, 8], Enc::Fp8, 8),
            rec(&[8, 8], Enc::Int8, 8),
        );
        let e = derive(&[("g", &g1), ("b", &gb)]);
        assert!(matches!(e, Err(AuthorError::WeightShapeMismatch { .. })));
        let e = derive(&[("1", &gf), ("2", &gi)]);
        assert!(matches!(e, Err(AuthorError::InvalidOp { .. })));

        let of_two_streams = mk_res(&[("model", "norm.weight", &[16], Enc::F32)]);
        let g = Net::record(&[("x", x)], &of_two_streams, |n, xs| n.rms_norm_with_weight("norm", "norm.weight", &[16], xs[0], 1e-6, false)).unwrap();
        assert_eq!(derive(&[("g", &g)]).unwrap().weight("model", "norm.weight").unwrap().shape, [16]);
    }

    #[test]
    fn header_and_lora_fit_controls_reordered_swapped_missing_and_scales() {
        let r = mk_res(&[
            ("model", "z.weight", &[16, 8], Enc::Bf16),
            ("model", "a.weight", &[8, 16], Enc::Bf16),
            ("model", "b.weight", &[16, 16], Enc::Bf16),
        ]);
        let x = TensorDesc::contiguous(vec![2, 8], DType::Bf16);
        let g1 = Net::record(&[("x", x.clone())], &r, |n, xs| {
            n.linear("a", n.linear("z", xs[0], 16)?, 8)
        })
        .unwrap();
        let g2 = Net::record(&[("x", x)], &r, |n, xs| {
            n.linear("b", n.linear("z", xs[0], 16)?, 16)
        })
        .unwrap();
        let c = derive(&[("gen", &g1), ("edit", &g2)]).unwrap();
        let fit = |s: &[Spec<'_>], m: Metadata| check_header_fit(&c, "model", &hdr(s, m));

        let (mut meta, empty) = (Metadata::new(), Metadata::new());
        meta.insert("unrelated".into(), V::from("upstream"));
        let a: Spec<'_> = ("a.weight", &[8, 16], None);
        let ok_s: [Spec<'_>; 4] = [
            ("b.weight", &[16, 16], None),
            ("extra", &[4], None),
            a,
            ("z.weight", &[16, 8], Some(Some(&[16]))),
        ];
        let ok = fit(&ok_s, meta);
        assert!(ok.fits && ok.mismatches.is_empty() && ok.enabled_operations == ["gen", "edit"]);
        assert_eq!(ok.unused_checkpoint_extras, ["extra"]);

        let p = fit(&[a, ("z.weight", &[16, 8], None)], empty.clone());
        assert!(p.fits && p.enabled_operations == ["gen"] && !p.fits_operation("edit"));

        let bads: [&[Spec<'_>]; 4] = [
            &[("z.weight", &[8, 16], None), a],
            &[a],
            &[("z.weight", &[16, 8], Some(Some(&[1]))), a],
            &[("z.weight", &[16, 8], Some(None)), a],
        ];
        for s in bads {
            let rep = fit(s, empty.clone());
            assert!(!rep.fits && rep.mismatches.iter().any(|m| m.key == "z.weight"));
        }

        let z = "z.weight".to_owned();
        let ok_l = [(z.clone(), 8, 16, 4), ("a".into(), 16, 8, 4)];
        assert!(check_lora_fit(&c, "model", &ok_l).is_ok());
        assert!(check_lora_fit(&c, "model", &[(z.clone(), 16, 8, 4)]).is_err());
        assert!(check_lora_fit(&c, "model", &[(z.clone(), 8, 16, 0)]).is_err());
        let bad_l = [(z, 8, 16, 4), ("missing".into(), 8, 16, 4)];
        let err = check_lora_fit(&c, "model", &bad_l).unwrap_err();
        assert!(err.len() == 1 && err[0].key == "missing");
    }
}
