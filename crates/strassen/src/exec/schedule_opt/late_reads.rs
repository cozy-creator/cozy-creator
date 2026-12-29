//! The values merged steps read later than the graph does.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::exec::graph::{DType, ElementwiseOp, OpGraph, OpKind, OpNode, ValId, WeightEncoding};

/// `(value, step)`: a merge may put off reading `value` until `step`, so the arena keeps the value
/// that long. A merge that reads late belongs in this list; one that is missing isn't made wherever
/// the arena has given its value's place away.
pub(in crate::exec) fn late_reads(graph: &OpGraph) -> Vec<(ValId, usize)> {
    let made_by = MadeBy {
        graph,
        step: graph
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(at, node)| node.outputs.iter().map(move |&v| (v, at)))
            .collect(),
    };
    let mut late = Vec::new();
    for (at, node) in graph.nodes.iter().enumerate() {
        match &node.op {
            // Pass A: the output projection of a SwiGLU reads both halves as they were projected.
            OpKind::Linear {
                in_features,
                weight,
                ..
            } if weight.encoding.computed() == WeightEncoding::Int8 => {
                late.extend(made_by.swiglu_halves(node, *in_features).map(|v| (v, at)));
            }
            // `fused_ssm_conv`: history and new rows.
            OpKind::Elementwise(ElementwiseOp::Silu) => {
                late.extend(made_by.causal_conv_inputs(node).iter().map(|&v| (v, at)));
            }
            // `fused_sigmoid_gate`
            OpKind::Elementwise(ElementwiseOp::Mul) => {
                late.extend(made_by.sigmoid_gate(node).map(|v| (v, at)));
            }
            // Pass F5: the norm of one row may land on another that is still to be added.
            OpKind::RmsNorm { streams: 1, .. } => {
                late.extend(made_by.added_rows(node).iter().map(|&v| (v, at)));
            }
            // `fused_gdn_decay_beta` runs where the graph has the gate.
            OpKind::DeltaNet { .. } => late.extend(made_by.decay_and_beta(node)),
            _ => {}
        }
    }
    late
}

struct MadeBy<'a> {
    graph: &'a OpGraph,
    step: BTreeMap<ValId, usize>,
}

impl<'a> MadeBy<'a> {
    fn node(&self, value: ValId) -> Option<(usize, &'a OpNode)> {
        let &at = self.step.get(&value)?;
        Some((at, &self.graph.nodes[at]))
    }

    /// What made `value`, behind the operations `through` accepts.
    fn behind(&self, value: ValId, through: fn(&OpKind) -> bool) -> Option<(usize, &'a OpNode)> {
        let (mut at, mut node) = self.node(value)?;
        while through(&node.op) {
            (at, node) = self.node(*node.inputs.first()?)?;
        }
        Some((at, node))
    }

    fn swiglu_halves(&self, linear: &OpNode, width: usize) -> Option<ValId> {
        if width == 0 || !width.is_multiple_of(256) || width > 32_768 {
            return None;
        }
        let (_, silu_mul) = self.node(*linear.inputs.first()?)?;
        let (OpKind::SiluMul, &[gate, up]) = (&silu_mul.op, &silu_mul.inputs[..]) else {
            return None;
        };
        let half_from = |value: ValId, from: usize| {
            let (_, slice) = self.node(value)?;
            matches!(slice.op, OpKind::Slice { axis: 1, start, len } if start == from && len == width)
                .then(|| slice.inputs[0])
        };
        half_from(gate, 0).filter(|&both| half_from(up, width) == Some(both))
    }

    fn causal_conv_inputs(&self, silu: &OpNode) -> &'a [ValId] {
        let moved = |op: &OpKind| {
            matches!(
                op,
                OpKind::Reshape { .. } | OpKind::Permute { .. } | OpKind::Cast { .. }
            )
        };
        let inputs = || {
            let (_, conv) = self.behind(*silu.inputs.first()?, moved)?;
            let OpKind::Conv2d {
                in_channels,
                groups,
                kernel: [1, 4],
                ..
            } = &conv.op
            else {
                return None;
            };
            let (_, rows) = self.behind(*conv.inputs.first()?, moved)?;
            (in_channels == groups && matches!(rows.op, OpKind::Concat { .. })).then_some(&rows.inputs[..])
        };
        inputs().unwrap_or_default()
    }

    fn added_rows(&self, norm: &OpNode) -> &'a [ValId] {
        let inputs = || {
            let (_, add) = self.behind(*norm.inputs.first()?, reshaped)?;
            let shape = &self.graph.value_desc(add.outputs[0])?.shape;
            let several = shape.iter().rev().skip(1).any(|&rows| rows > 1);
            (several && matches!(add.op, OpKind::Elementwise(ElementwiseOp::Add)))
                .then_some(&add.inputs[..])
        };
        inputs().unwrap_or_default()
    }

    fn sigmoid_gate(&self, mul: &OpNode) -> Option<ValId> {
        let of = |v: ValId| self.graph.value_desc(v);
        mul.inputs.iter().find_map(|&factor| {
            let (_, sigmoid) = self.behind(factor, reshaped)?;
            let gate = *sigmoid.inputs.first()?;
            (matches!(sigmoid.op, OpKind::Elementwise(ElementwiseOp::Sigmoid))
                && of(gate)?.dtype == DType::Bf16
                && of(gate)?.numel().ok() == of(mul.outputs[0])?.numel().ok())
            .then_some(gate)
        })
    }

    fn decay_and_beta(&self, net: &OpNode) -> Vec<(ValId, usize)> {
        let &[_, _, _, gate, beta, ..] = &net.inputs[..] else {
            return Vec::new();
        };
        let Some((at, decay)) = self.behind(gate, reshaped) else {
            return Vec::new();
        };
        let unwrap_f32_cast = |value: ValId| -> ValId {
            self.behind(value, reshaped)
                .and_then(|(_, n)| match n.op {
                    OpKind::Cast { target: DType::F32 } => n.inputs.first().copied(),
                    _ => None,
                })
                .unwrap_or(value)
        };
        let input_of = |value: ValId, op: ElementwiseOp| {
            let (_, node) = self.behind(value, reshaped)?;
            (matches!(&node.op, OpKind::Elementwise(o) if *o == op)).then_some(&node.inputs[..])
        };
        let is_weight = |&value: &ValId| {
            let expanded = |op: &OpKind| matches!(op, OpKind::Reshape { .. } | OpKind::Expand { .. });
            self.behind(value, expanded)
                .is_some_and(|(_, node)| matches!(node.op, OpKind::WeightConst { .. }))
        };
        let alpha = if matches!(decay.op, OpKind::GdnDecayGate { .. }) {
            decay.inputs.first().copied().map(unwrap_f32_cast)
        } else {
            decay
                .inputs
                .iter()
                .find_map(|&factor| input_of(factor, ElementwiseOp::Softplus))
                .and_then(|sum| input_of(sum[0], ElementwiseOp::Add))
                .and_then(|terms| terms.iter().copied().find(|term| !is_weight(term)))
                .map(unwrap_f32_cast)
        };
        let beta = input_of(beta, ElementwiseOp::Sigmoid)
            .map(|inputs| unwrap_f32_cast(inputs[0]));
        alpha.into_iter().chain(beta).map(|value| (value, at)).collect()
    }
}

fn reshaped(op: &OpKind) -> bool {
    matches!(op, OpKind::Reshape { .. })
}
