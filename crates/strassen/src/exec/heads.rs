//! Attention by groups of heads, for a step whose Q, K and V don't fit whole (cr-619).
//!
//! Each head attends by itself, so a group of heads computes what it computes in the whole: the same bits with weights in 8
//! bits, and with weights in 16 all but the last. A group's Q, K and V are made, used and gone before the next group's, and
//! none of them is ever there whole.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::graph::{
    AttentionMask, AttentionParams, DType, GateMode, GraphFingerprint, Layout, NodeId, OpGraph, OpKind, OpNode, PrecisionReq, TensorDesc,
    ValId, ValueInfo, WeightEncoding, WeightRows,
};

/// Shorter sequences stay whole: they need little, and a kernel may take other tiles for a few heads there, which add up
/// in another order.
const FEWEST_ROWS: usize = 8192;

/// How a node that leads to Q, K or V gives a group of heads.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// A norm that the projections read: once more for each group, since it's cheaper made than kept.
    Again,
    /// A projection makes the outputs of these heads alone.
    Outputs,
    /// Rows split into heads.
    Split,
    /// The same for each head: a norm, positions, a join or a cut along the rows. So many of its inputs have heads.
    EachHead(usize),
}

/// One attention that can be taken apart.
struct Cut {
    parts: BTreeMap<usize, Part>,
    /// Norms among them that something else reads as well, such as an MLP beside the attention: those stay for it.
    stay: BTreeSet<usize>,
    /// Where its result goes on by rows: a reshape and the projection behind it, which then goes by rows as well.
    behind: Option<(usize, usize)>,
}

/// `graph` with every attention that can be taken apart in `groups` groups of heads, or `None` if it has none. Its inputs,
/// outputs and states keep their numbers, so whoever binds them needs to know nothing of it.
pub fn in_groups(graph: &OpGraph, groups: usize) -> Option<OpGraph> {
    longer_in_groups(graph, groups, FEWEST_ROWS)
}

fn longer_in_groups(graph: &OpGraph, groups: usize, fewest_rows: usize) -> Option<OpGraph> {
    if groups < 2 || !graph.states.is_empty() || !graph.growing.is_empty() || graph.ulysses_rank.world_size > 1 {
        return None;
    }
    let old = Old::new(graph, fewest_rows);
    let cuts: BTreeMap<usize, Cut> =
        (0..graph.nodes.len()).filter_map(|at| old.cut(at).map(|cut| (at, cut))).collect();
    if cuts.is_empty() {
        return None;
    }
    let gone = cuts.values().flat_map(|cut| cut.parts.keys().filter(|led| !cut.stay.contains(led)).copied().chain(cut.behind.map(|(reshape, _)| reshape)));
    let gone: BTreeSet<usize> = gone.collect();
    let mut free: Vec<ValId> = gone.iter().flat_map(|&at| graph.nodes[at].outputs.iter().copied()).collect();
    free.extend(cuts.iter().filter(|(_, cut)| cut.behind.is_some()).flat_map(|(&at, _)| graph.nodes[at].outputs.iter().copied()));
    let mut new = New { values: graph.values.clone(), free, nodes: Vec::with_capacity(graph.nodes.len() * 2) };

    let (mut now_at, mut results) = (vec![0; graph.nodes.len()], BTreeMap::new());
    for (at, node) in graph.nodes.iter().enumerate() {
        if gone.contains(&at) {
            continue;
        }
        if let Some(cut) = cuts.get(&at) {
            let made = old.attend(&mut new, node, cut, groups);
            match cut.behind {
                Some((_, projection)) => _ = results.insert(projection, made),
                None => new.join(node, made.into_iter().map(|(value, _)| value).collect(), 2, node.outputs[0]),
            }
        } else if let Some(made) = results.remove(&at) {
            old.project_by_rows(&mut new, node, made, groups);
        } else {
            now_at[at] = new.nodes.len();
            new.nodes.push(node.clone());
        }
    }
    if !new.free.is_empty() {
        return None;
    }

    let (nodes, moved_to) = slices_at_once(new.nodes, &new.values, graph, fewest_rows);
    let mut cut = OpGraph { values: new.values, nodes, fingerprint: GraphFingerprint([0; 4]), ..graph.clone() };
    for (at, node) in cut.nodes.iter_mut().enumerate() {
        node.id = NodeId(at as u32);
        for output in &node.outputs {
            cut.values[output.index()].producer = Some(node.id);
        }
    }
    for block in &mut cut.blocks {
        block.enter_node = NodeId(moved_to[now_at[block.enter_node.index()]] as u32);
        block.exit_node = NodeId(moved_to[now_at[block.exit_node.index()]] as u32);
        block.is_stripeable = cut.nodes[block.enter_node.index()..=block.exit_node.index()].iter().all(|node| node.op.is_stripeable());
    }
    cut.by_segment = by_segment(&cut);
    cut.is_stripeable = cut.by_segment.is_empty() && cut.nodes.iter().all(|node| node.op.is_stripeable());
    cut.fingerprint = cut.compute_fingerprint();
    Some(cut)
}

/// Makes all slices of a long value where the first of them is, if nothing but slices reads it: then it's gone, and what is
/// done with a slice stands beside the other slices only. Gives the nodes and where each has gone.
fn slices_at_once(nodes: Vec<OpNode>, values: &[ValueInfo], graph: &OpGraph, fewest_rows: usize) -> (Vec<OpNode>, Vec<usize>) {
    let mut slices = BTreeMap::<ValId, Vec<usize>>::new();
    let mut whole: BTreeSet<ValId> = graph.inputs.iter().chain(&graph.outputs).copied().collect();
    for (at, node) in nodes.iter().enumerate() {
        for &input in &node.inputs {
            let is_long = values[input.index()].desc.shape.iter().any(|&len| len >= fewest_rows);
            match slices.entry(input).or_default() {
                readers if is_long && matches!(node.op, OpKind::Slice { .. }) && readers.first().is_none_or(|&first| nodes[first].block == node.block) => readers.push(at),
                _ => _ = whole.insert(input),
            }
        }
    }
    let mut first_at: Vec<usize> = (0..nodes.len()).collect();
    for readers in slices.iter().filter(|(value, _)| !whole.contains(value)).map(|(_, readers)| readers) {
        for &reader in readers {
            first_at[reader] = readers[0];
        }
    }
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|&at| (first_at[at], at));
    let mut moved_to = vec![0; nodes.len()];
    for (to, &from) in order.iter().enumerate() {
        moved_to[from] = to;
    }
    let mut nodes: Vec<Option<OpNode>> = nodes.into_iter().map(Some).collect();
    (order.iter().filter_map(|&at| nodes[at].take()).collect(), moved_to)
}

/// The values that only norms and gates read which take one row for each segment (`schedule_opt`'s Pass E). That pass sees
/// one stretch of the schedule at a time, and blocks come and go between them, so a value that others than its maker's
/// block read is written.
fn by_segment(graph: &OpGraph) -> BTreeSet<ValId> {
    let (mut readers, mut stretch) = (BTreeMap::<ValId, Vec<&OpNode>>::new(), 0);
    let (mut made_in, mut beyond) = (BTreeMap::new(), BTreeSet::new());
    for node in &graph.nodes {
        stretch += usize::from(matches!(node.op, OpKind::BlockEnter(_) | OpKind::BlockExit(_) | OpKind::WeightH2D { .. }));
        for &input in &node.inputs {
            readers.entry(input).or_default().push(node);
            if made_in.get(&input) != Some(&stretch) {
                beyond.insert(input);
            }
        }
        made_in.extend(node.outputs.iter().map(|&output| (output, stretch)));
    }
    let desc = |value: ValId| &graph.values[value.index()].desc;
    // How often each single row is repeated, and what was joined of such.
    let (mut segments, mut joined) = (BTreeMap::<ValId, Vec<usize>>::new(), BTreeSet::new());
    for node in &graph.nodes {
        let &[output] = node.outputs.as_slice() else { continue };
        if desc(output).dtype != DType::Bf16 || desc(output).shape.len() != 2 || graph.outputs.contains(&output) || beyond.contains(&output) {
            continue;
        }
        match &node.op {
            OpKind::Expand { target_shape } if desc(node.inputs[0]).shape == [1, target_shape[1]] && desc(node.inputs[0]).dtype == DType::Bf16 => {
                segments.insert(output, vec![target_shape[0]]);
            }
            OpKind::Concat { axis: 0, update_in0_tail: false, has_snap_out: false } => {
                if let Some(parts) = node.inputs.iter().map(|input| segments.get(input).cloned()).collect::<Option<Vec<_>>>() {
                    segments.insert(output, parts.concat());
                    joined.insert(output);
                }
            }
            _ => {}
        }
    }
    let reads_segments = |node: &OpNode, value: ValId, joined: &BTreeSet<ValId>| {
        let rows = |of: &[ValId]| of.iter().all(|&of| desc(of).dtype == DType::Bf16 && desc(of).shape.last() == desc(value).shape.last() && desc(of).numel().ok() == desc(value).numel().ok());
        match (&node.op, node.inputs.as_slice()) {
            (OpKind::Modulate { zero_centered: false, weight: None, bias: None, .. }, &[x, shift, scale]) => {
                x != value && rows(&[x]) && joined.contains(&shift) && joined.contains(&scale) && segments[&shift] == segments[&scale]
            }
            (OpKind::GateResidual { mode: GateMode::Linear }, &[x, y, gate, ..]) => gate == value && x != value && y != value && rows(&[x, y]),
            (OpKind::Concat { .. }, _) => joined.contains(&node.outputs[0]),
            _ => false,
        }
    };
    loop {
        let all = joined.clone();
        joined.retain(|value| readers.get(value).is_some_and(|readers| readers.iter().all(|node| reads_segments(node, *value, &all))));
        if joined.len() == all.len() {
            break;
        }
    }
    let parts = segments.keys().copied().filter(|part| {
        readers.get(part).is_some_and(|readers| readers.iter().all(|node| matches!(node.op, OpKind::Concat { .. }) && joined.contains(&node.outputs[0])))
    });
    parts.chain(joined.iter().copied()).collect()
}

/// The graph as it was recorded.
struct Old<'g> {
    graph: &'g OpGraph,
    fewest_rows: usize,
    makers: BTreeMap<ValId, usize>,
    readers: BTreeMap<ValId, Vec<usize>>,
}

impl<'g> Old<'g> {
    fn new(graph: &'g OpGraph, fewest_rows: usize) -> Self {
        let (mut makers, mut readers) = (BTreeMap::new(), BTreeMap::<_, Vec<_>>::new());
        for (at, node) in graph.nodes.iter().enumerate() {
            makers.extend(node.outputs.iter().map(|&output| (output, at)));
            for &input in &node.inputs {
                readers.entry(input).or_default().push(at);
            }
        }
        for &output in &graph.outputs {
            readers.entry(output).or_default().push(usize::MAX);
        }
        Self { graph, fewest_rows, makers, readers }
    }

    fn desc(&self, value: ValId) -> &'g TensorDesc {
        &self.graph.values[value.index()].desc
    }

    fn params(node: &OpNode) -> Option<&AttentionParams> {
        let OpKind::Attention(params) = &node.op else { return None };
        (params.kv_heads == params.heads
            && matches!(params.mask, AttentionMask::Dense | AttentionMask::SolBlockSparse { .. })
            && !node.sequence_parallel
            && !node.sequence_partitioned
            && node.inputs.len() == 3)
            .then_some(params)
    }

    /// Whether `value` is `[batch, rows, heads, width]`.
    fn by_heads(&self, value: ValId, heads: usize, width: usize) -> bool {
        let desc = self.desc(value);
        desc.shape.len() == 4 && desc.shape[2..] == [heads, width] && desc.layout != Layout::Bhsd
    }

    fn cut(&self, at: usize) -> Option<Cut> {
        let node = &self.graph.nodes[at];
        let &AttentionParams { heads, head_dim, .. } = Self::params(node)?;
        let mut values = node.inputs.iter().chain(&node.outputs);
        if heads < 2 || !values.all(|&value| self.by_heads(value, heads, head_dim)) || self.desc(node.inputs[0]).shape[1] < self.fewest_rows {
            return None;
        }
        let mut parts = BTreeMap::new();
        for &input in &node.inputs {
            self.lead(input, node, (heads, head_dim), &mut parts);
        }
        // What something else reads as well stays whole, and so does whatever that needs, and the split of a projection that
        // does. A norm is made again all the same, as long as a projection here reads it and it rounds as in the whole.
        while let Some(whole) = parts.iter().map(|(&led, &part)| (led, part)).find(|&(led, part)| match part {
            Part::Again => !self.rounds_as_in_the_whole(led, at, &parts) || self.readers_of(led).all(|reader| !parts.contains_key(&reader)),
            Part::Split if self.makers.get(&self.graph.nodes[led].inputs[0]).is_none_or(|made| !parts.contains_key(made)) => true,
            _ => self.readers_of(led).any(|reader| reader != at && !parts.contains_key(&reader)),
        }) {
            parts.remove(&whole.0);
        }
        let mut stay = BTreeSet::new();
        for (&led, _) in parts.iter().rev().filter(|(_, part)| **part == Part::Again) {
            if self.readers_of(led).any(|reader| !parts.contains_key(&reader) || stay.contains(&reader)) {
                stay.insert(led);
            }
        }
        parts.values().any(|&part| part == Part::Outputs).then(|| Cut { behind: self.behind(at, heads * head_dim), parts, stay })
    }

    /// Whether the norm `led` comes out the same made again. A modulated one is merged with the projections in 8 bits that
    /// read it (`schedule_opt`'s Pass B), and is rounded to BF16 between them where it can't be. Each group merges its own.
    /// So the whole has to as well, and what reads it beside this attention has to come first.
    fn rounds_as_in_the_whole(&self, led: usize, attention: usize, parts: &BTreeMap<usize, Part>) -> bool {
        let in_8_bits = |at: usize| match self.graph.nodes.get(at).map(|node| &node.op) {
            Some(OpKind::Linear { weight, .. } | OpKind::SwiGluLinear { weight, .. }) => weight.encoding.quant_layout(&[1, 1]).is_some(),
            _ => false,
        };
        let mut readers: Vec<usize> = self.readers_of(led).collect();
        if let [reshape] = readers[..] && self.graph.nodes.get(reshape).is_some_and(|node| matches!(node.op, OpKind::Reshape { .. })) {
            readers = self.readers_of(reshape).collect();
        }
        let modulated = match &self.graph.nodes[led].op {
            OpKind::Reshape { .. } => self.makers.get(&self.graph.nodes[led].inputs[0]).is_some_and(|&made| matches!(self.graph.nodes[made].op, OpKind::Modulate { .. })),
            op => matches!(op, OpKind::Modulate { .. }),
        };
        if !modulated || !readers.iter().any(|&reader| in_8_bits(reader)) {
            return true;
        }
        let last = readers.iter().copied().max().unwrap_or(led);
        readers.iter().all(|&reader| in_8_bits(reader) && (parts.contains_key(&reader) || reader < attention))
            && (led + 1..=last).all(|between| !in_8_bits(between) || readers.contains(&between))
    }

    fn readers_of(&self, at: usize) -> impl Iterator<Item = usize> + '_ {
        self.graph.nodes[at].outputs.iter().flat_map(|output| self.readers.get(output).into_iter().flatten()).copied()
    }

    /// Notes the nodes that lead to `value`, back to the projections and their norm.
    fn lead(&self, value: ValId, attention: &OpNode, (heads, width): (usize, usize), parts: &mut BTreeMap<usize, Part>) {
        let Some(&at) = self.makers.get(&value) else { return };
        let node = &self.graph.nodes[at];
        if parts.contains_key(&at) || node.block != attention.block || !node.state_in.is_empty() || node.sequence_partitioned || !self.by_heads(value, heads, width) {
            return;
        }
        let with_heads = match &node.op {
            OpKind::QkNormRope { heads: q, kv_heads: k, .. } if (*q, *k) == (heads, heads) => 2,
            OpKind::RmsNorm { streams: 1, .. } | OpKind::RoPE { .. } | OpKind::Slice { axis: 1, .. } => 1,
            OpKind::Concat { axis: 1, update_in0_tail: false, has_snap_out: false } => node.inputs.len(),
            OpKind::Reshape { .. } => {
                let Some(&made) = self.makers.get(&node.inputs[0]) else { return };
                let projection = &self.graph.nodes[made];
                let OpKind::Linear { out_features, weight, .. } = &projection.op else { return };
                let takes_part = matches!(weight.encoding, WeightEncoding::Int8 | WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32);
                if *out_features == heads * width && takes_part && weight.rows.is_none() && projection.block == attention.block {
                    parts.insert(at, Part::Split);
                    parts.insert(made, Part::Outputs);
                    self.lead_norm(projection.inputs[0], attention, parts);
                }
                return;
            }
            _ => return,
        };
        parts.insert(at, Part::EachHead(with_heads));
        for &input in &node.inputs[..with_heads] {
            self.lead(input, attention, (heads, width), parts);
        }
    }

    fn lead_norm(&self, value: ValId, attention: &OpNode, parts: &mut BTreeMap<usize, Part>) {
        let Some(&at) = self.makers.get(&value) else { return };
        let node = &self.graph.nodes[at];
        if node.block != attention.block || !node.state_in.is_empty() {
            return;
        }
        match node.op {
            OpKind::Reshape { .. } => {
                let before = parts.len();
                self.lead_norm(node.inputs[0], attention, parts);
                if parts.len() > before || parts.get(&at).is_some() {
                    parts.insert(at, Part::Again);
                }
            }
            OpKind::Modulate { .. } | OpKind::RmsNorm { .. } | OpKind::LayerNorm { .. } => _ = parts.insert(at, Part::Again),
            _ => {}
        }
    }

    fn only_reader(&self, value: ValId, of: &OpNode) -> Option<usize> {
        let &[reader] = self.readers.get(&value)?.as_slice() else { return None };
        (self.graph.nodes.get(reader)?.block == of.block).then_some(reader)
    }

    fn behind(&self, at: usize, width: usize) -> Option<(usize, usize)> {
        let node = &self.graph.nodes[at];
        let rows = self.desc(node.outputs[0]).shape[1];
        let reshape = self.only_reader(node.outputs[0], node)?;
        let joined = self.desc(*self.graph.nodes[reshape].outputs.first()?);
        let projection = self.only_reader(*self.graph.nodes[reshape].outputs.first()?, node)?;
        let of_rows = |desc: &TensorDesc| {
            matches!(desc.shape.as_slice(), [ones @ .., all, _] if *all == rows && ones.iter().all(|&one| one == 1))
        };
        let fits = self.desc(node.outputs[0]).shape[0] == 1
            && matches!(self.graph.nodes[reshape].op, OpKind::Reshape { .. })
            && matches!(&self.graph.nodes[projection].op, OpKind::Linear { in_features, .. } if *in_features == width)
            && of_rows(joined)
            && of_rows(self.desc(self.graph.nodes[projection].outputs[0]));
        fits.then_some((reshape, projection))
    }

    /// The attention of each group, with how many heads it has.
    fn attend(&self, new: &mut New, node: &OpNode, cut: &Cut, groups: usize) -> Vec<(ValId, usize)> {
        let Some(params) = Self::params(node) else { return Vec::new() };
        let (heads, width) = (params.heads, params.head_dim);
        ranges(heads, heads.div_ceil(groups)).map(|group| {
            let mut made = BTreeMap::new();
            for (&at, &part) in &cut.parts {
                let led = &self.graph.nodes[at];
                let with_heads = if let Part::EachHead(inputs) = part { inputs } else { 0 };
                let inputs = led.inputs.iter().enumerate().map(|(nth, &input)| match made.get(&input) {
                    Some(&part) => part,
                    None if nth < with_heads => new.slice(led, input, 2, &group),
                    None => input,
                });
                let inputs: Vec<_> = inputs.collect();
                let mut op = led.op.clone();
                match &mut op {
                    OpKind::Linear { out_features, weight, bias, .. } if part == Part::Outputs => {
                        *out_features = group.len() * width;
                        for weight in [Some(weight), bias.as_mut()].into_iter().flatten() {
                            weight.rows = Some(WeightRows { start: group.start * width, of: heads * width });
                        }
                    }
                    OpKind::QkNormRope { heads, kv_heads, .. } => (*heads, *kv_heads) = (group.len(), group.len()),
                    OpKind::Reshape { target_shape } if part == Part::Split => target_shape[2] = group.len(),
                    _ => {}
                }
                let outputs = led.outputs.iter().map(|&output| {
                    let mut desc = self.desc(output).clone();
                    match part {
                        Part::Again => {}
                        Part::Outputs => *desc.shape.last_mut().unwrap_or(&mut 0) = group.len() * width,
                        Part::Split | Part::EachHead(_) => desc.shape[2] = group.len(),
                    }
                    desc
                });
                let values = new.push(led, op, inputs, outputs.collect());
                made.extend(led.outputs.iter().copied().zip(values));
            }
            let inputs = node.inputs.iter().map(|input| made.get(input).copied().unwrap_or_else(|| new.slice(node, *input, 2, &group))).collect();
            let desc = with_axis(self.desc(node.outputs[0]), 2, group.len());
            let op = OpKind::Attention(AttentionParams { heads: group.len(), kv_heads: group.len(), ..params.clone() });
            (new.push(node, op, inputs, vec![desc])[0], group.len())
        })
        .collect()
    }

    /// The projection behind an attention, by rows: the groups are joined for a few rows at a time.
    fn project_by_rows(&self, new: &mut New, node: &OpNode, groups: Vec<(ValId, usize)>, parts: usize) {
        let OpKind::Linear { in_features, .. } = node.op else { return };
        let result = self.desc(node.outputs[0]).clone();
        let first = new.values[groups[0].0.index()].desc.clone();
        let (rows, heads) = (first.shape[1], groups.iter().map(|(_, heads)| heads).sum());
        let by_rows = result.shape.len() - 2;
        let made = ranges(rows, rows.div_ceil(parts).next_multiple_of(128)).map(|part| {
            let of_groups = groups.iter().map(|&(value, _)| new.slice(node, value, 1, &part)).collect();
            let joined = new.value(node, with_axis(&with_axis(&first, 1, part.len()), 2, heads));
            new.join(node, of_groups, 2, joined);
            let mut shape = result.shape.clone();
            (shape[by_rows], shape[by_rows + 1]) = (part.len(), in_features);
            let flat = TensorDesc::contiguous(shape.clone(), first.dtype);
            let input = new.push(node, OpKind::Reshape { target_shape: shape }, vec![joined], vec![flat]);
            new.push(node, node.op.clone(), input, vec![with_axis(&result, by_rows, part.len())])[0]
        });
        let made = made.collect();
        new.join(node, made, by_rows, node.outputs[0]);
    }
}

fn ranges(all: usize, each: usize) -> impl Iterator<Item = Range<usize>> {
    (0..all).step_by(each.max(1)).map(move |start| start..(start + each).min(all))
}

fn with_axis(desc: &TensorDesc, axis: usize, len: usize) -> TensorDesc {
    let mut desc = desc.clone();
    desc.shape[axis] = len;
    desc
}

/// The graph that is written.
struct New {
    values: Vec<ValueInfo>,
    /// Numbers of values that are gone. The new ones take them first, as a plan gives room to every value there is.
    free: Vec<ValId>,
    nodes: Vec<OpNode>,
}

impl New {
    fn value(&mut self, like: &OpNode, desc: TensorDesc) -> ValId {
        let id = self.free.pop().unwrap_or(ValId(self.values.len() as u32));
        let info = ValueInfo { id, name: format!("{}.part", like.name), desc, producer: None };
        match self.values.get_mut(id.index()) {
            Some(value) => *value = info,
            None => self.values.push(info),
        }
        id
    }

    fn node(&mut self, like: &OpNode, op: OpKind, inputs: Vec<ValId>, outputs: Vec<ValId>) {
        let copies = matches!(op, OpKind::Slice { .. } | OpKind::Concat { .. } | OpKind::Reshape { .. });
        let precision = if copies { PrecisionReq::exact_dense() } else { like.precision };
        self.nodes.push(OpNode { op, inputs, outputs, precision, ..like.clone() });
    }

    fn push(&mut self, like: &OpNode, op: OpKind, inputs: Vec<ValId>, descs: Vec<TensorDesc>) -> Vec<ValId> {
        let outputs: Vec<_> = descs.into_iter().map(|desc| self.value(like, desc)).collect();
        self.node(like, op, inputs, outputs.clone());
        outputs
    }

    fn slice(&mut self, like: &OpNode, value: ValId, axis: usize, part: &Range<usize>) -> ValId {
        let desc = with_axis(&self.values[value.index()].desc, axis, part.len());
        self.push(like, OpKind::Slice { axis, start: part.start, len: part.len() }, vec![value], vec![desc])[0]
    }

    fn join(&mut self, like: &OpNode, parts: Vec<ValId>, axis: usize, into: ValId) {
        self.node(like, OpKind::Concat { axis, update_in0_tail: false, has_snap_out: false }, parts, vec![into]);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::*;
    use crate::SmArch;
    use crate::author::net::{AuthorResult, Net, Value};
    use crate::author::weights::CheckpointWeightStore;
    use crate::engine::Engine;
    use crate::exec::cuda_backend::{LiveExecBackend, WeightByteSource};
    use crate::exec::executor::execute_plan;
    use crate::exec::graph::{DType, NormKind};
    use crate::exec::check::{CheckError, verify_schedule};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{CompiledPlan, HardwareBudget, ScheduleOp, compile_plan_ladder, compile_plan_ladder_prepared};

    const ROWS: usize = 300;
    const HEADS: usize = 7;
    const WIDTH: usize = 8;
    const HIDDEN: usize = 16;

    fn numbers(count: usize, seed: u32) -> Vec<f32> {
        (0..count as u32).map(|i| ((i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) as f32 / (1 << 23) as f32 - 1.0).collect()
    }

    fn result(graph: &OpGraph, store: &Arc<CheckpointWeightStore>) -> Vec<Vec<u8>> {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let ladder = compile_plan_ladder(graph, ExecTarget::CpuRef, &budget).unwrap();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        backend.bind_weight_source(Arc::clone(store) as Arc<dyn WeightByteSource>);
        let inputs: BTreeMap<_, _> = graph.inputs.iter().map(|&input| {
            let count = graph.value_desc(input).unwrap().numel().unwrap();
            (input, numbers(count, input.0).iter().flat_map(|number| number.to_le_bytes()).collect())
        }).collect();
        let done = execute_plan(graph, ladder.primary().unwrap(), &mut backend, &inputs).unwrap();
        graph.outputs.iter().map(|output| done.outputs[output].clone()).collect()
    }

    /// Two blocks as MiniMax H3 has them. With `joined` each attends to rows of its own as well, as models do that keep
    /// their text apart, and the first block's K, the second's projection for Q and its norm are read once more beside the
    /// attention.
    fn blocks<'p>(net: &Net<'p>, xs: &[Value<'p>], joined: bool) -> AuthorResult<Vec<Value<'p>>> {
        let (mut x, mut beside) = (xs[0], Vec::new());
        for block in 0..2 {
            x = net.block(block, "blocks", |net| {
                let normed = net.reshape(net.modulate(net.reshape(x, [1, ROWS, HIDDEN])?, xs[1], xs[2], 1e-6, NormKind::RmsNorm)?, [ROWS, HIDDEN])?;
                let split = |name: &str| net.reshape(net.linear(name, normed, HEADS * WIDTH)?, [1, ROWS, HEADS, WIDTH]);
                let for_q = net.linear("to_q", normed, HEADS * WIDTH)?;
                if joined && block == 1 {
                    beside.push(net.slice(for_q, 0, 5, 20)?);
                    beside.push(net.slice(normed, 0, 5, 20)?);
                }
                let (q, k, mut v) = (net.reshape(for_q, [1, ROWS, HEADS, WIDTH])?, split("to_k")?, split("to_v")?);
                let (q, mut k) = net.qk_norm_rope(q, k, xs[3], xs[4], 1e-6)?;
                if joined {
                    if block == 0 {
                        beside.push(net.slice(k, 1, 5, 20)?);
                    }
                    k = net.concat(&[xs[5], k], 1)?;
                    v = net.concat(&[xs[5], v], 1)?;
                }
                let params = AttentionParams { heads: HEADS, kv_heads: HEADS, head_dim: WIDTH, mask: AttentionMask::Dense, scale: None };
                let attended = net.reshape(net.attention(q, k, v, params)?, [ROWS, HEADS * WIDTH])?;
                net.add(x, net.linear("to_out", attended, HIDDEN)?)
            })?;
        }
        Ok([vec![x], beside].concat())
    }

    #[test]
    fn groups_of_heads_make_what_the_whole_makes() {
        let store = Arc::new(CheckpointWeightStore::new());
        for block in 0..2 {
            for (seed, name) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
                store.insert_f32("net", format!("blocks.{block}.{name}.weight"), [HEADS * WIDTH, HIDDEN], &numbers(HEADS * WIDTH * HIDDEN, seed as u32)).unwrap();
            }
            store.insert_f32("net", format!("blocks.{block}.to_out.weight"), [HIDDEN, HEADS * WIDTH], &numbers(HEADS * WIDTH * HIDDEN, 9)).unwrap();
            for name in ["norm_q", "norm_k"] {
                store.insert_f32("net", format!("blocks.{block}.{name}.weight"), [WIDTH], &numbers(WIDTH, 11)).unwrap();
            }
        }
        let of = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let inputs = [
            ("x", of(&[ROWS, HIDDEN])),
            ("shift", of(&[1, HIDDEN])),
            ("scale", of(&[1, HIDDEN])),
            ("cos", of(&[ROWS, WIDTH / 2])),
            ("sin", of(&[ROWS, WIDTH / 2])),
            ("text", of(&[1, 11, HEADS, WIDTH])),
        ];
        for joined in [false, true] {
            let graph = Net::record_multi_with_slot("net", &inputs, store.as_ref(), |net, xs| blocks(net, xs, joined)).unwrap();
            let whole = result(&graph, &store);
            assert!(longer_in_groups(&graph, 2, ROWS + 1).is_none(), "a short sequence stays whole");
            for groups in [2, 3, 7] {
                let cut = longer_in_groups(&graph, groups, ROWS).unwrap();
                assert_eq!((&cut.inputs, &cut.outputs), (&graph.inputs, &graph.outputs));
                assert_ne!(cut.fingerprint, graph.fingerprint);
                let attentions = cut.nodes.iter().filter(|node| matches!(node.op, OpKind::Attention(_))).count();
                assert_eq!(attentions, 2 * HEADS.div_ceil(HEADS.div_ceil(groups)));
                assert_eq!(cut.blocks.iter().map(|block| block.weight_bytes).collect::<Vec<_>>(), graph.blocks.iter().map(|block| block.weight_bytes).collect::<Vec<_>>());
                assert!(result(&cut, &store) == whole, "{groups} groups, joined {joined}");
            }
        }
    }

    /// Two blocks as H3 has them on a card: weights and attention in 8 bits, and one row of shift, scale and gate for each of
    /// two segments.
    mod h3_like {
        use super::*;
        use crate::exec::graph::OperandQuantMask;

        pub(super) const ROWS: usize = 9_000;
        pub(super) const FIRST: usize = 700;
        pub(super) const HEADS: usize = 8;
        pub(super) const WIDTH: usize = 128;
        pub(super) const HIDDEN: usize = 1024;

        pub(super) fn store(encoding: WeightEncoding) -> Arc<CheckpointWeightStore> {
            let store = Arc::new(CheckpointWeightStore::new());
            for block in 0..2 {
                for (seed, name) in ["to_q", "to_k", "to_v", "to_out", "mlp"].into_iter().enumerate() {
                    let key = format!("blocks.{block}.{name}.weight");
                    if encoding == WeightEncoding::Bf16 {
                        let numbers: Vec<f32> = numbers(HIDDEN * HIDDEN, 100 * block + seed as u32).into_iter().map(|number| number / 32.0).collect();
                        store.insert_bf16("net", key, [HIDDEN, HIDDEN], &numbers).unwrap();
                        continue;
                    }
                    let layout = encoding.quant_layout(&[HIDDEN, HIDDEN]).unwrap();
                    let mut bytes = vec![0; encoding.device_bytes(&[HIDDEN, HIDDEN]).unwrap() as usize];
                    let (weight, scale) = (layout.offset("weight").unwrap() as usize, layout.offset("scale").unwrap() as usize);
                    for (at, number) in numbers(HIDDEN * HIDDEN, 100 * block + seed as u32).into_iter().enumerate() {
                        bytes[weight + at] = (number * 127.0) as i8 as u8;
                    }
                    for (row, number) in numbers(HIDDEN, seed as u32).into_iter().enumerate() {
                        bytes[scale + 4 * row..][..4].copy_from_slice(&((1.5 + number) / 4096.0).to_le_bytes());
                    }
                    store.insert_bytes("net", key, [HIDDEN, HIDDEN], encoding, bytes).unwrap();
                }
                for name in ["norm_q", "norm_k"] {
                    store.insert_bf16("net", format!("blocks.{block}.{name}.weight"), [WIDTH], &[1.0; WIDTH]).unwrap();
                }
            }
            store
        }

        /// With `parallel` an MLP reads the norm beside Q, K and V, as in FLUX.3 Klein.
        pub(super) fn graph(mask: AttentionMask, parallel: bool, store: &CheckpointWeightStore) -> OpGraph {
            let of = |shape: &[usize], dtype| TensorDesc::contiguous(shape.to_vec(), dtype);
            let inputs = [
                ("x", of(&[ROWS, HIDDEN], DType::Bf16)),
                ("rows", of(&[6, HIDDEN], DType::Bf16)),
                ("cos", of(&[ROWS, WIDTH / 2], DType::F32)),
                ("sin", of(&[ROWS, WIDTH / 2], DType::F32)),
            ];
            let quantized = PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8);
            Net::record_with_slot("net", &inputs, store, |net, xs| {
                let mut x = net.add(xs[0], xs[0])?;
                for block in 0..2 {
                    x = net.block(block, "blocks", |net| {
                        let segments = |first: usize| {
                            let part = |row, len| net.expand(net.slice(xs[1], 0, row, 1)?, &[len, HIDDEN]);
                            net.concat(&[part(first, FIRST)?, part(first + 1, ROWS - FIRST)?], 0)
                        };
                        let normed = net.modulate(x, segments(0)?, segments(2)?, 1e-6, NormKind::RmsNorm)?;
                        let split = |name: &str| net.reshape(net.linear(name, normed, HIDDEN)?, [1, ROWS, HEADS, WIDTH]);
                        let (q, k, v) = (split("to_q")?, split("to_k")?, split("to_v")?);
                        let mlp = parallel.then(|| net.linear("mlp", normed, HIDDEN)).transpose()?;
                        let (q, k) = net.qk_norm_rope(q, k, xs[2], xs[3], 1e-6)?;
                        let params = AttentionParams { heads: HEADS, kv_heads: HEADS, head_dim: WIDTH, mask, scale: None };
                        let attended = net.with_precision(quantized).attention(q, k, v, params)?;
                        let mut made = net.linear("to_out", net.reshape(attended, [ROWS, HIDDEN])?, HIDDEN)?;
                        if let Some(mlp) = mlp {
                            made = net.add(made, mlp)?;
                        }
                        net.gate_residual(x, made, segments(4)?, GateMode::Linear)
                    })?;
                }
                Ok(x)
            })
            .unwrap()
        }
    }

    /// A value without room is read by nobody but the merged steps, or the plan is refused.
    #[test]
    fn a_plan_is_refused_that_reads_or_writes_what_has_no_room() {
        let refused = |graph: &OpGraph, plan: &CompiledPlan| matches!(verify_schedule(graph, plan), Err(CheckError::InvalidScheduleOpt { context, .. }) if context.starts_with("by_segment"));
        let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let plan = |graph: &OpGraph| compile_plan_ladder_prepared(graph, ExecTarget::Sm89, &budget, |_, _| Ok(1 << 20)).unwrap().primary().unwrap().clone();
        let mut cut = in_groups(&h3_like::graph(AttentionMask::Dense, false, &h3_like::store(WeightEncoding::Int8)), 2).unwrap();
        let good = plan(&cut);
        verify_schedule(&cut, &good).unwrap();
        assert!(cut.by_segment.iter().all(|value| good.arena.value_slices[value].is_outside()));

        let mut tried = 0;
        for at in 0..good.segment_opts.len() {
            for value in good.segment_opts[at].plan.segmented_broadcast.keys() {
                let mut reads = good.clone();
                reads.segment_opts[at].plan.segmented_broadcast.remove(value);
                assert!(refused(&cut, &reads), "a step reads {value} whole");
                tried += 1;
            }
            for &op in &good.segment_opts[at].plan.skip_ops {
                let ScheduleOp::ComputeNode { output_slices, .. } = &good.schedule[op] else { continue };
                if output_slices[0].1.is_outside() {
                    let mut writes = good.clone();
                    writes.segment_opts[at].plan.skip_ops.remove(&op);
                    assert!(refused(&cut, &writes), "op {op} writes what has no room");
                    tried += 1;
                }
            }
        }
        assert_eq!(tried, 2 * 3 + 2 * 3 * 3);

        // Named by mistake: the hidden rows, which every step reads whole.
        cut.by_segment.insert(cut.nodes[0].outputs[0]);
        cut.fingerprint = cut.compute_fingerprint();
        assert!(refused(&cut, &plan(&cut)));
    }

    /// Each norm is merged with the projections that read it, in 8 bits from its F32: once for each group, and once more for
    /// an MLP beside the attention. Else it would be rounded to BF16 between them, which the whole step doesn't do.
    #[test]
    fn every_norm_of_a_cut_step_is_merged_as_in_the_whole() {
        let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let merged = |graph: &OpGraph| {
            let ladder = compile_plan_ladder_prepared(graph, ExecTarget::Sm89, &budget, |_, _| Ok(1 << 20)).unwrap();
            ladder.primary().unwrap().segment_opts.iter().map(|segment| segment.plan.fused_mod_quant.len()).sum::<usize>()
        };
        for parallel in [false, true] {
            let whole = h3_like::graph(AttentionMask::Dense, parallel, &h3_like::store(WeightEncoding::Int8));
            assert_eq!(merged(&whole), 2);
            for groups in [2, 8] {
                assert_eq!(merged(&in_groups(&whole, groups).unwrap()), 2 * (groups + usize::from(parallel)));
            }
        }
    }

    /// On a card, H3's block with its modulation by segments, dense and with Sol, eager and from a captured graph: the same
    /// bits with weights in 8 bits, and all but the last with weights in 16.
    #[cfg(feature = "cuda")]
    #[test]
    fn groups_of_heads_make_what_the_whole_makes_on_a_card() {
        use crate::author::pipeline::compile_plan_for_with_policy;
        use crate::exec::planner::PlanSearchPolicy;
        use crate::exec::cuda_backend::LiveBackendConfig;
        let Ok(engine) = Engine::cuda(crate::EngineConfig::default()) else {
            eprintln!("[skip] groups_of_heads_make_what_the_whole_makes_on_a_card: no CUDA GPU");
            return;
        };
        let halves = |count: usize, seed: u32| -> Vec<u8> {
            numbers(count, seed).into_iter().flat_map(|number| crate::toolkit::diffusion::f32_to_bf16_bits(number).to_le_bytes()).collect()
        };
        let (dense, sol) = (AttentionMask::Dense, AttentionMask::sol_block_sparse(h3_like::FIRST, 1.0));
        for (weights, mask, parallel) in [(WeightEncoding::Int8, dense, false), (WeightEncoding::Int8, dense, true), (WeightEncoding::Int8, sol, false), (WeightEncoding::Bf16, dense, false)] {
            let store = h3_like::store(weights);
            let graph = h3_like::graph(mask, parallel, &store);
            let run = |graph: &OpGraph, capture: bool| {
                let config = LiveBackendConfig { enable_cuda_graphs: capture, ..LiveBackendConfig::default() };
                let mut backend = LiveExecBackend::with_config(Arc::clone(&engine), config);
                backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
                let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
                // As the session plans it.
                let policy = PlanSearchPolicy { tight: !graph.by_segment.is_empty(), ..PlanSearchPolicy::default() };
                let ladder = compile_plan_for_with_policy(graph, &backend, &budget, policy).unwrap();
                let values = graph.inputs.iter().map(|&input| {
                    let desc = graph.value_desc(input).unwrap();
                    let count = desc.numel().unwrap();
                    let bytes = if desc.dtype == DType::Bf16 { halves(count, input.0) } else { numbers(count, input.0).iter().flat_map(|number| number.to_le_bytes()).collect() };
                    (input, bytes)
                });
                let values: BTreeMap<_, _> = values.collect();
                let mut out = Vec::new();
                for _ in 0..if capture { 3 } else { 1 } {
                    out = backend.execute_plan_with_graph_capture(graph, ladder.primary().unwrap(), &values).unwrap().outputs[&graph.outputs[0]].clone();
                }
                assert_eq!(backend.stats().cuda_graph_replays, if capture { 2 } else { 0 });
                (out, ladder.least_bytes().unwrap())
            };
            let (whole, most) = run(&graph, false);
            for (groups, capture) in [(2, false), (4, false), (8, false), (8, true)] {
                let cut = in_groups(&graph, groups).unwrap();
                assert_eq!(cut.by_segment.len(), 2 * 3 * 3);
                let (made, least) = run(&cut, capture);
                if weights == WeightEncoding::Bf16 {
                    // cuBLASLt takes other tiles for fewer outputs and rows, which add up in another order.
                    let numbers = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<2>().0.iter().map(|two| crate::toolkit::diffusion::bf16_bits_to_f32(u16::from_le_bytes(*two))).collect() };
                    let (made, whole) = (numbers(&made), numbers(&whole));
                    let (most, largest) = made.iter().zip(&whole).fold((0.0, 0.0), |(most, largest): (f32, f32), (a, b)| (most.max((a - b).abs()), largest.max(b.abs())));
                    assert!(most <= largest / 64.0, "{groups} groups: {most} of {largest}");
                    continue;
                }
                assert!(made == whole, "{mask:?}, parallel {parallel}: {groups} groups, captured {capture}");
                assert!(least < most, "{groups} groups need {least} bytes, the whole {most}");
            }
        }
    }
}
