//! A step by parts of its rows, where it doesn't fit whole.
//!
//! **A network of norms and convolutions** (cr-681): what lies between two group norms, by parts of the picture's rows. A group norm needs all of its input. What comes between two of them needs little beside a row: a convolution the rows around
//! it, the rest nothing. So each such stretch is computed for one part of the rows after the other, and each part's result goes
//! to its rows of a value that is there already. Two values are then there whole at most. A part reads the true rows of its
//! neighbours, so nothing is blended and there are no seams.
//!
//! **A transformer** (cr-621): what lies between two operations that look past a row, such as attention and experts. Norms, products,
//! gates and turns give each row what they'd give it in the whole. What they make on the way, often several times as wide as what
//! comes out, is then there for one part of the rows at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::graph::{DType, ElementwiseOp, GraphFingerprint, NodeId, OpGraph, OpKind, TensorDesc, ValId, ValueInfo};
use super::heads::{New, fewest_in_a_part, fewest_rows};

/// Where a value holds the picture's rows: so many numbers around them, so many rows, so many numbers in each.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Rows {
    outer: usize,
    rows: usize,
    inner: usize,
}

impl Rows {
    fn of_axis(shape: &[usize], axis: usize) -> Self {
        Self { outer: shape[..axis].iter().product(), rows: shape[axis], inner: shape[axis + 1..].iter().product() }
    }

    /// The axis of `shape` that holds the rows, and what it holds beside them: `before * rows * after`.
    fn find(self, shape: &[usize]) -> Option<(usize, usize, usize)> {
        let mut outer = 1;
        for (axis, &len) in shape.iter().enumerate() {
            let before = self.outer / outer;
            if before == 0 {
                break;
            }
            if before * outer == self.outer && len.is_multiple_of(before * self.rows) && len > 0 {
                let after = len / (before * self.rows);
                if after * shape[axis + 1..].iter().product::<usize>() == self.inner {
                    return Some((axis, before, after));
                }
            }
            outer *= len.max(1);
        }
        None
    }

    fn part_of(self, desc: &TensorDesc, rows: usize) -> Option<TensorDesc> {
        let (axis, before, after) = self.find(&desc.shape)?;
        let mut desc = desc.clone();
        desc.shape[axis] = before * rows * after;
        Some(TensorDesc::contiguous(desc.shape, desc.dtype))
    }
}

/// Nodes that go by rows, with the rows of each value they pass on.
struct Stretch {
    nodes: BTreeSet<usize>,
    rows: BTreeMap<ValId, Rows>,
    /// The last of them, the only one that others read.
    last: usize,
}

struct Old<'g> {
    graph: &'g OpGraph,
    makers: BTreeMap<ValId, usize>,
    readers: BTreeMap<ValId, BTreeSet<usize>>,
}

/// `graph` with what lies between its norms in so many parts, or `None` if nothing there can go in parts. Its inputs, outputs
/// and states keep their numbers.
pub fn in_parts(graph: &OpGraph, parts: usize) -> Option<OpGraph> {
    if parts < 2 || !goes_in_parts(graph) {
        return None;
    }
    let old = Old::new(graph);
    let mut stretches: Vec<Stretch> = Vec::new();
    for at in 0..graph.nodes.len() {
        if old.reach(at).is_some() && !stretches.iter().any(|stretch| stretch.nodes.contains(&at)) {
            stretches.extend(old.stretch(at));
        }
    }
    // Small ones stay whole: they don't decide what the network needs.
    let size = |stretch: &Stretch| stretch.rows.keys().filter_map(|&value| old.desc(value).byte_len().ok()).max().unwrap_or(0);
    let largest = stretches.iter().map(size).max()?;
    let cuts = stretches.into_iter().filter(|stretch| size(stretch) >= largest / 4).filter_map(|stretch| old.place(&stretch, parts).map(|place| (stretch, place, parts)));
    old.cut(cuts.collect())
}

/// `graph` with what goes by rows between attention, experts and the like in so many parts, or in as many as its rows allow, or `None` if
/// nothing gains by it. Its inputs, outputs and states keep their numbers.
pub fn rows_in_parts(graph: &OpGraph, parts: usize) -> Option<OpGraph> {
    if parts < 2 || !goes_in_parts(graph) {
        return None;
    }
    let old = Old::new(graph);
    let mut taken = BTreeSet::new();
    let mut runs: Vec<(Stretch, u64)> = Vec::new();
    for last in (0..graph.nodes.len()).rev() {
        if !taken.contains(&last)
            && let Some((run, within)) = old.run(last, fewest_rows())
        {
            taken.extend(run.nodes.iter().copied());
            runs.push((run, within));
        }
    }
    // The widest decide what the step needs. The finer it goes, the more of the others count.
    let widest = runs.iter().map(|(_, within)| *within).max()?;
    let cuts = runs.into_iter().filter(|(_, within)| *within >= widest / parts as u64).filter_map(|(run, _)| {
        let parts = parts.min(run.rows[&graph.nodes[run.last].outputs[0]].rows / fewest_in_a_part());
        let place = old.over(&run, parts).map_or(Place::Room, Place::Over);
        (parts > 1).then_some((run, place, parts))
    });
    old.cut(cuts.collect())
}

/// Check branch only: the nodes that [`rows_in_parts`] computes in parts.
pub fn nodes_in_parts(graph: &OpGraph, parts: usize) -> Vec<usize> {
    let old = Old::new(graph);
    let mut nodes = BTreeSet::new();
    let mut runs = Vec::new();
    for last in (0..graph.nodes.len()).rev() {
        if !nodes.contains(&last) && let Some((run, within)) = old.run(last, fewest_rows()) {
            nodes.extend(run.nodes.iter().copied());
            runs.push((run, within));
        }
    }
    let widest = runs.iter().map(|(_, within)| *within).max().unwrap_or(0);
    runs.into_iter().filter(|(_, within)| *within >= widest / parts as u64).flat_map(|(run, _)| run.nodes).collect()
}

/// Check branch only: one node of `graph` alone, whole and with its rows in each of these numbers of parts.
pub fn alone(graph: &OpGraph, at: usize, parts: &[usize]) -> Option<(OpGraph, Vec<OpGraph>)> {
    let mut node = graph.nodes[at].clone();
    (node.id, node.block) = (NodeId(0), None);
    let (inputs, outputs) = (node.inputs.iter().copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(), node.outputs.clone());
    // Only its own values, numbered anew: a plan packs every value there is.
    let held: Vec<ValId> = inputs.iter().chain(&outputs).copied().collect();
    let now = |value: &ValId| ValId(held.iter().position(|old| old == value).unwrap() as u32);
    node.inputs = node.inputs.iter().map(now).collect();
    node.outputs = node.outputs.iter().map(now).collect();
    let values = held.iter().map(|old| ValueInfo { id: now(old), producer: outputs.contains(old).then_some(NodeId(0)), ..graph.values[old.index()].clone() }).collect();
    let (inputs, outputs): (Vec<_>, Vec<_>) = (inputs.iter().map(now).collect(), outputs.iter().map(now).collect());
    let mut one = OpGraph { nodes: vec![node], values, inputs, outputs: outputs.clone(), blocks: Vec::new(), fingerprint: GraphFingerprint([0; 4]), ..graph.clone() };
    one.pinned_weights = one.nodes[0].op.weight_refs().into_iter().cloned().collect();
    one.pinned_weight_bytes = one.pinned_weights.iter().map(|weight| weight.bytes).sum();
    one.beside = 0;
    one.in_place.clear();
    one.is_stripeable = false;
    one.fingerprint = one.compute_fingerprint();
    let old = Old::new(&one);
    let shape = &old.desc(outputs[0]).shape;
    let rows = Rows::of_axis(shape, shape.iter().position(|&len| len >= fewest_rows())?);
    let mut rows_of: BTreeMap<_, _> = old.by_rows(0, rows)?.into_iter().collect();
    rows_of.insert(outputs[0], rows);
    let cuts = parts.iter().map(|&parts| old.cut(vec![(Stretch { nodes: BTreeSet::from([0]), rows: rows_of.clone(), last: 0 }, Place::Room, parts)])).collect::<Option<Vec<_>>>()?;
    Some((one.clone(), cuts))
}

/// Whether [`rows_in_parts`] can take anything of `graph` apart. Networks of convolutions have [`in_parts`].
pub fn has_rows(graph: &OpGraph) -> bool {
    goes_in_parts(graph) && {
        let old = Old::new(graph);
        (0..graph.nodes.len()).all(|at| old.reach(at).is_none()) && (0..graph.nodes.len()).any(|last| old.run(last, fewest_rows()).is_some())
    }
}

/// Whether [`in_parts`] can take anything of `graph` apart.
pub fn has_parts(graph: &OpGraph) -> bool {
    goes_in_parts(graph) && {
        let old = Old::new(graph);
        (0..graph.nodes.len()).any(|at| old.reach(at).is_some() && old.stretch(at).is_some_and(|stretch| old.place(&stretch, 2).is_some()))
    }
}

fn goes_in_parts(graph: &OpGraph) -> bool {
    graph.states.is_empty() && graph.growing.is_empty() && graph.ulysses_rank.world_size <= 1
}

/// Where the parts of a stretch's result go.
enum Place {
    /// Over the rows of a value of the same shape that nobody reads after this.
    Over(ValId),
    /// Joined at the end, as the result is small beside what it's made of.
    Joined,
    /// To room of its own, which a repeated row of the first part makes.
    Room,
}

impl<'g> Old<'g> {
    fn new(graph: &'g OpGraph) -> Self {
        let (mut makers, mut readers) = (BTreeMap::new(), BTreeMap::<_, BTreeSet<_>>::new());
        for (at, node) in graph.nodes.iter().enumerate() {
            makers.extend(node.outputs.iter().map(|&output| (output, at)));
            for &input in &node.inputs {
                readers.entry(input).or_default().insert(at);
            }
        }
        for &output in &graph.outputs {
            readers.entry(output).or_default().insert(usize::MAX);
        }
        Self { graph, makers, readers }
    }

    fn desc(&self, value: ValId) -> &'g TensorDesc {
        &self.graph.values[value.index()].desc
    }

    /// The graph with these stretches in so many parts each, written to their places.
    fn cut(&self, cuts: Vec<(Stretch, Place, usize)>) -> Option<OpGraph> {
        let graph = self.graph;
        let cuts: BTreeMap<usize, (Stretch, Place, usize)> = cuts.into_iter().map(|cut| (cut.0.last, cut)).collect();
        if cuts.is_empty() {
            return None;
        }

        let gone: BTreeSet<usize> = cuts.values().flat_map(|(stretch, ..)| stretch.nodes.iter().copied()).collect();
        let free = gone.iter().filter(|at| !cuts.contains_key(at)).flat_map(|&at| graph.nodes[at].outputs.iter().copied()).collect();
        let mut new = New { values: graph.values.clone(), free, nodes: Vec::with_capacity(2 * graph.nodes.len()) };
        let mut now_at = vec![0; graph.nodes.len()];
        for (at, node) in graph.nodes.iter().enumerate() {
            if let Some((stretch, place, parts)) = cuts.get(&at) {
                self.emit(&mut new, stretch, place, *parts)?;
            } else if !gone.contains(&at) {
                now_at[at] = new.nodes.len();
                new.nodes.push(node.clone());
            }
        }
        // A plan gives room to every value there is, so numbers that nothing took become as small as can be.
        for value in new.free {
            new.values[value.index()].desc = TensorDesc::contiguous(vec![1], DType::F32);
            new.values[value.index()].producer = None;
        }
        let mut cut = OpGraph { values: new.values, nodes: new.nodes, fingerprint: GraphFingerprint([0; 4]), ..graph.clone() };
        for (at, node) in cut.nodes.iter_mut().enumerate() {
            node.id = NodeId(at as u32);
            for output in &node.outputs {
                cut.values[output.index()].producer = Some(node.id);
            }
        }
        for block in &mut cut.blocks {
            block.enter_node = NodeId(now_at[block.enter_node.index()] as u32);
            block.exit_node = NodeId(now_at[block.exit_node.index()] as u32);
            block.is_stripeable = false;
        }
        cut.is_stripeable = false;
        cut.fingerprint = cut.compute_fingerprint();
        Some(cut)
    }

    /// How many rows above and below a convolution over the picture reads for one, if it gives as many as it takes.
    fn reach(&self, at: usize) -> Option<usize> {
        match &self.graph.nodes[at].op {
            OpKind::Conv2d { kernel: [k, _], stride: [1, _], padding: [pad, _], .. } | OpKind::Conv3d { kernel: [_, k, _], stride: [_, 1, _], padding: [_, pad, _], .. } => {
                (*k == 2 * pad + 1).then_some(*pad)
            }
            _ => None,
        }
    }

    /// The rows of every value of the node `at` that has them, if `value`'s are `rows` and the node goes by rows. The others
    /// are the same for each row.
    fn relate(&self, at: usize, value: ValId, rows: Rows) -> Option<Vec<(ValId, Rows)>> {
        let node = &self.graph.nodes[at];
        let &[output] = node.outputs.as_slice() else { return None };
        if !node.state_in.is_empty() || !node.state_out.is_empty() || node.sequence_parallel || node.sequence_partitioned {
            return None;
        }
        let (shape, made) = (|value: ValId| self.desc(value).shape.as_slice(), shape_len(self.desc(output))?);
        let alike = |inputs: &[ValId]| Some(inputs.iter().chain([&output]).map(|&value| (value, rows)).collect::<Vec<_>>());
        match &node.op {
            _ if self.reach(at).is_some() => {
                let of = |value: ValId| (value, Rows::of_axis(shape(value), shape(value).len() - 2));
                let related = vec![of(node.inputs[0]), of(output)];
                related.contains(&(value, rows)).then_some(related)
            }
            OpKind::Conv1d { .. } => {
                let (0, before, after) = rows.find(shape(value))? else { return None };
                let of = |value: ValId| (value, Rows { inner: after * shape(value)[1..].iter().product::<usize>(), ..rows });
                (before == rows.outer).then(|| vec![of(node.inputs[0]), of(output)])
            }
            OpKind::Reshape { .. } => [node.inputs[0], output].iter().all(|&value| rows.find(shape(value)).is_some()).then(|| alike(&node.inputs)).flatten(),
            OpKind::Permute { dims } => {
                let (axis, 1, 1) = rows.find(shape(value))? else { return None };
                let (from, to) = if value == output { (dims[axis], axis) } else { (axis, dims.iter().position(|&dim| dim == axis)?) };
                Some(vec![(node.inputs[0], Rows::of_axis(shape(node.inputs[0]), from)), (output, Rows::of_axis(shape(output), to))])
            }
            OpKind::Expand { .. } => {
                let (axis, _, _) = rows.find(shape(output))?;
                (value == output && shape(node.inputs[0]).len() == shape(output).len() && shape(node.inputs[0])[axis] == 1).then(|| vec![(output, rows)])
            }
            // Stays with its norm: a card launches both as one, which rounds once, so the whole network's numbers come of it.
            OpKind::Elementwise(ElementwiseOp::Silu) if self.makers.get(&node.inputs[0]).is_some_and(|&maker| matches!(self.graph.nodes[maker].op, OpKind::GroupNorm { .. })) => None,
            OpKind::Cast { .. } | OpKind::Elementwise(ElementwiseOp::Silu | ElementwiseOp::Gelu | ElementwiseOp::Relu | ElementwiseOp::Scale(_)) => alike(&node.inputs[..1]),
            OpKind::Elementwise(ElementwiseOp::Add | ElementwiseOp::Sub | ElementwiseOp::Mul) if node.inputs.iter().all(|&input| shape(input) == shape(output)) => {
                alike(&node.inputs)
            }
            OpKind::GateResidual { .. } if node.inputs.len() == 3 && node.inputs[..2].iter().all(|&input| shape(input) == shape(output)) => {
                // One gate for each picture of the batch, whatever its rows.
                let one = shape_len(self.desc(node.inputs[2]))?;
                (shape(output).len() == 3 && one * shape(output)[1] == made).then(|| alike(&node.inputs[..2])).flatten()
            }
            _ => None,
        }
    }

    /// The rows of what the node `at` reads, if each row of its result, which are `rows`, comes of one row of that alone. What isn't
    /// listed is the same for all rows.
    fn by_rows(&self, at: usize, rows: Rows) -> Option<Vec<(ValId, Rows)>> {
        let node = &self.graph.nodes[at];
        let &[output] = node.outputs.as_slice() else { return None };
        if !node.state_in.is_empty() || !node.state_out.is_empty() || node.sequence_parallel || node.sequence_partitioned {
            return None;
        }
        let shape = |value: ValId| self.desc(value).shape.as_slice();
        let of = |value: ValId, axis: usize| (value, Rows::of_axis(shape(value), axis));
        let has = |value: ValId, axis: usize| shape(value).get(axis) == Some(&rows.rows);
        let at_axis = rows.find(shape(output)).filter(|&(_, before, after)| before == 1 && after == 1).map(|(axis, ..)| axis);
        let (Some(axis), x) = (at_axis, *node.inputs.first()?) else { return self.related_inputs(at, output, rows) };
        let in_a_row = axis + 1 < shape(output).len() && shape(x).len() == shape(output).len() && has(x, axis);
        match &node.op {
            OpKind::Linear { .. } | OpKind::RmsNorm { streams: 1, .. } | OpKind::LayerNorm { .. } | OpKind::SwiGluPacked { .. } | OpKind::ScaleBy if in_a_row => Some(vec![of(x, axis)]),
            OpKind::Elementwise(ElementwiseOp::ScaleBy) if in_a_row => Some(vec![of(x, axis)]),
            OpKind::Elementwise(_) if node.inputs.len() == 1 => Some(vec![of(x, axis)]),
            OpKind::SiluMul if node.inputs.iter().all(|&input| shape(input) == shape(output)) => Some(node.inputs.iter().map(|&input| of(input, axis)).collect()),
            OpKind::Slice { .. } | OpKind::Concat { update_in0_tail: false, has_snap_out: false, .. } => Some(node.inputs.iter().map(|&input| of(input, axis)).collect()),
            OpKind::Expand { .. } if shape(x).len() == shape(output).len() => match shape(x)[axis] {
                1 => Some(Vec::new()),
                _ => Some(vec![of(x, axis)]),
            },
            OpKind::GatedStreamSum { .. } | OpKind::GatedStreamAdd { .. } if axis == 0 && node.inputs.iter().all(|&input| has(input, 0)) => {
                Some(node.inputs.iter().map(|&input| of(input, 0)).collect())
            }
            // Its tables have a line for each row.
            OpKind::RoPE { .. } if axis == 1 && node.inputs[1..].iter().all(|&table| shape(table).len() == 2 && has(table, 0)) => {
                Some(vec![of(x, 1), of(node.inputs[1], 0), of(node.inputs[2], 0)])
            }
            _ => self.related_inputs(at, output, rows),
        }
    }

    fn related_inputs(&self, at: usize, output: ValId, rows: Rows) -> Option<Vec<(ValId, Rows)>> {
        let related = self.relate(at, output, rows)?;
        let first = |&(value, rows): &(ValId, Rows)| rows.find(&self.desc(value).shape).is_some_and(|(_, before, _)| before == 1);
        related.iter().all(first).then(|| related.into_iter().filter(|(value, _)| *value != output).collect())
    }

    /// What goes by rows up to the node `last` and is read by nothing else, and the size of the largest value on the way.
    fn run(&self, last: usize, fewest_rows: usize) -> Option<(Stretch, u64)> {
        let &[result] = self.graph.nodes[last].outputs.as_slice() else { return None };
        let shape = &self.desc(result).shape;
        let axis = shape.iter().position(|&len| len >= fewest_rows).filter(|axis| axis + 1 < shape.len())?;
        let (mut nodes, mut rows_of) = (BTreeSet::new(), BTreeMap::from([(result, Rows::of_axis(shape, axis))]));
        // From the last one back, so that all that read a value are known before what makes it.
        let mut todo = BTreeSet::from([last]);
        let mut within = 0;
        while let Some(at) = todo.pop_last() {
            let node = &self.graph.nodes[at];
            let &[output] = node.outputs.as_slice() else { continue };
            let stays = at == last || self.readers[&output].is_subset(&nodes);
            if node.block != self.graph.nodes[last].block || !stays {
                continue;
            }
            let Some(inputs) = self.by_rows(at, rows_of[&output]) else { continue };
            if inputs.iter().any(|(input, rows)| rows_of.get(input).is_some_and(|known| known != rows)) {
                continue;
            }
            nodes.insert(at);
            if at != last {
                within = within.max(self.desc(output).byte_len().ok()?);
            }
            todo.extend(inputs.iter().filter_map(|(input, _)| self.makers.get(input)));
            rows_of.extend(inputs);
        }
        let run = Stretch { nodes, rows: rows_of, last };
        (within > 0 && self.keeps_pairs(&run)).then_some((run, within))
    }

    /// Whether a card may launch the nodes `a` and then `b` as one, which rounds once instead of twice: a norm or a gate and a product
    /// of quantized weights behind it, or such a product and its gate.
    fn may_merge(&self, a: usize, b: usize) -> bool {
        let Some([a, b]) = self.graph.nodes.get(a).zip(self.graph.nodes.get(b)).map(|(a, b)| [&a.op, &b.op]) else { return false };
        let quantized = |op: &OpKind| matches!(op, OpKind::Linear { weight, .. } if !weight.encoding.is_dense());
        let gate = |op: &OpKind| matches!(op, OpKind::SwiGluPacked { .. } | OpKind::SiluMul);
        let norm = matches!(a, OpKind::RmsNorm { .. } | OpKind::LayerNorm { .. } | OpKind::Modulate { .. });
        ((norm || gate(a)) && quantized(b)) || (quantized(a) && gate(b))
    }

    /// Whether the parts of `run` launch the same pairs as one that the whole does: none is cut in two at its ends, and none comes about
    /// where the whole joins kinds of rows in between and a part has a single kind.
    fn keeps_pairs(&self, run: &Stretch) -> bool {
        let maker = |value: &ValId| self.makers.get(value).copied();
        run.nodes.iter().all(|&at| {
            let node = &self.graph.nodes[at];
            let cut_in_two = self.readers[&node.outputs[0]].iter().any(|&reader| !run.nodes.contains(&reader) && self.may_merge(at, reader))
                || node.inputs.iter().filter_map(maker).any(|made_by| !run.nodes.contains(&made_by) && self.may_merge(made_by, at));
            let mut behind: Vec<usize> = node.inputs.iter().filter_map(maker).filter(|made_by| run.nodes.contains(made_by) && self.along_rows(run, *made_by)).collect();
            let mut comes_about = false;
            while let Some(joins) = behind.pop() {
                for made_by in self.graph.nodes[joins].inputs.iter().filter_map(maker).filter(|made_by| run.nodes.contains(made_by)) {
                    if self.along_rows(run, made_by) { behind.push(made_by) } else { comes_about |= self.may_merge(made_by, at) }
                }
            }
            !cut_in_two && !comes_about
        })
    }

    /// The value over whose rows those of the result can go: as large, read by nothing later, and by each part only where that part's
    /// result goes.
    fn over(&self, run: &Stretch, parts: usize) -> Option<ValId> {
        let result = self.graph.nodes[run.last].outputs[0];
        let needs: Vec<_> = (0..parts).map(|n| self.needs(run, n, parts)).collect();
        self.sources(run).into_iter().find(|&source| {
            self.desc(source) == self.desc(result)
                && !self.graph.inputs.contains(&source)
                && !self.graph.outputs.contains(&source)
                && self.readers[&source].iter().all(|&reader| reader <= run.last)
                && needs.iter().all(|needs| needs.get(&source).is_none_or(|rows| *rows == needs[&result]))
        })
    }

    /// Whether the node `at` cuts or joins along the rows.
    fn along_rows(&self, stretch: &Stretch, at: usize) -> bool {
        let node = &self.graph.nodes[at];
        let (OpKind::Slice { axis, .. } | OpKind::Concat { axis, .. }) = &node.op else { return false };
        stretch.rows[&node.outputs[0]].find(&self.desc(node.outputs[0]).shape).is_some_and(|(rows, ..)| rows == *axis)
    }

    /// The rows of its inputs, in their order, from which the node `at` makes `rows` of its result.
    fn asks(&self, stretch: &Stretch, at: usize, rows: &Range<usize>) -> Vec<(ValId, Range<usize>)> {
        let node = &self.graph.nodes[at];
        let of = |value: &ValId| stretch.rows.get(value).map(|rows| rows.rows);
        match &node.op {
            OpKind::Slice { start, .. } if self.along_rows(stretch, at) => vec![(node.inputs[0], rows.start + start..rows.end + start)],
            OpKind::Concat { .. } if self.along_rows(stretch, at) => {
                let mut from = 0;
                let mut asked = Vec::new();
                for input in &node.inputs {
                    let len = of(input).unwrap_or(0);
                    let here = rows.start.clamp(from, from + len)..rows.end.clamp(from, from + len);
                    if !here.is_empty() {
                        asked.push((*input, here.start - from..here.end - from));
                    }
                    from += len;
                }
                asked
            }
            _ => {
                let reach = self.reach(at).unwrap_or(0);
                node.inputs.iter().filter_map(|input| Some((*input, rows.start.saturating_sub(reach)..(rows.end + reach).min(of(input)?)))).collect()
            }
        }
    }

    /// The rows of each value that the part `n` of the result needs.
    fn needs(&self, stretch: &Stretch, n: usize, parts: usize) -> BTreeMap<ValId, Range<usize>> {
        let result = self.graph.nodes[stretch.last].outputs[0];
        let mut needs = BTreeMap::from([(result, part(stretch.rows[&result].rows, n, parts))]);
        for &at in stretch.nodes.iter().rev() {
            let Some(rows) = needs.get(&self.graph.nodes[at].outputs[0]).cloned() else { continue };
            for (input, asked) in self.asks(stretch, at, &rows) {
                let known = needs.entry(input).or_insert_with(|| asked.clone());
                *known = known.start.min(asked.start)..known.end.max(asked.end);
            }
        }
        needs
    }

    /// Whether a norm stands between two nodes. A side path from before it stays there: computed behind it, it would hold what
    /// it reads for as long.
    fn norm_between(&self, a: usize, b: usize) -> bool {
        self.graph.nodes[a.min(b)..a.max(b)].iter().any(|node| matches!(node.op, OpKind::GroupNorm { .. }))
    }

    /// What lies between norms around the convolution `at`.
    fn stretch(&self, at: usize) -> Option<Stretch> {
        let input = self.graph.nodes[at].inputs[0];
        let shape = &self.desc(input).shape;
        let mut nodes = BTreeSet::from([at]);
        let mut rows_of = BTreeMap::new();
        let mut todo = self.relate(at, input, Rows::of_axis(shape, shape.len().checked_sub(2)?))?;
        while let Some((value, rows)) = todo.pop() {
            match rows_of.insert(value, rows) {
                Some(before) if before == rows => continue,
                Some(_) => return None,
                None => {}
            }
            // What more than one node reads has to be there whole, and what makes it or reads it lies in another stretch.
            let Some(&reader) = self.readers.get(&value).filter(|readers| readers.len() == 1).and_then(BTreeSet::first) else { continue };
            for next in self.makers.get(&value).copied().into_iter().chain([reader]) {
                if self.graph.nodes.get(next).is_some_and(|node| node.block == self.graph.nodes[at].block)
                    && !nodes.contains(&next)
                    && !self.norm_between(at, next)
                    && let Some(related) = self.relate(next, value, rows)
                {
                    nodes.insert(next);
                    todo.extend(related);
                }
            }
        }
        // All of it is computed where its last node stands, so that has to be the only one whose result others read.
        let last = *nodes.last()?;
        let stays = |&node: &usize| self.graph.nodes[node].outputs.iter().all(|output| self.readers.get(output).is_some_and(|readers| readers.is_subset(&nodes)));
        nodes.iter().all(|node| (*node == last) != stays(node)).then_some(Stretch { nodes: nodes.clone(), rows: rows_of, last })
    }

    /// The values that `stretch` reads and doesn't make, and that have rows.
    fn sources(&self, stretch: &Stretch) -> Vec<ValId> {
        stretch.rows.keys().copied().filter(|value| self.makers.get(value).is_none_or(|maker| !stretch.nodes.contains(maker))).collect()
    }

    /// Where the result of `stretch` goes in so many parts, or `None` if it had better stay whole.
    fn place(&self, stretch: &Stretch, parts: usize) -> Option<Place> {
        let result = self.graph.nodes[stretch.last].outputs[0];
        let by_rows = |value: ValId| stretch.rows[&value].find(&self.desc(value).shape).is_some_and(|(_, before, _)| before == 1);
        let sources = self.sources(stretch);
        let rows = stretch.rows[&result].rows;
        let reach: usize = stretch.nodes.iter().filter_map(|&at| self.reach(at)).sum();
        if rows / parts <= reach || !sources.iter().chain([&result]).all(|&value| by_rows(value)) || sources.iter().any(|source| stretch.rows[source].rows != rows) {
            return None;
        }
        let whole = |value: ValId| self.graph.inputs.contains(&value) || self.graph.outputs.contains(&value);
        let over = sources.iter().copied().find(|&source| {
            self.desc(source) == self.desc(result) && !whole(source) && self.readers[&source].iter().all(|&reader| reader <= stretch.last)
        });
        let size = |value: ValId| self.desc(value).byte_len().unwrap_or(u64::MAX);
        // While it's joined, a result is there twice: worth it from half its source's size on. A cut that then needs more than the whole isn't taken
        // (`plans_that_fit`).
        let small = sources.iter().any(|&source| size(source) / 2 >= size(result));
        over.map(Place::Over).or(small.then_some(Place::Joined))
    }

    /// Computes `stretch` in `parts` parts of its rows.
    fn emit(&self, new: &mut New, stretch: &Stretch, place: &Place, parts: usize) -> Option<()> {
        let last = &self.graph.nodes[stretch.last];
        let result = last.outputs[0];
        let all = stretch.rows[&result].rows;
        let needs: Vec<BTreeMap<ValId, Range<usize>>> = (0..parts).map(|n| self.needs(stretch, n, parts)).collect();
        let cut = |new: &mut New, from: ValId, of: ValId, held: &Range<usize>, rows: &Range<usize>| {
            let (axis, _, after) = stretch.rows[&of].find(&self.desc(of).shape)?;
            let start = (rows.start - held.start) * after;
            Some(if held == rows { from } else { new.slice(last, from, axis, &(start..start + rows.len() * after)) })
        };
        let over = match place {
            Place::Over(value) => Some(*value),
            Place::Joined | Place::Room => None,
        };
        let (axis, _, after) = stretch.rows[&result].find(&self.desc(result).shape)?;
        let (mut whole, mut made) = (over, Vec::new());
        // What a convolution reads of the value it is written over is taken out before the part ahead of it is written.
        let looks_around = stretch.nodes.iter().any(|&at| self.reach(at).is_some());
        let mut ahead = over.filter(|_| looks_around).map(|value| cut(new, value, value, &(0..all), &needs[0][&value]));
        for n in 0..parts {
            let (needs, next) = (&needs[n], needs.get(n + 1));
            let mut now: BTreeMap<ValId, ValId> = BTreeMap::new();
            for source in self.sources(stretch) {
                let Some(rows) = needs.get(&source) else { continue };
                let taken = match whole.filter(|_| Some(source) == over) {
                    Some(_) if looks_around => ahead.take()??,
                    there => cut(new, there.unwrap_or(source), source, &(0..stretch.rows[&source].rows), rows)?,
                };
                now.insert(source, taken);
            }
            for &at in &stretch.nodes {
                let node = &self.graph.nodes[at];
                let output = node.outputs[0];
                let Some(wanted) = needs.get(&output) else { continue };
                if self.along_rows(stretch, at) {
                    let asked = self.asks(stretch, at, wanted);
                    let pieces = asked.iter().map(|(input, rows)| cut(new, now[input], *input, &needs[input], rows)).collect::<Option<Vec<_>>>()?;
                    let value = match pieces.as_slice() {
                        &[piece] => piece,
                        _ => new.push(node, node.op.clone(), pieces, vec![stretch.rows[&output].part_of(self.desc(output), wanted.len())?])[0],
                    };
                    now.insert(output, value);
                    continue;
                }
                // A convolution is given its neighbours' rows as well, and what it makes of those falls away.
                let held = if self.reach(at).is_some_and(|reach| reach > 0) { needs[&node.inputs[0]].clone() } else { wanted.clone() };
                let desc = stretch.rows[&output].part_of(self.desc(output), held.len())?;
                let op = match &node.op {
                    OpKind::Reshape { .. } => OpKind::Reshape { target_shape: desc.shape.clone() },
                    OpKind::Expand { .. } => OpKind::Expand { target_shape: desc.shape.clone() },
                    op => op.clone(),
                };
                let mut inputs = Vec::with_capacity(node.inputs.len());
                for &input in &node.inputs {
                    inputs.push(match now.get(&input) {
                        Some(&value) => cut(new, value, input, &needs[&input], &held)?,
                        None => input,
                    });
                }
                let value = new.push(node, op, inputs, vec![desc])[0];
                now.insert(output, cut(new, value, output, &held, wanted)?);
            }
            if n == 0 && matches!(place, Place::Room) {
                let row = new.slice(last, now[&result], axis, &(0..1));
                let desc = self.desc(result).clone();
                whole = Some(new.push(last, OpKind::Expand { target_shape: desc.shape.clone() }, vec![row], vec![desc])[0]);
            }
            let Some(there) = &mut whole else {
                made.push(now[&result]);
                continue;
            };
            let op = OpKind::WriteSlice { axes: vec![axis], const_starts: vec![Some(part(all, n, parts).start * after)] };
            let inputs = vec![*there, now[&result]];
            if let Some(next) = next {
                if let Some(value) = over.filter(|_| looks_around) {
                    ahead = Some(cut(new, *there, value, &(0..all), &next[&value]));
                }
                *there = new.push(last, op, inputs, vec![self.desc(result).clone()])[0];
            } else {
                new.node(last, op, inputs, vec![result]);
            }
        }
        if whole.is_none() {
            new.join(last, made, axis, result);
        }
        Some(())
    }
}

/// Which of `all` rows the part `n` of so many has.
fn part(all: usize, n: usize, parts: usize) -> Range<usize> {
    all * n / parts..all * (n + 1) / parts
}

fn shape_len(desc: &TensorDesc) -> Option<usize> {
    desc.numel().ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::author::net::{AuthorResult, BiasMode, MemoryWeightResolver, Net, Value};
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::check::{AliasHazard, CheckError, verify_schedule};
    use crate::exec::graph::{AttentionMask, AttentionParams, GateMode, WeightEncoding};
    use crate::exec::heads::tests::{numbers, result};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{ArenaSlice, CompiledPlan, HardwareBudget, PlanSearchPolicy, ScheduleOp, compile_plan_ladder_prepared_with_policy};

    #[derive(Clone, Copy)]
    pub(crate) struct Size {
        pub(crate) channels: usize,
        pub(crate) frames: usize,
        pub(crate) rows: usize,
        pub(crate) wide: usize,
    }

    const SMALL: Size = Size { channels: 8, frames: 3, rows: 13, wide: 5 };

    /// As the network that enlarges MiniMax H3's latents: residual blocks with a scale and shift from outside, and convolutions
    /// along the frames.
    fn network<'p>(net: &Net<'p>, xs: &[Value<'p>], size: Size) -> AuthorResult<Value<'p>> {
        let Size { channels, frames, rows, wide } = size;
        let conv = |net: &Net<'p>, name: &str, x, out| net.conv3d(name, x, out, [3, 3, 3], [1, 1, 1], [1, 1, 1]);
        let mut h = conv(net, "conv_in", xs[0], channels)?;
        for n in 0..2 {
            h = net.block(2 * n, "blocks", |net| {
                let y = conv(net, "conv_1", net.silu(net.group_norm("norm_1", h, 2, 1e-5)?)?, channels)?;
                let y = net.reshape(net.permute(net.group_norm("norm_2", y, 2, 1e-5)?, &[0, 2, 3, 4, 1])?, [1, frames * rows * wide, channels])?;
                let (scale, shift) = (net.slice(xs[1], 1, 0, channels)?, net.slice(xs[1], 1, channels, channels)?);
                let shift = net.expand(net.reshape(shift, [1, 1, channels])?, &[1, frames * rows * wide, channels])?;
                let y = net.add(net.gate_residual(y, y, scale, GateMode::Linear)?, shift)?;
                let y = net.permute(net.reshape(y, [1, frames, rows, wide, channels])?, &[0, 4, 1, 2, 3])?;
                net.add(h, conv(net, "conv_2", net.silu(y)?, channels)?)
            })?;
            h = net.block(2 * n + 1, "blocks", |net| {
                let dtype = net.desc(h)?.dtype;
                let y = net.permute(net.silu(net.group_norm("norm", h, 2, 1e-5)?)?, &[0, 3, 4, 1, 2])?;
                let y = net.cast(net.reshape(y, [rows * wide, channels, frames])?, DType::F32)?;
                let y = net.conv1d("along", y, channels, 5, 1, 2, 2, 1, channels, 0, BiasMode::Required)?;
                let y = net.permute(net.reshape(net.cast(y, dtype)?, [1, rows, wide, channels, frames])?, &[0, 3, 4, 1, 2])?;
                net.add(h, net.conv3d("mix", y, channels, [1, 1, 1], [1, 1, 1], [0, 0, 0])?)
            })?;
        }
        conv(net, "conv_out", net.silu(net.group_norm("norm_out", h, 2, 1e-5)?)?, 2)
    }

    fn weights(dtype: DType, channels: usize) -> Arc<CheckpointWeightStore> {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut seed = 0;
        let mut put = |key: String, shape: &[usize], dtype: DType| {
            seed += 1;
            // So that what goes through a layer stays of about the same size.
            let into = shape[1..].iter().product::<usize>().max(1) as f32;
            let numbers: Vec<f32> = numbers(shape.iter().product(), seed).into_iter().map(|number| number / into.sqrt()).collect();
            match dtype {
                DType::Bf16 => store.insert_bf16("net", key, shape.to_vec(), &numbers).unwrap(),
                _ => store.insert_f32("net", key, shape.to_vec(), &numbers).unwrap(),
            };
        };
        let mut layer = |name: &str, weight: &[usize], dtype| {
            put(format!("{name}.weight"), weight, dtype);
            put(format!("{name}.bias"), &weight[..1], dtype);
        };
        layer("conv_in", &[channels, 2, 3, 3, 3], dtype);
        for n in 0..2 {
            for name in ["norm_1", "norm_2"] {
                layer(&format!("blocks.{}.{name}", 2 * n), &[channels], dtype);
            }
            for name in ["conv_1", "conv_2"] {
                layer(&format!("blocks.{}.{name}", 2 * n), &[channels, channels, 3, 3, 3], dtype);
            }
            layer(&format!("blocks.{}.norm", 2 * n + 1), &[channels], dtype);
            layer(&format!("blocks.{}.along", 2 * n + 1), &[channels, 1, 5], DType::F32);
            layer(&format!("blocks.{}.mix", 2 * n + 1), &[channels, channels, 1, 1, 1], dtype);
        }
        layer("norm_out", &[channels], dtype);
        layer("conv_out", &[2, channels, 3, 3, 3], dtype);
        store
    }

    pub(crate) fn graph(dtype: DType, size: Size) -> (OpGraph, Arc<CheckpointWeightStore>) {
        let store = weights(dtype, size.channels);
        let inputs = [
            ("x", TensorDesc::contiguous(vec![1, 2, size.frames, size.rows, size.wide], dtype)),
            ("scale and shift", TensorDesc::contiguous(vec![1, 2 * size.channels], dtype)),
        ];
        (Net::record_with_slot("net", &inputs, store.as_ref(), |net, xs| network(net, xs, size)).unwrap(), store)
    }

    #[test]
    fn parts_of_the_rows_make_what_the_whole_makes() {
        let (graph, store) = graph(DType::F32, SMALL);
        let whole = result(&graph, &store);
        let count = |graph: &OpGraph, which: fn(&OpKind) -> bool| graph.nodes.iter().filter(|node| which(&node.op)).count();
        assert!(has_parts(&graph));
        for parts in [2, 3, 4] {
            let cut = in_parts(&graph, parts).unwrap();
            assert_eq!((&cut.inputs, &cut.outputs), (&graph.inputs, &graph.outputs));
            // All but `conv_in`, which makes much of little. The norms stay whole.
            assert_eq!(count(&cut, |op| matches!(op, OpKind::Conv3d { .. })), 1 + parts * 7);
            assert_eq!(count(&cut, |op| matches!(op, OpKind::Conv1d { .. })), parts * 2);
            assert_eq!(count(&cut, |op| matches!(op, OpKind::GroupNorm { .. })), 7);
            assert_eq!(count(&cut, |op| matches!(op, OpKind::Elementwise(ElementwiseOp::Silu))), 5 + parts * 2);
            assert!(result(&cut, &store) == whole, "{parts} parts");
        }
        assert!(in_parts(&graph, SMALL.rows + 1).is_none(), "a part has a row at least");
    }

    /// As a picture decoder's block that makes fewer channels: its side path reads the block's input, whose room the norm takes next.
    #[test]
    fn a_side_path_stays_before_the_norm_it_was_recorded_before() {
        let (wide, narrow) = (8, 4);
        let store = Arc::new(CheckpointWeightStore::new());
        let layers: [(&str, &[usize]); 6] = [
            ("conv_in", &[wide, 2, 3, 3]), ("side", &[narrow, wide, 1, 1]), ("norm_1", &[wide]), ("conv_1", &[narrow, wide, 3, 3]), ("norm_2", &[narrow]), ("conv_2", &[narrow, narrow, 3, 3]),
        ];
        for (seed, (name, shape)) in layers.into_iter().enumerate() {
            store.insert_f32("net", format!("{name}.weight"), shape.to_vec(), &numbers(shape.iter().product(), 2 * seed as u32 + 1)).unwrap();
            store.insert_f32("net", format!("{name}.bias"), vec![shape[0]], &numbers(shape[0], 2 * seed as u32 + 2)).unwrap();
        }
        let graph = Net::record_with_slot("net", &[("x", TensorDesc::contiguous(vec![1, 2, 13, 5], DType::F32))], store.as_ref(), |net, xs| {
            let conv = |name: &str, x, out, k: usize| net.conv2d(name, x, out, [k, k], [1, 1], [k / 2, k / 2]);
            let x = conv("conv_in", xs[0], wide, 3)?;
            let side = conv("side", x, narrow, 1)?;
            let y = conv("conv_1", net.silu(net.group_norm("norm_1", x, 2, 1e-6)?)?, narrow, 3)?;
            net.add(conv("conv_2", net.silu(net.group_norm("norm_2", y, 2, 1e-6)?)?, narrow, 3)?, side)
        })
        .unwrap();
        let cut = in_parts(&graph, 4).unwrap();
        let at = |name: &str| cut.nodes.iter().enumerate().filter(|(_, node)| node.name.ends_with(name)).map(|(at, _)| at).collect::<Vec<_>>();
        assert_eq!(["side", "conv_1", "conv_2"].map(|name| at(name).len() >= 4), [true; 3], "all but `conv_in`, which makes much of little");
        assert!(at("side").iter().max() < at("norm_1").first(), "it would hold its input behind the norm");
        assert!(result(&cut, &store) == result(&graph, &store));
    }

    /// Two whole values are enough, the one that is carried on and the one that is worked on, beside those of one part.
    #[test]
    fn a_network_in_parts_holds_two_whole_values() {
        let (graph, _) = graph(DType::Bf16, SMALL);
        let whole = (2 * SMALL.channels * SMALL.frames * SMALL.rows * SMALL.wide) as u64;
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, steps: 1 };
        let policy = PlanSearchPolicy { over_operands: true, ..PlanSearchPolicy::default() };
        let plan = |graph: &OpGraph| {
            let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, |_, _| Ok(0)).unwrap();
            ladder.primary().unwrap().clone()
        };
        // Each value takes a multiple of 256 bytes here, so of a small network a few more than its own.
        let cut = in_parts(&graph, 6).unwrap();
        let good = plan(&cut);
        verify_schedule(&cut, &good).unwrap();
        assert_eq!(good.segment_opts.iter().map(|segment| segment.plan.fused_gn_silu.len()).sum::<usize>(), 5, "each norm in one launch with its SiLU");
        assert!(good.arena.total_arena_bytes < 3 * whole + 4096, "{} for values of {whole}", good.arena.total_arena_bytes);

        // Over what is read once more, and over an input of the graph, nothing may be written.
        let moved = |plan: &CompiledPlan, value: ValId, to: ArenaSlice| {
            let mut plan = plan.clone();
            let place = |slice: &mut ArenaSlice| (slice.offset, slice.len) = (to.offset, to.len);
            place(plan.arena.value_slices.get_mut(&value).unwrap());
            for op in &mut plan.schedule {
                if let ScheduleOp::ComputeNode { input_slices, output_slices, .. } = op {
                    input_slices.iter_mut().chain(output_slices).filter(|(of, _)| *of == value).for_each(|(_, slice)| place(slice));
                }
            }
            plan
        };
        let mut tried = 0;
        for (at, node) in cut.nodes.iter().enumerate() {
            let Some(&over) = node.op.may_write_over().first().map(|&operand| &node.inputs[operand]) else { continue };
            let read_later = cut.nodes[at + 1..].iter().any(|later| later.inputs.contains(&over));
            if (read_later || cut.inputs.contains(&over)) && good.arena.value_slices[&over].len == good.arena.value_slices[&node.outputs[0]].len {
                let bad = moved(&good, node.outputs[0], good.arena.value_slices[&over]);
                assert!(matches!(verify_schedule(&cut, &bad), Err(CheckError::OverlappingArenaSlice { hazard: AliasHazard::War, .. })), "{} over {over}", node.name);
                tried += 1;
            }
        }
        assert!(tried >= 4, "{tried}");
    }

    const STREAMS: usize = 2;
    const WIDTH: usize = 8;
    const HEADS: usize = 2;
    /// Of the gates and the other half together: what is widest in a step.
    const UP: usize = 32 * WIDTH;

    /// As MAGI-2: streams that gates read and write, kinds of rows with weights of their own, Q, K and V from one layer, turns for a
    /// part of each head, a gate on what attention read, and an MLP.
    fn sequence<'p>(net: &Net<'p>, xs: &[Value<'p>], kinds: [usize; 3]) -> AuthorResult<Vec<Value<'p>>> {
        let (all, rows) = (STREAMS * WIDTH, kinds.iter().sum::<usize>());
        let by_kind = |net: &Net<'p>, x: Value<'p>, of: &dyn Fn(&Net<'p>, usize, Value<'p>) -> AuthorResult<Value<'p>>| {
            let parts = (0..3).map(|kind| of(net, kind, net.slice(x, 1, kinds[..kind].iter().sum(), kinds[kind])?)).collect::<AuthorResult<Vec<_>>>()?;
            net.concat(&parts, 1)
        };
        let given = (0..3).map(|kind| {
            let wide = net.linear_bias(&format!("in.{kind}"), xs[kind], all)?;
            let time = net.expand(net.reshape(net.slice(xs[3], 1, 0, 3)?, [1, 1, 3])?, &[1, kinds[kind], 3])?;
            net.concat(&[time, net.slice(wide, 2, 3, all - 3)?], 2)
        });
        let mut streams = net.reshape(net.concat(&given.collect::<AuthorResult<Vec<_>>>()?, 1)?, [rows, STREAMS, WIDTH])?;
        for layer in 0..2 {
            streams = net.block(layer, "layers", |net| {
                let mut streams = streams;
                for name in ["attention", "mlp"] {
                    let flat = net.reshape(streams, [1, rows, all])?;
                    let said = by_kind(net, flat, &|net, kind, x| net.linear(&format!("{name}_said.{kind}"), net.rms_norm("", x, 1e-6)?, 2 * STREAMS + STREAMS * STREAMS))?;
                    let said = net.cast(net.reshape(said, [rows, 2 * STREAMS + STREAMS * STREAMS])?, DType::F32)?;
                    let mix = net.reshape(net.slice(said, 1, 2 * STREAMS, STREAMS * STREAMS)?, [rows, STREAMS, STREAMS])?;
                    let sum = net.softplus(net.subtract(net.slice(mix, 2, 1, 1)?, net.slice(mix, 2, 0, 1)?)?)?;
                    let mix = net.subtract(mix, net.expand(sum, &[rows, STREAMS, STREAMS])?)?;
                    let x = net.gated_stream_sum(streams, net.slice(said, 1, 0, STREAMS)?, 1.0)?;
                    let x = net.rms_norm_weighted(&format!("{name}_norm"), net.reshape(x, [1, rows, WIDTH])?, 1e-6)?;
                    let made = if name == "mlp" {
                        let up = by_kind(net, x, &|net, kind, x| net.linear(&format!("up.{kind}"), x, UP))?;
                        by_kind(net, net.clamped_swiglu_packed(up, true)?, &|net, kind, x| net.linear(&format!("down.{kind}"), x, WIDTH))?
                    } else {
                        let qkv = net.linear("qkv", x, 3 * HEADS * WIDTH)?;
                        let split = |n: usize| net.reshape(net.slice(qkv, 2, n * HEADS * WIDTH, HEADS * WIDTH)?, [1, rows, HEADS, WIDTH]);
                        let turned = |x: Value<'p>| net.concat(&[net.rope(net.slice(x, 3, 0, 6)?, xs[4], xs[5], false, 10_000.0)?, net.slice(x, 3, 6, WIDTH - 6)?], 3);
                        let params = AttentionParams { heads: HEADS, kv_heads: HEADS, head_dim: WIDTH, mask: AttentionMask::Dense, scale: None };
                        let read = net.attention(turned(split(0)?)?, turned(split(1)?)?, split(2)?, params)?;
                        let gate = net.reshape(net.sigmoid(net.linear("gate", x, HEADS)?)?, [1, rows, HEADS, 1])?;
                        let read = net.mul(read, net.expand(gate, &[1, rows, HEADS, WIDTH])?)?;
                        net.linear("out", net.reshape(read, [1, rows, HEADS * WIDTH])?, WIDTH)?
                    };
                    streams = net.mixed_stream_add(streams, net.reshape(made, [rows, WIDTH])?, net.slice(said, 1, STREAMS, STREAMS)?, mix, 2.0, 20)?;
                }
                Ok(streams)
            })?;
        }
        let flat = net.reshape(streams, [1, rows, all])?;
        (0..2).map(|kind| net.linear(&format!("end.{kind}"), net.rms_norm("", net.slice(flat, 1, kinds[..kind].iter().sum(), kinds[kind])?, 1e-6)?, 2)).collect()
    }

    fn sequence_graph(dtype: DType, kinds: [usize; 3]) -> (OpGraph, Arc<CheckpointWeightStore>) {
        let (store, all, rows) = (Arc::new(CheckpointWeightStore::new()), STREAMS * WIDTH, kinds.iter().sum::<usize>());
        let mut seed = 0;
        let mut put = |name: String, shape: &[usize]| {
            seed += 1;
            let numbers = numbers(shape.iter().product(), seed);
            match dtype {
                DType::Bf16 => store.insert_bf16("net", name, shape.to_vec(), &numbers).unwrap(),
                _ => store.insert_f32("net", name, shape.to_vec(), &numbers).unwrap(),
            };
        };
        for kind in 0..3 {
            put(format!("in.{kind}.weight"), &[all, 5]);
            put(format!("in.{kind}.bias"), &[all]);
            put(format!("end.{kind}.weight"), &[2, all]);
        }
        for layer in 0..2 {
            let mut put = |name: &str, shape: &[usize]| put(format!("layers.{layer}.{name}.weight"), shape);
            for name in ["attention", "mlp"] {
                put(&format!("{name}_norm"), &[WIDTH]);
                (0..3).for_each(|kind| put(&format!("{name}_said.{kind}"), &[2 * STREAMS + STREAMS * STREAMS, all]));
            }
            put("qkv", &[3 * HEADS * WIDTH, WIDTH]);
            put("gate", &[HEADS, WIDTH]);
            put("out", &[WIDTH, HEADS * WIDTH]);
            for kind in 0..3 {
                put(&format!("up.{kind}"), &[UP, WIDTH]);
                put(&format!("down.{kind}"), &[WIDTH, UP / 2]);
            }
        }
        let of = |shape: &[usize], dtype| TensorDesc::contiguous(shape.to_vec(), dtype);
        let inputs = [
            ("picture", of(&[1, kinds[0], 5], dtype)),
            ("sound", of(&[1, kinds[1], 5], dtype)),
            ("text", of(&[1, kinds[2], 5], dtype)),
            ("time", of(&[1, 4], dtype)),
            ("cos", of(&[rows, 3], DType::F32)),
            ("sin", of(&[rows, 3], DType::F32)),
        ];
        (Net::record_multi_with_slot("net", &inputs, store.as_ref(), |net, xs| sequence(net, xs, kinds)).unwrap(), store)
    }

    #[test]
    fn parts_of_a_sequence_make_what_the_whole_makes() {
        crate::exec::heads::CUT_FROM.set(Some(6));
        let (graph, store) = sequence_graph(DType::F32, [11, 6, 4]);
        let whole = result(&graph, &store);
        let launched = |graph: &OpGraph, name: &str| graph.nodes.iter().filter(|node| node.name.contains(name) && matches!(node.op, OpKind::Linear { .. })).count();
        assert!(has_rows(&graph) && !has_parts(&graph) && !crate::exec::heads::has_groups(&graph));
        // 2: the border lies in the picture. 21: each part is a single row. Most of 3, 7 and 8 hold two kinds somewhere.
        for parts in [2, 3, 7, 8, 21] {
            let cut = rows_in_parts(&graph, parts).unwrap();
            assert_eq!((&cut.inputs, &cut.outputs), (&graph.inputs, &graph.outputs));
            let several = (0..parts).map(|n| part(21, n, parts)).map(|rows| [0..11, 11..17, 17..21].iter().filter(|kind| kind.start < rows.end && rows.start < kind.end).count()).sum::<usize>();
            assert_eq!((launched(&cut, "up."), launched(&cut, "down.")), (2 * several, 2 * several), "{parts} parts");
            assert_eq!(launched(&cut, "qkv"), 2, "what makes much of little for attention stays whole");
            assert!(result(&cut, &store) == whole, "{parts} parts");
            let wide = cut.values.iter().filter(|value| value.desc.shape.last() == Some(&UP)).map(|value| value.desc.shape[1]).max();
            assert!(wide <= Some(21usize.div_ceil(parts)), "{wide:?} rows of the widest values at once in {parts} parts");
        }
        crate::exec::heads::CUT_FROM.set(Some(22));
        assert!(!has_rows(&graph), "short sequences stay whole");
        crate::exec::heads::CUT_FROM.set(None);
    }

    /// A norm is computed straight into the 8 bits that the product behind it reads, and a part has to do the same.
    #[test]
    fn what_a_card_launches_as_one_stays_together() {
        crate::exec::heads::CUT_FROM.set(Some(6));
        let mut weights = MemoryWeightResolver::new();
        weights.insert_shaped("net", "up.weight", vec![16 * WIDTH, WIDTH], WeightEncoding::Int8).unwrap();
        weights.insert_shaped("net", "down.weight", vec![WIDTH, 8 * WIDTH], WeightEncoding::Int8).unwrap();
        let x = [("x", TensorDesc::contiguous(vec![1, 20, WIDTH], DType::Bf16))];
        let graph = |norm_by_kind: bool, norm_read_twice: bool| {
            Net::record_multi_with_slot("net", &x, &weights, |net, xs| {
                let norm = |x| net.rms_norm("", x, 1e-6);
                let n = if norm_by_kind { net.concat(&[norm(net.slice(xs[0], 1, 0, 12)?)?, norm(net.slice(xs[0], 1, 12, 8)?)?], 1)? } else { norm(xs[0])? };
                let made = net.linear("down", net.swiglu_packed(net.linear("up", n, 16 * WIDTH)?, true)?, WIDTH)?;
                Ok(if norm_read_twice { vec![made, net.silu(n)?] } else { vec![made] })
            })
            .unwrap()
        };
        let cut = rows_in_parts(&graph(false, false), 2).unwrap();
        for norm in cut.nodes.iter().filter(|node| matches!(node.op, OpKind::RmsNorm { .. })) {
            assert!(cut.nodes.iter().any(|node| node.name.contains("up") && node.inputs == norm.outputs), "{}", norm.name);
        }
        assert!(!has_rows(&graph(false, true)), "the norm stays whole for its other reader, and its product would lose it");
        let cut = rows_in_parts(&graph(true, false), 2).unwrap();
        let products = cut.nodes.iter().filter(|node| matches!(node.op, OpKind::Linear { .. })).count();
        assert_eq!(products, 2, "a part of a single kind would merge its norm with the product, which the whole can't");
        crate::exec::heads::CUT_FROM.set(None);
    }

    /// What an MLP makes on the way is most of what this step needs, until its attention, which stays whole, needs more.
    #[test]
    fn a_sequence_that_does_not_fit_goes_in_the_fewest_parts() {
        crate::exec::heads::CUT_FROM.set(Some(6));
        let (graph, _) = sequence_graph(DType::Bf16, [64_000, 12_000, 4_000]);
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, steps: 1 };
        let plans = |graph: &OpGraph, tight| {
            let policy = PlanSearchPolicy { tight, over_operands: tight, ..PlanSearchPolicy::default() };
            compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, |_, _| Ok(0))
        };
        let needs = |(room, leaving): (u64, u64)| {
            let (ladder, right_for) = crate::exec::finer::plans_that_fit(&graph, room, Some(leaving), false, |graph, pieces| plans(graph, pieces.is_some())).unwrap();
            assert!(right_for.holds(room, Some(leaving)) && !right_for.holds(right_for.from - leaving - 1, Some(leaving)));
            ladder.least_bytes().unwrap()
        };
        let in_parts = [2, 4].map(|parts| {
            let cut = rows_in_parts(&graph, parts).unwrap();
            let ladder = plans(&cut, true).unwrap();
            verify_schedule(&cut, ladder.primary().unwrap()).unwrap();
            ladder.least_bytes().unwrap()
        });
        let whole = plans(&graph, false).unwrap().least_bytes().unwrap();
        assert!(in_parts[0] < whole * 2 / 3 && in_parts[1] < in_parts[0], "{whole}, in 2 and 4 parts {in_parts:?}");
        let (_, unasked) = crate::exec::finer::plans_that_fit(&graph, whole - 1, None, false, |graph, pieces| plans(graph, pieces.is_some())).unwrap();
        assert!(unasked.holds(whole - 1, None) && !unasked.holds(whole - 1, Some(0)), "asked again once it's known what can leave");
        // Its inputs leave the card before it goes in parts.
        assert_eq!([(whole, 0), (whole - 9, 9), (whole - 9, 8), (in_parts[0] - 1, 0)].map(needs), [whole, whole, in_parts[0], in_parts[1]]);
        crate::exec::heads::CUT_FROM.set(None);
    }

    /// On a card: with results over their operands each step makes the same bits, which tries each kernel that writes so, and in
    /// parts the network's result is as close as cuDNN's convolutions come for fewer rows. Both hold with each step launched alone.
    /// As a run launches them, a norm and its SiLU are one launch wherever the plan's places allow it, and round once instead of
    /// twice. Two plans that don't merge the same ones differ by that.
    #[cfg(feature = "cuda")]
    #[test]
    fn parts_of_the_rows_make_what_the_whole_makes_on_a_card() {
        use crate::author::pipeline::compile_plan_for_with_policy;
        use crate::engine::Engine;
        use crate::exec::cuda_backend::{LiveBackendConfig, LiveExecBackend, WeightByteSource};
        use crate::exec::executor::ExecBackend;
        use crate::exec::schedule_opt::ScheduleOptPlan;
        use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
        let Ok(engine) = Engine::cuda(crate::EngineConfig::default()) else {
            eprintln!("[skip] parts_of_the_rows_make_what_the_whole_makes_on_a_card: no CUDA GPU");
            return;
        };
        let mut wrong = Vec::new();
        for size in [Size { channels: 64, frames: 9, rows: 40, wide: 24 }, Size { channels: 512, frames: 37, rows: 48, wide: 84 }] {
            let (graph, store) = graph(DType::Bf16, size);
            let inputs: BTreeMap<_, Vec<u8>> = graph.inputs.iter().map(|&input| {
                let count = graph.value_desc(input).unwrap().numel().unwrap();
                (input, numbers(count, input.0).into_iter().flat_map(|number| f32_to_bf16_bits(number).to_le_bytes()).collect())
            }).collect();
            let planned = |graph: &OpGraph, over_operands: bool| {
                let mut backend = LiveExecBackend::with_config(Arc::clone(&engine), LiveBackendConfig { enable_cuda_graphs: false, ..LiveBackendConfig::default() });
                backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
                let budget = HardwareBudget { usable_vram_bytes: 16 << 30, vram_cap_bytes: None, steps: 1 };
                let ladder = compile_plan_for_with_policy(graph, &backend, &budget, PlanSearchPolicy { over_operands, ..PlanSearchPolicy::default() }).unwrap();
                let plan = ladder.primary().unwrap().clone();
                let over = graph.nodes.iter().filter(|node| node.op.may_write_over().first().is_some_and(|&at| plan.arena.value_slices[&node.inputs[at]].offset == plan.arena.value_slices[&node.outputs[0]].offset)).count();
                eprintln!("{} channels: {} nodes, {over} over an operand, {} KiB, {:?}", size.channels, graph.nodes.len(), plan.arena.total_arena_bytes >> 10, plan.residency_mode);
                (backend, plan)
            };
            // What each step makes, read back before the next is launched.
            let steps = |over_operands: bool| -> Vec<(String, u64)> {
                let (mut backend, plan) = planned(&graph, over_operands);
                backend.prepare(&graph, &plan).unwrap();
                inputs.iter().for_each(|(input, bytes)| backend.write_input(&plan.arena.value_slices[input], bytes).unwrap());
                let mut made = Vec::new();
                for op in &plan.schedule {
                    let ScheduleOp::ComputeNode { node_id, kernel_id, input_slices, output_slices, workspace_slice, weight_slot, .. } = op else { continue };
                    let node = graph.node(*node_id).unwrap();
                    let descs = |values: &[ValId]| values.iter().map(|&value| graph.value_desc(value).unwrap()).collect::<Vec<_>>();
                    backend.execute_node(node, kernel_id, &descs(&node.inputs), input_slices, &descs(&node.outputs), output_slices, workspace_slice.as_ref(), *weight_slot).unwrap();
                    for (_, slice) in output_slices {
                        let sum = |sum: u64, eight: &[u8; 8]| (sum ^ u64::from_le_bytes(*eight)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
                        made.push((format!("{} ({kernel_id})", node.name), backend.read_output(slice).unwrap().as_chunks::<8>().0.iter().fold(0, sum)));
                    }
                }
                made
            };
            let apart = steps(false);
            for (what, others) in [("the same plan once more", steps(false)), ("results over their operands", steps(true))] {
                let differ: Vec<_> = apart.iter().zip(&others).filter(|(a, b)| a != b).map(|((name, _), _)| name.as_str()).collect();
                eprintln!("{what}, step by step: {} of {} differ, the first {:?}", differ.len(), apart.len(), differ.iter().take(3).collect::<Vec<_>>());
                if !differ.is_empty() || apart.len() != others.len() {
                    wrong.push(format!("{} channels, {what}: {}", size.channels, differ.first().unwrap_or(&"another count")));
                }
            }
            // As a run launches them, or each step alone.
            let run = |graph: &OpGraph, over_operands: bool, merged: bool| -> Vec<f64> {
                let (mut backend, mut plan) = planned(graph, over_operands);
                if merged {
                    let merged = plan.segment_opts.iter().flat_map(|segment| segment.plan.fused_gn_silu.keys());
                    let name = |&at: &usize| match &plan.schedule[at] { ScheduleOp::ComputeNode { node_id, .. } => graph.node(*node_id).unwrap().name.as_str(), _ => "?" };
                    eprintln!("norms launched with their SiLU: {:?}", merged.map(name).collect::<Vec<_>>());
                } else {
                    plan.segment_opts.iter_mut().for_each(|segment| segment.plan = ScheduleOptPlan::default());
                }
                let made = backend.execute_plan_with_graph_capture(graph, &plan, &inputs).unwrap().outputs[&graph.outputs[0]].clone();
                made.as_chunks::<2>().0.iter().map(|two| f64::from(bf16_bits_to_f32(u16::from_le_bytes(*two)))).collect()
            };
            // How many numbers differ, and how far off the worst row is, in dB. A fault where two parts meet would sit in a few rows.
            let compare = |what: &str, made: &[f64], with: &[f64]| {
                let (mut others, mut signal, mut by_row) = (0, 0.0, vec![0.0; size.rows]);
                for (at, (a, b)) in made.iter().zip(with).enumerate() {
                    others += usize::from(a != b);
                    signal += b * b;
                    by_row[at / size.wide % size.rows] += (a - b).powi(2);
                }
                let db = |error: f64| 10.0 * (signal / error).log10();
                let worst = (0..size.rows).max_by(|&a, &b| by_row[a].total_cmp(&by_row[b])).unwrap();
                let of_worst = db(by_row[worst] * size.rows as f64);
                eprintln!("{what}: {others} of {} numbers differ, {:.1} dB, in row {worst}, the worst, {of_worst:.1}", made.len(), db(by_row.iter().sum()));
                (others, of_worst)
            };
            let (alone, whole) = (run(&graph, false, false), run(&graph, false, true));
            compare("the whole, against each step alone", &whole, &alone);
            if compare("results over their operands, each step alone", &run(&graph, true, false), &alone).0 > 0 {
                wrong.push(format!("{} channels, results over their operands", size.channels));
            }
            compare("results over their operands", &run(&graph, true, true), &whole);
            for parts in [2, 4, 8, 16] {
                let cut = in_parts(&graph, parts).unwrap();
                compare(&format!("{parts} parts"), &run(&cut, true, true), &whole);
                let (others, of_worst) = compare(&format!("{parts} parts, each step alone"), &run(&cut, true, false), &alone);
                if others > 0 && of_worst < 50.0 {
                    wrong.push(format!("{} channels, {parts} parts: {of_worst:.1} dB in the worst row", size.channels));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
