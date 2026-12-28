//! What lies between two group norms by parts of the picture's rows, for a network of norms and convolutions that doesn't fit
//! whole (cr-681).
//!
//! A group norm needs all of its input. What comes between two of them needs little beside a row: a convolution the rows around
//! it, the rest nothing. So each such stretch is computed for one part of the rows after the other, and each part's result goes
//! to its rows of a value that is there already. Two values are then there whole at most. A part reads the true rows of its
//! neighbours, so nothing is blended and there are no seams.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::graph::{ElementwiseOp, GraphFingerprint, NodeId, OpGraph, OpKind, TensorDesc, ValId};
use super::heads::New;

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

/// The nodes between norms around one convolution or more, with the rows of each value they pass on.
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
    let cuts: BTreeMap<usize, (Stretch, Place)> = stretches
        .into_iter()
        .filter(|stretch| size(stretch) >= largest / 4)
        .filter_map(|stretch| old.place(&stretch, parts).map(|place| (stretch.last, (stretch, place))))
        .collect();
    if cuts.is_empty() {
        return None;
    }

    let gone: BTreeSet<usize> = cuts.values().flat_map(|(stretch, _)| stretch.nodes.iter().copied()).collect();
    let free = gone.iter().filter(|at| !cuts.contains_key(at)).flat_map(|&at| graph.nodes[at].outputs.iter().copied()).collect();
    let mut new = New { values: graph.values.clone(), free, nodes: Vec::with_capacity(graph.nodes.len() * parts) };
    let mut now_at = vec![0; graph.nodes.len()];
    for (at, node) in graph.nodes.iter().enumerate() {
        if let Some((stretch, place)) = cuts.get(&at) {
            old.emit(&mut new, stretch, place, parts)?;
        } else if !gone.contains(&at) {
            now_at[at] = new.nodes.len();
            new.nodes.push(node.clone());
        }
    }
    if !new.free.is_empty() {
        return None;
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
        let part = |n: usize| all * n / parts..all * (n + 1) / parts;
        // The rows of each value that each part of the result needs.
        let needs = |n: usize| {
            let mut needs = BTreeMap::from([(result, part(n))]);
            for &at in stretch.nodes.iter().rev() {
                let node = &self.graph.nodes[at];
                let (rows, reach) = (needs[&node.outputs[0]].clone(), self.reach(at).unwrap_or(0));
                for input in node.inputs.iter().filter(|input| stretch.rows.contains_key(input)) {
                    let wide = rows.start.saturating_sub(reach)..(rows.end + reach).min(all);
                    let known = needs.entry(*input).or_insert_with(|| wide.clone());
                    *known = known.start.min(wide.start)..known.end.max(wide.end);
                }
            }
            needs
        };
        let needs: Vec<BTreeMap<ValId, Range<usize>>> = (0..parts).map(needs).collect();
        let cut = |new: &mut New, from: ValId, of: ValId, held: &Range<usize>, rows: &Range<usize>| {
            let (axis, _, after) = stretch.rows[&of].find(&self.desc(of).shape)?;
            let start = (rows.start - held.start) * after;
            Some(if held == rows { from } else { new.slice(last, from, axis, &(start..start + rows.len() * after)) })
        };
        let over = match place {
            Place::Over(value) => Some(*value),
            Place::Joined => None,
        };
        let (mut whole, mut made) = (over, Vec::new());
        // What a part reads of the value it is written over is taken out before the part ahead of it is written.
        let mut ahead = over.map(|value| cut(new, value, value, &(0..all), &needs[0][&value]));
        for n in 0..parts {
            let (needs, next) = (&needs[n], needs.get(n + 1));
            let mut now: BTreeMap<ValId, ValId> = BTreeMap::new();
            for source in self.sources(stretch) {
                let taken = if Some(source) == over { ahead.take()?? } else { cut(new, source, source, &(0..all), &needs[&source])? };
                now.insert(source, taken);
            }
            for &at in &stretch.nodes {
                let node = &self.graph.nodes[at];
                let output = node.outputs[0];
                // A convolution is given its neighbours' rows as well, and what it makes of those falls away.
                let held = if self.reach(at).is_some_and(|reach| reach > 0) { needs[&node.inputs[0]].clone() } else { needs[&output].clone() };
                let desc = stretch.rows[&output].part_of(self.desc(output), held.len())?;
                let op = match &node.op {
                    OpKind::Reshape { .. } => OpKind::Reshape { target_shape: desc.shape.clone() },
                    OpKind::Expand { .. } => OpKind::Expand { target_shape: desc.shape.clone() },
                    op => op.clone(),
                };
                let mut inputs = Vec::with_capacity(node.inputs.len());
                for &input in &node.inputs {
                    inputs.push(match now.get(&input) {
                        Some(&value) if needs[&input] == held => value,
                        Some(&value) => cut(new, value, input, &needs[&input], &held)?,
                        None => input,
                    });
                }
                let value = new.push(node, op, inputs, vec![desc])[0];
                now.insert(output, cut(new, value, output, &held, &needs[&output])?);
            }
            let (axis, _, after) = stretch.rows[&result].find(&self.desc(result).shape)?;
            match (&mut whole, over) {
                (Some(whole), Some(value)) => {
                    let op = OpKind::WriteSlice { axes: vec![axis], const_starts: vec![Some(part(n).start * after)] };
                    let inputs = vec![*whole, now[&result]];
                    if let Some(next) = next {
                        ahead = Some(cut(new, *whole, value, &(0..all), &next[&value]));
                        *whole = new.push(last, op, inputs, vec![self.desc(result).clone()])[0];
                    } else {
                        new.node(last, op, inputs, vec![result]);
                    }
                }
                _ => made.push(now[&result]),
            }
        }
        if over.is_none() {
            let (axis, _, _) = stretch.rows[&result].find(&self.desc(result).shape)?;
            new.join(last, made, axis, result);
        }
        Some(())
    }
}

fn shape_len(desc: &TensorDesc) -> Option<usize> {
    desc.numel().ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::author::net::{AuthorResult, BiasMode, Net, Value};
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::check::{AliasHazard, CheckError, verify_schedule};
    use crate::exec::graph::{DType, GateMode};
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
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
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
                let budget = HardwareBudget { usable_vram_bytes: 16 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
                let ladder = compile_plan_for_with_policy(graph, &backend, &budget, PlanSearchPolicy { over_operands, ..PlanSearchPolicy::default() }).unwrap();
                let plan = ladder.primary().unwrap().clone();
                let over = graph.nodes.iter().filter(|node| node.op.may_write_over().first().is_some_and(|&at| plan.arena.value_slices[&node.inputs[at]].offset == plan.arena.value_slices[&node.outputs[0]].offset)).count();
                eprintln!("{} channels: {} nodes, {over} over an operand, {} KiB, {:?}", size.channels, graph.nodes.len(), plan.arena.total_arena_bytes >> 10, plan.residency_mode);
                (backend, plan)
            };
            // What each step makes, read back before the next is launched.
            let steps = |over_operands: bool| -> Vec<(String, u64)> {
                let (mut backend, plan) = planned(&graph, over_operands);
                backend.prepare(&graph, &plan, 0).unwrap();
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
