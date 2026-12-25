//! What the nodes of a captured CUDA graph launch, compared between two captures of the same work.
//!
//! When kernels have to read elsewhere, or more rows, their launches are captured once more and set
//! in the nodes they match. Nothing here calls CUDA.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// A `CUgraphNode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Node(pub(crate) usize);

/// `CUgraphEdgeData`.
pub(crate) type Edge = [u8; 8];

/// What a node does.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Launch {
    Kernel {
        /// The `CUfunction`, or the `CUkernel` if there is none, and its context.
        func: usize,
        kern: usize,
        ctx: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        /// The bytes of each argument. Each starts a new word in `args`.
        sizes: Arc<[usize]>,
        args: Vec<u64>,
    },
    /// `CUDA_MEMCPY3D`: the last three words are its width, height and depth.
    Copy(Box<[u64; 25]>),
    /// `CUDA_MEMSET_NODE_PARAMS`: value and element size share a word, the last one is the height.
    Fill([u64; 5]),
    Nothing,
}

impl Launch {
    /// Whether CUDA lets a node of an executable graph go from this to `next`.
    fn can_become(&self, next: &Self) -> bool {
        let flat = |copy: &[u64; 25]| copy[23] <= 1 && copy[24] <= 1;
        match (self, next) {
            (Self::Kernel { func, kern, ctx, .. }, Self::Kernel { func: f, kern: k, ctx: c, .. }) => {
                (func, kern, ctx) == (f, k, c)
            }
            (Self::Copy(a), Self::Copy(b)) => a == b || flat(a) && flat(b),
            (Self::Fill(a), Self::Fill(b)) => {
                a == b || a[4] == 1 && b[4] == 1 && a[2] >> 32 == b[2] >> 32
            }
            _ => self == next,
        }
    }
}

/// A captured graph that can be asked about its nodes. `None` if the driver can't say.
pub(crate) trait Nodes {
    /// Those it waits for.
    fn before(&self, node: Node) -> Option<Vec<(Node, Edge)>>;
    fn launch(&self, node: Node) -> Option<Launch>;
}

/// A node, and those of the same [`Stretch`] it waits for by their places in it.
#[derive(Debug, Clone)]
pub(crate) struct Placed {
    pub(crate) node: Node,
    pub(crate) launch: Launch,
    after: Vec<(usize, Edge)>,
}

/// Nodes captured one after another, each behind those it waits for.
#[derive(Debug, Clone, Default)]
pub(crate) struct Stretch {
    pub(crate) nodes: Vec<Placed>,
    /// Which of them the next node of each stream waits for.
    ends: Vec<Vec<usize>>,
}

impl Stretch {
    /// Whether `next` is this work captured again, so that its launches can be set in these nodes.
    pub(crate) fn can_become(&self, next: &Self) -> bool {
        let places = |p: &Placed| p.after.iter().map(|(at, _)| *at).collect::<Vec<_>>();
        self.ends == next.ends
            && self.nodes.len() == next.nodes.len()
            && self
                .nodes
                .iter()
                .zip(&next.nodes)
                .all(|(a, b)| a.launch.can_become(&b.launch) && places(a) == places(b))
    }

    /// Where the two launch something else or in another order. Edges count with their data.
    pub(crate) fn difference(&self, other: &Self) -> Option<String> {
        if self.nodes.len() != other.nodes.len() {
            return Some(format!("{} nodes and {}", self.nodes.len(), other.nodes.len()));
        }
        let pairs = self.nodes.iter().zip(&other.nodes).enumerate();
        let mut others = pairs.filter(|(_, (a, b))| (&a.launch, &a.after) != (&b.launch, &b.after));
        let (at, (a, b)) = others.next()?;
        Some(format!(
            "node {at}, one of {}: {:?} after {:?} and {:?} after {:?}",
            1 + others.count(),
            a.launch,
            a.after,
            b.launch,
            b.after
        ))
    }
}

/// Goes through a graph while it is captured.
#[derive(Debug, Default)]
pub(crate) struct Walk {
    seen: BTreeSet<Node>,
}

impl Walk {
    /// Passes the nodes captured so far. `ends` has the last ones of each stream.
    pub(crate) fn pass(&mut self, graph: &impl Nodes, ends: &[Vec<Node>]) -> Option<()> {
        let mut left = ends.concat();
        while let Some(node) = left.pop() {
            if self.seen.insert(node) {
                left.extend(graph.before(node)?.iter().map(|(node, _)| *node));
            }
        }
        Some(())
    }

    /// `None` if two of them could stand for each other: which is which would hang on their arguments.
    fn unseen(&self, graph: &impl Nodes, nodes: impl Iterator<Item = Node>) -> Option<Vec<Node>> {
        let new: Vec<Node> = nodes.filter(|node| !self.seen.contains(node)).collect();
        if new.len() < 2 {
            return Some(new);
        }
        let mut new: Vec<(Launch, Node)> =
            new.into_iter().map(|node| Some((graph.launch(node)?, node))).collect::<Option<_>>()?;
        new.sort();
        let alike = new
            .windows(2)
            .any(|pair| pair[0].0 != Launch::Nothing && pair[0].0.can_become(&pair[1].0));
        (!alike).then(|| new.into_iter().map(|(_, node)| node).collect())
    }

    /// The nodes captured since the last call. Their order follows from what they launch and wait
    /// for, so the same work captured again comes in the same one.
    pub(crate) fn stretch(&mut self, graph: &impl Nodes, ends: &[Vec<Node>]) -> Option<Stretch> {
        enum Visit {
            Open(Node),
            Close(Node, Vec<(Node, Edge)>),
        }
        let mut nodes: Vec<Placed> = Vec::new();
        let mut place = BTreeMap::new();
        for stream in ends {
            let last = self.unseen(graph, stream.iter().copied())?;
            let mut visits: Vec<Visit> = last.into_iter().map(Visit::Open).collect();
            while let Some(visit) = visits.pop() {
                match visit {
                    Visit::Open(node) => {
                        if self.seen.insert(node) {
                            let before = graph.before(node)?;
                            let next = self.unseen(graph, before.iter().map(|(node, _)| *node))?;
                            visits.push(Visit::Close(node, before));
                            visits.extend(next.into_iter().map(Visit::Open));
                        }
                    }
                    Visit::Close(node, before) => {
                        let mut after: Vec<(usize, Edge)> = before
                            .iter()
                            .filter_map(|(node, edge)| Some((*place.get(node)?, *edge)))
                            .collect();
                        after.sort_unstable();
                        place.insert(node, nodes.len());
                        nodes.push(Placed { node, launch: graph.launch(node)?, after });
                    }
                }
            }
        }
        let ends = ends.iter().map(|stream| {
            let mut at: Vec<usize> = stream.iter().filter_map(|n| place.get(n).copied()).collect();
            at.sort_unstable();
            at
        });
        Some(Stretch { nodes, ends: ends.collect() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nodes in the order they were captured, each with what it runs and those it waits for.
    struct Captured(Vec<(Launch, Vec<usize>)>);

    impl Nodes for Captured {
        fn before(&self, node: Node) -> Option<Vec<(Node, Edge)>> {
            Some(self.0.get(node.0)?.1.iter().map(|&n| (Node(n), [0; 8])).collect())
        }
        fn launch(&self, node: Node) -> Option<Launch> {
            Some(self.0.get(node.0)?.0.clone())
        }
    }

    fn kernel(func: usize, args: &[u64]) -> Launch {
        Launch::Kernel {
            func,
            kern: 0,
            ctx: 1,
            grid: [1; 3],
            block: [64, 1, 1],
            shared_bytes: 0,
            sizes: vec![8; args.len()].into(),
            args: args.to_vec(),
        }
    }

    /// Two operations: a norm, then an attention that writes K and V on a second stream while the
    /// first one works on Q. `waits` has the nodes in the order the driver lists them.
    fn attention(rows: u64, state: u64, waits: [usize; 2]) -> Captured {
        Captured(vec![
            (kernel(10, &[7]), vec![]),
            (kernel(20, &[8]), vec![0]),
            (kernel(30, &[state, rows]), vec![0]),
            (kernel(30, &[state + 1, rows]), vec![2]),
            (kernel(40, &[9, state, rows]), waits.to_vec()),
        ])
    }

    fn stretch(graph: &Captured, passed: &[usize], end: usize) -> Stretch {
        let mut walk = Walk::default();
        walk.pass(graph, &[passed.iter().map(|&n| Node(n)).collect()]).unwrap();
        walk.stretch(graph, &[vec![Node(end)], vec![Node(3)]]).unwrap()
    }

    #[test]
    fn work_captured_again_matches_node_by_node() {
        let (old, new) = (attention(256, 100, [1, 3]), attention(512, 500, [3, 1]));
        let (old, new) = (stretch(&old, &[0], 4), stretch(&new, &[0], 4));
        assert_eq!(old.nodes.len(), 4);
        assert!(old.can_become(&new));
        for (a, b) in old.nodes.iter().zip(&new.nodes) {
            assert_eq!(a.node, b.node);
        }
        // Captured alone, with nothing in front of it.
        let mut alone = attention(512, 500, [1, 3]);
        alone.0[1].1.clear();
        alone.0[2].1.clear();
        assert!(old.can_become(&stretch(&alone, &[], 4)));
    }

    #[test]
    fn other_work_does_not_match() {
        let old = stretch(&attention(256, 100, [1, 3]), &[0], 4);
        let mut other_kernel = attention(256, 100, [1, 3]);
        other_kernel.0[1].0 = kernel(21, &[8]);
        let mut other_order = attention(256, 100, [1, 3]);
        other_order.0[3].1 = vec![1, 2];
        let mut one_less = attention(256, 100, [1, 3]);
        one_less.0[4].1 = vec![3];
        for other in [other_kernel, other_order, one_less] {
            assert!(!old.can_become(&stretch(&other, &[0], 4)));
        }
        let fill = |height, value: u64| Launch::Fill([1, 0, value | 4 << 32, 16, height]);
        assert!(fill(1, 0).can_become(&fill(1, 7)));
        assert!(!fill(2, 0).can_become(&fill(2, 7)));
        assert!(!fill(1, 0).can_become(&kernel(1, &[])));
    }

    #[test]
    fn nodes_that_could_be_swapped_are_not_matched() {
        // K and V written side by side by one kernel, and an attention that waits for both.
        let graph = |state: u64| {
            Captured(vec![
                (kernel(30, &[state]), vec![]),
                (kernel(30, &[state + 1]), vec![]),
                (kernel(40, &[9, state]), vec![0, 1]),
            ])
        };
        assert!(Walk::default().stretch(&graph(100), &[vec![Node(2)]]).is_none());
    }

    #[test]
    fn one_node_left_as_it_was_is_found() {
        let want = stretch(&attention(512, 100, [1, 3]), &[], 4);
        let old = stretch(&attention(256, 100, [1, 3]), &[], 4);
        let changed: Vec<usize> = (0..want.nodes.len())
            .filter(|&at| old.nodes[at].launch != want.nodes[at].launch)
            .collect();
        assert_eq!(changed.len(), 3);
        let set = |but: Option<usize>| {
            let mut kept = old.clone();
            for &at in changed.iter().filter(|&&at| Some(at) != but) {
                kept.nodes[at].launch = want.nodes[at].launch.clone();
            }
            kept.difference(&want)
        };
        assert_eq!(set(None), None);
        for &at in &changed {
            assert!(set(Some(at)).unwrap().starts_with(&format!("node {at}, one of 1:")));
        }
    }
}
