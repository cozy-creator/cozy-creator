//! Reads what the nodes of a captured graph launch, and sets it in the executable graph.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use libloading::Library;

use super::{
    CuContext, CuGraph, CuGraphExec, CuGraphNode, CuResult, CuStream, CudaBlockGraphRuntime,
    CudaDriver, check_cu,
};
use crate::graph_nodes::{Edge, Launch, Node, Nodes};
use crate::{Error, Result};

/// `CUDA_ERROR_INVALID_VALUE`.
const INVALID_VALUE: CuResult = 1;

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
struct KernelParams {
    func: *mut c_void,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_bytes: c_uint,
    args: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    ctx: CuContext,
}

type FnCaptureInfo = unsafe extern "system" fn(
    CuStream,
    *mut c_int,
    *mut u64,
    *mut CuGraph,
    *mut *const CuGraphNode,
    *mut *const Edge,
    *mut usize,
) -> CuResult;
type FnParamInfo =
    unsafe extern "system" fn(*mut c_void, usize, *mut usize, *mut usize) -> CuResult;
type FnGet<T> = unsafe extern "system" fn(CuGraphNode, *mut T) -> CuResult;
type FnSet<T> = unsafe extern "system" fn(CuGraphNode, *const T) -> CuResult;
type FnSetExec<T> =
    unsafe extern "system" fn(CuGraphExec, CuGraphNode, *const T, CuContext) -> CuResult;

pub(super) struct GraphNodeFns {
    capture_info: FnCaptureInfo,
    before: unsafe extern "system" fn(CuGraphNode, *mut CuGraphNode, *mut Edge, *mut usize) -> CuResult,
    kind: FnGet<c_int>,
    func_param: FnParamInfo,
    kern_param: FnParamInfo,
    kernel: FnGet<KernelParams>,
    copy: FnGet<[u64; 25]>,
    fill: FnGet<[u64; 5]>,
    set_kernel: FnSet<KernelParams>,
    set_copy: FnSet<[u64; 25]>,
    set_fill: FnSet<[u64; 5]>,
    set_exec_kernel:
        unsafe extern "system" fn(CuGraphExec, CuGraphNode, *const KernelParams) -> CuResult,
    set_exec_copy: FnSetExec<[u64; 25]>,
    set_exec_fill: FnSetExec<[u64; 5]>,
}

impl GraphNodeFns {
    /// `None` for a driver without all of them: they came with CUDA 12.4.
    pub(super) fn load(lib: &Library) -> Option<Self> {
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: names and signatures are those of NVIDIA's `cuda.h`.
                *unsafe { lib.get($name) }.ok()?
            };
        }
        Some(Self {
            capture_info: sym!(b"cuStreamGetCaptureInfo_v3\0"),
            before: sym!(b"cuGraphNodeGetDependencies_v2\0"),
            kind: sym!(b"cuGraphNodeGetType\0"),
            func_param: sym!(b"cuFuncGetParamInfo\0"),
            kern_param: sym!(b"cuKernelGetParamInfo\0"),
            kernel: sym!(b"cuGraphKernelNodeGetParams_v2\0"),
            copy: sym!(b"cuGraphMemcpyNodeGetParams\0"),
            fill: sym!(b"cuGraphMemsetNodeGetParams\0"),
            set_kernel: sym!(b"cuGraphKernelNodeSetParams_v2\0"),
            set_copy: sym!(b"cuGraphMemcpyNodeSetParams\0"),
            set_fill: sym!(b"cuGraphMemsetNodeSetParams\0"),
            set_exec_kernel: sym!(b"cuGraphExecKernelNodeSetParams_v2\0"),
            set_exec_copy: sym!(b"cuGraphExecMemcpyNodeSetParams\0"),
            set_exec_fill: sym!(b"cuGraphExecMemsetNodeSetParams\0"),
        })
    }
}

fn handle(node: Node) -> CuGraphNode {
    node.0 as CuGraphNode
}

/// The nodes of the graphs that are captured on a runtime's streams.
pub(crate) struct GraphReader {
    driver: Arc<CudaDriver>,
    streams: [usize; 2],
    /// The bytes of each argument, by function.
    sizes: Mutex<BTreeMap<(usize, usize), Arc<[usize]>>>,
}

impl GraphReader {
    fn fns(&self) -> Option<&GraphNodeFns> {
        self.driver.graph_nodes.as_ref()
    }

    /// The nodes that the next one captured on each stream will wait for.
    pub(crate) fn ends(&self) -> Option<Vec<Vec<Node>>> {
        let end = |&stream: &usize| {
            let (mut status, mut count) = (0, 0);
            let mut nodes: *const CuGraphNode = null_mut();
            let mut edges: *const Edge = null_mut();
            // SAFETY: the stream belongs to the live runtime, the rest are out-pointers or null.
            let rc = unsafe {
                (self.fns()?.capture_info)(
                    stream as CuStream,
                    &mut status,
                    null_mut(),
                    null_mut(),
                    &mut nodes,
                    &mut edges,
                    &mut count,
                )
            };
            const NOT_CAPTURING: c_int = 0;
            const CAPTURING: c_int = 1;
            match (rc, status) {
                (0, NOT_CAPTURING) => Some(Vec::new()),
                (0, CAPTURING) if count == 0 || nodes.is_null() => Some(Vec::new()),
                (0, CAPTURING) => {
                    // SAFETY: the driver's array of `count` nodes is valid until the next call on
                    // the stream, and copied here.
                    let nodes = unsafe { std::slice::from_raw_parts(nodes, count) };
                    Some(nodes.iter().map(|&node| Node(node as usize)).collect())
                }
                _ => None,
            }
        };
        self.streams.iter().map(end).collect()
    }

    fn arg_sizes(&self, func: usize, kern: usize) -> Option<Arc<[usize]>> {
        let mut known = self.sizes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sizes) = known.get(&(func, kern)) {
            return Some(Arc::clone(sizes));
        }
        let fns = self.fns()?;
        let (info, of) = if func != 0 { (fns.func_param, func) } else { (fns.kern_param, kern) };
        let mut sizes = Vec::new();
        loop {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: `of` is the live function of a captured node; past its last argument the
            // driver returns an error and writes nothing.
            match unsafe { info(of as *mut c_void, sizes.len(), &mut offset, &mut size) } {
                0 => sizes.push(size),
                INVALID_VALUE => break,
                // An earlier launch's error, which says nothing about the arguments.
                _ => return None,
            }
        }
        let sizes: Arc<[usize]> = sizes.into();
        known.insert((func, kern), Arc::clone(&sizes));
        Some(sizes)
    }

    fn kernel(&self, node: Node) -> Option<Launch> {
        let mut p = KernelParams {
            func: null_mut(),
            grid: [0; 3],
            block: [0; 3],
            shared_bytes: 0,
            args: null_mut(),
            extra: null_mut(),
            kern: null_mut(),
            ctx: null_mut(),
        };
        // SAFETY: a kernel node of a live graph and an out-pointer of NVIDIA's layout.
        if unsafe { (self.fns()?.kernel)(handle(node), &mut p) } != 0 {
            return None;
        }
        let sizes = self.arg_sizes(p.func as usize, p.kern as usize)?;
        // Arguments packed in one buffer (`extra`) can't be told apart.
        if p.args.is_null() || sizes.is_empty() {
            return None;
        }
        let mut args = Vec::with_capacity(sizes.len());
        for (at, &size) in sizes.iter().enumerate() {
            let start = args.len();
            args.resize(start + size.div_ceil(8), 0u64);
            // SAFETY: the node owns `args[at]`, `size` bytes long, until it is changed; the words
            // just added have room for them.
            unsafe {
                let from = (*p.args.add(at)).cast::<u8>();
                std::ptr::copy_nonoverlapping(from, args[start..].as_mut_ptr().cast(), size);
            }
        }
        Some(Launch::Kernel {
            func: p.func as usize,
            kern: p.kern as usize,
            ctx: p.ctx as usize,
            grid: p.grid,
            block: p.block,
            shared_bytes: p.shared_bytes,
            sizes,
            args,
        })
    }
}

impl Nodes for GraphReader {
    fn before(&self, node: Node) -> Option<Vec<(Node, Edge)>> {
        let mut room = 8;
        loop {
            let (mut nodes, mut edges, mut count) = (vec![null_mut(); room], vec![[0; 8]; room], room);
            // SAFETY: a node of a live graph; both arrays have room for `count` entries.
            let rc = unsafe {
                (self.fns()?.before)(handle(node), nodes.as_mut_ptr(), edges.as_mut_ptr(), &mut count)
            };
            if rc != 0 {
                return None;
            }
            if count < room {
                let nodes = nodes.iter().map(|&node| Node(node as usize));
                return Some(nodes.zip(edges).take(count).collect());
            }
            // There may be more than fit.
            room *= 4;
        }
    }

    fn launch(&self, node: Node) -> Option<Launch> {
        const KERNEL: c_int = 0;
        const COPY: c_int = 1;
        const FILL: c_int = 2;
        const NOTHING: c_int = 5;
        let fns = self.fns()?;
        let mut kind = -1;
        // SAFETY: a node of a live graph and an out-pointer.
        if unsafe { (fns.kind)(handle(node), &mut kind) } != 0 {
            return None;
        }
        match kind {
            KERNEL => self.kernel(node),
            COPY => {
                let mut copy = Box::new([0; 25]);
                // SAFETY: a copy node of a live graph; `CUDA_MEMCPY3D` is 25 words long.
                let rc = unsafe { (fns.copy)(handle(node), &mut *copy) };
                // Both kinds of memory are half a word, with nothing certain in the other half.
                for kind in [4, 15] {
                    copy[kind] &= u64::from(u32::MAX);
                }
                (rc == 0).then_some(Launch::Copy(copy))
            }
            FILL => {
                let mut fill = [0; 5];
                // SAFETY: a fill node of a live graph; `CUDA_MEMSET_NODE_PARAMS` is 5 words long.
                (unsafe { (fns.fill)(handle(node), &mut fill) } == 0).then_some(Launch::Fill(fill))
            }
            NOTHING => Some(Launch::Nothing),
            _ => None,
        }
    }
}

impl CudaBlockGraphRuntime {
    /// `None` if the driver can't be asked about nodes.
    pub(crate) fn graph_reader(&self) -> Option<GraphReader> {
        self.driver.graph_nodes.as_ref()?;
        Some(GraphReader {
            driver: Arc::clone(&self.driver),
            streams: [self.compute_stream as usize, self.copy_stream as usize],
            sizes: Mutex::default(),
        })
    }

    /// Lets nodes of `block`'s executable graph do something else, and with `both` those of the one
    /// it was made from. Launches under way aren't affected. After an error neither is of use.
    pub(crate) fn set_launches<'a>(
        &self,
        block: usize,
        nodes: impl Iterator<Item = (Node, &'a Launch)>,
        both: bool,
    ) -> Result<()> {
        let (Some(exec), Some(fns)) = (self.block_graph(block), self.driver.graph_nodes.as_ref())
        else {
            return Err(Error::Schedule(format!("block graph {block} can't be changed")));
        };
        for (node, launch) in nodes {
            let node = handle(node);
            match launch {
                Launch::Kernel { func, kern, ctx, grid, block, shared_bytes, sizes, args } => {
                    let mut at = 0;
                    let mut args: Vec<*mut c_void> = sizes
                        .iter()
                        .map(|size| {
                            let arg = args[at..].as_ptr();
                            at += size.div_ceil(8);
                            arg.cast_mut().cast()
                        })
                        .collect();
                    let params = KernelParams {
                        func: *func as *mut c_void,
                        grid: *grid,
                        block: *block,
                        shared_bytes: *shared_bytes,
                        args: args.as_mut_ptr(),
                        extra: null_mut(),
                        kern: *kern as *mut c_void,
                        ctx: *ctx as CuContext,
                    };
                    // SAFETY: `node` is a kernel node of the live graph `exec` was made from; the
                    // driver copies the arguments, which it only reads.
                    unsafe {
                        check_cu(
                            "cuGraphExecKernelNodeSetParams_v2",
                            (fns.set_exec_kernel)(exec, node, &params),
                        )?;
                        if both {
                            check_cu(
                                "cuGraphKernelNodeSetParams_v2",
                                (fns.set_kernel)(node, &params),
                            )?;
                        }
                    }
                }
                Launch::Copy(copy) => {
                    // SAFETY: as above, for a copy node.
                    unsafe {
                        check_cu(
                            "cuGraphExecMemcpyNodeSetParams",
                            (fns.set_exec_copy)(exec, node, &**copy, self.context),
                        )?;
                        if both {
                            check_cu("cuGraphMemcpyNodeSetParams", (fns.set_copy)(node, &**copy))?;
                        }
                    }
                }
                Launch::Fill(fill) => {
                    // SAFETY: as above, for a fill node.
                    unsafe {
                        check_cu(
                            "cuGraphExecMemsetNodeSetParams",
                            (fns.set_exec_fill)(exec, node, fill, self.context),
                        )?;
                        if both {
                            check_cu("cuGraphMemsetNodeSetParams", (fns.set_fill)(node, fill))?;
                        }
                    }
                }
                Launch::Nothing => {}
            }
        }
        Ok(())
    }
}
