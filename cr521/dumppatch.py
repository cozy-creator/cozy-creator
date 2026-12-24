# throwaway, for a comparison: writes every operation's output in the first three passes, and the logits of every pass, to /home/q4/dmp; captures off
import sys,re
R=sys.argv[1]+"/crates/strassen/src/"; f=R+"exec/cuda_backend.rs"; t=open(f).read()
def r(a,b):
    global t
    assert t.count(a)==1,(t.count(a),a[:80]); t=t.replace(a,b)
r("""        segment_idx: Option<usize>,
    ) -> bool {
        self.declined_captures
            .contains(plan_layout_digest, segment_idx)
""","""        segment_idx: Option<usize>,
    ) -> bool {
        if true { return true; }
        self.declined_captures
            .contains(plan_layout_digest, segment_idx)
""")
r("""            for (rel_idx, op) in plan.schedule[start_op..end_op].iter().enumerate() {
                let op_idx = start_op + rel_idx;
                if opt.skip_ops.contains(&op_idx) || decode_opt.skip_ops.contains(&op_idx) {
                    continue;
                }
""","""            static DBG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let dbg = graph.nodes.iter().any(|n| n.name == "output" && matches!(n.op, OpKind::Linear { .. }));
            let dbg_pass = if dbg { DBG.fetch_add(1, std::sync::atomic::Ordering::SeqCst) } else { 0 };
            let mut dbg_prev: Option<usize> = None;
            for (rel_idx, op) in plan.schedule[start_op..end_op].iter().enumerate() {
                let op_idx = start_op + rel_idx;
                if opt.skip_ops.contains(&op_idx) || decode_opt.skip_ops.contains(&op_idx) {
                    continue;
                }
                if dbg {
                    if let Some(p) = dbg_prev { self.cr515_dbg(graph, plan, opt, p, dbg_pass); }
                    dbg_prev = Some(op_idx);
                }
""")
a="    #[cfg(feature = \"cuda\")]\n    fn exec_fused_gdn_out_gate(\n"
r(a,"""    #[cfg(feature = "cuda")]
    fn cr515_dbg(&self, graph: &OpGraph, plan: &CompiledPlan, opt: &ScheduleOptPlan, op_idx: usize, pass: usize) {
        use std::io::Write as _;
        let ScheduleOp::ComputeNode { node_id, output_slices, .. } = &plan.schedule[op_idx] else { return };
        let (Some(node), Some(state), Ok(cuda)) = (graph.node(*node_id), self.cuda_state.as_ref(), self.engine.cuda_inner()) else { return };
        if pass > 2 && node.name != "output" { return; }
        let Some(arena) = state.arena.as_ref() else { return };
        for (k, &(v, s)) in output_slices.iter().enumerate() {
            let Some(d) = graph.value_desc(v) else { continue };
            let n = d.numel().unwrap_or(0);
            if n == 0 || (n > 500_000 && node.name != "output") { continue; }
            let (ptr, dt, at) = if let Some(&p) = state.f32_val_ptrs.get(&v) { (p, DType::F32, "f32") }
                else if let Some(&p) = state.scratch_val_ptrs.get(&v) { (p, d.dtype, "scr") }
                else if let Some(&p) = state.direct_device_input_ptrs.get(&v) { (p, d.dtype, "dir") }
                else { let sl = opt.alias_slice.get(&v).copied().unwrap_or(s); match arena.ptr_at(sl.offset as usize) { Ok(p) => (p, d.dtype, "ar"), Err(_) => continue } };
            let eb = match dt { DType::F32 => 4, DType::Bf16 => 2, _ => continue };
            let mut raw = vec![0u8; n * eb];
            unsafe { let _ = cuda.driver_arc().memcpy_dtoh_async(raw.as_mut_ptr().cast(), ptr, n * eb, cuda.compute_stream().raw()); }
            let _ = cuda.driver_arc().synchronize_stream(cuda.compute_stream());
            let file = format!("/home/q4/dmp/{pass:04}-{op_idx:05}-{k}.bin");
            let _ = std::fs::write(&file, &raw);
            if let Ok(mut ix) = std::fs::OpenOptions::new().create(true).append(true).open("/home/q4/dmp/index.txt") {
                let _ = writeln!(ix, "{pass} {op_idx} {k} {:?} {} {at} {} {}", node.op.tag(), node.name, if eb == 4 { "f32" } else { "bf16" }, d.shape.iter().map(ToString::to_string).collect::<Vec<_>>().join("x"));
            }
        }
    }

"""+a)
open(f,"w").write(t)
for g in ("exec/cuda_backend.rs","exec/mod.rs","lib.rs"):
    q=R+g; s=open(q).read(); s=re.sub(r"(?m)^#!\[(forbid|deny)\(unsafe_code\)\]","#![allow(unsafe_code)]",s); open(q,"w").write(s)
