# Throwaway (cr-541): the binary says, for each plan it makes, where merged convolutions write and how large the arena is.
import sys,pathlib
f=pathlib.Path(sys.argv[1])/"crates/strassen/src/exec/planner.rs"; s=f.read_text()
m="    Ok(CompiledPlan {\n        graph_fingerprint: graph.fingerprint,\n        target: arena.target,\n        residency_mode: mode,"
assert s.count(m)==1
s=s.replace(m,r'''    {
        let (mut rows, mut later, mut same, mut earlier, mut apart, mut gates, mut decays) = (0, 0, 0, 0, 0, 0, 0);
        for seg in &segment_opts {
            let fused = &seg.plan.decode_fusions;
            gates += fused.fused_sigmoid_gate.len();
            decays += fused.fused_gdn_decay_beta.len();
            for (&at, conv) in &fused.fused_ssm_conv {
                let ScheduleOp::ComputeNode { output_slices, .. } = &schedule[at] else { continue };
                let (out, raw) = (output_slices[0].1, conv.raw_slice);
                rows = conv.seq_len;
                if !out.overlaps_bytes(&raw)? {
                    apart += 1;
                } else if out.offset > raw.offset {
                    later += 1;
                } else if raw.offset - out.offset < 3 * (conv.channels * conv.dtype.byte_size()) as u64 {
                    same += 1;
                } else {
                    earlier += 1;
                }
            }
        }
        let sigmoids = graph.nodes.iter().filter(|n| matches!(n.op, OpKind::Elementwise(crate::exec::graph::ElementwiseOp::Sigmoid))).count();
        eprintln!("cr541 rows={rows} mode={mode:?} arena={} total={peak_total_vram_bytes} conv: later={later} same={same} earlier={earlier} apart={apart} gates={gates} decays={decays} sigmoids={sigmoids} ops={}", arena.total_arena_bytes, graph.nodes.len());
    }

'''+m)
f.write_text(s)
