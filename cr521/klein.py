# Throwaway (cr-541): says where merged GroupNorm + SiLU steps read and write, keeps each picture's encoding, and makes no such merge
# while /tmp/cr541/nomerge is there. Everything goes to /tmp/cr541.
import sys,pathlib,re
root=pathlib.Path(sys.argv[1])
f=root/"crates/strassen/src/exec/planner.rs"; s=f.read_text()
m="    Ok(CompiledPlan {\n        graph_fingerprint: graph.fingerprint,\n        target: arena.target,\n        residency_mode: mode,"
assert s.count(m)==1
s=s.replace(m,r'''    for seg in &segment_opts {
        for (&at, out) in &seg.plan.fused_gn_silu {
            let ScheduleOp::ComputeNode { node_id, input_slices, .. } = &schedule[at] else { continue };
            let input = seg.plan.alias_slice.get(&input_slices[0].0).copied().unwrap_or(input_slices[0].1);
            let place = match () {
                _ if !out.overlaps_bytes(&input)? => "apart",
                _ if out.offset == input.offset => "same place",
                _ => "SHIFTED",
            };
            let node = graph.node(*node_id).map_or("", |n| n.name.as_str());
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/tmp/cr541/plans.txt") {
                let _ = writeln!(f, "{mode:?} {node}: {place}, input {} result {} bytes {}, arena {}", input.offset, out.offset, input.len, arena.total_arena_bytes);
            }
        }
    }

'''+m)
f.write_text(s)
f=root/"crates/strassen/src/exec/schedule_opt.rs"; s=f.read_text()
s,n=re.subn(r"(let silu_out_slice = outs_silu\[0\]\.1;\n        let mut safe = )([^;]+);",r'\1!std::path::Path::new("/tmp/cr541/nomerge").exists() && (\2);',s); assert n==1
f.write_text(s)
f=root/"crates/strassen-components/src/vae/autoencoder_kl_net.rs"; s=f.read_text()
a="            flux2_vae_encode_tokens(&ops.slot(vae_slot)?, x, cfg)\n        })\n        .await\n    {\n        Ok(toks) => return Ok(toks),"
assert s.count(a)==1
s=s.replace(a,a.replace("Ok(toks) => return Ok(toks),",r'''Ok(toks) => {
            if std::path::Path::new("/tmp/cr541").is_dir() {
                let host = req.readback(&toks).await?;
                let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
                let _ = std::fs::write(format!("/tmp/cr541/encoding-{t}-{:?}.bin", host.desc().dtype), host.bytes());
            }
            return Ok(toks);
        }'''))
f.write_text(s)
