# Throwaway (cr-541): measure_patch.py (last logits and plans to /home/q4/cr523), where merged convolutions write, and, with the
# file /home/q4/cr523/onepass there, a prompt read anew in one pass.
import sys,pathlib,subprocess
here,root=pathlib.Path(__file__).parent,pathlib.Path(sys.argv[1])
subprocess.run([sys.executable,"-I",here/"measure_patch.py",root],check=True)
subprocess.run([sys.executable,"-I",here/"probe.py",root],check=True)
f=root/"crates/strassen/src/exec/planner.rs"; s=f.read_text()
a='eprintln!("cr541 rows={rows} mode={mode:?} arena={} total={peak_total_vram_bytes} conv: later={later} same={same} earlier={earlier} apart={apart} gates={gates} decays={decays} sigmoids={sigmoids} ops={}", arena.total_arena_bytes, graph.nodes.len());'
assert s.count(a)==1
s=s.replace(a,r'''crate::author::llm::cr523_say(&format!(r#""conv_rows": {rows}, "mode": "{mode:?}", "arena": {}, "total": {peak_total_vram_bytes}, "later": {later}, "same": {same}, "earlier": {earlier}, "apart": {apart}, "gates": {gates}, "decays": {decays}, "sigmoids": {sigmoids}, "ops": {}"#, arena.total_arena_bytes, graph.nodes.len()));''')
f.write_text(s)
f=root/"crates/strassen/src/author/llm.rs"; s=f.read_text()
one='std::path::Path::new("/home/q4/cr523/onepass").exists()'
a="                    if !drafting {\n                        state.head = None;\n                    }\n                    if !live && self.session.reusable {\n"
assert s.count(a)==1; s=s.replace(a,f"                    if {one} {{\n                        read = 0;\n                    }}\n"+a)
a="                    if !checkpoint_ends.is_empty()\n                        && !keeps_latest("
assert s.count(a)==1; s=s.replace(a,f"                    if {one} {{\n                        checkpoint_ends.clear();\n                    }}\n"+a)
f.write_text(s)
