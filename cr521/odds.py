# Throwaway (cr-540): a build that keeps a prompt's last logits in ~/logits.f32. patch.py <source tree>
import sys
f = sys.argv[1] + "/crates/strassen/src/author/llm.rs"; s = open(f).read()
a = "                    let prefill_us = prefill_t0.elapsed().as_micros() as u64;\n"
assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + '''                    if let Some(home) = std::env::var_os("HOME") {
                        let bytes: Vec<u8> = next_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let _ = std::fs::write(std::path::Path::new(&home).join("logits.f32"), bytes);
                    }
''')
open(f, "w").write(s)
