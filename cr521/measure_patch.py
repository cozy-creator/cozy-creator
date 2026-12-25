# throwaway (cr-523): a build that says what it planned and keeps a prompt's last logits; with pieces, their size is read from a file
import sys
root=sys.argv[1]+"/crates/strassen/src/author/"
def edit(f,pairs):
    s=open(root+f).read()
    for a,b in pairs:
        assert s.count(a)==1,(f,s.count(a),a); s=s.replace(a,a+b)
    open(root+f,"w").write(s)
edit("session.rs",[("        let first_tier = start_tier.min(compiled.ladder.plans.len().saturating_sub(1));\n","""        if let Some(plan) = compiled.ladder.plans.get(first_tier).filter(|_| graph.nodes.len() > 200) {
            let scratch: u64 = plan
                .vmm_reservations
                .iter()
                .filter(|r| r.role == crate::exec::planner::VmmHandleRole::DecodeScratch)
                .map(|r| r.aligned_bytes)
                .sum();
            crate::author::llm::cr523_say(&format!(
                r#""step": {}, "arena": {}, "scratch": {scratch}, "tier": {first_tier}, "planned": {}"#,
                graph.nodes.len(),
                plan.arena.total_arena_bytes,
                !cache_hit,
            ));
        }
""")])
edit("llm.rs",[("                    let prefill_us = prefill_t0.elapsed().as_micros() as u64;\n","""                    {
                        let bytes: Vec<u8> = next_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let _ = std::fs::write("/home/q4/cr523/logits.f32", bytes);
                        let state = [Some(&self.session.state.target), self.session.state.head.as_ref().map(|h| &h.state)];
                        let state = state.into_iter().flatten().flat_map(|s| s.kept.values());
                        let state: u64 = state.filter_map(|(_, t)| t.desc().byte_len().ok()).sum();
                        let t = crate::telemetry::snapshot();
                        cr523_say(&format!(
                            r#""prompt": {full_n}, "read": {}, "us": {prefill_us}, "state": {state}, "cap": {}, "cudnn_us": {}, "cudnn_built": {}, "cudnn_disk": {}"#,
                            full_n - cached_len, self.session.state.target.cap, t.cudnn_compile_us, t.cudnn_compiles, t.cudnn_disk_hits,
                        ));
                    }
"""),("const SHORT_STEP: usize = 8;\n","""
pub(crate) fn cr523_say(line: &str) {
    use std::io::Write;
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("/home/q4/cr523/log.jsonl") {
        let _ = writeln!(f, r#"{{"t": {t}, {line}}}"#);
    }
}
""")])
f=root+"llm.rs"; s=open(f).read()
if "piece: PROMPT_PIECE," in s:
    assert s.count("piece: PROMPT_PIECE,")==1
    s=s.replace("piece: PROMPT_PIECE,","""piece: std::fs::read_to_string("/home/q4/cr523/piece")
                .ok()
                .and_then(|p| p.trim().parse().ok())
                .unwrap_or(PROMPT_PIECE),""")
    open(f,"w").write(s)
