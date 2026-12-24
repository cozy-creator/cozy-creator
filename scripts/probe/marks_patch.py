"""Throwaway: writes when each step around a run's end and a lock happens to /tmp/marks, on either build."""
import re, sys
def sub(p, pairs):
    s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (p, a, s.count(a)); s = s.replace(a, b)
    open(p, "w").write(s)
M = "crate::mark"
sub("crates/calcifer/src/lib.rs", [
    ("impl Calcifer {\n    /// Opens Calcifer's home", '''pub(crate) fn mark(said: &str) {
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open("/tmp/marks") {
        let _ = writeln!(f, "{} {said}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros());
    }
}

impl Calcifer {
    /// Opens Calcifer's home'''),
    ("                    self.record_batch(id, &mut batch)?;\n                    // An update succeeds", '                    crate::mark("outcome received");\n                    self.record_batch(id, &mut batch)?;\n                    crate::mark("last batch recorded");\n                    // An update succeeds'),
    ("                    // Identical replays keep the first stream's attempt number.", '                    crate::mark("settle returned");\n                    // Identical replays keep the first stream\'s attempt number.'),
    ("                    return Ok(());\n                }\n            }\n            batch.cursor", '                    crate::mark("told");\n                    return Ok(());\n                }\n            }\n            batch.cursor'),
    ("            private_io::context(scope,me.follow_to_end(&id,&wake)).await;\n            lock(&me.live).remove(&id);\n            me.hand_on(&id).await;\n            me.driver_done(&id);", '            private_io::context(scope,me.follow_to_end(&id,&wake)).await;\n            crate::mark("followed to the end");\n            lock(&me.live).remove(&id);\n            me.hand_on(&id).await;\n            crate::mark("handed on");\n            me.driver_done(&id);\n            crate::mark("driver done");'),
    ("        lock(&self.calcifer.let_go).remove(&self.id);\n        crate::project::vault::stir();", '        lock(&self.calcifer.let_go).remove(&self.id);\n        crate::mark("driver gone");\n        crate::project::vault::stir();'),
])
s = open("crates/calcifer/src/project/folder.rs").read()
i = s.index("fn journal_write_with_sync"); j = s.index("\n    }\n", i); f = s[i:j]
f = f.replace("            tx.commit()?;\n", '            tx.commit()?;\n            crate::mark(if durable { "project commit" } else { "project commit, no flush" });\n').replace("                self.flush_turn(turn, commit)?;\n", '                self.flush_turn(turn, commit)?;\n                crate::mark("project flushed");\n')
assert f.count("crate::mark") == 2; open("crates/calcifer/src/project/folder.rs", "w").write(s[:i] + f + s[j:])
sub("crates/calcifer/src/project/vault.rs", [
    ('    let (mut ended, mut cut, mut deferred) = (vec![], vec![], vec![]);\n    let mut unanswered = false;\n', '    let (mut ended, mut cut, mut deferred) = (vec![], vec![], vec![]);\n    let mut unanswered = false;\n    crate::mark("LOCK operating");\n'),
    ("        ended = end_work(&api, &root)?;\n", '        crate::mark("LOCK receipt kept");\n        ended = end_work(&api, &root)?;\n        crate::mark(&format!("LOCK ended {} run(s)", ended.len()));\n'),
    ("    if let Some(error) = saving(api, root) { return Err(error); }\n", '    if let Some(error) = saving(api, root) { crate::mark("LOCK REFUSED"); return Err(error); }\n    crate::mark("LOCK closes");\n'),
])
