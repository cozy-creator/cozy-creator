# Only for a trial: a folder that's gone counts as any other error as a driver begins
p = "crates/calcifer/src/lib.rs"
s = open(p).read()
a = "                Err(error) if error.code == private_io::MOVED_AWAY => self.waiting(id, FOLDER_AWAY.into()),\n                said => {"
assert s.count(a) == 1
open(p, "w").write(s.replace(a, "                said => {").replace("            pause.wait(wake, None).await;\n            if self.active_run", "            #[allow(unreachable_code)]\n            pause.wait(wake, None).await;\n            if self.active_run"))
