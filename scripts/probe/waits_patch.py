"""Throwaway (cl-1743): who waits for the disk, when and for how long, into /tmp/chat-time.log: every Durable::wait, every file put in another's place, every folder synced."""
p = "crates/platform/src/durable/commits.rs"; s = open(p).read()
def sub(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
sub("    pub fn wait(&self, commit: u64) -> io::Result<()> {\n", '''    pub fn wait(&self, commit: u64) -> io::Result<()> {
        let began = std::time::SystemTime::now();
        let was = self.sync_count();
        let done = self.wait_(commit);
        super::marked(began, format!("{} {}", if self.sync_count() == was { "found" } else { "SYNC" }, self.db.file_name().unwrap_or_default().to_string_lossy()));
        done
    }

    fn wait_(&self, commit: u64) -> io::Result<()> {
''')
open(p, "w").write(s)
p = "crates/platform/src/durable/mod.rs"; s = open(p).read()
sub("fn renamed(path: &Path, bytes: &[u8], mode: u32, flush: Flush) -> Result<()> {\n", '''fn renamed(path: &Path, bytes: &[u8], mode: u32, flush: Flush) -> Result<()> {
    let began = std::time::SystemTime::now();
    let durable = matches!(flush, Flush::Durable);
    let done = renamed_(path, bytes, mode, flush);
    if durable { marked(began, format!("SYNC file {}", path.file_name().unwrap_or_default().to_string_lossy())); }
    done
}

/// Throwaway: a line of when it began, how long it took, what it was, and who asked.
pub fn marked(began: std::time::SystemTime, what: String) {
    static OUT: std::sync::LazyLock<std::sync::mpsc::Sender<(f64, f64, String, std::backtrace::Backtrace)>> = std::sync::LazyLock::new(|| {
        let (tell, heard) = std::sync::mpsc::channel::<(f64, f64, String, std::backtrace::Backtrace)>();
        std::thread::spawn(move || for (at, took, what, from) in heard {
            let from = from.to_string();
            let mut names: Vec<&str> = from.lines().map(str::trim).filter_map(|l| l.split_once(": ").map(|(_, name)| name)).filter(|n| ["calcifer", "engine", "cozy", "api"].iter().any(|c| n.trim_start_matches('<').starts_with(c))).collect();
            names.dedup();
            let names: Vec<String> = names.iter().map(|n| n.replace("::{{closure}}", "").rsplit("::h").last().unwrap_or(n).to_owned()).collect();
            let mut own: Vec<String> = vec![];
            for n in names { if own.last() != Some(&n) { own.push(n); } }
            own.retain(|n| !["flush_turn", "store::blocking", "acted", "act_outer", "write_past", "wrote_past", "poll", "block_in_place", "sealed_vault::within", "private_io::within", "with_journal_deferred"].iter().any(|w| n.contains(w)));
            own.truncate(16);
            if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open("/tmp/chat-time.log") { let _ = writeln!(f, "{at:.1} {took:.0} ms {what} | {}", own.join(" < ")); }
        });
        tell
    });
    let at = began.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs_f64() * 1000.0;
    let _ = OUT.send((at, began.elapsed().unwrap_or_default().as_secs_f64() * 1000.0, what, std::backtrace::Backtrace::force_capture()));
}

fn renamed_(path: &Path, bytes: &[u8], mode: u32, flush: Flush) -> Result<()> {
''')
sub("pub fn sync_dir(dir: &Path) -> Result<()> {\n    sys::sync_dir(dir)\n", '''pub fn sync_dir(dir: &Path) -> Result<()> {
    let began = std::time::SystemTime::now();
    let done = sys::sync_dir(dir);
    marked(began, format!("folder {}", dir.file_name().unwrap_or_default().to_string_lossy()));
    done
''')
open(p, "w").write(s)
