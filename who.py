# Only for a trial: who opens a database, or writes the marker, in a folder that is still being copied; and four more copies of the test
P = "crates/calcifer/src/"


def edit(name, pairs):
    s = open(P + name).read()
    for a, b in pairs:
        assert s.count(a) == 1, (name, a[:80], s.count(a))
        s = s.replace(a, b)
    open(P + name, "w").write(s)


edit("project/db.rs", [("pub(crate) fn connect(path: &Path, read_only: bool) -> Result<Connection, Error> {\n",
                        "pub(crate) fn connect(path: &Path, read_only: bool) -> Result<Connection, Error> {\n    copying(path, if read_only { \"opens the database to read\" } else { \"opens the database to write\" });\n")])
s = open(P + "project/db.rs").read()
s += '''
pub(crate) static COPYING: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());
pub(crate) fn copying(path: &Path, what: &str) {
    if !COPYING.lock().unwrap().iter().any(|to| path.starts_with(to)) { return; }
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let way: Vec<_> = trace.lines().filter(|line| line.contains("calcifer::") && !line.contains("copying")).map(|line| line.trim().split("calcifer::").last().unwrap_or_default().to_owned()).take(14).collect();
    eprintln!("WHILE COPIED: {} {what} {}: {}", std::thread::current().name().unwrap_or("?"), path.file_name().unwrap().to_string_lossy(), way.join(" < "));
}
'''
open(P + "project/db.rs", "w").write(s)
edit("private_io.rs", [("    let path = view.join(LOCAL_PRIVATE_MARKER);\n    // A copy that was just given",
                        "    let path = view.join(LOCAL_PRIVATE_MARKER);\n    crate::project::db_copying(&path);\n    // A copy that was just given")])
s = open(P + "project/mod.rs").read()
s += "\npub(crate) fn db_copying(path: &FsPath) { db::copying(path, \"writes\"); }\n"
open(P + "project/mod.rs", "w").write(s)
edit("project/copied_tests.rs", [('    assert!(std::process::Command::new("cp").arg("-a").args([from, to]).status().unwrap().success());\n    platform::durable::canonical(to).unwrap()\n',
                                  '''    db::COPYING.lock().unwrap().push(to.to_owned());
    let copied = std::process::Command::new("cp").arg("-a").args([from, to]).env("LC_ALL", "C").output().unwrap();
    db::COPYING.lock().unwrap().retain(|at| at != to);
    let said = String::from_utf8_lossy(&copied.stderr);
    if !copied.status.success() {
        let size = |at: &FsPath| std::fs::metadata(at.join("project.db-wal")).map_or(0, |meta| meta.len());
        eprintln!("COPY SPOILED: {} / the log has {} bytes there, {} here", said.replace('\\n', " / "), size(from), size(to));
    }
    platform::durable::canonical(to).unwrap()
''')])
