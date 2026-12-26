# Only for a trial: as who.py, and: opens that began before the move and ended after it, each refusal with its words and its way, why a run
# failed, and the driver's write put into the copy on purpose
import re
exec(open("../trial/who.py").read())
s = open(P + "project/db.rs").read()
a = "pub(crate) fn connect(path: &Path, read_only: bool) -> Result<Connection, Error> {\n"
assert s.count(a) == 1
s = s.replace(a, "pub(crate) fn connect(path: &Path, read_only: bool) -> Result<Connection, Error> {\n    let it = connect_now(path, read_only);\n    copying(path, \"has just opened\");\n    it\n}\n" + a.replace("connect(", "connect_now("))
a = "pub(crate) fn copying(path: &Path, what: &str) {\n"
assert s.count(a) == 1
s = s.replace(a, '''pub(crate) fn way() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let way: Vec<_> = trace.lines().filter(|line| line.contains("calcifer::") && !line.contains("db::way")).map(|line| line.trim().split("calcifer::").last().unwrap_or_default().to_owned()).take(12).collect();
    way.join(" < ")
}
''' + a)
open(P + "project/db.rs", "w").write(s)
s = open(P + "project/mod.rs").read()
s += "\npub(crate) fn db_way() -> String { db::way() }\n"
open(P + "project/mod.rs", "w").write(s)
edit("private_io.rs", [("fn error(detail: &'static str) -> Error {\n", "fn error(detail: &'static str) -> Error {\n    eprintln!(\"REFUSED: {} {detail}: {}\", std::thread::current().name().unwrap_or(\"?\"), crate::project::db_way());\n")])
edit("project/copied_tests.rs", [("    (row.state, row.reason.map(|reason| reason.code.to_string()))\n",
                                  "    if let Some(reason) = &row.reason { eprintln!(\"REASON: {} / {} / {:?} in {}\", reason.code, reason.message, reason.origin, root.display()); }\n    (row.state, row.reason.map(|reason| reason.code.to_string()))\n")])
s = open(P + "project/copied_tests.rs").read()
s += '''
async fn planted(after_open: bool, looked: bool) {
    let temp = tempfile::tempdir().unwrap();
    let id = format!("planted-{after_open}-{looked}");
    let root = project(&temp.path().join("film"), &id);
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let was = api.projects.open(&api, &root).unwrap();
    let work = at_work_in(&api, &was).await;
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    if looked { api.calcifer.at_rest(0).unwrap(); }
    copy(&moved, &root);
    if !after_open { eprintln!("PLANTED: {:?}", crate::private_io::descriptor_for_mounted(&root, &id, 1).map(drop)); }
    let theirs = api.projects.open(&api, &root).unwrap();
    if after_open { eprintln!("PLANTED: {:?}", crate::private_io::descriptor_for_mounted(&root, &id, 1).map(drop)); }
    assert_ne!(theirs.id, id);
    assert_eq!(api.projects.open(&api, &moved).unwrap().id, id);
    goes_on_in(&api, &moved, work).await;
    off(&api).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planted_before_it_opens() { planted(false, false).await }
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planted_before_it_opens_looked() { planted(false, true).await }
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planted_after_it_opened() { planted(true, false).await }
'''
open(P + "project/copied_tests.rs", "w").write(s)
