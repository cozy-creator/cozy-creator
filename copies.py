# Only for a trial. copies.py moved: three copies of the moved copy's test beside the test itself, each with project ids of its own.
# copies.py fixed: the repair, and twenty copies of the first test
import subprocess
import sys

P = "crates/calcifer/src/project/"
AGAIN = "macro_rules! again { ($($name:ident)*) => { $(#[tokio::test(flavor = \"multi_thread\", worker_threads = 2)] async fn $name() { %s })* } }\nagain! { %s }\n"
if sys.argv[1] == "moved":
    s = open(P + "copied_tests.rs").read()
    a = '#[tokio::test(flavor = "multi_thread", worker_threads = 2)]\nasync fn a_copy_of_a_moved_project_has_its_own_id() {\n'
    assert s.count(a) == 1
    s = s.replace(a, '#[tokio::test(flavor = "multi_thread", worker_threads = 2)]\nasync fn a_copy_of_a_moved_project_has_its_own_id() { moved_copy("").await }\nasync fn moved_copy(of: &str) {\n')
    a = 'let id = format!("moved-from-its-copy-{around}-{looked}");'
    assert s.count(a) == 1
    s = s.replace(a, 'let id = format!("moved-from-its-copy{of}-{around}-{looked}");')
    s += AGAIN % ("moved_copy(stringify!($name)).await", "moved_copy_1 moved_copy_2 moved_copy_3 moved_copy_4")
    open(P + "copied_tests.rs", "w").write(s)
else:
    subprocess.run(["git", "apply", "../trial/fix.patch"], check=True)
    s = open(P + "rewrite_tests.rs").read()
    a = '#[tokio::test(flavor = "multi_thread", worker_threads = 2)]\nasync fn a_run_of_a_project_no_one_has_open_shows_the_words_typed() {\n'
    assert s.count(a) == 1
    s = s.replace(a, a + "    held().await\n}\nasync fn held() {\n")
    s += AGAIN % ("held().await", " ".join(f"held_{n:02}" for n in range(20)))
    open(P + "rewrite_tests.rs", "w").write(s)
