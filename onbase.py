# Only for a trial: the new test on the code before the change
P = "crates/calcifer/src/"
def edit(name, a, b):
    s = open(P + name).read()
    assert s.count(a) == 1, (name, a, s.count(a))
    open(P + name, "w").write(s.replace(a, b))
edit("project/copied_tests.rs", "execution_link(&Located::named(&id, root), &placed, &link)", "execution_link(&id, root, &placed, &link)")
edit("project/vault.rs", "\nfn try_transition(root: &FsPath)", "\npub(super) fn try_transition(root: &FsPath)")
edit("lib.rs", "const FOLDER_AWAY: &str = \"waiting for its project's files\";\n", "const FOLDER_AWAY: &str = \"waiting for its project's files\";\n#[cfg(test)]\nconst LET_GO: &str = \"waiting until its project is opened\";\n")
