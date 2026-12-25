"""Rebase help: where #5702's fields of TakeNow meet `character_look`, both stay: ours as the commit has them, and `character_look` before them."""
import pathlib, re, subprocess, sys
top = pathlib.Path(sys.argv[1])
FIELD = {".rs": '    /// A Character\'s: the destination Look id (`"default"` or a named Look\'s id).\n    #[serde(default, skip_serializing_if = "Option::is_none")]\n    pub character_look: Option<String>,\n',
         ".ts": '/**\n * A Character\'s: the destination Look id (`"default"` or a named Look\'s id).\n */\ncharacter_look?: string | null,\n'}
for name in subprocess.run(["git", "-C", top, "diff", "--name-only", "--diff-filter=U"], capture_output=True, text=True, check=True).stdout.split():
    at = top / name; text = at.read_text()
    def both(found):
        head, mine = found.group(1), found.group(2)
        assert head.count("character_look") == 1 or "TakeNow {" in head, (name, head)
        if "TakeNow {" in mine:
            assert mine.count("\n") == 1 and mine.count("after: None") == 1, mine
            return mine.replace("after: None", "after: None, character_look: None")
        if "                character_look,\n" in head: return "                character_look,\n" + mine
        field = FIELD[at.suffix]
        if at.suffix == ".ts" and field.rstrip(",\n") in head: return field + mine if not mine.startswith("after") else mine.replace("\n", "\n" + field, 1)
        assert field in head, (name, head, mine); return field + mine
    text, n = re.subn(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", both, text, flags=re.S); at.write_text(text); print(name, n)
