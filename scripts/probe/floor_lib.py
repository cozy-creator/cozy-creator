"""cl-1762: a person's computer with a disk of any size (sparse, nothing written for what fills it)."""
import re
from lib import *
def sudo(*a):
    o = subprocess.run(["sudo", *map(str, a)], capture_output=True, text=True); o.returncode and check("the disk is made", False, f"{o.args} {o.stderr}"); return o.stdout.strip()
class Vol:
    def __init__(s, at, gb):
        s.at, s.image, s.n = at, T / f"{at.name}.ext4", 0; at.mkdir(parents=True, exist_ok=True); subprocess.run(["truncate", "-s", f"{gb}G", str(s.image)], check=True)
        sudo("mkfs.ext4", "-q", "-m", "0", "-E", "lazy_itable_init=1,lazy_journal_init=1", s.image); sudo("mount", "-o", "loop,discard", s.image, at); sudo("chown", os.getuid(), at)
    def free(s): v = os.statvfs(s.at); return v.f_bavail * v.f_frsize / 1e9
    def leave(s, gb):
        """Filled, or emptied, until `gb` are free."""
        for f in s.at.glob("filler*"): f.unlink()
        subprocess.run(["sync"]); more = s.free() - gb
        if more > 0: subprocess.run(["fallocate", "-l", str(int(more * 1e9)), str(s.at / "filler")], check=True)
        say(f"  {s.free():.1f} GB free now")
def said(o): return re.sub(r"\s+", " ", (o.out + " " + o.err))[-900:].strip()
def held(h): return {m["repository"]: m for m in (h.cozy("machine", "show", "local", "--json").json() or {}).get("status", {}).get("models", []) if m["total_bytes"] > 5e7}
