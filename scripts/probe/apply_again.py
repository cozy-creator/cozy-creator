"""A file changes on the disk, and `cozy apply` names the same path again."""
import hashlib, struct, math
from lib import *
h = Home("home-apply", os.environ["COZY_RC"]); h.start(); p = Project(h, "apply", True)
def wav(f, tone): f.write_bytes(b"RIFF" + (96000 + 36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16) + b"data" + (96000).to_bytes(4, "little") + b"".join(struct.pack("<h", int(9000 * math.sin(i * tone / 48000 * 6.283))) for i in range(48000)))
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
def files(): return sorted(f.name[:12] for f in (p.dir / "files").iterdir()) if (p.dir / "files").exists() else []
a, note = T / "voice.wav", T / "voice.yaml"; note.write_text(f'voice:\n  kind: audio\n  takes:\n    - file: "{a}"\n')
for what, tone in (("first", 440), ("the same file again", 440), ("changed", 660), ("changed again", 880)):
    wav(a, tone); time.sleep(1.1); o = p.cozy("apply", "-f", note, "--json"); t = p.cozy("apply", "-f", note, "--dry-run"); say(f"== {what}: {sha(a)[:12]}; exit {o.code}\n{o.out}\n{o.err}"); say("  files/:", files()); say("  plain words of a dry run:", t.code, t.out, t.err)
b = T / "other.wav"; wav(b, 990); note.write_text(f'voice:\n  kind: audio\n  takes:\n    - file: "{b}"\n'); o = p.cozy("apply", "-f", note); say(f"== another path: {sha(b)[:12]}; exit {o.code}\n{o.out}\n{o.err}"); say("  files/:", files())
o = p.cozy("get", "--all", "--takes"); say(o.out, o.err); h.kill(); finish()
