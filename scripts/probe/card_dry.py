"""The card's script on a runner without a card, for its typos: every render downloads and then fails."""
import os, subprocess, sys
from pathlib import Path
T = Path(os.environ["PROBE_DIR"]); me = os.environ["USER"] if "USER" in os.environ else "runner"
def sh(line): print("$", line[:200], flush=True); subprocess.run(line, shell=True, check=True)
sh(f"sudo install -d -o {me} -m755 /srv/way /srv/way/fill /home/person")
sh(f"cp {os.environ['COZY_MINE']} /srv/way/cozy-mine; cp {os.environ['COZY_RC']} /srv/way/cozy-rc; chmod +x /srv/way/cozy-*; df -h /home /; mount | grep -E ' / | /home '")
Path("/srv/way/nvidia-smi").write_text("#!/bin/sh\necho 0 MiB\n"); os.chmod("/srv/way/nvidia-smi", 0o755)
text = (Path(__file__).parent / "card4.py").read_text()
# One disk holds one side's models only.
was = 'if which == "rc": stop()'; assert text.count(was) == 1
Path("/srv/way/card.py").write_text(text.replace(was, was + '; __import__("shutil").rmtree(HOME + "/.cozy")'))
env = {**os.environ, "PATH": "/srv/way:" + os.environ["PATH"], "END": str(int(__import__("time").time()) + 2700)}
code = subprocess.run([sys.executable, "-I", "-u", "/srv/way/card.py", str(T / "way")], env=env).returncode
sh("df -h /")
sys.exit(code)
