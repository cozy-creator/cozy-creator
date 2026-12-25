# The prompt under a take (cl-1629): under/takes.py against this page, with its own home; STEPS="small corner" picks some.
import base64, io, os, subprocess, sys
from pathlib import Path
from PIL import Image
W = Path(os.environ["W"]); name = "under-" + os.environ.get("PAGE", "x") + os.environ.get("AGAIN", ""); keep = W/"out"/name; probe = W/name
for x in (keep, probe): x.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "wasmtime"], check=True)
code = subprocess.run([sys.executable, str(Path(__file__).parent/"under/takes.py")], env={**os.environ, "PROBE_DIR": str(probe), "COZY_MINE": str(W/"cozy"), "KEEP": str(keep)}).returncode
for p in sorted(keep.glob("*.png")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100)); b = io.BytesIO(); im.save(b, "JPEG", quality=72); print("IMG", p.stem, base64.b64encode(b.getvalue()).decode(), flush=True)
subprocess.run([str(W/"cozy"), "stop"], env={**os.environ, "HOME": str(probe/"home")}, capture_output=True)
sys.exit(code)
