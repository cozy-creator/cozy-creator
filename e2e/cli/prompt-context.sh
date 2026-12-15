#!/usr/bin/env bash
# Run on a disposable runner with COZY pointing to the tested binary. No model or rental.
set -euo pipefail
: "${COZY:?path to the tested Cozy executable}"
python3 - "$COZY" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

binary = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="prompt-context-", dir=Path.home()) as root:
    project = Path(root) / "canvas"

    def cli(*args, data=None, plain=False, refuse=False):
        words = list(args) if plain else ["--json", *args]
        if log := os.environ.get("ARGV_LOG"):
            with open(log, "a", encoding="utf-8") as stream:
                stream.write("\x1f".join(words) + "\x1f\x1e")
        result = subprocess.run(
            [binary, *words],
            cwd=project if project.exists() else root, capture_output=True, text=True,
            input=None if data is None else json.dumps(data), timeout=90,
        )
        assert (result.returncode != 0) == refuse, (args, result.stdout, result.stderr)
        return result.stdout if plain else json.loads(result.stdout)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    # Import two different images. The GET should disclose only ordered content digests.
    nodes = {}
    digests = []
    for name, color in [("harbor", b"\x18\x24\x68"), ("sail", b"\x40\x12\x15")]:
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 2, 2, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress((b"\0" + color * 2) * 2)) + chunk(b"IEND", b""))
        path = Path(root) / (name + ".png")
        path.write_bytes(png)
        digests.append("sha256:" + hashlib.sha256(png).hexdigest())
        nodes[name] = {"kind": "image", "description": name + " description", "takes": [{"file": str(path)}]}

    cli("new", str(project), "--unencrypted", "--no-open")
    original = "A red <sail> at dawn. Avoid fog."
    enhanced = "Red <sail.1> above <harbor>, no wake"
    nodes["still"] = {
        "sdxl/image": {"instructions": original, "aspect_ratio": "16:9", "negative_prompt": "rain"},
        "enhanced": {
            "sdxl/image": {"prompt": enhanced, "negative_prompt": "fog"},
            "qwen-image-2/image": {"prompt": "inactive secret"},
        },
    }
    nodes["motion"] = {"minimax-h3/generate": {
        "summary": "A boat departs.", "beats": [{"duration": 5, "description": "Follow <sail>."}],
    }}
    nodes["auto_shot"] = {
        "kind": "image",
        "cozy/auto": {"instructions": "Portrait of <sail> at sunset.", "aspect_ratio": "16:9"},
    }
    assert cli("apply", "-f", "-", data=nodes)["applied"]

    def snapshot():
        return cli("get", "still", "motion", "auto_shot", "--takes"), cli("run", "ls")

    before = snapshot()
    get = ("get", "still", "--prompt-context", "instructions")
    saved = cli(*get)
    assert saved["rev"] == before[0]["rev"]
    assert saved == cli(*get, "--full") == cli(*get, "--prompt-source", "enhanced")
    assert saved["tool"] == "sdxl/image"
    assert saved["original"] == {"prompt": original, "negative_prompt": "rain"}
    assert saved["enhanced"] == saved["effective"] == {"prompt": enhanced, "negative_prompt": "fog"}
    assert saved["request"]["mode"] == "polish" and saved["request"]["prompt"] == enhanced
    assert saved["supports_negative"] and saved["request"]["supports_negative"] and saved["schema_source"] == "installed"
    assert "NEGATIVE:" in saved["messages"]["system"]
    assert "harbor description" in saved["messages"]["system"]
    assert saved["image_digests"] == digests[::-1], saved
    assert all(private not in json.dumps(saved) for private in (root, "inactive secret", "iVBORw0KGgo"))
    initial = cli(*get, "--prompt-source", "original")
    assert initial["request"]["prompt"] == original and initial["request"]["mode"] == "auto"
    assert initial["effective"] == saved["effective"]
    summary = cli("get", "motion", "--prompt-context", "summary")
    assert "pure T2VA" in summary["messages"]["system"]
    beat = cli("get", "motion", "--prompt-context", "beats.0.description")
    assert "retention_analysis:" in beat["messages"]["system"] and beat["preserve"] == ["<sail>"]
    auto_ctx = cli("get", "auto_shot", "--prompt-context", "instructions")
    assert auto_ctx["tool"] == "cozy/auto" and auto_ctx["request"]["tool"] == "cozy/auto"
    assert auto_ctx["model_key"] is None and not auto_ctx["supports_negative"]
    assert auto_ctx["source"] == "original" and auto_ctx["preserve"] == ["<sail>"]
    assert auto_ctx["image_digests"] == [digests[1]]
    assert "sdxl/image" in cli(*get, plain=True)
    for args in [("get", "motion", "--prompt-context", "beats.1.description"),
                 ("get", "still", "--prompt-context", "aspect_ratio"),
                 ("get", "motion", "--prompt-context", "summary", "--prompt-source", "enhanced"),
                 ("get", "auto_shot", "--prompt-context", "instructions", "--prompt-source", "enhanced"),
                 ("get", "motion", "still", "--prompt-context", "summary")]:
        assert cli(*args, refuse=True)["error"]["code"].startswith("prompt_")
    assert snapshot() == before, "context reads changed the project, takes or runs"
    print("prompt-context OK", saved["rev"])
PY
