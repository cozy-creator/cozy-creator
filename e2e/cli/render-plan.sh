#!/usr/bin/env bash
# cl-1334. Run on a disposable account with COZY set to the candidate binary.
set -euo pipefail
: "${COZY:?path to the candidate binary}"
python3 - "$COZY" <<'PY'
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

exe = str(Path(sys.argv[1]).resolve())


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


with tempfile.TemporaryDirectory(prefix="render-plan-", dir=Path.home()) as tmp:
    work = Path(tmp)
    project = work / "canvas"

    def cli(*args, data=None, status=0):
        result = subprocess.run(
            [exe, *args, "--json"],
            cwd=project if project.exists() else work,
            input=json.dumps(data) if data is not None else None,
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == status, (args, result.returncode, result.stdout, result.stderr)
        return json.loads(result.stdout)

    def edit(src):
        clips = [{"clip": src, "in": 0, "out": 24}]
        return {"cozy/edit": {"fps": 24, "resolution": "720p", "timeline": {"tracks": [{"clips": clips}]}}}

    source = work / "still.png"
    source.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\x00" + b"\xaa\x90\x82" * 2) * 2))
        + chunk(b"IEND", b"")
    )
    sha = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    cli("new", str(project), "--unencrypted", "--no-open")
    cli("apply", "-f", "-", data={"source": {"takes": [{"file": str(source)}]}, "draft": {"kind": "video"}})
    cli("apply", "-f", "-", data={"first": edit("<source.1>"), "other": edit("<source>"), "blocked": edit("<draft>")})
    before = cli("get", "--all", "--takes", "--full")
    runs = cli("run", "ls")
    plan = cli("plan", "first", "--offline", "--on", "local")
    assert plan["type"] == "render_plan" and plan["rev"] == before["rev"], plan
    first, = plan["targets"]
    assert first["name"] == "first" and "request" not in first, first
    ref, = first["inputs"]
    assert ref["name"] == "source" and ref["take"] == 1 and ref["files"]["image"] == sha, first
    both = cli("plan", "other", "first", "--full", "--offline")
    assert [t["name"] for t in both["targets"]] == ["other", "first"], both
    assert all(t["request"]["fps"] == 24 for t in both["targets"]), both
    blocked = cli("plan", "blocked", "--offline", status=1)
    assert blocked["targets"][0]["blockers"], blocked
    assert cli("get", "--all", "--takes", "--full") == before
    assert cli("run", "ls") == runs
    print("render-plan OK")
PY
