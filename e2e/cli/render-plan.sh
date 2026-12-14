#!/usr/bin/env bash
# cl-1334. Run on a disposable account with COZY set to the candidate binary.
set -euo pipefail
: "${COZY:?path to the candidate binary}"
python3 - "$COZY" <<'PY'
import hashlib
import json
import os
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
        argv = [*args, "--json"]
        if log := os.environ.get("ARGV_LOG"):
            with open(log, "a", encoding="utf-8") as stream:
                stream.write("\x1f".join(argv) + "\x1f\x1e")
        result = subprocess.run(
            [exe, *argv],
            cwd=project if project.exists() else work,
            input=json.dumps(data) if data is not None else None,
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == status, (args, result.returncode, result.stdout, result.stderr)
        return json.loads(result.stdout)

    def edit(src):
        clips = [{"clip": src}]
        return {"cozy/edit": {"fps": 24, "resolution": "720p", "timeline": {"tracks": [{"clips": clips}]}}}

    manifest, = cli("schema", "plan")["commands"]
    assert manifest["mutability"] == "read_only" and manifest["cost"] == "none" and manifest["requires_project"], manifest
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
    def shot(text):
        return {"minimax-h3/generate": {
            "summary": text, "turbo": True, "seed": 73,
            "beats": [{"duration": 15, "description": "Camera moves left."}],
        }}

    cli("apply", "-f", "-", data={
        "shot": shot("Private text with <source.1>."),
        "next_shot": shot("Different angle on <source>."),
        "text_only": shot("A hillside."),
        "combined": edit("<shot>"),
        "portrait": {
            "sdxl/image": {"instructions": "Original view of <source.1>.", "negative_prompt": "Manual exclusion."},
            "enhanced": {
                "sdxl/image": {"prompt": "Private portrait of <edit:source.1>.", "negative_prompt": "No haze."},
                "flux-2/image": {"prompt": "Inactive view of <draft>."},
            },
        },
    })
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
    assert all(t["settings"]["fps"] == 24 and t["settings"]["frames"] == 72 for t in both["targets"]), both
    assert both["unique_missing_bytes"] == 0
    assert all(t["estimate"]["cost_usd_micros"] == 0 for t in both["targets"])
    shots = cli("plan", "shot", "next_shot", "--on", "machine-without-report", "--offline")
    assert shots["reported"] is None and shots["unique_missing_bytes"] is None, shots
    assert "Private text" not in json.dumps(shots)
    assert [t["name"] for t in shots["targets"]] == ["shot", "next_shot"]
    for target in shots["targets"]:
        assert target["settings"]["seed"] == 73 and target["seed_policy"] == "fixed", target
        assert target["estimate"]["size"]["steps"] == 8, target
        assert target["estimate"]["run_ms"] is None and target["estimate"]["cost_usd_micros"] is None, target
        assert target["package"]["executor_compatible"] is None
        components = {c for m in target["models"] if m["need"] == "required" for c in m["components"]}
        assert "transformer_ref" in components and "transformer" not in components, target
    assert shots["downloads"] and all(v["targets"] == ["shot", "next_shot"] for v in shots["downloads"].values())
    one, = cli("plan", "shot", "--full", "--offline")["targets"]
    assert one["request"]["summary"]["references"][0]["file"] == sha, one
    without, = cli("plan", "text_only", "--offline")["targets"]
    components = {c for m in without["models"] if m["need"] == "required" for c in m["components"]}
    assert "transformer" in components and "transformer_ref" not in components, without
    upstream, downstream = cli("plan", "shot", "combined", "--offline")["targets"]
    assert downstream["inputs"][0]["selection"] == "pending_target", downstream
    assert downstream["inputs"][0]["take"] is None and downstream["inputs"][0]["files"] is None
    portrait, = cli("plan", "portrait", "--offline")["targets"]
    assert set(portrait["enhanced_fields"]) == {"instructions", "negative_prompt"}, portrait
    assert "Private portrait" not in json.dumps(portrait) and "No haze" not in json.dumps(portrait)
    active, = portrait["inputs"]
    assert active["name"] == "source" and active["take"] == 1 and active["roles"] == ["edit"], active
    full, = cli("plan", "portrait", "--full", "--offline")["targets"]
    request = full["request"]
    assert request["instructions"]["text"].startswith("Private portrait") and request["negative_prompt"] == "No haze.", request
    assert request["instructions"]["references"][0]["role"] == "edit"
    blocked = cli("plan", "blocked", "--offline", status=1)
    assert blocked["targets"][0]["blockers"], blocked
    assert cli("get", "--all", "--takes", "--full") == before
    assert cli("run", "ls") == runs
    print("render-plan OK")
PY
