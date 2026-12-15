#!/usr/bin/env bash
# End-to-end verification of prospective take reference and timeline validation.
# Run on a disposable test account with COZY set to its installed binary.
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
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

cozy = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="validate-refs-", dir=Path.home()) as tmpdir:
    work = Path(tmpdir)
    project = work / "canvas"

    def cli(*args, expected=0, nodes=None):
        result = subprocess.run(
            [str(cozy), "--json", *args],
            input=json.dumps(nodes) if nodes is not None else None,
            text=True,
            capture_output=True,
            cwd=project if project.exists() else work,
            timeout=90,
        )
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        return json.loads(result.stdout)

    def edit(verb, nodes, expected):
        return cli(verb, "-f", "-", nodes=nodes, expected=expected)

    def snapshot():
        return cli("get", "--all", "--takes")

    def timeline(*inputs):
        return {"cozy/edit": {"timeline": {"tracks": [{"clips": [{"clip": x} for x in inputs]}]}}}

    def refuse(nodes):
        before = snapshot()
        preview = edit("diff", nodes, 2)
        assert before == snapshot(), "diff mutated the project"
        write = edit("apply", nodes, 1)
        assert not preview["applied"] and not write["applied"]
        assert preview["errors"] == write["errors"], (preview, write)
        assert before == snapshot(), "refusal mutated the project"
        return preview["errors"]

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    # Each scratch project gets unique, valid image bytes, independent of any globally cached file.
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\x00" + uuid.uuid4().bytes[:6]) * 2))
        + chunk(b"IEND", b"")
    )
    asset = work / "source.png"
    asset.write_bytes(png)
    digest = "sha256:" + hashlib.sha256(png).hexdigest()
    cli("new", str(project), "--unencrypted", "--no-open")
    candidates = ([Path(os.environ["XDG_RUNTIME_DIR"]) / "cozy/calcifer.lock.holder"] if os.environ.get("XDG_RUNTIME_DIR") else []) + [
        Path.home() / ".cozy/run/calcifer.lock.holder",
        Path.home() / ".cozy/calcifer/calcifer.lock.holder",
    ]
    holder = json.loads(next((p for p in candidates if p.exists()), candidates[0]).read_text())
    url = "http://" + holder["address"]
    scope = urllib.parse.quote(str(project.resolve()), safe="")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def page(method, route, body=None):
        headers = {
            "Authorization": "Bearer " + holder["token"],
            "Cozy-Client": "page e2e",
            "Content-Type": "application/json",
            "Idempotency-Key": str(uuid.uuid4()),
        }
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url + route, data=data, method=method, headers=headers)
        with opener.open(req, timeout=30) as reply:
            return reply.read()

    def assert_not_uploaded():
        try:
            page("HEAD", "/v1/project-files/" + digest + "?project=" + scope)
        except urllib.error.HTTPError as exc:
            assert exc.code == 404, exc
        else:
            raise AssertionError("dry-run bytes present in project upload store")

    start = snapshot()
    before_runs = cli("run", "ls")
    good = {
        "cut": timeline("<still.1>", "<draft>"),
        "draft": {"kind": "video"},
        "still": {"takes": [{"file": str(asset)}]},
    }
    assert_not_uploaded()
    edit("diff", good, 1)
    assert snapshot() == start
    assert_not_uploaded()
    try:
        page(
            "POST",
            "/v1/projects/" + scope + "/apply",
            {"nodes": {"forged": {"takes": [{"file": digest}]}}, "preview_media": {digest: "image"}},
        )
    except urllib.error.HTTPError as exc:
        assert b"preview_only" in exc.read(), exc
    else:
        raise AssertionError("apply accepted dry-run file hints")
    assert snapshot() == start
    assert edit("apply", good, 0)["applied"]
    edit("diff", snapshot()["nodes"], 0)
    bad = {
        "untouched": {"kind": "image"},
        "film": timeline("<still.3>", "<still.2>", "<draft.1>", "<gone.4>"),
    }
    errors = refuse(bad)
    assert len(errors) == 4, errors
    for i, expected in enumerate([[1], [1], [], []]):
        e = errors[i]
        assert e["path"] == f"film.timeline.tracks.0.clips.{i}.clip", e
        assert e["available_takes"] == expected and e["code"] in (
            "reference_take_missing",
            "reference_node_missing",
        ), e
        assert e["expected"] and e["remedy"] and e["next"], e
    broken = timeline("<still.1>")
    broken["cozy/edit"]["timeline"]["tracks"].append({"clips": [], "gain": 0.5})
    assert {e["code"] for e in refuse({"film": broken})} == {
        "timeline_field_unknown",
        "timeline_track_unsupported",
    }
    assert refuse({"message": {"text": "Fix <still.7>."}})[0]["code"] == "reference_take_missing"
    # A person discards the source between preview and committing the proposed cut.
    pending = {"other_cut": timeline("<still.1>")}
    edit("diff", pending, 1)
    page("DELETE", "/v1/projects/" + scope + "/assets/still/versions/1")
    assert refuse(pending)[0]["code"] == "reference_take_missing"
    # The old cut is broken now. A new unrelated draft must still be writable.
    assert edit("apply", {"notes": {"text": "Working draft"}}, 0)["applied"]
    assert before_runs == cli("run", "ls"), "validation started a run"
    schema = cli("schema", "diff")["commands"][0]
    assert [entry[0] for entry in schema["result_codes"]] == [0, 1, 2]
    print("validate-node-references OK", project)
PY
