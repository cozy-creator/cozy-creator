#!/usr/bin/env bash
# cl-1343. Paul asked for one Markdown file explaining the CLI. Keep it available offline.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${COZY:?set COZY to the candidate executable}"
python3 - "$COZY" "$root/crates/cli/skills/cozy/SKILL.md" <<'PY'
import json, os, pathlib, subprocess, sys, tempfile
binary = pathlib.Path(sys.argv[1]).resolve()
skill = pathlib.Path(sys.argv[2]).read_text()
with tempfile.TemporaryDirectory() as tmp:
    home = pathlib.Path(tmp)
    bad = home / '.cozy' / 'config.toml'
    bad.parent.mkdir()
    bad.write_text('deliberately invalid config = [')
    env = dict(os.environ, HOME=tmp, USERPROFILE=tmp)
    def call(*args, ok=True):
        p = subprocess.run([binary,*args], cwd=tmp, env=env, capture_output=True, text=True)
        assert (p.returncode == 0) == ok, (args,p.returncode,p.stderr,p.stdout[:200])
        return p.stdout
    guide = ('explain','--guide','video-editing')
    assert call(*guide) == skill
    assert json.loads(call('--json',*guide)) == {'guide':'video-editing','markdown':skill}
    assert '--guide' in call('explain','--help')
    assert '--guide video-editing' in call('--help')
    call('explain','--guide','unknown',ok=False)
    call(*guide,'--schema',ok=False)
    call(*guide,'video',ok=False)
    assert sorted(bad.parent.iterdir()) == [bad]
print('cl-1343: standalone Markdown and JSON match the shipped skill, offline')
PY
