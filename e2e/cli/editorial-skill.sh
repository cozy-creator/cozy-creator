#!/usr/bin/env bash
# Keep the portable editorial CLI guide available offline without config or Calcifer.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${COZY:?set COZY to the candidate executable}"
python3 - "$COZY" "$root/crates/cli/skills/cozy/SKILL.md" <<'PY'
import json, os, pathlib, subprocess, sys, tempfile
binary = pathlib.Path(sys.argv[1]).resolve()
skill = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')
argv_log = os.environ.get('ARGV_LOG')
with tempfile.TemporaryDirectory() as tmp:
    home = pathlib.Path(tmp)
    bad = home / '.cozy' / 'config.toml'
    bad.parent.mkdir()
    bad.write_text('deliberately invalid config = [', encoding='utf-8')
    env = dict(os.environ, HOME=tmp, USERPROFILE=tmp)
    def log_call(*args):
        if argv_log:
            with open(argv_log, 'a', encoding='utf-8') as stream:
                stream.write('\x1f'.join(args) + '\x1f\x1e')
    def call(*args, ok=True):
        log_call(*args)
        p = subprocess.run([binary, *args], cwd=tmp, env=env, capture_output=True, text=True)
        assert (p.returncode == 0) == ok, (args, p.returncode, p.stderr, p.stdout[:200])
        return p.stdout
    def closed(*args):
        log_call(*args)
        read, write = os.pipe()
        os.close(read)
        try:
            p = subprocess.run([binary, *args], cwd=tmp, env=env, stdout=write, stderr=subprocess.PIPE)
        finally:
            os.close(write)
        assert p.returncode == 0, (args, p.returncode, p.stderr)
        assert b'panicked' not in p.stderr and b'broken pipe' not in p.stderr.lower(), p.stderr
    guide = ('explain', '--guide', 'video-editing')
    assert call(*guide) == skill
    assert json.loads(call('--json', *guide)) == {'guide': 'video-editing', 'markdown': skill}
    closed(*guide)
    closed('--json', *guide)
    assert '--guide' in call('explain', '--help')
    assert '--guide video-editing' in call('--help')
    call('explain', '--guide', 'unknown', ok=False)
    call(*guide, '--schema', ok=False)
    call(*guide, 'video', ok=False)
    assert sorted(bad.parent.iterdir()) == [bad]
print('editorial-skill: standalone Markdown and JSON match the shipped skill, offline')
PY
