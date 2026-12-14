#!/usr/bin/env bash
# cl-1336. Run against an installed CLI and Calcifer in a fresh runner's
# default home. No model, package, local-code runtime or rental is needed.
# Usage: COZY=/path/to/cozy bash e2e/cli/take-provenance.sh <scratch-directory>
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${1:?pass a scratch directory}/take-provenance.XXXXXXXX")
cd "$work"
ffmpeg -v error -f lavfi -i testsrc2=size=160x90:rate=24:duration=2 \
    -f lavfi -i sine=frequency=440:sample_rate=48000:duration=2 \
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest clip.mp4
python3 - "${COZY:-cozy}" "$here/../page.py" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

binary, page = sys.argv[1:]
project = Path.cwd() / 'film'
source = Path.cwd() / 'clip.mp4'
subprocess.run([binary, 'new', str(project), '--unencrypted', '--no-open'], check=True)

def run(*args, data=None):
    return subprocess.run([binary, *args], cwd=project, text=True, input=data,
                          stdout=subprocess.PIPE, timeout=120, check=True).stdout

def get(*args):
    return json.loads(run('--json', 'get', *args))

def apply(nodes):
    return json.loads(run('--json', 'apply', '-f', '-', data=json.dumps(nodes)))

def measured(name):
    # Import and probing are asynchronous. Reading metadata cannot trigger a render.
    until = time.monotonic() + 30
    while True:
        take = get(name, '--takes')['nodes'][name]['takes'][0]
        if take.get('frames') and take.get('sample_rate'):
            return take
        assert time.monotonic() < until, (name, take)
        time.sleep(.2)

assert apply({'source': {'kind':'video', 'takes':[{'file':str(source)}]}})['applied']
take = measured('source')
assert take['id'] and take['origin'] == 'imported' and 'run' not in take and 'run_id' not in take, take
assert take['availability'] == 'local' and Path(take['file']).is_file()
assert take['sha256'] == 'sha256:' + hashlib.sha256(source.read_bytes()).hexdigest()
assert [take[k] for k in ('frames', 'fps', 'duration_ms', 'width', 'height', 'sample_rate')] == [48, 24, 2000, 160, 90, 48000], take

timeline = {'tracks':[{'clips':[{'clip':'<source.1>', 'in':12, 'out':36}]}]}
assert apply({'cut': {'cozy/edit': {'fps':24, 'timeline':timeline}}})['applied']
run('--json', 'render', 'cut', '--on', 'local')
cut = measured('cut')
assert cut['origin'] == 'composed' and cut['id'] != take['id'] and 'run' not in cut, cut
assert (cut['frames'], cut['duration_ms']) == (24, 1000), cut
full = get('cut.1', '--full')['nodes']['cut']['takes'][0]
assert full['clips'][0]['sha256'] == take['sha256'], full
assert full['outputs']['video'] == cut['sha256'] and 'timeline' in full['outputs']
run('--json', 'render', 'cut', '--on', 'local')
assert get('cut', '--takes')['nodes']['cut']['takes'] == [cut]

# A YAML export is safe input. Even a JSON forgery nested in the read-only
# take must never alter a version or be interpreted as a new file import.
before = get('source', 'cut', '--takes')
export = run('get', 'source', 'cut', '--takes')
run('diff', '-f', '-', data=export)
run('apply', '-f', '-', data=export)
assert get('source', 'cut', '--takes') == before
changed = get('source.1', '--full')['nodes']
changed['source']['takes'][0].update(id='forged', run=97, run_id='forged', seed=5,
                                   sha256='forged', origin='generated', sample_rate=1,
                                   fields={'summary':'forged'}, outputs={'video':'forged'})
apply(changed)
assert get('source', 'cut', '--takes') == before
assert get('source.1', '--full')['nodes']['source']['takes'][0]['fields'] is None
subprocess.run([sys.executable, page, 'rename', str(project), 'source', 'renamed'], check=True)
assert get('renamed.1')['nodes']['renamed']['takes'] == [take]
print('cl-1336: stable identities, import, composition, reused cut, YAML, unforgeable facts and rename passed')
PY
