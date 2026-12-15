#!/usr/bin/env bash
# xs-246 (Paul, 2026-12-14): Can a fresh external agent finish a film with the
# public Cozy CLI? CI checks the commands. --prepare stops before the solution
# so an independent client can attempt the brief in docs/external-agent-trial.md.
set -euo pipefail
: "${COZY:?path to the installed candidate in a disposable test account}"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ "${2:---prepare}" != --prepare ]; then
  echo "usage: COZY=/path/to/cozy bash $0 SCRATCH [--prepare]" >&2
  exit 2
fi
work=$(mktemp -d "$1/crossing.XXXXXXXX")
if [ "$#" = 1 ]; then trap 'rm -rf "$work"' EXIT; fi

# Original public-domain fixture (CC0). No downloads, fonts, packages or models.
# 48 frames per take. The latest ending changes the square's identity.
clip() {
  ffmpeg -nostdin -v error -f lavfi -i color=c=0x132334:s=320x180:r=24:d=2 \
    -f lavfi -i "color=c=$3:s=28x28:r=24:d=2" \
    -f lavfi -i sine=frequency=440:sample_rate=48000:duration=2 \
    -filter_complex "[0:v][1:v]overlay=x=$2+3*n:y=76[v]" -map '[v]' -map 2:a \
    -threads 1 -c:v libx264 -pix_fmt yuv420p -c:a aac "$work/$1.mp4"
}
clip a 2 0xffad1c
clip b 146 0xffad1c
clip c 146 0x18d6df

python3 -E - "$COZY" "$work" "${2:-}" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

binary, work = (Path(arg).resolve() for arg in sys.argv[1:3])
project = work / 'film'


def cli(*args, data=None, expected=(0,)):
    result = subprocess.run(
        [binary, '--json', *args], cwd=project if project.exists() else work,
        input=json.dumps(data) if data is not None else None,
        text=True, capture_output=True, timeout=120,
    )
    assert result.returncode in expected, (args[0], result.returncode, expected)
    if args[:2] == ('run', 'wait'):
        return json.loads(result.stdout.splitlines()[-1])
    return json.loads(result.stdout)


def get(*args):
    return cli('get', *args)['nodes']


def digest(path):
    return 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()


guide = cli('explain', '--guide', 'video-editing')['markdown']
assert all(example in guide for example in ('cozy schema', 'cozy get', 'cozy diff', 'cozy apply', 'cozy render'))
cli('new', str(project), '--unencrypted', '--no-open')
files = [work / f'{name}.mp4' for name in 'abc']
sources = {
    'bay': {'kind': 'video', 'takes': [{'file': str(files[0])}]},
    'pier': {'kind': 'video', 'takes': [{'file': str(path)} for path in files[1:]]},
}
assert cli('apply', '-f', '-', data=sources)['applied']

# Import probes run asynchronously. Freeze the three public take facts before
# inspection so ordinary metadata arrival cannot look like an edit.
deadline = time.monotonic() + 60
while True:
    before = get('--all', '--takes')
    takes = before['bay']['takes'] + before['pier']['takes']
    if len(takes) == 3 and all(t.get('frames') and t.get('sample_rate') for t in takes):
        break
    assert time.monotonic() < deadline, 'expected three measured takes'
    time.sleep(.2)
assert [t['number'] for t in takes] == [1, 1, 2]
assert [t['sha256'] for t in takes] == list(map(digest, files))
for take in takes:
    assert take['origin'] == 'imported' and take['availability'] == 'local'
    assert (take['frames'], take['fps'], take['sample_rate']) == (48, 24, 48000)

if sys.argv[3] == '--prepare':
    skill = work / 'SKILL.md'
    skill.write_text(guide, encoding='utf-8')
    print('project', project)
    print('skill', digest(skill))
    print('media', *(t['sha256'] for t in takes))
    sys.exit(0)

# Exercise the installed guide's discovery and edit loop, substituting a free
# built-in timeline for the example's model. No private API, DB or source reads.
schema = {cmd['name']: cmd for cmd in cli('schema')['commands']}
assert [code for code, _ in schema['diff']['result_codes']] == [0, 1, 2]
assert {'--on', '--detach', '--action-id'} <= {arg.get('long') for arg in schema['render']['args']}
assert cli('schema', 'run', 'wait')['commands'][0]['mutability'] == 'read_only'
assert 'timeline' in cli('explain', 'cozy/edit', '--schema')['properties']
assert {node['name'] for node in get()} == {'bay', 'pier'}
assert get('pier.1', '--full')['pier']['takes'][0]['sha256'] == takes[1]['sha256']
assert get('--all', '--takes') == before, 'inspection changed the project'


def clips(ending):
    return [{'clip': f'<{ref}>', 'out': 48} for ref in ('bay.1', ending)]


def revise(doc, ending):
    track = doc['film']['cozy/edit']['timeline']['tracks'][0]
    track['clips'] = clips(ending)
    snapshot = get('--all', '--takes')
    assert cli('diff', '-f', '-', data=doc, expected=(1,))['changes']
    assert get('--all', '--takes') == snapshot, 'preview changed the project'
    assert cli('apply', '-f', '-', data=doc)['applied']
    latest = get('film')
    assert latest['film']['cozy/edit']['timeline']['tracks'][0]['clips'] == clips(ending)
    return latest


edit = {'film': {'cozy/edit': {'fps': 24, 'timeline': {'tracks': [{}]}}}}
chosen = revise(edit, 'pier.1')
alternative = revise(chosen, 'pier.2')
restored = revise(alternative, 'pier.1')
cli('diff', '-f', '-', data=restored)

# Exit after admission. A zero-budget observer may already see completion.
receipt = cli('render', 'film', '--on', 'local', '--action-id', 'crossing', '--detach')
handle = receipt['handle']
assert receipt['type'] == 'receipt' and handle == 'render:crossing' and receipt['added'] == 1
job, = receipt['jobs']
assert job['name'] == 'film' and job['job_id']
first = cli('run', 'wait', handle, '--timeout', '0s', expected=(3, 0))
assert first['type'] in ('pending', 'rendered') and first['handle'] == handle
result = cli('run', 'wait', handle, '--timeout', '60s')
assert result['type'] == 'rendered' and result['handle'] == handle
outcome, = result['outcomes']
assert outcome['job_id'] == job['job_id'] and outcome['number'] == 1
film = get('film', '--takes', '--full')['film']
output, = film['takes']
assert output['origin'] == 'composed' and output['sha256'] == digest(Path(outcome['file']))
assert [clip['sha256'] for clip in output['clips']] == [t['sha256'] for t in takes[:2]]
assert film['cozy/edit']['timeline'] == restored['film']['cozy/edit']['timeline']

# Decode the export. Check motion and identity at both edges and the splice,
# plus audible samples throughout. Human review remains a separate trial.
def decode(*args):
    return subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i',
                                    outcome['file'], *args, '-'], timeout=30)


rgb = decode('-vsync', '0', '-vf', 'scale=320:180,crop=320:2:0:90', '-pix_fmt', 'rgb24', '-f', 'rawvideo')
assert len(rgb) == 96 * 320 * 2 * 3, 'expected 96 decoded frames'
for frame in (0, 47, 48, 95):
    offset = (frame * 640 + 18 + 3 * frame) * 3
    r, g, b = rgb[offset:offset+3]
    assert r > 180 and g > 110 and b < 85, (frame, r, g, b)
audio = decode('-ac', '1', '-ar', '8000', '-f', 'u8')
assert len(audio) >= 32000 and all(max(audio[i:i+400]) > 132 for i in range(0, 32000, 400))
print('xs-246: public CLI, pinned takes, reversible edit, one recovered cut, 96 frames with audio')
PY
