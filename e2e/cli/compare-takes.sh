#!/usr/bin/env bash
# cl-1338. Local files only. COZY=/absolute/path/to/cozy bash e2e/cli/compare-takes.sh "$scratch"
set -eu -o pipefail
work=$(mktemp -d "${1:?pass a scratch directory}/compare-takes.XXXXXXXX")
cd "$work"
ffmpeg -v error -f lavfi -i testsrc2=size=160x90:rate=24:duration=8 -c:v libx264 -pix_fmt yuv420p wide.mp4
ffmpeg -v error -f lavfi -i testsrc2=size=90x160:rate=30:duration=2 -c:v libx264 -pix_fmt yuv420p tall.mp4
ffmpeg -v error -f lavfi -i color=green:size=96x96 -frames:v 1 -threads 1 still.png
python3 - "${COZY:-cozy}" <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

binary = sys.argv[1]
project = Path.cwd() / 'compare'
subprocess.run([binary, 'new', str(project), '--unencrypted', '--no-open'], check=True)

def run(*args, data=None, status=0):
    if os.environ.get('ARGV_LOG'):
        with open(os.environ['ARGV_LOG'], 'a', encoding='utf-8') as log:
            log.write('\x1f'.join(('--json', *args)) + '\x1f\x1e')
    p = subprocess.run([binary, '--json', *args], cwd=project, text=True, input=data,
                       capture_output=True, timeout=120)
    assert p.returncode == status, (args, p.returncode, p.stderr, p.stdout[:500])
    if not status:
        return json.loads(p.stdout)

def read():
    return run('get', 'guide', 'shot', '--takes')

def file(name):
    return {'file': str(Path.cwd() / name)}

nodes = {'guide': {'kind': 'image', 'takes': [file('still.png')]},
         'shot': {'kind': 'video', 'takes': [file('wide.mp4'), file('tall.mp4')]}}
assert run('apply', '-f', '-', data=json.dumps(nodes))['applied']
until = time.monotonic() + 45
while True:
    before = read()
    shot = before['nodes']['shot']['takes']
    if len(shot) == 2 and all(t.get('fps') and t.get('duration_ms') for t in shot):
        break
    assert time.monotonic() < until, shot
    time.sleep(.2)
runs = run('run', 'ls', '--limit', '0')['runs']
result = run('compare', 'guide.1', 'shot.2', 'shot.1', '--at', '1,2,7.92s', '--full')
assert result['rev'] == before['rev'] and result['alignment'] == 'source'
assert result['common_end_s'] == 2 and result['framing'] == 'contain'
expected = [before['nodes']['guide']['takes'][0], shot[1], shot[0]]
assert [t['id'] for t in result['takes']] == [t['id'] for t in expected]
assert [t['sha256'] for t in result['takes']] == [t['sha256'] for t in expected]
assert [t['take'] for t in result['takes']] == ['guide.1', 'shot.2', 'shot.1']
assert all('outputs' in t for t in result['takes'])
query = parse_qs(urlsplit(result['url']).query)
assert query['compare'] == [t['id'] for t in expected]
assert query['sha256'] == [t['sha256'] for t in expected] and query['at'] == ['1','2','7.92']
assert [row['gap'] for row in result['samples'][1]['positions']] == [False, True, False]
assert result['samples'][2]['positions'][2]['nominal_frame'] == 190
run('compare', 'shot.1', 'shot.1', status=2)
run('compare', 'shot.1', 'shot.3', status=4)
run('compare', 'shot', 'shot.1', status=2)
assert read() == before, 'reading changed project nodes, versions or approval'
assert run('run', 'ls', '--limit', '0')['runs'] == runs, 'reading created a run'
print('compare-takes: pinned files, ordered source seconds, gaps, nominal frame 190 and unchanged project')
PY
