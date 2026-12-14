#!/usr/bin/env bash
# xs-239 · Paul: “don't specify things you don't want” in motion reference.
# Reuse the two scenes produced by blender-orbit.sh, or provide equivalent
# private authored inputs as orbit/guide.blend and minute/guide.blend.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../examples/blender-blocking" && pwd)
original=$(cd "${1:?input directory}" && pwd)
out=${2:?new output directory}
mkdir -m 700 "$out"
cd "$out"
for preset in orbit minute; do
  scene=$original/$preset/guide.blend
  pilot() { python3 -I "$src/pilot.py" "$@" --preset "$preset"; }
  pilot inspect "$preset-before" --source "$scene"
  pilot standin "$preset" --source "$scene"
  pilot export "$preset-web" --source "$preset/guide.blend"
  if pilot standin "$preset-repeat" --source "$preset/guide.blend" >"$preset.refused" 2>&1; then
    echo 'Second stand-in should have been refused' >&2
    exit 1
  fi
  grep -F 'already contains the stand-in' "$preset.refused"
done
python3 -I "$src/pilot.py" render jump --preset orbit --view A --source orbit/guide.blend --start 156 --end 276
python3 -I - "$original" <<'PY'
from pathlib import Path
import hashlib,json,struct,sys

def read(name):
    return json.loads(Path(name).read_text())

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

for name,end in (('orbit',360),('minute',1440)):
    scene=Path(sys.argv[1],name,'guide.blend')
    assert digest(scene)==read(name+'/receipt.json')['source_sha256']
    old=read(name+'-before/motion.json')
    new=read(name+'-web/motion.json')
    assert old['markers']==new['markers'] and old['camera_by_id']==new['camera_by_id']
    assert len(new['samples'])==end
    for a,b in zip(old['samples'],new['samples'],strict=True):
        for k in ('frame','camera_id','camera_world','camera_direction','witness_world','world'):
            assert a[k]==b[k], (name,a['frame'],k)
        n=b['frame']
        flying=168<n<252 or 936<n<1020
        assert b['base_z']>=0 and (b['base_z']>0)==flying, (name,n,b['base_z'])
    with open(name+'-web/guide.glb','rb') as f:
        size=struct.unpack_from('<I',f.read(20),12)[0]
        glb=json.loads(f.read(size))
    courier,=[n for n in glb['nodes'] if n.get('name')=='courier']
    assert len(courier['children'])==2
    parts=[glb['nodes'][i] for i in courier['children']]
    assert {p['name'] for p in parts}=={'standin.head','standin.body'}
    assert all('mesh' in p and not p.get('children')for p in parts)
assert read('jump/motion.json')==read('orbit-web/motion.json')
stream,=read('jump/probe.json')['streams']
assert int(stream['nb_read_frames'])==120 and float(stream['duration'])==5.
print("xs-239 PASS. Two courier meshes, all 1,800 motion samples matched, both jump timings preserved.")
PY
