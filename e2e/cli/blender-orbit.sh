#!/usr/bin/env bash
# xs-239 · Paul, 2026-12-13: “you can move around the camera as needed”.
# Optional perspective cell. Pass a new private output directory.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../examples/blender-blocking" && pwd)
dst=${1:?provide a new private destination}
mkdir -m 700 "$dst"
cd "$dst"
pilot() { python3 -I "$src/pilot.py" "$@"; }
for preset in orbit minute; do
  pilot author "$preset" --preset "$preset"
  pilot export "$preset-web" --preset "$preset" --source "$preset/guide.blend"
done
for view in A B; do
  pilot render "$view" --preset orbit --source orbit/guide.blend --view "$view" --start 156 --end 276
done
pilot render clip --preset minute --source minute/guide.blend --start 432 --end 528
"${BLENDER:-blender}" -b --factory-startup --disable-autoexec --offline-mode minute/guide.blend \
  --python-exit-code 1 -P "$src/audit_minute.py" -- physics.json
python3 -I - <<'PY'
import hashlib,json,math,struct
from pathlib import Path

def load(root,name):
    return json.loads(Path(root,name).read_text())

def digest(path):
    return hashlib.file_digest(path.open("rb"),"sha256").hexdigest()

def check(condition,message):
    if not condition:
        raise SystemExit(message)

for d in ('A','B','orbit','minute','orbit-web','minute-web','clip'):
    r=load(d,'receipt.json')
    for name,expected in r['sha256'].items():
        check(digest(Path(d,name))==expected, name)
for d in ('A','B','clip'):
    r=load(d,'receipt.json')
    v,=load(d,'probe.json')['streams']
    check(int(v['nb_read_frames'])==(96 if d=='clip' else 120),d)
    check(r['blender_frames']==([433,528] if d=='clip' else [157,276]),d)
a,b=(load(d,'motion.json')['samples'] for d in ('A','B'))
check([s['world'] for s in a]==[s['world'] for s in b],'actor positions changed between views')
check(a[210]['camera_world']!=b[210]['camera_world'],'views are identical')
check(load('A','receipt.json')['source_sha256']==load('B','receipt.json')['source_sha256'],'source changed')
check(digest(Path('A/guide.mp4'))!=digest(Path('B/guide.mp4')),'videos are identical')
for d,n,cuts in [('orbit-web',360,1),('minute-web',1440,12)]:
    with Path(d,'guide.glb').open('rb') as f:
        magic,version,size,length,kind=struct.unpack('<4sIII4s',f.read(20))
        check(magic==b'glTF' and version==2 and kind==b'JSON','invalid GLB')
        glb=json.loads(f.read(length))
    samples=load(d,'motion.json')['samples']
    check(len(samples)==n and len(set(s['camera_id'] for s in samples))==cuts,'camera edit list')
    check(all(min(s['sole_z'])>=-1e-5 for s in samples),'foot below ground')
    for takeoff,landing in [(168,252),(936,1020)]:
        if takeoff>=n: continue
        check(all(min(s['sole_z'])>0 for s in samples[takeoff+1:landing]),'early foot contact')
        check(samples[landing]['sole_z']==[0,0],'landing')
    animation,=glb['animations']
    names={glb['nodes'][c['target']['node']]['name']for c in animation['channels']}
    check({'courier','manta.gold','manta.coral','camera.orbit'}<=names,'unanimated actor or camera')
    check({s['camera_id']for s in samples}<={c['name']for c in glb['cameras']},'missing camera')
    end=max(glb['accessors'][sm['input']]['max'][0] for sm in animation['samplers'])
    check(math.isclose(end,(n-1)/24),'wrong animation length')
print('xs-239 PASS. Same shot in two perspectives, 96-frame range, 12 cuts and both GLB animations.')
PY
