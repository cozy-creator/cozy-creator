#!/usr/bin/env bash
# xs-239 · Paul, 2026-12-13: “precise edits -> use as input for video generation”.
# Optional stock Blender worker cell. No Cozy service, network, project or GPU required.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../examples/blender-blocking" && pwd)
dest=${1:?supply a fresh directory to keep the two scenes, clips and JSON evidence}
mkdir -m 700 "$dest"
cd "$dest"
blender="${BLENDER:-blender}"
pilot() { python3 -I "$src/pilot.py" "$@"; }
refuse() {
  local message=$1
  shift
  if pilot "$@" > refused.log 2>&1; then
    echo "Expected refusal containing $message" >&2
    exit 1
  fi
  grep -F "$message" refused.log
}
python3 -I - "$src" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
from pilot import inclusive
assert inclusive(1,432,528) == (433,528)
assert inclusive(50,0,1) == (50,50)
PY
pilot author base
refuse 'fresh directory' author base
# Simulate a human edit to the tracking camera in stock Blender. Leave the
# original intact and save a second fixture with an unresolved file texture.
"$blender" -b --factory-startup --disable-autoexec --offline-mode base/guide.blend \
  --python-exit-code 1 --python-expr '
import bpy, os
scene=bpy.context.scene
scene.camera.data.ortho_scale = 13.25
scene.frame_set(101)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath("authored.blend"))
im=bpy.data.images.new("missing", width=1, height=1)
im.use_fake_user=True
im.source="FILE"
im.filepath="//missing-texture.png"
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath("broken.blend"))
'
refuse 'external scene dependency' render invalid --source broken.blend
test ! -e invalid
pilot plan plan --source authored.blend
hash=$(python3 -c 'import json;print(json.load(open("plan/receipt.json"))["source_sha256"])')
refuse 'source changed since plan' revise stale --source base/guide.blend --expected-sha256 "$hash"
test ! -e stale
pilot revise revised --source authored.blend --expected-sha256 "$hash"
cmp plan/changes.json revised/changes.json
pilot render before --source authored.blend --expected-sha256 "$hash" --start 168 --end 264
pilot render after --source revised/guide.blend --start 168 --end 264
python3 -I - <<'PY'
import hashlib,json
from pathlib import Path

def read(file):
    return json.loads(Path(file).read_text())

def digest(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()

assert digest(Path('authored.blend')) == read('plan/receipt.json')['source_sha256']
assert read('plan/changes.json')['affected'] == [169,287]
for folder in ('base','plan','revised','before','after'):
    receipt=read(folder+'/receipt.json')
    for name,want in receipt['sha256'].items():
        assert digest(Path(folder)/name)==want
for folder,landing in (('before',252), ('after',258)):
    receipt=read(folder+'/receipt.json')
    assert receipt['blender_frames']==[169,264]
    video,=read(folder+'/probe.json')['streams']
    assert int(video['nb_read_frames'])==96 and float(video['duration'])==4
    data=read(folder+'/motion.json')
    assert data['ortho_width']==13.25
    assert data['markers']==dict(occluded=72,visible=96,takeoff=168,landing=landing)
    samples=data['samples']
    assert len(samples)==360
    assert all(min(s['sole_z'])>0 for s in samples[169:landing])
    assert samples[landing]['sole_z']==[0,0]
a,b=(read(d+'/motion.json')['samples'] for d in ['before','after'])
for left,right in zip(a,b,strict=True):
    assert left['camera_world']==right['camera_world']
    for actor in ['manta.gold','manta.coral','pillar']:
        assert left['centers'][actor]==right['centers'][actor]
assert digest(Path('before/guide.mp4'))!=digest(Path('after/guide.mp4'))
print('xs-239 PASS. Two 96-frame previews, unchanged camera and ray positions, contact at 252 and 258.')
PY
