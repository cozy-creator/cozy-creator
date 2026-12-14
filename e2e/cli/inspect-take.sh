#!/usr/bin/env bash
# cl-1337 · Paul asked agents to examine generated clips and revise them with the public CLI.
# Run on an installed Cozy + matching Calcifer. No inference, rentals or model downloads.
set -euo pipefail
work=$(mktemp -d "${1:?pass a scratch directory}/inspect.XXXXXXXX")
cd "$work"
# A second at 6 fps followed by one at 12 fps. The white frame at the cut is index 6.
ffmpeg -nostdin -loglevel error -f lavfi -i color=black:size=160x90:rate=6:duration=1 \
  -f lavfi -i color=white:size=160x90:rate=12:duration=1 \
  -f lavfi -i sine=frequency=440:sample_rate=48000:duration=2 \
  -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0[v]' -map '[v]' -map 2:a -fps_mode vfr \
  -c:v libx264 -g 12 -pix_fmt yuv420p -c:a aac clip.mp4
ffmpeg -nostdin -loglevel error -i clip.mp4 -an -c:v copy silent.mp4
ffmpeg -nostdin -loglevel error -i clip.mp4 -frames:v 1 -threads 1 still.png
ffmpeg -nostdin -loglevel error -i clip.mp4 -vn sound.wav
ffmpeg -nostdin -loglevel error -i sound.wav -t 0.010 click.wav
python3 - "${COZY:-cozy}" <<'PY'
import json, os, subprocess as sp, sys
from pathlib import Path
binary=sys.argv[1]
root=Path.cwd()/'film'
sp.run([binary,'new',str(root),'--unencrypted','--no-open'],check=True)
def run(*args,stdin=None,ok=True):
    if path:=os.environ.get("ARGV_LOG"):
        with open(path,"a",encoding="utf-8") as log:
            log.write("\x1f".join(("--json",*args))+"\x1f\x1e")
    p=sp.run([binary,'--json',*args],input=stdin,cwd=root,capture_output=True,text=True)
    assert (p.returncode == 0)==ok,(args,p.returncode,p.stderr,p.stdout[:500])
    return json.loads(p.stdout) if ok else p
def inspect(*args):return run('inspect',*args)
src=Path.cwd()/'clip.mp4'
nodes={k:{'kind':kind,'takes':[{'file':str(src.with_name(f))}]} for k,kind,f in [
    ('shot','video','clip.mp4'),('silent','video','silent.mp4'),
    ('still','image','still.png'),('sound','audio','sound.wav'),('click','audio','click.wav')]}
assert run('apply','-f','-',stdin=json.dumps(nodes))['applied']
before=run('get','shot','--takes')['nodes']['shot']
first=inspect('shot','--at','1s,0.91,1.125,1','--audio','--motion')
assert first['take']=='shot.1' and first['take_id']==before['takes'][0]['id'],first
assert [s['frame'] for s in first['samples']]==[6,5,7,6],first
assert [s['cell'] for s in first['samples']]==[1,0,2,1],first
assert first['audio']['present'] and first['audio']['peak_dbfs'] < 0,first
assert first['motion']['peak_frame']==6,first
sheet=Path(first['sheet'])
assert sheet.is_file() and sheet.is_relative_to(root/'.thumbs'),sheet
# Pixel evidence distinguishes actual selected frames from plausible time labels.
pixels=sp.check_output(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(sheet),'-vf','format=gray','-threads','1','-f','rawvideo','pipe:1'])
assert len(pixels)==964*180
assert pixels[90*964+160] < 8 and pixels[90*964+482] > 247 and pixels[90*964+804] > 247
assert Path(first['audio']['waveform']).is_file()
assert first['audio']['integrated_lufs'] < 0 and first['audio']['silence_s']==0
assert first['motion']['possible_cuts_s']==[1.0]
assert not inspect('silent.1','--audio')['audio']['present']
assert inspect('sound.1')['audio']['sample_rate']==48000
assert Path(inspect('click.1')['audio']['waveform']).stat().st_size > 0
assert inspect('still.1')['frames']==1
run('inspect','sound.1','--frame','0',ok=False)
stamp=sheet.stat().st_mtime_ns
assert inspect('shot.1','--at','1s,0.91,1.125,1','--audio','--motion')['sheet']==str(sheet)
assert sheet.stat().st_mtime_ns==stamp
assert inspect('shot.1','--frame','6')['samples'][0]['time_s']==1
assert len(inspect('shot','--frames','4')['samples'])==4
for args in [('shot','--at','-1'),('shot','--at','2.5'),('shot','--frames','0'),('shot','--frames','33'),('shot','--frame','18'),('shot','--at','NaN'),('shot.99','--frames','1'),('shot','--at','1','--frame','1')]:
    run('inspect',*args,ok=False)
after=run('get','shot','--takes')['nodes']['shot']
assert (before['rev'],len(before['takes']))==(after['rev'],len(after['takes']))
assert run('run','ls')['runs']==[]
print('PASS cl-1337: exact VFR frames, stable pins, motion, audio, reuse and refusals')
PY
