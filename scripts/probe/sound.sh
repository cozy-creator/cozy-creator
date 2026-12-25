#!/bin/bash
# Throwaway: where the time goes when a video gets its sound.
set -uo pipefail
cd "$RUNNER_TEMP"; nproc; sudo apt-get update -qq; sudo apt-get install -y -qq ffmpeg > /dev/null
grep -rhoE 'https://[^"]*ffmpeg[^"]*' "$GITHUB_WORKSPACE/crates" --include=*.rs 2>/dev/null | sort -u | head
for v in n8.0 n9.0; do u=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-$v-latest-linux64-gpl-${v#n}.tar.xz; mkdir -p $v; curl -sSfL $u | tar -xJ -C $v --strip-components=1 && echo "have $v"; done
python3 - <<'P'
import struct, math, random
random.seed(1)
with open("a.f32le","wb") as f:
    for i in range(48000*15):
        s = 0.3*math.sin(i*0.05)+0.2*math.sin(i*0.013)+0.1*random.uniform(-1,1); f.write(struct.pack("<ff", s, s*0.9))
P
t(){ local a=$(date +%s%N); "$@" > /dev/null 2>err.txt; local c=$?; echo $(( ($(date +%s%N)-a)/1000000 )); [ $c = 0 ] || { echo "exit $c"; head -c 300 err.txt; }; }
for ff in ffmpeg n8.0/bin/ffmpeg n9.0/bin/ffmpeg; do
  [ -x "$(command -v $ff)" ] || continue; echo "AUDIT == $($ff -version | head -1 | cut -c1-60)"
  $ff -y -loglevel error -f lavfi -i "testsrc2=s=1920x1080:r=24:d=15,noise=alls=12:allf=t" -an -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p v.mp4; ls -la v.mp4 | awk '{print "AUDIT video bytes " $5}'
  A="-f f32le -ar 48000 -ac 2 -i a.f32le"; AF="-c:a aac -b:a 192k -af aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
  for r in 1 2 3; do
    echo "AUDIT round $r: start $(t $ff -version) | as now $(t $ff -y -loglevel error -i v.mp4 $A -map 0:v:0 -map 1:a:0 -c:v copy $AF -movflags +faststart+use_metadata_tags o.mp4) | sound alone $(t $ff -y -loglevel error $A $AF a.m4a) | both copied $(t $ff -y -loglevel error -i v.mp4 -i a.m4a -map 0:v:0 -map 1:a:0 -c copy -movflags +faststart+use_metadata_tags o2.mp4) | copied, no faststart $(t $ff -y -loglevel error -i v.mp4 -i a.m4a -map 0:v:0 -map 1:a:0 -c copy o3.mp4)"
  done
  # One ffmpeg, the sound through a second pipe that gets its first byte only after the last picture.
  rm -f vp ap one.mp4; mkfifo vp ap
  $ff -y -loglevel error -f lavfi -i "testsrc2=s=1920x1080:r=24:d=15" -f rawvideo -pix_fmt rgb24 - 2>/dev/null > frames.rgb
  a=$(date +%s%N)
  timeout 60 $ff -y -loglevel error -f rawvideo -pix_fmt rgb24 -s:v 1920x1080 -r 24 -i vp -f f32le -ar 48000 -ac 2 -i ap -map 0:v:0 -map 1:a:0 -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p $AF -movflags +faststart+use_metadata_tags one.mp4 & p=$!
  exec 9<>ap; ( timeout 40 cat frames.rgb > vp; echo $? > fed ); echo "AUDIT pictures fed: exit $(cat fed) after $(( ($(date +%s%N)-a)/1000000 )) ms"; cat a.f32le >&9; exec 9>&-; wait $p; echo "AUDIT one ffmpeg, late sound: exit $? after $(( ($(date +%s%N)-a)/1000000 )) ms, $(stat -c %s one.mp4 2>/dev/null) bytes"
done
