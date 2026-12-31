#!/bin/bash
# two.sh <source>: two films at once, in both sizes and under three loads.
set -uo pipefail; S=$1; W=$RUNNER_TEMP/w; mkdir -p "$W"
cut() { ffmpeg -hide_banner -loglevel error -y -ss "$2" -t "$3" -i "$S" -f lavfi -i "sine=frequency=$4:duration=$3:sample_rate=48000" -map 0:v:0 -map 1:a -vf "scale=$5:force_original_aspect_ratio=increase:flags=bicubic,crop=$5,fps=24,format=yuv420p" -c:v libx264 -preset veryfast -crf 18 -g 24 -c:a aac -movflags +faststart -shortest "$W/$1.mp4"; ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,bit_rate -of csv=p=0 "$W/$1.mp4" | tr '\n' ' '; echo; }
cut fhd-own 150 11 220 1920:1080; cut fhd-over 300 7 440 1920:1080; cut uhd-own 150 11 220 3840:2160; cut uhd-over 300 7 440 3840:2160
echo "$(nproc) cores"
for load in calm nice busy; do
  case $load in busy) n=$(($(nproc) * 2)) by=;; nice) n=$(($(nproc) * 4)) by="nice -n 19";; *) n=0 by=;; esac
  held=; for _ in $(seq $n); do $by bash -c 'while :; do :; done' & held="$held $!"; done; sleep 2
  for size in fhd uhd; do timeout 400 node trial/two.mjs "$size $load" "$W/$size-own.mp4" "$W/$size-over.mp4"; done
  [ -z "$held" ] || kill $held; sleep 2
done
