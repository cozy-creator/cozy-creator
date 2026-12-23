#!/usr/bin/env bash
# cl-1459 manual consumer check. Pass a built cozy and a new directory for the fixtures.
# `ffmpeg` on PATH makes and reads the fixtures. The command itself runs with nothing on PATH, on Cozy's own copy.
set -euo pipefail
cozy=$(realpath "${1:?path to cozy}")
mkdir "${2:?new fixture directory}"
cd "$2"
ff=(ffmpeg -v error -nostdin -filter_threads 1 -threads 1)
clip() {
    "${ff[@]}" -f lavfi -i "color=$1:s=96x64:r=12:d=1" "${@:3}" \
        -c:v libx264 -threads 1 -pix_fmt yuv420p -colorspace bt709 -color_trc bt709 "$2"
}
clip black source.mp4 -f lavfi -i 'sine=frequency=440:duration=1' -c:a aac
clip white take.mp4
clip white shifted.mp4 -output_ts_offset 1
clip white gamut.mp4 -bsf:v h264_metadata=colour_primaries=9
# A vertical mirror carries a display matrix with zero reported rotation (FFmpeg 6+).
"${ff[@]}" -display_vflip -i take.mp4 -c copy flipped.mp4
"${ff[@]}" -f lavfi -i "nullsrc=s=96x64,format=gray,geq=lum='if(lt(X,32),0,if(lt(X,64),128,255))'" \
    -frames:v 1 -threads 1 mask.png
"${ff[@]}" -f lavfi -i "nullsrc=s=96x64,format=gray,geq=lum=0" -frames:v 1 -threads 1 empty.png
"${ff[@]}" -f lavfi -i "nullsrc=s=96x64:r=12:d=1,format=gray,geq=lum='255*eq(N,5)'" \
    -threads 1 -c:v ffv1 pulse.mkv
media() { env PATH=/nonexistent "$cozy" media composite "$@"; }
composite() { media --json --source source.mp4 "$@"; }
replace() { composite --take take.mp4 --mask mask.png "$@"; }
replace --start-frame 2 --end-frame 8 --fade-frames 1 -o result.mp4
composite --preview --mask mask.png -o preview.mp4
composite --take take.mp4 --mask pulse.mkv -o pulse.mp4
composite --take take.mp4 --mask empty.png -o kept.mp4
cmp source.mp4 kept.mp4
"${ff[@]}" -i take.mp4 -c copy -f matroska disguised.mp4
# Core samples in the three bands, independent of the implementation. Allow
# two 8-bit levels for the BT.709 round trip through the final lossy encode.
for file in result preview pulse; do
    "${ff[@]}" -i "$file.mp4" -an -threads 1 -pix_fmt rgb24 -f rawvideo - |
        od -An -v -tu1 | awk -v file="$file" '
        { for (i=1;i<=NF;i++) {
            k=n++; c=k%3; p=int(k/3); x=p%96; y=int(p/96)%64; frame=int(p/(96*64))
            if(y!=32 || x%32!=16) continue
            intensity=x<32?0:(x<64?128:255)
            if(file=="pulse") expected=frame==5?255:0
            if(file=="result") expected=frame<2||frame>=8?0:(frame==2||frame==7?int((intensity+1)/2):intensity)
            if(file=="preview") expected=(c==0?255:(c==1?0:150))*intensity/510
            if($i<expected-2 || $i>expected+2){ print file,frame,x,c,$i,expected; failed=1 }
        }}
        END {exit (failed || n!=12*96*64*3)}'
done
# Saturated bars with no colour tags. The protected left half must come back as it was, read as BT.709.
bars() {
    "${ff[@]}" -f lavfi -i "color=$1:s=$2:r=12:d=0.5" -f lavfi -i "color=$3:s=$2:r=12:d=0.5" -filter_complex \
        "hstack,scale=out_color_matrix=bt709:out_range=limited,format=yuv420p,setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown" \
        -c:v libx264 -crf 8 -threads 1 "$4"
}
bars red 640x720 lime bare.mp4
bars blue 640x720 blue bare-take.mp4
bars red 320x360 lime bare-small.mp4
"${ff[@]}" -f lavfi -i "nullsrc=s=1280x720,format=gray,geq=lum='255*gte(X,640)'" -frames:v 1 -threads 1 half.png
"${ff[@]}" -f lavfi -i "nullsrc=s=640x360,format=gray,geq=lum=255" -frames:v 1 -threads 1 small.png
test -z "$(ffprobe -v error -show_entries stream=color_space -of default=nw=1:nk=1 bare.mp4 | grep -v unknown)"
media --source bare.mp4 --take bare-take.mp4 --mask half.png -o coloured.mp4
# The middle of each half, decoded as BT.709.
halves() {
    "${ff[@]}" -i "$1" -frames:v 1 -vf 'scale=in_color_matrix=bt709,format=rgb24' -f rawvideo - |
        od -An -v -tu1 -w3 | awk -v half="$2" 'NR==360*1280+320+640*half { print $1, $2, $3 }'
}
for half in 0 1; do
    from=bare.mp4; ((half)) && from=bare-take.mp4
    awk -v want="$(halves $from $half)" -v got="$(halves coloured.mp4 $half)" 'BEGIN {
        n=split(want, w); split(got, g)
        for (c=1;c<=3;c++) if (n!=3 || g[c]<w[c]-2 || g[c]>w[c]+2) { print "colour: want", want, "got", got; exit 1 } }'
done
test "$(ffprobe -v error -show_entries stream=color_space,color_transfer,color_primaries -of csv=p=0 coloured.mp4)" = bt709,bt709,bt709
for file in source result; do
    ffprobe -v error -select_streams a -show_entries stream=time_base:packet=pts,dts,duration,data_hash \
        -show_data_hash sha256 -of compact "$file.mp4" > "$file.audio"
done
test -s source.audio
cmp source.audio result.audio
reject(){ if "$@"; then echo "Unexpectedly succeeded: $*" >&2;exit 1;fi; }
cp source.mp4 saved.mp4
reject media --source disguised.mp4 --take take.mp4 --mask empty.png -o invalid.mp4
test ! -e invalid.mp4
reject replace -o source.mp4
cmp saved.mp4 source.mp4
reject replace --end-frame 13 -o invalid.mp4
reject replace --start-frame 2 --end-frame 6 --fade-frames 3 -o invalid.mp4
for bad in shifted flipped gamut; do
    reject composite --take "$bad.mp4" --mask mask.png -o invalid.mp4
    test ! -e invalid.mp4
done
reject media --source bare-small.mp4 --preview --mask small.png -o invalid.mp4
test ! -e invalid.mp4
test -z "$(find . -name '.cozy_media_*' -print)"
echo "PASS: mask intensity, frame range, fade, preview, moving mask, untagged colour, source audio, no-op and refusals"
