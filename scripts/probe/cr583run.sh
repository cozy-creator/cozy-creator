#!/bin/bash
# run.sh <rental> <results folder> <part…>: cr-583 (#5861) on a card, on a rental that has had session.sh's `setup` (/srv/card, the user q4 with FLUX.3 Klein), while nothing else runs on it. It rents and ends nothing.
# setup: both builds. About 8 minutes with pictures (14 at most), update 5 (9 at most): estimates. pictures: pictures.py, whose head says what it does. update: the rental's own Cozy gets the RC and then cr-583, as `soundwave` did on 25 December; last of all, since the machine keeps that build.
# Limits, set before: a file that differs from the RC's; a library of NVIDIA's that isn't from the package's folder; the 858 MB downloaded again; a warm picture over 3% slower; a run fails.
set -euo pipefail
M=$1; mkdir -p "$2"; TO=$(cd "$2" && pwd); shift 2; H=$(cd "$(dirname "$0")" && pwd); R=cozy-creator/cozy-creator; S=/srv/card; KLEIN=black-forest-labs/flux-3-klein@0.1.0
on() { cozy machine ssh "$M" -- "$@"; }
setup() { # dev-build.yaml's artifacts: cozy-linux-<arch> and its .sha256
    local name run what commit id url; echo "set -euo pipefail; S=$S" > "$TO/setup.sh"
    while read -r name run what commit; do id=$(gh api "repos/$R/actions/runs/$run/artifacts" --jq "[.artifacts[]|select(.name==\"$what\" and .expired==false)][0].id")
        url=$(curl -sS -o /dev/null -w '%{redirect_url}' -K - "https://api.github.com/repos/$R/actions/artifacts/$id/zip" <<< "header = \"Authorization: Bearer $(gh auth token)\""); case $url in https://*) ;; *) echo "no link for $what" >&2; return 1;; esac
        echo "D=\$(mktemp -d -p /srv); curl -fsS --retry 3 -o \$D/a.zip '$url'; mkdir \$D/x; python3 -I -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \$D/a.zip \$D/x; (cd \$D/x && sha256sum -c --quiet *.sha256; rm *.sha256); mkdir -p \$S/$name/bin; install -m755 \$D/x/cozy-linux-* \$S/$name/bin/cozy; rm -rf \$D; \$S/$name/bin/cozy --version | grep -F '+g${commit:0:8}' || { echo 'WRONG COMMIT: $name'; exit 3; }" >> "$TO/setup.sh"
    done < <(grep -v '^#' "$H/builds.txt"); echo "chmod -R a+rX \$S" >> "$TO/setup.sh"; on bash -s < "$TO/setup.sh"; rm "$TO/setup.sh"
    tar -C "$H" -cf - pictures.py -C "$H/../cr-521-drafted-round-20261224" cudnn.sh | on "mkdir -p $S/cr583-in; tar -x -C $S/cr583-in"; on "cat > $S/nvidia.py" < "$H/../next-card-20261225/nvidia.py"; }
pictures() { on "python3 -I $S/cr583-in/pictures.py q4 $S/package-base/bin/cozy $S/package/bin/cozy" < /dev/null; }
there() { on 'cd /usr/local/lib/cozy; ldconfig; echo "beside the kernels: $(ls strassen | grep -cE "lib(cudnn|cublas|cudart|nvrtc)") files of NVIDIA'"'"'s; packages: $(find /usr/local/lib/cozy /var/lib/cozy /root -maxdepth 7 -type d -path "*/cuda-runtime/*" 2>/dev/null | cut -c1-80 | tr "\n" " "); the loader finds cuDNN in: $(ldconfig -p | grep libcudnn | sed "s/.*=> //" | xargs -r -n1 dirname | sort | uniq -c | tr -s " \n" " "); received $(cat /sys/class/net/*/statistics/rx_bytes | paste -sd+ | sed "s/$/\n/" | python3 -c "print(eval(input()) // 1000000)") MB so far"' < /dev/null; }
numbers() { on 'ls /usr/local/lib/cozy/strassen | grep -cE "lib(cudnn|cublas|cudart|nvrtc)"; cat /sys/class/net/*/statistics/rx_bytes | python3 -c "import sys; print(sum(map(int, sys.stdin)) // 1000000)"' < /dev/null | tr -d '\r' | tr '\n' ' '; echo; } # NVIDIA's files beside the kernels, MB received so far
update() { local name run what commit bin beside had now no=""
    on "bash $S/card.sh stop" < /dev/null; cozy model install $KLEIN --on "$M" -y < /dev/null 2>&1 | tail -1; there
    while read -r name run what commit; do
        rm -rf "$TO/$name"; gh run download "$run" -R $R -n "$what" -D "$TO/$name"; (cd "$TO/$name" && sha256sum -c --quiet ./*.sha256 && rm ./*.sha256); bin=$(ls "$TO/$name"/cozy-linux-*); chmod +x "$bin"
        cozy machine update "$M" --engine "$bin" -y < /dev/null 2>&1 | tail -2; on "setsid python3 -I $S/nvidia.py /usr/lib/x86_64-linux-gnu /usr/local/lib \$(find /usr/local/lib/cozy /var/lib/cozy /root -maxdepth 7 -type d -path '*/cuda-runtime/*') > $S/cr583-opened.txt 2>&1 & echo \$! > $S/cr583-watch.pid" < /dev/null
        cozy new --unencrypted --no-open "$TO/project-$name" < /dev/null > /dev/null # one for each build, or the second gets the first one's picture from memory
        (cd "$TO/project-$name" && cozy run flux.3-klein/generate_turbo --on "$M" --no-enhance -o "$TO/$name-out" 'prompt=A red lighthouse on a cliff at dawn, photograph' megapixels=1 aspect_ratio=1:1 seed=41 < /dev/null 2>&1 | tail -1) || no="$no; $name: the run failed"
        echo "$name: $(find "$TO/$name-out" -type f -exec sha256sum {} + | cut -c1-12 | tr '\n' ' ')"; there; on "kill \$(cat $S/cr583-watch.pid); sort $S/cr583-opened.txt | uniq -c" < /dev/null | tee "$TO/$name-opened.txt"; read -r beside had < <(numbers)
        [ -n "$(find "$TO/$name-out" -type f)" ] || no="$no; $name: no picture"
    done < <(grep -v '^#' "$H/builds.txt")
    # what the first start with `package`, the last one, left. A worker's maps can't be read on a rental, so this goes by what was opened where
    [ "$beside" = 0 ] || no="$no; $beside of NVIDIA's files lie beside the kernels"; [[ $(grep -oE '/[^ ]*/cuda-runtime/[^ ]*/lib(cudnn|cublasLt)\.so' "$TO/package-opened.txt" | sort -u | xargs -r -n1 dirname | uniq -c) =~ ^\ *2\ [^\ ]+$ ]] || no="$no; cuDNN and cuBLASLt weren't opened in one package's folder"
    ! grep -E '^ *[0-9]+ /' "$TO/package-opened.txt" | grep -v /cuda-runtime/ || no="$no; a library that isn't the package's"
    echo "once more from the start:"; cozy machine update "$M" --gpu-memory-limit off -y < /dev/null 2>&1 | tail -1; there; cozy machine logs "$M" engine -n 0 > "$TO/engine.log"; read -r beside now < <(numbers)
    ((now - had < 100)) || no="$no; the start after it received $((now - had)) MB"; [ -z "$no" ] && echo "RULE: yes" || { echo "RULE: no$no"; return 1; }; }
for p in "$@"; do case $p in setup|pictures|update) ;; *) echo "what is $p?" >&2; exit 2;; esac; done
bad=0; for p in "$@"; do began=$SECONDS; echo "$(date -u +%T) === $p"; rc=0; "$p" 2>&1 | tee "$TO/$p.txt" || rc=$?; echo "$(date -u +%T) $p ended with $rc after $((SECONDS - began)) s"; [ $rc = 0 ] || { bad=1; [ "$p" != setup ] || exit 1; }; done
on "mkdir -p $S/cr583; tar -C $S -czf - cr583" < /dev/null > "$TO/cr583.tgz"; tar -tzf "$TO/cr583.tgz" | wc -l; exit $bad
