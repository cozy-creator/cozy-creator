# Suite `bench` (README.md): this pod's group of cells.tsv, each a cold run on its fixed seed and its warm runs on fresh ones,
# between two runs of the reference workload, on a host held to the group's RAM (`skus`). bench.tsv names every run;
# bench.py judges them (check.py in analyze.py; bench.sh's table across groups).
BG=${GROUP:-${SKU}x${GPUS:-1}} FX=$HERE/suites/bench/fixtures
echo "$BG" > bench-group; : > bench.tsv
read -r _ HOST_GIB _ < <(cat "$HERE"/suites/bench/*skus | awk -v g="$BG" '$1 == g')  # skus: the release gate's; matrix-skus
[ -n "${HOST_GIB:-}" ] || { expect bench-group FAIL "no group $BG in suites/bench/*skus"; return 0; }
BENCH_PY=(nice -n 19 uv run -q --no-project --with numpy python -I "$HERE/bench.py")
# Never the caller's stdin: inside the cell loop that is cells.tsv, which an ssh would swallow after the first cell (1a, 11-10).
podsh() { timeout 900 "$CLI" machine ssh "$M" "$1" < /dev/null; }
# retried <cmd...>: again with backoff and jitter while it fails, for about 5 minutes (this computer's cozy restarting).
retried() { local w=2 t=$SECONDS; until "$@"; do [ $((SECONDS - t)) -lt 300 ] || return 1; sleep $((w + RANDOM % (w + 1))); w=$((w * 2 > 60 ? 60 : w * 2)); done; }
# The pod side's scripts, then the host's RAM held to the group's: the rest of the pod's limit is a hog no cozy process can
# take back. One attempt: a pod it cannot hold runs its cells anyway, labelled in host-ram and the table (coordinator 11-10).
podsh "echo $(base64 -w0 "$HERE/suites/bench/pod.sh") | base64 -d > /var/tmp/bench-pod.sh && echo $(base64 -w0 "$HERE/suites/bench/hog.py") |
  base64 -d > /var/tmp/bench-hog.py && echo $(base64 -w0 "$HERE/suites/bench/vram.py") | base64 -d > /var/tmp/bench-vram.py" > pod-copy.log 2>&1 ||
  log "copying the pod scripts: $(tr '\n\r' '  ' < pod-copy.log | tail -c 300)"
if timeout 360 "$CLI" machine ssh "$M" "sh /var/tmp/bench-pod.sh hold $(awk -v g="$HOST_GIB" 'BEGIN {printf "%d", g * 2^30}')" < /dev/null > host.txt 2>&1; then
  echo "held to $HOST_GIB GiB ($(grep -h '^hog ' host.txt))$(grep -h '^SHORT' host.txt | sed 's/^/; /')" > host-ram
  log "host held to $HOST_GIB GiB: $(tr '\n\r' '  ' < host.txt)"
else
  timeout 120 "$CLI" machine ssh "$M" "sh /var/tmp/bench-pod.sh release" < /dev/null > /dev/null 2>&1
  echo "NOT held to $HOST_GIB GiB: $(tr '\n\r' '  ' < host.txt | tail -c 300)" > host-ram
  expect bench-host FAIL "host RAM not held, the cells run on the pod's own: $(cat host-ram)"
fi
podsh "sh /var/tmp/bench-pod.sh gpu" > pod-facts.txt 2> /dev/null || log "no GPU facts: $(tail -c 200 pod-facts.txt)"
# The pod's disk under a direct read (pod.sh disk): one that holds requests and completes none for 10 s or more poisons every
# cold read and paged weight (jeanne 11-11), so it is refused whatever host this is.
podsh "sh /var/tmp/bench-pod.sh disk" >> pod-facts.txt 2> /dev/null
stall=$(sed -n 's/^disk_stall_s=//p' pod-facts.txt)
log "disk: stall ${stall:-?} s on $(sed -n 's/^disk_device=//p' pod-facts.txt), read $(sed -n 's/^disk_read_gbps=//p' pod-facts.txt) GB/s"
if [ -z "$ON" ] && awk -v s="${stall:-0}" 'BEGIN {exit !(s >= 10)}'; then
  echo "disk stalled ${stall} s (requests in flight, none completed)" > host-slow
  expect bench-disk FAIL "$(cat host-slow)"
  exit 1
fi
# Another of the account's controllers can place its runs on this pod: the Hub authorizes every device of the account on each
# rental, and each Calcifer adopts the account's live rentals as its machines. Every 20 s, each run the machine holds that this
# controller has no record of goes to foreign.tsv (epoch ms, run, state); bench.py sets aside every timed run and ComfyUI
# pass one overlaps, so a number here is always one the pod made alone.
( while sleep 20 && kill -0 $$ 2> /dev/null; do
    "$CLI" --json machine show "$M" 2> /dev/null < /dev/null |
      jq -r --arg t "$(date +%s%3N)" '.status.runs[]? | select(.run == null) | [$t, .id, .state] | @tsv' >> foreign.tsv 2> /dev/null
  done ) &
# refs <args>: the pictures a cell's prompts mention (<still>, <lead>, <photo>, <teapot>), as the run's own references.
refs() {
  local nf out=()
  for nf in "still $HERE/ref/seed.jpg" "lead $HERE/ref/seed.jpg" "photo $FX/lighthouse.jpg" "teapot $FX/teapot.jpg"; do
    [[ $1 != *"<${nf%% *}>"* ]] || out+=("{\"name\":\"${nf%% *}\",\"image\":\"${nf#* }\"}")
  done
  [ ${#out[@]} = 0 ] || printf " references:='[%s]'" "$(IFS=,; echo "${out[*]}")"
}
ln -sfn "$HERE/suites/bench/calibrate" "$OUT/bench-calibrate"
ONLY_ASKED=$ONLY ONLY=  # --only names bench cells, each run of which is a gate cell of its own name
cell calibrate-before ./bench-calibrate/measure seed:="$R"
if ! "${BENCH_PY[@]}" admit "$OUT" > admit.txt 2>&1; then
  if [ "$HOST" -lt 3 ] && [ -z "$ON" ]; then
    # Another class of pod: ended, and the gate starts again on the next host (gate.sh `again`).
    ONLY=$ONLY_ASKED; echo "pod out of range: $(paste -sd';' admit.txt)" > host-slow
    expect bench-pod FAIL "$(cat host-slow)"
    exit 1
  fi
  # The third host, or the machine --on named, runs whatever it is: labelled, and what runs on the same pod still compares.
  expect bench-pod FAIL "host $HOST${ON:+ ($ON)} runs anyway, out of range: $(paste -sd';' admit.txt)"
else
  expect bench-pod PASS "$(paste -sd';' admit.txt)"
fi
# A capped cell runs on a card of that size, as ComfyUI does: Cozy's executors leave the GPU (one restart), then a holder
# process takes all but `cap` GiB (vram.py). Each run's row carries the holder's MiB, which bench.py takes off its peak.
CAPNOW=off HELD=0 LEVEL_OK=1
# ingroup <cells.tsv group>: this pod's group, or one of its comma-separated `*<suffix>` patterns (bench.py in_group).
ingroup() { local p; for p in ${1//,/ }; do [ "$p" = "$BG" ] || { [ "${p:0:1}" = '*' ] && [[ $BG == *"${p:1}" ]]; } && return 0; done; return 1; }
# build: this computer's cozy, the version and the file's digest: the laptop may be rebuilt mid-run (a dev install), and
# each run says which build sent it, and which the machine ran.
build() { local f; f=$(readlink -f "$(command -v "$CLI")" 2>/dev/null); echo "$("$CLI" --version 2>/dev/null | awk '{print $2}')@$(sha256sum "$f" 2>/dev/null | cut -c1-12)"; }
# vary <args> <i>: warm run i gets its own prompt, the cold run's and a fixed phrase, so neither engine reuses the last
# request's text encoding (Paul 09-30; an LM's question stays as it is); comfy.py hands ComfyUI each run's prompt.
VARY=("at dawn" "in light rain" "in deep winter" "under a full moon" "in late autumn")
vary() {
  local v=${VARY[$((($2 - 1) % ${#VARY[@]}))]}
  sed -E "s/prompt=\"([^\"]*)\"/prompt=\"\\1, $v\"/; s/\"description\":\"([^\"]*)\"/\"description\":\"\\1 The scene is set $v.\"/; s/\"high_level_description\":\"([^\"]*)\"/\"high_level_description\":\"\\1, $v\"/" <<< "$1"
}
# wait_gpu_ready <before_ms>: after a engine restart (`machine update --gpu-memory-limit off`), wait until the restarted
# machine is reachable, ready, and reports every GPU in service (`out_of_service` cleared after foreign_at_start's 2 s
# NVML poll sees exiting executors release CUDA memory). Starting vram.py before that traps GPU 0 out of service.
wait_gpu_ready() {
  local before=${1:-0} i
  for i in $(seq 30); do
    if "$CLI" --json machine show "$M" 2> /dev/null < /dev/null |
      jq -e --argjson before "$before" '
        .unreachable == null
        and .status.phase == "ready"
        and ($before == 0 or (.status.started_at_ms // 0) > $before)
        and (.status.gpus | length) > 0
        and all(.status.gpus[]; (.out_of_service // "") == "" and (.memory_limit_bytes // 0) == 0)
      ' > /dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}
while IFS=$'\t' read -r name group cap warm seed target args before _; do
  [ "${name:0:1}" != '#' ] && ingroup "$group" || continue
  [ -z "$ONLY_ASKED" ] || [[ $ONLY_ASKED == *",$name,"* ]] || continue
  want=off; [ "$cap" = - ] || want=$cap
  if [ "$want" != "$CAPNOW" ]; then
    [ "$CAPNOW" = off ] || podsh "sh /var/tmp/bench-pod.sh vram off" > /dev/null 2>&1
    before_ms=$("$CLI" --json machine show "$M" 2> /dev/null < /dev/null | jq -r '.status.started_at_ms // 0' 2> /dev/null || true)
    [[ ${before_ms:-} =~ ^[0-9]+$ ]] || before_ms=0
    if ! retried "$CLI" machine update "$M" --gpu-memory-limit off -y < /dev/null > "restart-$want.log" 2>&1; then
      log "restart for $want: $(tail -c 300 "restart-$want.log")"
      before_ms=0
    fi
    gpu_ready=1
    if ! wait_gpu_ready "$before_ms"; then
      gpu_ready=0
      log "restart for $want: GPU not ready/in-service after 60 s: $("$CLI" --json machine show "$M" 2> /dev/null < /dev/null | jq -c '{unreachable, phase: .status.phase, started_at_ms: .status.started_at_ms, gpus: [.status.gpus[]? | {index, out_of_service, memory_limit_bytes}]}' 2> /dev/null || true)"
    fi
    HELD=0 LEVEL_OK=1
    if [ "$want" = off ]; then
      podsh "sh /var/tmp/bench-pod.sh vram off" > /dev/null 2>&1
    elif [ "$gpu_ready" = 0 ]; then
      LEVEL_OK=0; log "no ${want} GiB holder: GPU did not come back in service after restart"
    elif line=$(podsh "sh /var/tmp/bench-pod.sh vram $((want * 1073741824))" 2>&1) && read -r _ held free _ <<< "$line" && [ "${held:-x}" -ge 0 ] 2>/dev/null; then
      HELD=$((held / 1048576))
      log "a ${want} GiB card: holder $HELD MiB, $((free / 1048576)) MiB free ($line)"
    else
      LEVEL_OK=0; log "no ${want} GiB holder: $line"
    fi
    CAPNOW=$want
  fi
  if [ "$LEVEL_OK" = 0 ]; then expect "$name" FAIL "no holder for a ${want} GiB card"; continue; fi
  t=$(pkg "${target%/*}" "${target##*/}")
  for ((i = 0; i <= warm; i++)); do
    s=; [ "$seed" = - ] || s="seed:=$((seed + 100000 * i))"
    if [ "$before" != - ]; then
      b=${before%% *}
      eval "cell \"\$name-before-\$i\" \"\$(pkg \${b%/*} \${b##*/})\" ${before#* } seed:=$((RANDOM + 1000000))"
    fi
    a=$args; [ "$i" = 0 ] || [[ $target == */ask ]] || a=$(vary "$args" "$i")
    b=$(build)
    eval "cell \"\$name-\$i\" \"\$t\" $a $s$(refs "$a")"
    [ "$(build)" = "$b" ] || b="$b>$(build)"
    mv=$("$CLI" --json machine show "$M" 2> /dev/null < /dev/null | jq -r '"\(.status.version // "?") \(.status.executor_backend // "strassen"):\((.status.executor_sha256 // "")[0:12])"')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$([ "$i" = 0 ] && echo cold || echo warm)" "$name-$i" "$HELD" "$b" "$mv" >> bench.tsv
  done
  read -r held want_bytes < <(podsh "sh /var/tmp/bench-pod.sh check" 2>/dev/null)
  [ "${held:-0}" -ge "${want_bytes:-0}" ] || expect "$name-host" FAIL "the host hog shrank to ${held:-?} of ${want_bytes:-?} bytes: this cell ran on more RAM"
done < "$HERE/suites/bench/cells.tsv"
[ "$CAPNOW" = off ] || podsh "sh /var/tmp/bench-pod.sh vram off" > /dev/null 2>&1
cell calibrate-after ./bench-calibrate/measure seed:="$R"
ONLY=$ONLY_ASKED
podsh "cat /var/tmp/memavail.log" > memavail.log 2>/dev/null  # the hog stays: comfyui.sh runs under it, and the pod ends after
