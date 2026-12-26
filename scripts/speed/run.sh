#!/bin/bash
# run.sh <part>...: the newest published RC build of cozy (release profile, the built page inside), an isolated home, a scratch project, Chrome.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); export W=${RUNNER_TEMP:?}/speed; mkdir -p "$W/out"
# BUILD=<sha>: a development build of that commit instead, for one whose page needs its own Calcifer.
if [ -n "${BUILD:-}" ]; then
  git fetch -q --depth 1 origin "$BUILD"; git worktree add -q "$RUNNER_TEMP/build" "$BUILD"; mkdir -p "$RUNNER_TEMP/build/web/app/dist"; echo '<!doctype html><title>x</title>' > "$RUNNER_TEMP/build/web/app/dist/index.html"
  (cd "$RUNNER_TEMP/build" && cargo build --locked -p cozy --bin cozy --features dev-unpinned-kernels > "$W/out/build.log" 2>&1) || { tail -40 "$W/out/build.log"; exit 1; }
  cp "$RUNNER_TEMP/build/target/debug/cozy" "$W/cozy"; rm -rf "$RUNNER_TEMP/build/target"; echo "built $BUILD"
else
base=https://github.com/cozy-creator/cozy-creator/releases/download/rc-0.30.0
curl -fsSL "$base/SHA256SUMS" -o "$W/sums"
read -r sum name < <(grep -E 'cozy-.*linux-x86_64$' "$W/sums" | head -1)
curl -fsSL "$base/${name//+/%2B}" -o "$W/cozy"; echo "$sum  $W/cozy" | sha256sum -c -; chmod +x "$W/cozy"
fi
sudo apt-get install -y -qq ffmpeg >/dev/null 2>&1 || { sudo apt-get update -qq; sudo apt-get install -y -qq ffmpeg >/dev/null; }
python3 -m venv "$W/venv"; "$W/venv/bin/pip" -q install playwright numpy pillow
# DISK=<ms>: the home and the projects on a disk that takes that long for each write, as a full or failing one does; 0 until a part disk=<ms>.
delay() { sz=$(sudo blockdev --getsz "$loop"); echo "0 $sz delay $loop 0 0 $loop 0 $1"; }
if [ -n "${DISK:-}" ]; then
  sudo modprobe dm-delay || { sudo apt-get install -y -qq "linux-modules-extra-$(uname -r)" >/dev/null; sudo modprobe dm-delay; }
  truncate -s 12G "$W.img"; loop=$(sudo losetup -f --show "$W.img"); delay 0 | sudo dmsetup create slow; sudo mkfs.ext4 -q /dev/mapper/slow; mkdir -p "$W.d"; sudo mount /dev/mapper/slow "$W.d"; sudo chown "$(id -u)" "$W.d"; cp -a "$W"/. "$W.d"/; export W=$W.d
fi
# PAGES="mine=<sha> base=<sha>": those commits' pages, built, served by the same Calcifer; a part page=<name> picks one.
if [ -n "${PAGES:-}" ]; then
  npm install -g pnpm@11.0.0 >/dev/null 2>&1
  for one in $PAGES; do src=$RUNNER_TEMP/src-${one%%=*}; git fetch -q --depth 1 origin "${one#*=}"; git worktree add -q "$src" "${one#*=}"; # Calcifer fetches only /src/ and the like of Vite, so that's where the built files go.
    (cd "$src/web/app" && { pnpm install --frozen-lockfile --ignore-scripts && pnpm exec tsc --noEmit -p . && node --test tests/*.test.mjs && pnpm exec vite build --assetsDir src; } > "$src.log" 2>&1 || { tail -40 "$src.log"; exit 1; }); done
  one=${PAGES%% *}; ln -sfn "$RUNNER_TEMP/src-${one%%=*}/web/app/dist" "$RUNNER_TEMP/page"
  (cd "$RUNNER_TEMP/src-${one%%=*}/web/app" && nohup pnpm exec vite preview --host 127.0.0.1 --port 5173 --strictPort --outDir "$RUNNER_TEMP/page" > "$W/out/vite.log" 2>&1 &)
  mkdir -p "$W/home/.cozy"; printf 'dev = true\n[calcifer]\ndevelopment_web = "127.0.0.1:5173"\n' > "$W/home/.cozy/config.toml"
  timeout 60 bash -c 'until curl -sf http://127.0.0.1:5173/ >/dev/null; do sleep 1; done' || { cat "$W/out/vite.log"; exit 1; }
fi
nproc; free -g | sed -n 2p; google-chrome --version
# A part is its script's name, with settings before it: HOLD=1,writes
for part in "$@"; do set=()
  if [[ $part == disk=* ]]; then sync; sudo dmsetup suspend slow; delay "${part#disk=}" | sudo dmsetup reload slow; sudo dmsetup resume slow; echo "one small write and sync:"; for _ in 1 2 3; do dd if=/dev/zero of="$W/t" bs=4k count=1 conv=fsync 2>&1 | tail -1; done; continue; fi
  if [[ $part == page=* ]]; then ln -sfn "$RUNNER_TEMP/src-${part#page=}/web/app/dist" "$RUNNER_TEMP/page"; export PAGE=${part#page=}; echo "PAGE $PAGE"; continue; fi
  case $part in *,*) IFS=, read -ra set <<< "${part%,*}" ;; esac; echo "PART $part"; env "${set[@]}" "$W/venv/bin/python" "$here/${part##*,}.py" || { echo "PART $part ended $?"; bad=1; }; done
exit "${bad:-0}"
