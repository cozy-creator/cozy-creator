#!/usr/bin/env bash
# cr-583 on Windows: see where.py.
set -uo pipefail
O=$RUNNER_TEMP/out; say() { echo "$*" | tee -a "$O/result"; }; T=$(cygpath -u "$RUNNER_TEMP")
for f in crates/strassen-kernels/scripts/bundle_cuda_runtime.sh crates/strassen-kernels/TOOLCHAIN-PINS.toml; do git show HEAD:$f > $f; done
mkdir -p "$T/bin"; printf '#!/usr/bin/env bash\n7z x -y "$3" -o"${@: -1}" > /dev/null\n' > "$T/bin/unzip"; chmod +x "$T/bin/unzip"; export PATH="$T/bin:$PATH"
bash crates/strassen-kernels/scripts/bundle_cuda_runtime.sh windows-x86_64 "$T/w.tar.gz" > "$O/bundle.log" 2>&1 || { tail -20 "$O/bundle.log"; exit 1; }
mkdir -p "$T/pkg" "$T/pathother"; tar -xzf "$T/w.tar.gz" -C "$T/pkg"; rm "$T/w.tar.gz"; ls "$T/pkg" | tr '\n' ' '; pkg=$(cygpath -w "$T/pkg")
run() { say " $1"; PATH="$2:$PATH" python "$RUNNER_TEMP/where.py" "$pkg" "$3" 2>&1 | tee -a "$O/result"; }
say "== another cuDNN only on PATH, after Cozy's"; cp "$T"/pkg/*.dll "$T/pathother/"; run "Cozy's folder first on PATH" "$T/pkg:$T/pathother" path
say "== another one in System32 too"; mv "$T"/pathother/*.dll /c/Windows/System32/; run "Cozy's folder first on PATH" "$T/pkg" path; run "and SetDllDirectory" "$T/pkg" dir; run "SetDllDirectory without PATH" "/c/Windows" dir
