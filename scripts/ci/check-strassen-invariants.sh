#!/usr/bin/env bash
# Mandatory Strassen v1 architecture invariants guard (cr-410 Wave 5, Owner decision 2026-12-18).
# Pure bash — ZERO Python! Wired into .github/workflows/ci.yaml alongside scripts/memory-safety.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LC_ALL=C

failures=0
fail() {
  echo "ERROR: $1" >&2
  failures=$((failures + 1))
}

# 1. Zero legacy *_app.rs / model_app.rs / dispatch.rs / edit_frame.rs or AppRegistry / enum ModelFamily
#    in crates/cozy-runtime/src/.
legacy_files="$(
  find crates/cozy-runtime/src -type f \( \
    -name '*_app.rs' -o -name 'model_app.rs' -o -name 'dispatch.rs' -o -name 'edit_frame.rs' \
  \) | sort
)"
if [[ -n "$legacy_files" ]]; then
  fail "Legacy runtime files forbidden after cr-410 Wave 5 hardcut:"
  echo "$legacy_files" >&2
fi

legacy_symbols="$(
  git grep -nE '\b(AppRegistry|enum ModelFamily|trait ModelApp|trait ErasedModelApp|DispatchRoute::LegacyFamily|PreparedCallKind::LegacyApp)\b' -- \
    'crates/cozy-runtime/src/' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$legacy_symbols" ]]; then
  fail "Legacy ModelApp / AppRegistry / ModelFamily symbols forbidden in crates/cozy-runtime/src/:"
  echo "$legacy_symbols" >&2
fi

# 2. Zero hand-maintained crates/api/builtins/*.json (all builtins project from cozy-model-catalog).
if [[ -d crates/api/builtins ]]; then
  builtin_jsons="$(find crates/api/builtins -type f -name '*.json' | sort)"
  if [[ -n "$builtin_jsons" ]]; then
    fail "Hand-maintained crates/api/builtins/*.json files are forbidden:"
    echo "$builtin_jsons" >&2
  fi
fi

# 3. Zero faer anywhere (xs-282 removed the vendored SVDQ fitter), and zero faer or pulp
#    dependencies in cozytensors (Cargo.toml and Cargo.lock).
faer_lock_bad="$(grep -nE '^name = "faer(-[a-z0-9_-]+)?"$' Cargo.lock || true)"
if [[ -n "$faer_lock_bad" || -e vendor/faer ]]; then
  fail "Forbidden faer package in Cargo.lock or vendor/faer:"
  echo "$faer_lock_bad" >&2
fi

cozytensors_toml_bad="$(
  grep -nE '(^|[^a-zA-Z0-9_-])(faer|pulp)([^a-zA-Z0-9_-]|$)' crates/cozytensors/Cargo.toml \
    | grep -vE '^[0-9]+:\s*#' || true
)"
if [[ -n "$cozytensors_toml_bad" ]]; then
  fail "Forbidden faer/pulp dependency in crates/cozytensors/Cargo.toml:"
  echo "$cozytensors_toml_bad" >&2
fi

cozytensors_lock_bad="$(
  awk '
    /^\[\[package\]\]$/ { pkg = ""; in_deps = 0; next }
    /^name = "/ {
      pkg = $0
      sub(/^name = "/, "", pkg)
      sub(/"$/, "", pkg)
      seen_pkg[pkg] = 1
      next
    }
    /^dependencies = \[/ { in_deps = 1; next }
    in_deps && /^\]/ { in_deps = 0; next }
    in_deps && /^ "/ {
      dep = $0
      sub(/^ "/, "", dep)
      sub(/[ "].*$/, "", dep)
      if (pkg != "" && dep != "") {
        n = ++deg[pkg]
        adj[pkg, n] = dep
      }
    }
    END {
      if (!seen_pkg["cozytensors"]) {
        print "MISSING_ROOT: cozytensors not found in Cargo.lock"
        exit 0
      }
      head = 1; tail = 1
      q[tail++] = "cozytensors"
      vis["cozytensors"] = 1
      parent["cozytensors"] = ""
      while (head < tail) {
        u = q[head++]
        for (i = 1; i <= deg[u]; i++) {
          v = adj[u, i]
          if (v == "faer" || v == "pulp") {
            path = v
            cur = u
            while (cur != "") {
              path = cur " -> " path
              cur = parent[cur]
            }
            print path
          }
          if (!vis[v]) {
            vis[v] = 1
            parent[v] = u
            q[tail++] = v
          }
        }
      }
    }
  ' Cargo.lock
)"
if [[ -n "$cozytensors_lock_bad" ]]; then
  fail "Forbidden direct or transitive faer/pulp dependency under cozytensors in Cargo.lock:"
  echo "$cozytensors_lock_bad" >&2
fi

# 4. #![forbid(unsafe_code)] enforced on core safe crates and 100% of ModelPlugin crates/modules.
required_forbid_files=(
  crates/cozytensors/src/lib.rs
  crates/strassen-model/src/lib.rs
  crates/models/qwen-lm/src/lib.rs
  crates/cozy-eval/src/main.rs
)

for f in "${required_forbid_files[@]}"; do
  if [[ ! -f "$f" ]]; then
    fail "Expected safe crate/module missing: $f"
  elif ! grep -qE '^#!\[forbid\(unsafe_code\)\]' "$f"; then
    fail "Missing #![forbid(unsafe_code)] in $f"
  fi
done

model_checked=0
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  model_checked=$((model_checked + 1))
  if ! grep -qE '^#!\[forbid\(unsafe_code\)\]' "$f"; then
    fail "Missing #![forbid(unsafe_code)] in model crate/plugin file: $f"
  fi
done < <(find crates/models -maxdepth 3 -type f \( -name 'lib.rs' -o -name 'plugin.rs' -o -name 'plugin_*.rs' \) | sort)
if [[ "$model_checked" -eq 0 ]]; then
  fail "Expected model crate/plugin files under crates/models, found 0"
fi

# No model may depend on a private Strassen module.
model_internal_uses() {
  find crates/models -type f -name '*.rs' -exec awk '
    FNR == 1 { pending = "" }
    {
      sub(/\/\/.*/, "")
      gsub(/[[:space:]]+/, "")
      if (pending == "" && !index($0, "strassen")) next
      pending = pending $0
      if (pending ~ /strassen::internal([^[:alnum:]_]|$)/ ||
          pending ~ /strassen::\{([^;]*,)?internal([^[:alnum:]_]|$)/) {
        print FILENAME ":" pending
        pending = ""
      } else if (index(pending, ";") || length(pending) > 2048) {
        pending = ""
      }
    }
  ' {} + | sort
}
unexpected_internal="$(model_internal_uses)"
if [[ -n "$unexpected_internal" ]]; then
  fail "New strassen::internal dependency in a model crate. Use a public Strassen API."
  printf '%s\n' "$unexpected_internal" >&2
fi

# 5. Shrink-only allowlist of existing scripts/*.py files; fail loudly on any NEW .py file outside
#    sdk/python/ (legacy e2e/ + release-gate/ suites retired in xs-274).
allowed_scripts_py=(
  scripts/ci/check-timers-and-env.py
  scripts/ci/test_check_timers_and_env.py
  scripts/oracle-parity.py
  scripts/prepare-securefs.py
  scripts/restart-calcifer-when-idle.py
)

is_allowed_py() {
  local path="$1"
  case "$path" in
    sdk/python/*)
      return 0
      ;;
  esac
  local allowed
  for allowed in "${allowed_scripts_py[@]}"; do
    if [[ "$path" == "$allowed" ]]; then
      return 0
    fi
  done
  return 1
}

unexpected_py=""
while IFS= read -r pyfile; do
  [[ -z "$pyfile" ]] && continue
  if ! is_allowed_py "$pyfile"; then
    unexpected_py+="$pyfile"$'\n'
  fi
done < <(git ls-files --cached --others --exclude-standard -- '*.py' | sort -u)

if [[ -n "$unexpected_py" ]]; then
  fail "New Python script(s) forbidden outside sdk/python/ (shrink-only allowlist in scripts/ci/check-strassen-invariants.sh):"
  printf '%s' "$unexpected_py" >&2
fi

# 6. Ban manual PreparedInt8Input / PreparedFp8Input / forward_prepared* in model & component crates
#    (Linear::forward / forward_into automatically share quantized activations via QuantActCache).
forbidden_prepared_input="$(
  git grep -nE '\b(PreparedInt8Input|PreparedFp8Input|prepare_int8_input|prepare_fp8_input|forward_prepared|forward_prepared_into|forward_prepared_fp8|forward_prepared_fp8_into)\b' -- \
    'crates/models/' 'crates/strassen-components/' \
    | grep -vE '^[^:]+:[0-9]+:\s*//' || true
)"
if [[ -n "$forbidden_prepared_input" ]]; then
  fail "Manual PreparedInt8Input / PreparedFp8Input / forward_prepared* APIs are forbidden in crates/models/* and crates/strassen-components/* (use plain Linear::forward / forward_into):"
  echo "$forbidden_prepared_input" >&2
fi

if [[ "$failures" -ne 0 ]]; then
  echo "Strassen v1 architecture invariants FAILED ($failures violation(s))." >&2
  exit 1
fi

echo "Strassen v1 architecture invariants OK (0 legacy apps, 0 hand-maintained builtins, 0 faer, 0 pulp in cozytensors, 100% #![forbid(unsafe_code)] on plugins, shrink-only .py allowlist intact)."
