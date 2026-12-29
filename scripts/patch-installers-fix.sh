#!/usr/bin/env bash
# patch-installers-fix.sh <dir>: the installers in <dir> run `cozy doctor --fix` once cozy is in place (cl-1030), which installs the
# system packages cozy needs (asking once on the terminal before sudo, else saying the command) and fetches what cozy otherwise
# fetches at first need. Its stdin is never the piped script, and nothing it says or exits with fails the install. Then they name the
# next step, `cozy open`, by its whole path in sh, whose terminal doesn't have cozy on its PATH yet (cl-1849).
# patch-installers.sh runs it; an installer that has it is left as it is. Fails when dist's text moved.
set -euo pipefail
sh=$1/cozy-installer.sh ps=$1/cozy-installer.ps1
export FIX='    "$_install_dir/cozy" doctor --fix < /dev/null || true
    say ""
    say "Open Cozy in your browser with: $_install_dir/cozy open"'
grep -q -F 'cozy" doctor --fix < /dev/null' "$sh" || perl -pi -e 's/^(    say "cozy is installed in .*")$/$1\n$ENV{FIX}/' "$sh"
test "$(grep -c -F -e 'cozy" doctor --fix < /dev/null' -e 'cozy open"' "$sh")" = 2
export PSFIX='  try { & (Join-Path $dest_dir "cozy.exe") doctor --fix } catch { Write-Information "cozy doctor --fix: $_" }
  $global:LASTEXITCODE = 0
  Write-Information ""
  Write-Information "Open Cozy in your browser with: cozy open"'
grep -q -F '(Join-Path $dest_dir "cozy.exe") doctor --fix' "$ps" || perl -pi -e 's/^(  Write-Information "cozy is installed in .*")\r?$/$1\n$ENV{PSFIX}/' "$ps"
test "$(grep -c -F -e '(Join-Path $dest_dir "cozy.exe") doctor --fix' -e 'with: cozy open"' "$ps")" = 2
