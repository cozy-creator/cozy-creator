#!/bin/bash
# ways.sh <cozy>: folders with one id. A number for each, and + or -.
set -u; C=$1 N=0; export HOME=$(mktemp -d) NO_COLOR=1; mkdir -p "$HOME/run" "$HOME/.cozy"; chmod 700 "$HOME/run" "$HOME/.cozy"; export XDG_RUNTIME_DIR=$HOME/run; cd "$HOME"; umask 077; echo abc > pass
holder() { find "$HOME" -name calcifer.lock.holder 2> /dev/null | head -1; }
api() { local h; h=$(holder); curl -s -m 60 -X "$1" -H "Authorization: Bearer $(jq -r .token "$h")" -H 'Content-Type: application/json' ${3:+-d "$3"} "http://$(jq -r .address "$h")/v1/projects/$2"; }
enc() { jq -rn --arg p "$1" '$p|@uri'; }
views() { grep -c "$HOME" /proc/mounts; }
short() { jq -c '{id:(if .id then "id" else null end),state:(.state // .vault.state),error:(.error.code // null)}|with_entries(select(.value!=null))' 2> /dev/null || echo '-'; }
# one <what> <commands>: a project A, open, and B, a copy of its folder made while it was shut.
one() { local n=$1; shift; mkdir "$HOME/$n"; A=$HOME/$n/A B=$HOME/$n/B
  $C new "$A" --passphrase-file pass --no-open --json > /dev/null 2>&1; ID=$(api GET "$(enc "$A")/address" | jq -r .id); $C lock "$A" > /dev/null 2>&1; cp -r "$A" "$B"; [ "${SHUT:-}" ] || $C unlock "$A" --passphrase-file pass > /dev/null 2>&1
  N=$((N + 1)); eval "$*" > /dev/null 2>&1; api POST "$ID/vault" '{"action":"lock"}' > /dev/null; sleep 3; [ "$(views)" = 0 ] && echo "$N +" || echo "$N -"
  for x in "$A" "$B" "$HOME/$n/C"; do [ -d "$x" ] && $C lock "$x" > /dev/null 2>&1; done; }
$C open --port 18900 --json > /dev/null 2>&1
one address 'api GET "$(enc "$B")/address" | short'
one state 'api GET "$(enc "$B")" | short; api GET "$(enc "$B")/vault" | short'
one open '$C open "$B" --json | jq -c .error.code; (cd "$B"; $C status --json | jq -c ".error.code // .state")'
one unlock '$C unlock "$B" --passphrase-file pass --json | jq -c ".error.code // .vault.state"'
one lock '$C lock "$B" --json | jq -c ".error.code // .vault.state"'
one again '$C new "$B" --passphrase-file pass --no-open --json | jq -c ".error.code"; $C encrypt "$B" --json 2> /dev/null | head -c 0'
one passphrase '(cd "$B"; $C vault passphrase --passphrase-file "$HOME/pass" --json | jq -c ".error.code"; $C vault rotate --passphrase-file "$HOME/pass" --json | jq -c ".error.code"; $C vault decrypt --json | jq -c ".error.code")'
one moved 'mv "$A" "$HOME/$n/C"; sleep 2; $C vault status --json | head -c 0; api GET "$(enc "$HOME/$n/C")/vault" | short'
one replaced 'mv "$A" "$HOME/$n/C"; mv "$B" "$A"; sleep 2; api GET "$(enc "$A")/vault" | short'
one replaced-asked 'mv "$A" "$HOME/$n/C"; mv "$B" "$A"; $C unlock "$A" --passphrase-file pass --json | jq -c ".error.code // .vault.state"; api GET "$(enc "$HOME/$n/C")/address" | short'
one link 'ln -s "$A" "$HOME/$n/L"; api GET "$(enc "$HOME/$n/L")/address" | short; $C unlock "$HOME/$n/L" --passphrase-file pass --json | jq -c ".error.code // .vault.state"'
one restarted 'kill -9 "$(jq -r .pid "$(holder)")"; sleep 3; $C open --port 18900 --json | head -c 0; sleep 3; api GET "$(enc "$B")/vault" | short; $C unlock "$B" --passphrase-file pass --json | jq -c ".error.code // .vault.state"'
SHUT=1 one copy-first '$C unlock "$B" --passphrase-file pass --json | jq -c ".error.code // .vault.state"; $C lock "$A" --json | jq -c ".error.code // .vault.state"; api GET "$(enc "$A")/address" | short'
SHUT=1 one renamed 'api PUT "$(enc "$B")/name" "{\"name\":\"C\"}" | short; $C unlock "$A" --passphrase-file pass --json | jq -c ".error.code // .vault.state"; api PUT "$(enc "$HOME/$n/C")/name" "{\"name\":\"B\"}" | short'
one deleted 'api DELETE "$(enc "$B")" | short'
h=$(holder); [ -z "$h" ] || kill "$(jq -r .pid "$h")"
