#!/bin/bash
# prove.sh <cozy>: folders that can't be seen for a moment. Needs sudo, strace, sqlite3.
set -u; C=$1; export NO_COLOR=1; umask 077; TOP=$(mktemp -d); PORT=19100
home() { export HOME=$TOP/$1 XDG_RUNTIME_DIR=$TOP/$1/run; mkdir -p "$HOME/run" "$HOME/.cozy"; chmod 700 "$HOME" "$HOME/run" "$HOME/.cozy"; }
holder() { find "$HOME" -name calcifer.lock.holder 2> /dev/null | head -1; }
up() { PORT=$((PORT + 1)); $C open --port $PORT --json > /dev/null 2>&1; for i in $(seq 40); do [ -n "$(holder)" ] && break; sleep 0.5; done; }
down() { local h; h=$(holder); [ -z "$h" ] || sudo kill "$(jq -r .pid "$h")"; sleep 3; }
api() { local h; h=$(holder); curl -s -m 60 -X "$1" -H "Authorization: Bearer $(jq -r .token "$h")" -H 'Content-Type: application/json' ${3:+-d "$3"} "http://$(jq -r .address "$h")/v1/projects$2"; }
enc() { jq -rn --arg p "$1" '$p|@uri'; }
id_in() { sqlite3 "file:$1/project.db?mode=ro" "SELECT value FROM meta WHERE key='id'" 2>&1 | tail -c 9; }
code_in() { sqlite3 "file:$1/project.db?mode=ro" "SELECT value FROM meta WHERE key='code'" 2>&1; }
keys_in() { sqlite3 "file:$1/project.db?mode=ro" "SELECT group_concat(key) FROM (SELECT key FROM project_keys ORDER BY ord)" 2>&1; }
says() { jq -c '{id:(.id // null | if . then .[-8:] else null end),error:(.error.code // null),said:(.said // null)}|with_entries(select(.value!=null and .value!=[]))' 2> /dev/null || echo '-'; }
listed() { api GET '' | jq -c '[.projects[] | {name, id:(.id[-8:]), away:(.away // false)}]' 2>&1 | head -c 700; echo; }
drive() { [ -f "$TOP/$1.img" ] || { truncate -s 200M "$TOP/$1.img"; mkfs.ext4 -q "$TOP/$1.img"; }; sudo mkdir -p "$TOP/$1"; sudo mount -o loop "$TOP/$1.img" "$TOP/$1"; sudo chown "$(id -u)" "$TOP/$1"; }

echo "== 2a: the look at project.db fails once, then works"
for when in 1 2 3; do
  home "a$when"; up; mkdir "$TOP/film$when"; api POST "" "{\"path\":\"$TOP/film$when\",\"unencrypted\":true}" | says; down; echo "before $(id_in "$TOP/film$when") $(code_in "$TOP/film$when")"
  home "b$when"; PORT=$((PORT + 1))
  sudo -E strace -u "$(id -un)" -f -qq -o "$TOP/strace$when" -P "$TOP/film$when/project.db" -e trace=statx,newfstatat -e inject=statx:error=EIO:when=$when $C open --port $PORT --json > /dev/null 2>&1 &
  for i in $(seq 60); do [ -n "$(holder)" ] && break; sleep 0.5; done; sleep 1
  api POST "" "{\"path\":\"$TOP/film$when\",\"unencrypted\":true}" | says; down; echo "after  $(id_in "$TOP/film$when") $(code_in "$TOP/film$when")"; grep -c INJECTED "$TOP/strace$when"
done
echo "== 2b: made where its drive isn't mounted"
home c; drive d2; up; api POST "" "{\"path\":\"$TOP/d2/film\",\"unencrypted\":true}" | says; echo "on the drive $(id_in "$TOP/d2/film")"; sleep 4; down; sudo umount "$TOP/d2"; sudo chown "$(id -u)" "$TOP/d2"; up; api POST "" "{\"path\":\"$TOP/d2/film\",\"unencrypted\":true}" | says; down

one() { # <what> <away> <back>: a project on a drive, a copy of it elsewhere
  home "o-$1"; drive "d-$1"; O=$TOP/d-$1/film K=$TOP/k-$1/film; up; api POST "" "{\"path\":\"$O\",\"unencrypted\":true}" | says; sleep 4; mkdir -p "$TOP/k-$1"; cp -a "$O" "$K"; echo "original $(id_in "$O") $(code_in "$O") $(keys_in "$O")"
  [ -n "${SHUT:-}" ] && down; eval "$2"; [ -n "${SHUT:-}" ] && up; [ -n "${LIST:-}" ] && listed
  echo "the copy opened: $(api GET "/$(enc "$K")/address" | says) $(api GET "/$(enc "$K")" | says)"; echo "the copy has $(id_in "$K") $(keys_in "$K")"
  eval "$3"; echo "the original opened: $(api GET "/$(enc "$O")/address" | says) $(api GET "/$(enc "$O")" | says)"; sleep 4; echo "the original has $(id_in "$O") $(code_in "$O") $(keys_in "$O")"; listed; down; sudo umount "$TOP/d-$1" 2> /dev/null; }
echo "== 2c: no rights to look"
home e; up; mkdir -m 000 "$TOP/Holiday film"; api POST "" "{\"path\":\"$TOP/Holiday film\",\"unencrypted\":true}" | jq -c '{code:.error.code,message:.error.message,remedy:.error.remedy}'; chmod 700 "$TOP/Holiday film"; ls -A "$TOP/Holiday film" | wc -l; down
[ "${ONLY:-}" = 2 ] && exit 0
echo "== 1a: unmounted"; one a 'sleep 3; sudo umount "$TOP/d-a" || sudo umount -l "$TOP/d-a"' 'drive d-a'
echo "== 1b: unmounted, listed"; LIST=1 one b 'sleep 3; sudo umount -l "$TOP/d-b"' 'drive d-b'
echo "== 1c: no rights"; one c 'chmod 000 "$TOP/d-c"' 'chmod 700 "$TOP/d-c"'
echo "== 1d: shut meanwhile"; SHUT=1 one d 'sudo umount "$TOP/d-d"' 'drive d-d'

echo "== 3: the list while a drive is away"
three() { home "l-$1"; drive "e-$1"; up; api POST "" "{\"path\":\"$TOP/e-$1/plain\",\"unencrypted\":true}" | says; echo abc > "$HOME/pass"; $C new "$TOP/e-$1/shut" --passphrase-file "$HOME/pass" --no-open --json 2>&1 | says; $C lock "$TOP/e-$1/shut" > /dev/null 2>&1; sleep 4; listed; eval "$2"; echo away; listed; eval "$3"; echo back; listed; api GET "/$(enc "$TOP/e-$1/plain")/address" | says; listed; down; sudo umount "$TOP/e-$1" 2> /dev/null; }
three a 'sudo umount -l "$TOP/e-a"' 'drive e-a'
three b 'chmod 000 "$TOP/e-b"' 'chmod 700 "$TOP/e-b"'
three c 'mv "$TOP/e-c/plain" "$TOP/e-c/gone"' 'mv "$TOP/e-c/gone" "$TOP/e-c/plain"'
echo "== 3d: another drive in the same place, then the first again"
is() { stat -c '%d:%i made %W' "$TOP/e-d"; }
three d 'is; down; sudo umount "$TOP/e-d"; echo "none there: $(is)"; drive other; sudo umount "$TOP/other"; sudo mount -o loop "$TOP/other.img" "$TOP/e-d"; echo "the other: $(is)"; up' 'down; sudo umount "$TOP/e-d"; drive e-d; echo "the first: $(is)"; up'
