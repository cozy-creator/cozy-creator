#!/bin/bash
# cudnn.sh away|back|show, as root: takes the system's cuDNN out of the loader's reach and puts it back, exactly the same files. Stop the engine first.
set -euo pipefail; L=/usr/lib/x86_64-linux-gnu; A=/opt/system-cudnn; C=/etc/ld.so.conf.d/cozy-strassen.conf # an updated rental has all of cuDNN there too
case ${1:-show} in
away) mkdir -p $A; find $L -maxdepth 1 -name 'libcudnn*' -exec mv -nt $A {} +; [ ! -e $C ] || mv -n $C $A/; ldconfig;;
back) [ ! -d $A ] || { find $A -maxdepth 1 -name 'libcudnn*' -exec mv -nt $L {} +; [ ! -e $A/${C##*/} ] || mv -n $A/${C##*/} $C; rmdir $A; }; ldconfig;;
show) ;; *) echo "away, back or show?" >&2; exit 2;; esac
ldconfig -p | grep libcudnn || echo "no cuDNN on the system"
