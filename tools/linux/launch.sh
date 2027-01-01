#!/bin/sh
set -eu
umask 077
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec "$root/local/runtime/bin/python3.12" -I -B -X utf8 "$root/tools/linux/launch.py" "$@"
