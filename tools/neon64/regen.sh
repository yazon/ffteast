#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# regen.sh - regenerate the AArch64 static NEON kernels from tools/upstream/neon_static.s.
#
#   bash tools/neon64/regen.sh <out-dir> [--plain] [--include-dir DIR] [--src FILE] [--cpp CMD]
#
# Writes <out-dir>/neon64_static_e.S, neon64_static_o.S and neon64_static_x.S in the
# neon64_asm.h form (gen_dsplit.py --func e|o, gen_x48.py), then runs the symbolic
# checkers on the written files (check_eo.py for e and o; check_x48.py --mode final-state
# --form fused for x). The generators' other outputs (mapping rows, counts, statistics)
# and logs go to <out-dir>/aux/.
# These three files are the committed kernels src/neon64_static_{e,o,x}.S.
#
#   --plain            also writes the x kernels in the plain form (gen_x48.py --form plain), whose
#                      results are those of the A32 source bit for bit, as
#                      <out-dir>/plain/neon64_static_x.S, and checks them (check_x48.py: the
#                      final-state mode on the six functions, and the trace mode on x4, which keeps
#                      the A32 access order); the three files above do not change
#   --include-dir DIR  directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of
#                      this tree); the e/o generator checks its plan offsets against it
#   --src FILE         the A32 source (default: tools/upstream/neon_static.s of this tree)
#   --cpp CMD          C preprocessor driver of the checkers (default: gcc)
#
# Output: one line per generator and per check. Exit 0 if every file was written and
# every check reports EQUIVALENT, 1 if a generator or a check failed, 2 on usage errors.

set -euo pipefail
export LC_ALL=C

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd "$HERE/../.." && pwd -P)

usage() {
    echo "usage: regen.sh <out-dir> [--plain] [--include-dir DIR] [--src FILE] [--cpp CMD]" >&2
    exit 2
}

OUT=
PLAIN=0
INC=$ROOT/src
SRC=$ROOT/tools/upstream/neon_static.s
CPP=gcc
while [ $# -gt 0 ]; do
    case $1 in
        --plain)       PLAIN=1; shift ;;
        --include-dir) [ $# -ge 2 ] || usage; INC=$2; shift 2 ;;
        --src)         [ $# -ge 2 ] || usage; SRC=$2; shift 2 ;;
        --cpp)         [ $# -ge 2 ] || usage; CPP=$2; shift 2 ;;
        -*)            usage ;;
        *)             [ -z "$OUT" ] || usage; OUT=$1; shift ;;
    esac
done
[ -n "$OUT" ] || usage
[ -f "$SRC" ] || { echo "regen.sh: no such file: $SRC" >&2; exit 2; }
for h in neon64_asm.h ffts_asm_offsets.h; do
    [ -f "$INC/$h" ] || { echo "regen.sh: $h not found in $INC (use --include-dir)" >&2; exit 2; }
done
command -v python3 > /dev/null || { echo "regen.sh: python3 not found" >&2; exit 2; }

PY=(python3 -I -B)
mkdir -p "$OUT/aux"
rc=0

run() {    # run <description> <log> <command...>: one line, the command's output in <log>
    local d=$1 log=$2
    shift 2
    if "$@" > "$log" 2>&1; then
        echo "ok: $d"
    else
        echo "FAILED: $d (see $log)"
        rc=1
    fi
}

for f in e o; do
    run "gen_dsplit.py --func $f" "$OUT/aux/gen_$f.log" \
        "${PY[@]}" "$HERE/gen_dsplit.py" --src "$SRC" --func "$f" --out "$OUT/aux/$f" \
        --include-dir "$INC" --cpp "$CPP"
    if [ -f "$OUT/aux/$f/${f}_dsplit.S" ]; then
        cp "$OUT/aux/$f/${f}_dsplit.S" "$OUT/neon64_static_$f.S"
    fi
done
run "gen_x48.py --form fused" "$OUT/aux/gen_x.log" \
    "${PY[@]}" "$HERE/gen_x48.py" --form fused --src "$SRC" --out "$OUT/aux/x" --include-dir "$INC" --cpp "$CPP"
if [ -f "$OUT/aux/x/x48.S" ]; then
    cp "$OUT/aux/x/x48.S" "$OUT/neon64_static_x.S"
fi
if [ "$PLAIN" = 1 ]; then
    mkdir -p "$OUT/plain"
    run "gen_x48.py --form plain" "$OUT/aux/gen_x_plain.log" \
        "${PY[@]}" "$HERE/gen_x48.py" --form plain --src "$SRC" --out "$OUT/aux/x_plain" --include-dir "$INC" --cpp "$CPP"
    if [ -f "$OUT/aux/x_plain/x48.S" ]; then
        cp "$OUT/aux/x_plain/x48.S" "$OUT/plain/neon64_static_x.S"
    fi
fi

check() {    # check <file> <command...>: prints the checker's first line
    local f=$1 r c=0
    shift
    if [ ! -f "$f" ]; then
        echo "FAILED: $(basename "$f") was not written"; rc=1; return
    fi
    r=$("$@" 2>&1) || c=$?
    printf '%s\n' "${r%%$'\n'*}"
    if [ "$c" != 0 ]; then
        sed -n '2,6p' <<< "$r"
        rc=1
    fi
}
for f in e o; do
    check "$OUT/neon64_static_$f.S" "${PY[@]}" "$HERE/check_eo.py" --src "$SRC" --func "$f" \
        --asm "$OUT/neon64_static_$f.S" --include-dir "$INC" --cpp "$CPP"
done
check "$OUT/neon64_static_x.S" "${PY[@]}" "$HERE/check_x48.py" --mode final-state --form fused --src "$SRC" \
    --asm "$OUT/neon64_static_x.S" --include-dir "$INC" --cpp "$CPP"
if [ "$PLAIN" = 1 ]; then
    check "$OUT/plain/neon64_static_x.S" "${PY[@]}" "$HERE/check_x48.py" --mode final-state --form plain --src "$SRC" \
        --asm "$OUT/plain/neon64_static_x.S" --include-dir "$INC" --cpp "$CPP"
    check "$OUT/plain/neon64_static_x.S" "${PY[@]}" "$HERE/check_x48.py" --kernels x4 --src "$SRC" \
        --asm "$OUT/plain/neon64_static_x.S" --include-dir "$INC" --cpp "$CPP"
fi

exit $rc
