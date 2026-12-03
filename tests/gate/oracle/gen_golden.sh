#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# gen_golden.sh - the golden vectors of the kernel oracle, regenerated from the upstream base. Its exit status is the
# verdict.
#
#   bash tests/gate/oracle/gen_golden.sh <out-dir>
#   bash tests/gate/oracle/gen_golden.sh --check <dir>
#
# Builds the ARM32 reference a32 the way the gate does: "git archive b22d839" + patches/0001-ffts_trig-double_t-typo.patch
# (never the work tree), CMake with the ARM32 config A options of lib.sh and the toolchain file toolchains/
# arm32-gnueabihf.cmake. Links g1_gen.c with ld --wrap on the ten neon_static_* kernels against its libffts.a, with
# the compile flags of that build, and runs it under qemu-arm, three processes in parallel:
#   golden_n32-1024.g1v and manifest_n32-1024.txt   N = 2^5...2^10, both signs (write footprint checked)
#   golden_big.g1v                                  N = 2^5...2^16, both signs (write footprint checked)
#   golden_huge.g1v                                 N = 2^17, 2^18, both signs (no footprint check)
# Every generator process must exit 0 (no write outside a call's region, no leaf word left unwritten) and report no
# sentinel word left after its transforms. Then the four files must equal SHA256SUMS (next to this script,
# sha256sum --check --strict): pins that belong to exactly these size ranges; the small file's pin is the hash of the
# reference copy with which the oracle was first validated.
# --check <dir>: only that hash check, of the four files in <dir> (for files restored from a cache, and for the
# gate's negative control).
# <out-dir> must lie outside every git work tree; the build goes to <out-dir>/build, the files to <out-dir>.
# Exit status: 0 the four files equal their pins; 3 a file differs or is missing (reference drift: compare nothing);
# 1 a generator process failed; 2 infrastructure (a tool, the base commit, the patch, the build, a usage error).
set -euo pipefail
export LC_ALL=C
umask 022
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
GATE=$(cd "$HERE/.." && pwd -P)
# shellcheck source=tests/gate/lib.sh
. "$GATE/lib.sh"

usage() { echo "usage: bash tests/gate/oracle/gen_golden.sh <out-dir> | --check <dir>" >&2; exit 2; }
err() { echo "gen_golden.sh: $*" >&2; exit 2; }

# check <dir>: the four files in <dir> against SHA256SUMS; prints the check's lines; returns 0 or 3
check() {
    local n st=0
    n=$(grep -c . "$HERE/SHA256SUMS" || true)
    [ "$n" = 4 ] || { echo "SHA256SUMS must pin exactly four files, it has $n lines"; return 3; }
    (cd "$1" && sha256sum --check --strict "$HERE/SHA256SUMS") 2>&1 || st=$?
    [ "$st" = 0 ] || return 3
}

case ${1:-} in
    --check)
        [ $# = 2 ] && [ -d "$2" ] || usage
        st=0; check "$2" || st=$?
        exit "$st" ;;
    '' | -*) usage ;;
esac
[ $# = 1 ] || usage
for t in git cmake patch sha256sum arm-linux-gnueabihf-gcc qemu-arm; do
    command -v "$t" > /dev/null || err "missing tool: $t"
done
OUT=$(realpath -m "$1")
anc=$OUT
while [ ! -d "$anc" ]; do anc=$(dirname "$anc"); done
if [ "$(git -C "$anc" rev-parse --is-inside-work-tree 2>/dev/null || true)" = true ]; then
    err "the output directory must not lie inside a git work tree: $OUT"
fi
REPO=$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null) || err "gen_golden.sh must lie in a git work tree"
git -C "$REPO" cat-file -e "$GATE_BASE^{commit}" 2> /dev/null || err "the upstream base b22d839 is not in the repository"
mkdir -p "$OUT"
rm -rf "$OUT/build" "$OUT"/golden_n32-1024.g1v "$OUT"/manifest_n32-1024.txt "$OUT"/golden_big.g1v "$OUT"/golden_huge.g1v
WORK=$OUT/build
mkdir -p "$WORK/src" "$WORK/b" "$WORK/log"
BUILD_JOBS=$(nproc 2>/dev/null || echo 4)

# the reference a32: b22d839 + the double_t fix, ARM32 config A
git -C "$REPO" archive "$GATE_BASE" | tar -x -C "$WORK/src" --one-top-level=p || err "git archive b22d839"
patch -s -d "$WORK/src/p" -p1 --fuzz=0 < "$GATE/patches/0001-ffts_trig-double_t-typo.patch" > "$WORK/log/patch.log" 2>&1 ||
    err "patches/0001-ffts_trig-double_t-typo.patch does not apply (log: $WORK/log/patch.log)"
a32_args "$GATE/toolchains/arm32-gnueabihf.cmake"
build a32 "$WORK/src/p" "${A32[@]}"
built a32 || err "the a32 build failed (logs: $WORK/log/a32.cfg, $WORK/log/a32.build)"
F=$(static_flags "$WORK/b/a32")
[ -n "$F" ] || err "no compile flags of the a32 build"
WRAP=()
for k in e_f e_i o_f o_i x4_f x4_i x8_f x8_i x8_t_f x8_t_i; do WRAP+=("-Wl,--wrap=neon_static_$k"); done
# shellcheck disable=SC2086
arm-linux-gnueabihf-gcc $F -I"$HERE" "$HERE/g1_gen.c" "$HERE/g1v.c" "$WORK/b/a32/libffts.a" -lm -static "${WRAP[@]}" \
    -o "$WORK/g1_gen" > "$WORK/log/g1_gen.link" 2>&1 || err "cannot link g1_gen (log: $WORK/log/g1_gen.link)"
echo "a32 built (b22d839 + the double_t fix, ARM32 config A); g1_gen linked with --wrap on the ten neon_static_* kernels"

# the generator, three processes
gen() {   # gen <name> <g1_gen arguments...>: runs in $OUT; output in build/log/gen.<name>.{txt,rc}
    local name=$1 st=0
    shift
    (cd "$OUT" && qemu-arm "$WORK/g1_gen" "$@") > "$WORK/log/gen.$name.txt" 2>&1 || st=$?
    echo "$st" > "$WORK/log/gen.$name.rc"
}
gen small 5 10 golden_n32-1024.g1v build/final_small.bin manifest_n32-1024.txt 16 &
gen big 5 16 golden_big.g1v build/final_big.bin - 16 &
gen huge 17 18 golden_huge.g1v build/final_huge.bin - 0 &
wait
bad=0
for name in small big huge; do
    rc=$(cat "$WORK/log/gen.$name.rc" 2> /dev/null || echo missing)
    nt=$(grep -c '^N=.* footprint_violations=0 leaf_unwritten_words=0$' "$WORK/log/gen.$name.txt" || true)
    sl=$(tail -n 1 "$WORK/log/gen.$name.txt" 2> /dev/null || true)
    echo "g1_gen $name: exit $rc, $nt transforms without a footprint violation or an unwritten leaf word; $sl"
    [ "$rc" = 0 ] && [ "$sl" = 'sentinel words left after transforms: 0' ] || bad=1
done
[ "$bad" = 0 ] || { echo "gen_golden.sh: a generator process failed (logs: $WORK/log/gen.*.txt)" >&2; exit 1; }
st=0; check "$OUT" || st=$?
exit "$st"
