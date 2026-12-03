#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# run_gate.sh - the gate of ffteast. Its exit status is the verdict.
#
#   bash tests/gate/run_gate.sh [--tier quick|full|release] [--stages H,S0,S6,S7,R,S8,RT] <work-dir>
#        --tier     quick (default; CI: every push to main), full (CI: every pull request into main, and nightly) or
#                   release (CI: manual dispatch; full plus stage RT). The criteria of each tier and their counts are
#                   pinned in tests/gate/expect/<tier>.txt.
#        --stages   run only these stages (comma-separated); S6, S7 and R add S0 (the references and the tool checks),
#                   S8 adds S6 and S7, RT (release tier only) adds S6 and S7. Only the expect entries of the stages
#                   that ran are checked.
#        <work-dir> build, run and log directory; it must not lie inside a git work tree. Its subdirectories of
#                   earlier runs are replaced. Nothing is written into the repository.
#   Internal entry points of the stage S8 controls (they run the same code as the main flow):
#   bash tests/gate/run_gate.sh --check-refs <dir>                          (exit 0, or 3 on reference drift)
#   bash tests/gate/run_gate.sh --check-expect <expect> <record> <stages>   (exit 0 or 1)
#
# Stages (each criterion prints one PASS:, FAIL: or INFO: line; the run ends with "SUMMARY <n> PASS <m> FAIL"):
#   H   publication hygiene: hygiene.sh on b22d839..HEAD, and its self-test (the negative control of H)
#   S0  tools (GCC 13.x for aarch64 and armhf, qemu >= 8.2 with the cortex-a53 and max CPUs, the Android NDK r30 with
#       clang 21.0.0); the upstream base b22d839 is in the repository; the test-only patches apply and change exactly
#       their lines; the toolchain emulators; the references a32, a32n and e3, rebuilt every run from "git archive
#       b22d839" + patches/ (never from the work tree), whose hash files must equal e2e/ref.sha256 (else exit 3;
#       nothing is compared)
#         a32   ARM32 config A: NEON static assembly, -march=armv7-a -mfpu=neon -mfloat-abi=hard -marm, static, qemu-arm
#         a32n  a32 + patches/a32n.patch (the real-transform reference)
#         e3    AArch64 generic C, -DDISABLE_DYNAMIC_CODE=ON -ffp-contract=off, static, qemu-aarch64 -cpu cortex-a53
#   S6  end to end: the library under test is the work tree built as AArch64 generic C with -DDISABLE_DYNAMIC_CODE=ON
#       -DCMAKE_C_FLAGS=-ffp-contract=off, static and shared; e2e/ffts_hash.c run through the public API under
#       qemu-aarch64 -cpu cortex-a53 and compared run by run: complex kinds = a32, real 1-D = a32n, real 1-D and 2-D
#       = e3; every check clean; the shared library gives the static hash file; the numeric error bound; in place
#       = out of place (N <= 16, Bluestein, real 1-D, complex 2-D; also on a32 and e3); full tier: install smoke test
#   S7  Android: the work tree configured with the NDK r30 toolchain file and default options (arm64-v8a; API 37,
#       full tier also API 21) and built with make -k. Upstream does not compile for Android yet, so the criterion
#       pins the known failure: the configure succeeds and the only compiler error of the build is the undeclared
#       'cacheflush' at src/ffts.c:119. The change that fixes it must turn this criterion into the real build checks.
#   R   regression: the work tree's ARM32 config A and x86-64 default builds equal b22d839 (+ the double_t fix) run
#       by run, the ARM32 real 2-D fault included; the source changes against b22d839 are within the allowed list
#   S8  negative controls, each a planted defect that must turn its check red: a changed byte in a reference hash
#       file (exit 3), wrong and missing expect entries, a harness that stops cleanly after half its runs, a planted
#       numeric error, changes outside the allowed-diff list, a toolchain emulator without -cpu cortex-a53, NDK
#       build logs that differ from the known failure; full tier: the library under test built with GCC's default
#       floating-point contraction
#   RT  release toolchains (release tier only; outside the S0 pins, installed only where the release tier runs):
#       the library under test built with GCC 14 for AArch64 (-ffp-contract=off, no fused instruction) and its end
#       to end against the same references as S6; CMake 4 configures the library under test, ARM32 config A, the
#       x86-64 default and the NDK API 37 default without a CMake warning, and builds a library under test that is
#       byte-identical to the CMake 3 build of S6
# Exit status: 0 every criterion passed, 1 a criterion failed, 2 infrastructure (a missing tool, among them the NDK
# and, in the release tier, GCC 14 and CMake 4; a failed reference build; a usage error), 3 reference drift.
# Environment: GATE_JOBS (parallel harness processes, default nproc), GATE_JOB_TIMEOUT (seconds per harness process,
# default 1800); ANDROID_NDK_ROOT or ANDROID_NDK_HOME (the NDK directory; otherwise ndk/30.0.16248370 under
# ANDROID_HOME or ANDROID_SDK_ROOT); release tier: GATE_GCC14 (default aarch64-linux-gnu-gcc-14), GATE_CMAKE4 (the
# CMake 4 executable; required). Host: x86-64 Linux with the Ubuntu 24.04 cross toolchains, qemu-user, cmake,
# python3, pkg-config, and the Android NDK r30.
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
umask 022
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=tests/gate/lib.sh
. "$HERE/lib.sh"

usage() {
    echo "usage: bash tests/gate/run_gate.sh [--tier quick|full|release] [--stages H,S0,S6,S7,R,S8,RT] <work-dir>" >&2
    echo "       bash tests/gate/run_gate.sh --check-refs <dir>" >&2
    echo "       bash tests/gate/run_gate.sh --check-expect <expect> <record> <stages>" >&2
    exit 2
}

# --- internal entry points ------------------------------------------------------------------------------------
case ${1:-} in
    --check-refs)
        [ $# = 2 ] || usage
        st=0; verify_refs "$2" || st=$?
        exit "$st" ;;
    --check-expect)
        [ $# = 4 ] || usage
        st=0; check_expect "$2" "$3" "$4" || st=$?
        exit "$st" ;;
esac

# --- arguments ------------------------------------------------------------------------------------------------
TIER=quick
STAGE_ARG=
while [ $# -gt 1 ]; do
    case $1 in
        --tier) TIER=$2; shift 2 ;;
        --stages) STAGE_ARG=$2; shift 2 ;;
        *) usage ;;
    esac
done
[ $# = 1 ] || usage
case $TIER in
    quick) FULL=0; ALL_STAGES="H S0 S6 S7 R S8" ;;
    full) FULL=1; ALL_STAGES="H S0 S6 S7 R S8" ;;
    release) FULL=1; ALL_STAGES="H S0 S6 S7 R S8 RT" ;;
    *) usage ;;
esac
if [ -z "$STAGE_ARG" ]; then
    STAGES=$ALL_STAGES
else
    sel=" ${STAGE_ARG//,/ } "
    for s in $sel; do case " $ALL_STAGES " in *" $s "*) ;; *) usage ;; esac; done
    case $sel in *" S8 "* | *" RT "*) sel="$sel S6 S7 " ;; esac
    case $sel in *" S6 "* | *" S7 "* | *" R "*) sel="$sel S0 " ;; esac
    STAGES=
    for s in $ALL_STAGES; do case $sel in *" $s "*) STAGES="$STAGES $s" ;; esac; done
    STAGES=${STAGES# }
fi
on() { case " $STAGES " in *" $1 "*) return 0 ;; esac; return 1; }
EXPECT=$HERE/expect/$TIER.txt
[ -f "$EXPECT" ] || die "missing $EXPECT"

REPO=$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null) || die "run_gate.sh must lie in a git work tree"
REPO=$(cd "$REPO" && pwd -P)
WORK=$(realpath -m "$1")
anc=$WORK
while [ ! -d "$anc" ]; do anc=$(dirname "$anc"); done
if [ "$(git -C "$anc" rev-parse --is-inside-work-tree 2>/dev/null || true)" = true ]; then
    die "the work directory must not lie inside a git work tree: $WORK"
fi
mkdir -p "$WORK" || die "cannot create $WORK"
cd "$WORK"
for d in src b h res ref log stage s8 rt h-selftest; do rm -rf "${WORK:?}/$d"; done
mkdir -p src b h res ref log s8 rt
RECORD=$WORK/criteria.txt
: > "$RECORD"
ulimit -c 0
NPROC=$(nproc 2>/dev/null || echo 4)
JOBS=${GATE_JOBS:-$NPROC}
JOB_TIMEOUT=${GATE_JOB_TIMEOUT:-1800}
BUILD_JOBS=4
export WORK JOB_TIMEOUT
export -f run_job
T0=$(date +%s)
since() { echo "$(( $(date +%s) - $1 )) s"; }

HEAD_SHA=$(git -C "$REPO" rev-parse HEAD)
NMOD=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l)
NUNT=$(git -C "$REPO" ls-files --others --exclude-standard | wc -l)
echo "== gate: tier $TIER, stages $STAGES"
info "work tree at HEAD ${HEAD_SHA:0:12} ($(git -C "$REPO" log -1 --format=%s HEAD)), $NMOD modified tracked file(s), $NUNT untracked file(s); $NPROC CPUs, $JOBS parallel harness processes"

# Tools outside the base set, looked up before any stage runs; a missing one is an infrastructure error (exit 2).
# The Android NDK r30: every tier has stage S7, and S0 checks the NDK's version.
NDK_REV=30.0.16248370
NDK=
if on S0 || on S7; then
    NDK=${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}
    if [ -z "$NDK" ]; then
        for sdk in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}"; do
            if [ -n "$sdk" ] && [ -d "$sdk/ndk/$NDK_REV" ]; then NDK=$sdk/ndk/$NDK_REV; break; fi
        done
    fi
    [ -n "$NDK" ] && [ -f "$NDK/build/cmake/android.toolchain.cmake" ] ||
        die "stages S0 and S7 need the Android NDK r30 ($NDK_REV): set ANDROID_NDK_ROOT to its directory"
    NDK=$(cd "$NDK" && pwd -P)
fi
# Stage RT (release tier): GCC 14 for AArch64 and CMake 4, outside the S0 pins. Without them the release tier
# cannot give its verdict, so it stops here with exit 2; it never passes without them.
GCC14=${GATE_GCC14:-aarch64-linux-gnu-gcc-14}
CMAKE4=${GATE_CMAKE4:-}
if on RT; then
    command -v "$GCC14" > /dev/null ||
        die "the release tier needs GCC 14 for AArch64: '$GCC14' not found (Ubuntu 24.04: apt install gcc-14-aarch64-linux-gnu; or set GATE_GCC14)"
    [ -n "$CMAKE4" ] || die "the release tier needs CMake 4: set GATE_CMAKE4 to its cmake executable"
    command -v "$CMAKE4" > /dev/null || die "the release tier needs CMake 4: GATE_CMAKE4 '$CMAKE4' not found"
fi

KIND8="c1d c1d_small bluestein c2d c3d r1d r2d c1d_ip"
KIND7="c1d c1d_small bluestein c2d c3d r1d c1d_ip"         # r2d faults on ARM32 and x86-64 upstream
IPKIND="c1d_small_ip bluestein_ip r1d_ip c2d_ip"
IPPAIR="c1d_small=c1d_small_ip bluestein=bluestein_ip r1d=r1d_ip c2d=c2d_ip"
KIND12="$KIND8 $IPKIND"
KIND_A32="$KIND7 $IPKIND"
FL32="-march=armv7-a -mfpu=neon -mfloat-abi=hard -marm"
TC64=$HERE/toolchains/aarch64-gnu.cmake
TC32=$HERE/toolchains/arm32-gnueabihf.cmake
EMU64="qemu-aarch64;-cpu;cortex-a53;-L;/usr/aarch64-linux-gnu"
EMU32="qemu-arm;-L;/usr/arm-linux-gnueabihf"
HASH=$HERE/e2e/ffts_hash.c

# ==============================================================================================================
if on H; then
    echo "== H publication hygiene"
    t=$(date +%s)
    st=0; r=$(cd "$REPO" && bash "$HERE/hygiene.sh" --ci 2>&1) || st=$?
    printf '%s\n' "$r" > "$WORK/log/h_range.txt"
    printf '%s\n' "$r" | indent
    [ "$st" != 2 ] || die "hygiene.sh --ci: infrastructure error (see the lines above)"
    n=$(grep -oE '^(PASS|FAIL|INFO): H[0-9]+ ' <<< "$r" | awk '{ print $2 }' | sort -u | wc -l)
    verdict H.range "$n" "$st" "hygiene.sh on b22d839..HEAD (exit $st, $n rules reported): $(tail -n 1 <<< "$r")"
    st=0; r=$(cd "$REPO" && bash "$HERE/hygiene.sh" --self-test "$WORK/h-selftest" 2>&1) || st=$?
    printf '%s\n' "$r" > "$WORK/log/h_selftest.txt"
    [ "$st" != 2 ] || { printf '%s\n' "$r" | indent; die "hygiene.sh --self-test: infrastructure error"; }
    nd=$(grep -cE '^PASS: planted X[0-9]+ went red' <<< "$r" || true)
    n=$(( $(grep -c '^PASS: ' <<< "$r" || true) - nd ))
    [ "$st" = 0 ] || grep -E '^FAIL: ' <<< "$r" | indent
    verdict H.selftest "$n" "$st" "hygiene.sh --self-test (exit $st): $n planted cases and clean controls behaved, besides the deny-list controls; $(tail -n 1 <<< "$r")"
    if grep -q '^INFO: deny-list absent' <<< "$r"; then info "H deny-list controls skipped: the list is absent (CI)"
    else info "H deny-list controls: $nd entries planted, each went red"; fi
    info "H: $(since "$t")"
fi

# ==============================================================================================================
if on S0; then
    echo "== S0 tools, base, patches, toolchains"
    t=$(date +%s)
    for tool in git python3 cmake gcc aarch64-linux-gnu-gcc arm-linux-gnueabihf-gcc qemu-aarch64 qemu-arm pkg-config \
                patch sha256sum timeout xargs readelf objdump aarch64-linux-gnu-objdump; do
        command -v "$tool" > /dev/null || die "missing tool: $tool"
    done
    [ "$(uname -m)" = x86_64 ] || die "the gate runs on an x86-64 host (stage R runs x86-64 builds natively)"
    g64=$(aarch64-linux-gnu-gcc -dumpfullversion); g32=$(arm-linux-gnueabihf-gcc -dumpfullversion)
    check S0.gcc 2 "cross compilers GCC 13.x: aarch64-linux-gnu-gcc $g64, arm-linux-gnueabihf-gcc $g32" \
        bash -c "[[ '$g64' == 13.* && '$g32' == 13.* ]]"
    qv() { "$1" --version | sed -nE '1s/.* version ([0-9]+)\.([0-9]+).*/\1 \2/p'; }
    qge() { local v; v=$(qv "$1"); [ -n "$v" ] && [ "${v% *}" -gt 8 -o \( "${v% *}" = 8 -a "${v#* }" -ge 2 \) ]; }
    cpus=$( { qemu-aarch64 -cpu help 2>&1 || true; } | awk '{ print $1 }' | grep -xE 'cortex-a53|max' | sort | tr '\n' ' ' || true)
    st=0; { qge qemu-aarch64 && qge qemu-arm && [ "$cpus" = 'cortex-a53 max ' ]; } || st=1
    verdict S0.qemu 2 "$st" "qemu-aarch64 $(qv qemu-aarch64 | tr ' ' .) (CPUs: $cpus), qemu-arm $(qv qemu-arm | tr ' ' .): both >= 8.2, cortex-a53 and max available"
    info "tools: cmake $(cmake --version | sed -n '1s/.* //p'), $(python3 --version), host gcc $(gcc -dumpfullversion), pkg-config $(pkg-config --version), $(git --version)"
    st=0; git -C "$REPO" cat-file -e "$GATE_BASE^{commit}" 2> /dev/null || st=$?
    verdict S0.base 1 "$st" "the upstream base b22d839 is in the repository"
    [ "$st" = 0 ] || die "the references need b22d839 (fetch the full history)"
    # sources: p = git archive b22d839 + 0001-ffts_trig-double_t-typo.patch; a32n and e3z = p + their test-only patch
    git -C "$REPO" archive "$GATE_BASE" | tar -x -C "$WORK/src" --one-top-level=p || die "git archive b22d839"
    papply() {   # papply <tree> <patch> <expected files> <lines>: applies with --fuzz=0, touches exactly those lines
        local shape st=0
        shape=$(patch_shape "$2")
        patch -s -d "$1" -p1 --fuzz=0 < "$2" > "$WORK/log/patch.${2##*/}.log" 2>&1 || st=$?
        [ "$st" = 0 ] && [ "$shape" = "$3 $4 $4" ]
    }
    check S0.patch_0001 1 "patches/0001-ffts_trig-double_t-typo.patch applies to b22d839 with --fuzz=0 and replaces exactly 1 line of src/ffts_trig.c ($(patch_shape "$HERE/patches/0001-ffts_trig-double_t-typo.patch"))" \
        papply "$WORK/src/p" "$HERE/patches/0001-ffts_trig-double_t-typo.patch" src/ffts_trig.c 1
    cp -a "$WORK/src/p" "$WORK/src/a32n"; cp -a "$WORK/src/p" "$WORK/src/e3z"
    st=0; papply "$WORK/src/a32n" "$HERE/patches/a32n.patch" src/ffts_real.c 4 || st=$?
    nif=$(grep -c '^#if 0$' "$WORK/src/a32n/src/ffts_real.c" || true); nneon=$(grep -c '__ARM_NEON__' "$WORK/src/a32n/src/ffts_real.c" || true)
    [ "$nif" = 4 ] && [ "$nneon" = 0 ] || st=1
    verdict S0.patch_a32n 4 "$st" "patches/a32n.patch applies on top with --fuzz=0: the 4 '#ifdef __ARM_NEON__' of src/ffts_real.c become '#if 0' ($nif '#if 0', $nneon __ARM_NEON__ left)"
    st=0; papply "$WORK/src/e3z" "$HERE/patches/e3z.patch" src/ffts_static.c 2 || st=$?
    z=$(awk '/ffts_constants_32f\[16\]/ { t = "f"; i = 0; next } /ffts_constants_inv_32f\[16\]/ { t = "i"; i = 0; next }
             /^};/ { t = "" } t != "" && /f,?$/ { if ($1 ~ /^-0\.0f/) printf "%s[%d] ", (t == "f" ? "32f" : "inv_32f"), i; i++ }' "$WORK/src/e3z/src/ffts_static.c")
    [ "$z" = "32f[12] inv_32f[13] " ] || st=1
    verdict S0.patch_e3z 2 "$st" "patches/e3z.patch applies on top with --fuzz=0: the -0.0f constants are exactly ${z:-none}"
    st=0; { toolchain_ok "$TC64" "$EMU64" && toolchain_ok "$TC32" "$EMU32"; } || st=1
    verdict S0.toolchains 2 "$st" "toolchain emulators: aarch64-gnu.cmake '$(toolchain_emulator "$TC64")' (Cortex-A53, the Armv8.0-A baseline), arm32-gnueabihf.cmake '$(toolchain_emulator "$TC32")'"
    nrev=$(sed -nE 's/^Pkg\.Revision[[:space:]]*=[[:space:]]*([^[:space:]]+).*/\1/p' "$NDK/source.properties" 2> /dev/null || true)
    nclang=$("$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang" --version 2> /dev/null |
             sed -nE '1s/.*clang version ([0-9][0-9.]*).*/\1/p' || true)
    check S0.ndk 1 "Android NDK: revision ${nrev:-unknown} (r30 is $NDK_REV), clang ${nclang:-unknown} (r30 has 21.0.0)" \
        bash -c "[ '$nrev' = '$NDK_REV' ] && [ '$nclang' = 21.0.0 ]"
    info "S0 checks: $(since "$t")"
fi

# ==============================================================================================================
# sources of the work tree, builds, harness binaries, runs (all stages at once, in parallel)
if on S0 || on S6 || on S7 || on R || on S8 || on RT; then
echo "== builds and harness runs"
t=$(date +%s)
if on S6 || on S7 || on R; then
    mkdir -p "$WORK/src/b"
    (cd "$REPO" && git ls-files -z --cached --others --exclude-standard |
        while IFS= read -r -d '' f; do if [ -e "$f" ] || [ -L "$f" ]; then printf '%s\0' "$f"; fi; done |
        tar --null --no-recursion -T - -cf -) | tar -x -C "$WORK/src/b" || die "cannot copy the work tree"
fi
A32=(-DCMAKE_TOOLCHAIN_FILE="$TC32" -DCMAKE_BUILD_TYPE=Release -DENABLE_NEON=ON -DDISABLE_DYNAMIC_CODE=ON
     "-DCMAKE_C_FLAGS=$FL32" "-DCMAKE_ASM_FLAGS=$FL32" -DCMAKE_EXE_LINKER_FLAGS=-static)
E3=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DCMAKE_BUILD_TYPE=Release -DDISABLE_DYNAMIC_CODE=ON "-DCMAKE_C_FLAGS=-ffp-contract=off"
    -DCMAKE_EXE_LINKER_FLAGS=-static)
LUT=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DCMAKE_BUILD_TYPE=Release -DDISABLE_DYNAMIC_CODE=ON "-DCMAKE_C_FLAGS=-ffp-contract=off"
     -DENABLE_SHARED=ON "-DCMAKE_INSTALL_PREFIX=$WORK/stage")
CONTRACT=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DCMAKE_BUILD_TYPE=Release -DDISABLE_DYNAMIC_CODE=ON)
NDKA=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a)   # + -DANDROID_PLATFORM
NDK_APIS=37; [ "$FULL" = 0 ] || NDK_APIS="21 37"
if on RT; then
    # the AArch64 toolchain file with GCC 14 as C and assembler compiler, nothing else changed
    TC14=$WORK/rt/aarch64-gnu-gcc14.cmake
    g14=$(printf '%s' "$GCC14" | sed 's/[&#\\]/\\&/g')
    sed -E "s#^(set\(CMAKE_(C|ASM)_COMPILER[[:space:]]+)aarch64-linux-gnu-gcc\)\$#\1$g14)#" "$TC64" > "$TC14"
    c14=$(sed -nE 's/^set\(CMAKE_(C|ASM)_COMPILER[[:space:]]+(.*)\)$/\2/p' "$TC14" | sort | uniq -c | awk '{ print $1, $2 }')
    [ "$c14" = "2 $GCC14" ] && [ "$(diff "$TC64" "$TC14" | grep -c '^>' || true)" -le 2 ] ||
        die "cannot derive the GCC 14 toolchain file from aarch64-gnu.cmake"
    GCC14_LUT=(-DCMAKE_TOOLCHAIN_FILE="$TC14" "${LUT[@]:1}")
fi
BUILDS=()
if on S0; then build a32 "$WORK/src/p" "${A32[@]}" & build a32n "$WORK/src/a32n" "${A32[@]}" & build e3 "$WORK/src/p" "${E3[@]}" &
               BUILDS+=(a32 a32n e3); fi
if on S6; then build lut "$WORK/src/b" "${LUT[@]}" & BUILDS+=(lut); fi
if on S7; then for api in $NDK_APIS; do build_k "ndk$api" "$WORK/src/b" "${NDKA[@]}" -DANDROID_PLATFORM=android-$api & BUILDS+=("ndk$api"); done; fi
if on R; then build ra32 "$WORK/src/b" "${A32[@]}" & build x86p "$WORK/src/p" & build x86b "$WORK/src/b" &
              BUILDS+=(ra32 x86p x86b); fi
if on S8 && [ "$FULL" = 1 ]; then build contract "$WORK/src/b" "${CONTRACT[@]}" & BUILDS+=(contract); fi
if on RT; then
    build gcc14 "$WORK/src/b" "${GCC14_LUT[@]}" &
    BUILD_CMAKE=$CMAKE4 build c4lut "$WORK/src/b" "${LUT[@]}" &
    BUILD_CMAKE=$CMAKE4 configure c4a32 "$WORK/src/b" "${A32[@]}" &
    BUILD_CMAKE=$CMAKE4 configure c4x86 "$WORK/src/b" &
    BUILD_CMAKE=$CMAKE4 configure c4ndk37 "$WORK/src/b" "${NDKA[@]}" -DANDROID_PLATFORM=android-37 &
    BUILDS+=(gcc14 c4lut c4a32 c4x86 c4ndk37)
fi
wait
info "builds: ${BUILDS[*]} ($(since "$t"))"
for r in a32 a32n e3 x86p; do
    case $r in x86p) on R || continue ;; *) on S0 || continue ;; esac
    if ! built $r; then tail -n 5 "$WORK/log/$r.build" 2> /dev/null | indent || true; die "reference build $r failed (log/$r.cfg, log/$r.build)"; fi
done

# harness binaries
hl() {   # hl <name> <compiler and flags...>: link e2e/ffts_hash.c; log in log/link.<name>
    local name=$1; shift
    "$@" -o "$WORK/h/$name" > "$WORK/log/link.$name" 2>&1 || { rm -f "$WORK/h/$name"; return 1; }
}
CC64=(aarch64-linux-gnu-gcc -O2 -ffp-contract=off)
CC32=(arm-linux-gnueabihf-gcc $FL32 -O2 -ffp-contract=off)
CCX=(gcc -O2 -ffp-contract=off)
if on S0; then
    hl a32 "${CC32[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/a32/libffts.a" -lm -static || die "cannot link the a32 harness"
    hl a32n "${CC32[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/a32n/libffts.a" -lm -static || die "cannot link the a32n harness"
    hl e3 "${CC64[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/e3/libffts.a" -lm -static || die "cannot link the e3 harness"
fi
if on S6 && built lut; then
    hl lut_s "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/lut/libffts.a" -lm -static || true
    hl lut_d "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" -L"$WORK/b/lut" -lffts -lm -Wl,-rpath,"$WORK/b/lut" || true
fi
if on S8 && built lut; then
    hl plant_stop "${CC64[@]}" -DFFTS_HASH_PLANT_STOP=28 -I"$WORK/src/b/include" "$HASH" "$WORK/b/lut/libffts.a" -lm -static || true
    hl plant_err "${CC64[@]}" -DFFTS_HASH_PLANT_ERROR -I"$WORK/src/b/include" "$HASH" "$WORK/b/lut/libffts.a" -lm -static || true
fi
if on S8 && [ "$FULL" = 1 ] && built contract; then
    hl contract "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/contract/libffts.a" -lm -static || true
fi
if on RT && built gcc14; then
    hl gcc14 "$GCC14" -O2 -ffp-contract=off -I"$WORK/src/b/include" "$HASH" "$WORK/b/gcc14/libffts.a" -lm -static || true
fi
if on R; then
    if built ra32; then hl ra32 "${CC32[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/ra32/libffts.a" -lm -static || true; fi
    if built x86p; then hl x86p "${CCX[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/x86p/libffts.a" -lm || die "cannot link the pristine x86-64 harness"; fi
    if built x86b; then hl x86b "${CCX[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/x86b/libffts.a" -lm || true; fi
fi

# harness runs, the longest kinds first
{
    for k in c1d r1d r1d_ip bluestein bluestein_ip c2d c2d_ip c3d r2d c1d_ip c1d_small c1d_small_ip; do
        if on S0; then
            case " $KIND_A32 r2d " in *" $k "*) echo "a32|q32|h/a32||$k" ;; esac
            [ "$k" != r1d ] || echo "a32n|q32|h/a32n||$k"
            echo "e3|q64|h/e3||$k"
        fi
        if on S6; then echo "lut_s|q64|h/lut_s|-e|$k"; echo "lut_d|q64|h/lut_d|-e|$k"; fi
        if on R; then
            case " $KIND7 r2d " in *" $k "*) echo "ra32|q32|h/ra32||$k" ;; esac
            case " $KIND7 " in *" $k "*) echo "x86p|native|h/x86p||$k"; echo "x86b|native|h/x86b||$k" ;; esac
        fi
        if on S8; then
            [ "$k" != c1d_small ] || echo "plant_stop|q64|h/plant_stop||$k"
            case $k in c1d_small | bluestein) echo "plant_err|q64|h/plant_err|-e|$k" ;; esac
            if [ "$FULL" = 1 ]; then case $k in bluestein | r1d) echo "contract|q64|h/contract||$k" ;; esac; fi
        fi
        if on RT; then echo "gcc14|q64|h/gcc14|-e|$k"; fi
    done
} > "$WORK/jobs.txt"
t=$(date +%s)
xargs -P "$JOBS" -I{} bash -c 'run_job "$1"' _ {} < "$WORK/jobs.txt" || true
info "harness runs: $(wc -l < "$WORK/jobs.txt") processes, $(since "$t")"
fi

# ==============================================================================================================
if on S0; then
    echo "== S0 references"
    probs=$( { runs_done a32 $KIND_A32; runs_done a32n r1d; runs_done e3 $KIND12; } ) || true
    if [ -n "$probs" ]; then printf '%s\n' "$probs"; die "a reference run did not complete"; fi
    for f in $(for k in $KIND_A32; do echo a32.$k; done) a32n.r1d $(for k in $KIND12; do echo e3.$k; done); do
        [ "$(tail -n 1 "$WORK/res/$f.txt")" = 'END ffts_hash defects=0' ] || die "the reference run $f reported defects"
    done
    hash_file a32 $KIND_A32; hash_file a32n r1d; hash_file e3 $KIND12
    cp "$WORK/res/a32.txt" "$WORK/res/a32n.txt" "$WORK/res/e3.txt" "$WORK/ref/"
    st=0; out=$(verify_refs "$WORK/ref") || st=$?
    printf '%s\n' "$out"
    if [ "$st" != 0 ]; then
        fail S0.refs 3 "reference drift: the hash files of a32, a32n and e3 differ from e2e/ref.sha256; nothing is compared"
        summary_line
        exit 3
    fi
    pass S0.refs 3 "reference hash files a32 ($(grep -c ' chk=' "$WORK/ref/a32.txt") runs), a32n ($(grep -c ' chk=' "$WORK/ref/a32n.txt")), e3 ($(grep -c ' chk=' "$WORK/ref/e3.txt")) equal e2e/ref.sha256"
fi

# ==============================================================================================================
if on S6; then
    echo "== S6 end to end: the library under test (generic C) against the references"
    t=$(date +%s)
    nb=0; [ -f "$WORK/b/lut/libffts.a" ] && nb=$((nb + 1)); [ -f "$WORK/b/lut/libffts.so" ] && nb=$((nb + 1))
    st=0; { built lut && [ $nb = 2 ]; } || st=1
    verdict S6.build 2 "$st" "the work tree as AArch64 generic C (-DDISABLE_DYNAMIC_CODE=ON -DCMAKE_C_FLAGS=-ffp-contract=off -DENABLE_SHARED=ON): $nb of libffts.a and libffts.so built"
    hash_file lut_s $KIND12; hash_file lut_d $KIND12
    st=0; probs=$(runs_done lut_s $KIND12) || st=$?
    r=$(cmph --runs "$WORK/res/lut_s.txt" $KIND8 2>&1) || st=$?
    n=$(sed -nE 's/^([0-9]+) runs.*/\1/p' <<< "$r")
    [ -z "$probs" ] || printf '%s\n' "$probs"
    verdict S6.runs "${n:--}" "$st" "static, -e, the eight kinds: every process completed; $r (plan, guards, input unchanged, re-execute)"
    gate_cmp S6.a32 "complex kinds (1-D pow2 N = 2^5...2^20 and 2...16, Bluestein, 2-D, 3-D) == a32" "$WORK/ref/a32.txt" "$WORK/res/lut_s.txt" c1d c1d_small bluestein c2d c3d
    gate_cmp S6.a32n "real 1-D N = 2^3...2^20 == a32n" "$WORK/ref/a32n.txt" "$WORK/res/lut_s.txt" r1d
    gate_cmp S6.e3 "real 1-D and real 2-D == e3" "$WORK/ref/e3.txt" "$WORK/res/lut_s.txt" r1d r2d
    nl=$(grep -c ' chk=' "$WORK/res/lut_s.txt" || true)
    need=$(readelf -d "$WORK/h/lut_d" 2> /dev/null | sed -n 's/.*(NEEDED).*\[\(libffts[^]]*\)\].*/\1/p')
    st=0; runs_done lut_d $KIND12 > /dev/null || st=1
    [ -n "$need" ] && [ "$nl" -gt 0 ] && cmp -s "$WORK/res/lut_s.txt" "$WORK/res/lut_d.txt" || st=1
    verdict S6.shared "$nl" "$st" "the harness linked against libffts.so (NEEDED ${need:-none}) prints the static hash file byte for byte ($nl runs, every kind, -e)"
    st=0; r=$(cmph --bound "$WORK/res/lut_s.txt" c1d c1d_small bluestein c2d c3d r1d r2d 2>&1) || st=$?
    n=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r")
    verdict S6.bound "${n:--}" "$st" "numeric error bound on the pattern-0 out-of-place runs with a reference (complex pow2 1-D/2-D/3-D: relRMS/2^-24 <= 1 + 0.15 log2 N; others: relRMS and max|err|/peak <= 1e-6): $r"
    info "S6 worst error per kind (relRMS / max|err|/peak / formula ratio / relative ratio): $(grep -h '^ERRSUMMARY' "$WORK"/res/lut_s.{c1d,c1d_small,bluestein,c2d,c3d,r1d,r2d}.txt | sed 's/^ERRSUMMARY //' | tr '\n' ' ')"
    info "S6 pow2 3-D against the formula (shape/sign: ratio): $(grep -h '^c3d .* f=' "$WORK/res/lut_s.c3d.txt" | awk '{ for (i = 9; i <= NF; i++) if ($i ~ /^f=/) printf "%s/%s: %s, ", $2, $3, substr($i, 3) }' | sed 's/, $//')"
    for p in $IPPAIR; do
        gate_cmp "S6.ip_${p%%=*}" "in place ${p#*=} == out of place ${p%%=*} (same build)" "$WORK/res/lut_s.txt" "$WORK/res/lut_s.txt" "$p"
    done
    gate_cmp S6.ip_a32 "on the reference a32: in place == out of place, the four kinds" "$WORK/ref/a32.txt" "$WORK/ref/a32.txt" $IPPAIR
    gate_cmp S6.ip_e3 "on the reference e3: in place == out of place, the four kinds" "$WORK/ref/e3.txt" "$WORK/ref/e3.txt" $IPPAIR
    info "in place complex 1-D pow2 N = 2^5...2^12 (unsupported upstream, not gated): library under test vs a32: $(cmph "$WORK/ref/a32.txt" "$WORK/res/lut_s.txt" c1d_ip 2>&1 || true)"
    if [ "$FULL" = 1 ]; then
        st=0; r=$(bash "$HERE/e2e/install_smoke.sh" "$WORK/b/lut" "$WORK/stage" aarch64-linux-gnu-gcc \
                  qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu 2>&1) || st=$?
        printf '%s\n' "$r" | sed "s|$WORK|<work>|g" | indent
        verdict S6.install 1 "$st" "install smoke test (cmake --install into a staging prefix, pkg-config, a program linked against the staged libffts.so under qemu-aarch64 -cpu cortex-a53): $(tail -n 1 <<< "$r")"
        if grep -q 'plain query gives' <<< "$r"; then
            info "S6.install: the installed ffts.pc does not resolve exec_prefix, libdir and includedir by itself (upstream ffts.pc.cmake.in); the smoke test defines them on the pkg-config command line"
        fi
    fi
    info "S6 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S7; then
    echo "== S7 Android: NDK r30 builds of the work tree, default options"
    t=$(date +%s)
    na=$(wc -w <<< "$NDK_APIS")
    st=0; d=""
    for api in $NDK_APIS; do
        c=$(cat "$WORK/log/ndk$api.cfgrc" 2> /dev/null || echo missing)
        if [ "$c" != 0 ] || ! cmake_clean "$WORK/log/ndk$api.cfg"; then st=1; fi
        d="$d, API $api: exit $c"
    done
    verdict S7.configure "$na" "$st" "configure with the NDK toolchain file, arm64-v8a, no other option, no CMake warning${d}"
    st=0; d=""
    for api in $NDK_APIS; do
        r=$(ndk_known_error "$(cat "$WORK/log/ndk$api.rc" 2> /dev/null)" "$WORK/log/ndk$api.build" "$WORK/b/ndk$api") || st=1
        d="$d; API $api: $r"
    done
    verdict S7.known_error "$na" "$st" "the build (make -k) stops only at the known upstream error, 'cacheflush' undeclared at src/ffts.c:119 (bionic declares none on arm64)${d}"
    if [ "$st" != 0 ]; then
        for api in $NDK_APIS; do grep -E 'error:' "$WORK/log/ndk$api.build" 2> /dev/null | sed "s|$WORK/src/b/||" | indent || true; done
    fi
    info "S7: the Android build of the default configuration is pinned at its known failure; the change that fixes src/ffts.c:119 replaces S7.known_error with the real Android checks in expect/*.txt"
    info "S7 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on R; then
    echo "== R regression: ARM32 and x86-64 builds of the work tree against b22d839"
    t=$(date +%s)
    (cd "$REPO" && git diff --no-renames --name-status "$GATE_BASE" -- src include tests/test.c &&
        git ls-files --others --exclude-standard -- src include tests/test.c | sed 's/^/A\t/') > "$WORK/log/r_diff.txt" ||
        die "git diff against b22d839 failed"
    n=$(wc -l < "$WORK/log/r_diff.txt")
    st=0; r=$(allowed_diff "$WORK/log/r_diff.txt") || st=$?
    [ -z "$r" ] || printf '%s\n' "$r"
    verdict R.allowed "$n" "$st" "the $n source changes under src/, include/ and tests/test.c against b22d839 are within the allowed-diff list ($(awk '{ print $1 }' "$WORK/log/r_diff.txt" | sort | uniq -c | awk '{ printf "%s %s ", $2, $1 }'))"
    hash_file ra32 $KIND7; hash_file x86p $KIND7; hash_file x86b $KIND7
    st=0; probs=$( { runs_done ra32 $KIND7; runs_done x86p $KIND7; runs_done x86b $KIND7; } ) || st=1
    [ -z "$probs" ] || printf '%s\n' "$probs"
    gate_cmp R.a32 "ARM32 config A of the work tree == a32 (b22d839), every kind but real 2-D" "$WORK/ref/a32.txt" "$WORK/res/ra32.txt" $KIND7
    sig() { echo "exit $(cat "$WORK/res/$1.r2d.rc" 2> /dev/null), $(grep -c . "$WORK/res/$1.r2d.txt" || true) lines, stderr '$(head -n 1 "$WORK/res/$1.r2d.err" 2> /dev/null)'"; }
    sa=$(sig a32); sb=$(sig ra32)
    check R.r2d 1 "ARM32 real 2-D, work tree: $sb; a32: identical (upstream neon_transpose8 alignment fault)" \
        bash -c "[ \"\$1\" = \"\$2\" ] && grep -q 'signal 7' '$WORK/res/ra32.r2d.err' && cmp -s '$WORK/res/a32.r2d.txt' '$WORK/res/ra32.r2d.txt'" _ "$sa" "$sb"
    gate_cmp R.x86 "x86-64 default configure of the work tree == b22d839 (+ the double_t fix), every kind but real 2-D" "$WORK/res/x86p.txt" "$WORK/res/x86b.txt" $KIND7
    info "R evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S8; then
    echo "== S8 negative controls (each planted defect must turn its check red)"
    t=$(date +%s)
    # a changed byte in a reference hash file: --check-refs exits 3; the unchanged copy exits 0
    mkdir -p "$WORK/s8/refs" "$WORK/s8/refs_ok"
    cp "$WORK"/ref/*.txt "$WORK/s8/refs/"; cp "$WORK"/ref/*.txt "$WORK/s8/refs_ok/"
    c=$(dd if="$WORK/s8/refs/a32.txt" bs=1 skip=12 count=1 2> /dev/null)
    if [ "$c" = 0 ]; then printf 1; else printf 0; fi | dd of="$WORK/s8/refs/a32.txt" bs=1 seek=12 conv=notrunc 2> /dev/null
    s1=0; r1=$(bash "$HERE/run_gate.sh" --check-refs "$WORK/s8/refs" 2>&1) || s1=$?
    s2=0; bash "$HERE/run_gate.sh" --check-refs "$WORK/s8/refs_ok" > /dev/null 2>&1 || s2=$?
    check S8.refdrift 1 "one byte of the a32 hash file changed: --check-refs exits $s1 ($(grep -c 'FAILED' <<< "$r1" || true) file reported), the unchanged copy exits $s2" \
        bash -c "[ $s1 = 3 ] && [ $s2 = 0 ] && grep -q 'a32.txt: FAILED' <<< \"\$1\"" _ "$r1"
    # the expect check: a wrong count and a criterion that did not run must fail; the unchanged list passes
    done_st=""; for s in H S0 S6 S7 R; do if on "$s"; then done_st="$done_st $s"; fi; done; done_st=${done_st# }
    cp "$RECORD" "$WORK/s8/record.txt"
    awk '$1 == "S6.a32" && $2 ~ /^[0-9]+$/ { $2 = $2 + 1 } { print }' "$EXPECT" > "$WORK/s8/expect_count.txt"
    { cat "$EXPECT"; echo "S6.never_ran 1"; } > "$WORK/s8/expect_missing.txt"
    s0=0; bash "$HERE/run_gate.sh" --check-expect "$EXPECT" "$WORK/s8/record.txt" "$done_st" > "$WORK/s8/expect_ok.log" 2>&1 || s0=$?
    s1=0; r1=$(bash "$HERE/run_gate.sh" --check-expect "$WORK/s8/expect_count.txt" "$WORK/s8/record.txt" "$done_st" 2>&1) || s1=$?
    s2=0; r2=$(bash "$HERE/run_gate.sh" --check-expect "$WORK/s8/expect_missing.txt" "$WORK/s8/record.txt" "$done_st" 2>&1) || s2=$?
    check S8.expect 2 "expect list with the S6.a32 count changed: exit $s1; with a criterion that never runs: exit $s2; the unchanged list: exit $s0" \
        bash -c "[ $s1 = 1 ] && [ $s2 = 1 ] && [ $s0 = 0 ] && grep -q '^FAIL: EXPECT.S6.a32 ' <<< \"\$1\" && grep -q '^FAIL: EXPECT.S6.never_ran ' <<< \"\$2\"" _ "$r1" "$r2"
    # a harness that stops cleanly after half of its runs: the comparison must fail
    hs=$(cat "$WORK/res/plant_stop.c1d_small.rc" 2> /dev/null || echo missing)
    nh=$(grep -c ' chk=' "$WORK/res/plant_stop.c1d_small.txt" 2> /dev/null || true)
    s1=0; r1=$(cmph "$WORK/ref/a32.txt" "$WORK/res/plant_stop.c1d_small.txt" c1d_small 2>&1) || s1=$?
    check S8.halfrun "$nh" "harness built to stop after 28 of the 56 c1d_small runs (exit $hs, END line $(tail -n 1 "$WORK/res/plant_stop.c1d_small.txt" 2> /dev/null | grep -c '^END' || true)): comparison with a32 exits $s1: $r1" \
        bash -c "[ '$hs' = 0 ] && [ $s1 = 1 ]"
    # a planted numeric error (every output word x (1 + 2^-19) in the error check): every checked run over the bound
    hash_file plant_err c1d_small bluestein
    s1=0; r1=$(cmph --bound "$WORK/res/plant_err.txt" c1d_small bluestein 2>&1) || s1=$?
    nc=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r1"); no=$(sed -nE 's/^checked=[0-9]+ over=([0-9]+) .*/\1/p' <<< "$r1")
    e1=$(cat "$WORK/res/plant_err.c1d_small.rc" "$WORK/res/plant_err.bluestein.rc" 2> /dev/null | tr '\n' ' ')
    check S8.bound "${nc:--}" "harness with a planted relative error of 2^-19 (exit $e1): $r1" \
        bash -c "[ $s1 = 1 ] && [ -n '$nc' ] && [ '$nc' = '$no' ] && [ '$nc' -gt 0 ] && [ '$e1' = '1 1 ' ] && grep -q 'inconsistent=0' <<< \"\$1\"" _ "$r1"
    # changes outside the allowed-diff list
    { cat "$WORK/log/r_diff.txt" 2> /dev/null || true
      printf 'M\tsrc/macros.h\nM\tinclude/ffts.h\nD\tsrc/neon_static.s\nA\tsrc/new_file.c\n'; } > "$WORK/s8/r_diff.txt"
    s1=0; r1=$(allowed_diff "$WORK/s8/r_diff.txt") || s1=$?
    n=$(grep -c 'outside the allowed-diff list' <<< "$r1" || true)
    check S8.allowed "$n" "allowed-diff list with a modified src/macros.h and include/ffts.h, a deleted src/neon_static.s and an added src/new_file.c: exit $s1, $n changes reported" \
        bash -c "[ $s1 = 1 ] && [ $n = 4 ]"
    # a toolchain emulator without -cpu cortex-a53
    sed 's/;-cpu;cortex-a53//' "$TC64" > "$WORK/s8/aarch64-gnu.cmake"
    s1=0; toolchain_ok "$WORK/s8/aarch64-gnu.cmake" "$EMU64" || s1=$?
    check S8.toolchain 1 "toolchain file with the emulator '$(toolchain_emulator "$WORK/s8/aarch64-gnu.cmake")': the S0 check exits $s1" [ "$s1" = 1 ]
    # NDK build logs that differ from the known failure: a build that succeeds, and one more compiler error
    nl=$WORK/log/ndk37.build
    grep -v 'error:' "$nl" > "$WORK/s8/ndk_ok.build" 2> /dev/null || true
    { cat "$nl" 2> /dev/null || true; echo "$WORK/src/b/src/ffts_real.c:42:1: error: planted"; } > "$WORK/s8/ndk_more.build"
    s1=0; r1=$(ndk_known_error 0 "$WORK/s8/ndk_ok.build" "$WORK/b/ndk37") || s1=$?
    s2=0; r2=$(ndk_known_error 2 "$WORK/s8/ndk_more.build" "$WORK/b/ndk37") || s2=$?
    s0=0; ndk_known_error "$(cat "$WORK/log/ndk37.rc" 2> /dev/null)" "$nl" "$WORK/b/ndk37" > /dev/null || s0=$?
    check S8.ndk 2 "the API 37 build log as if the build succeeded ($r1): S7 check exits $s1; with a planted second compiler error ($r2): exits $s2; the real log: exits $s0" \
        bash -c "[ $s1 = 1 ] && [ $s2 = 1 ] && [ $s0 = 0 ]"
    if [ "$FULL" = 1 ]; then
        # the library under test built with GCC's default floating-point contraction
        nf=$(aarch64-linux-gnu-objdump -d "$WORK/b/contract/libffts.a" 2> /dev/null | grep -cE '[[:space:]](fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)[[:space:]]' || true)
        hash_file contract bluestein r1d
        s1=0; r1=$(cmph "$WORK/ref/a32.txt" "$WORK/res/contract.txt" bluestein 2>&1) || s1=$?
        s2=0; r2=$(cmph "$WORK/ref/a32n.txt" "$WORK/res/contract.txt" r1d 2>&1) || s2=$?
        st=0; { built contract && [ $s1 = 1 ] && [ $s2 = 1 ] && [ "$nf" -gt 0 ] && runs_done contract bluestein r1d > /dev/null; } || st=1
        verdict S8.contract 2 "$st" "library under test built without -ffp-contract=off ($nf fused instructions in libffts.a): Bluestein vs a32 exits $s1 (${r1%%;*}), real 1-D vs a32n exits $s2 (${r2%%;*})"
    fi
    info "S8 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on RT; then
    echo "== RT release toolchains: GCC 14 and CMake 4"
    t=$(date +%s)
    # GCC 14: the library under test built with it, and its end to end against the references of S6
    gv=$("$GCC14" -dumpfullversion 2> /dev/null || true)
    check RT.gcc14 1 "$GCC14 is GCC 14.x: ${gv:-unknown} ($("$GCC14" --version 2> /dev/null | head -n 1))" \
        bash -c "[[ '$gv' == 14.* ]]"
    nb=0; [ -f "$WORK/b/gcc14/libffts.a" ] && nb=$((nb + 1)); [ -f "$WORK/b/gcc14/libffts.so" ] && nb=$((nb + 1))
    st=0; { built gcc14 && [ $nb = 2 ] && grep -q -- '-ffp-contract=off' "$WORK/b/gcc14/CMakeFiles/ffts_static.dir/flags.make"; } || st=1
    verdict RT.gcc14_build 2 "$st" "the work tree as AArch64 generic C with GCC 14 (the S6 options, -ffp-contract=off in flags.make): $nb of libffts.a and libffts.so built"
    no=$(aarch64-linux-gnu-objdump -d "$WORK/b/gcc14/libffts.a" 2> /dev/null | grep -c ':[[:space:]]*file format' || true)
    nf=$(aarch64-linux-gnu-objdump -d "$WORK/b/gcc14/libffts.a" 2> /dev/null | grep -cE '[[:space:]](fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)[[:space:]]' || true)
    check RT.gcc14_fused "$no" "the $no objects of the GCC 14 libffts.a contain $nf fused multiply-add instructions (fmadd fmsub fnmadd fnmsub fmla fmls)" \
        bash -c "[ '$no' -gt 0 ] && [ '$nf' = 0 ]"
    hash_file gcc14 $KIND12
    st=0; probs=$(runs_done gcc14 $KIND12) || st=$?
    r=$(cmph --runs "$WORK/res/gcc14.txt" $KIND8 2>&1) || st=$?
    n=$(sed -nE 's/^([0-9]+) runs.*/\1/p' <<< "$r")
    [ -z "$probs" ] || printf '%s\n' "$probs"
    verdict RT.gcc14_runs "${n:--}" "$st" "GCC 14 build, static, -e, the eight kinds: every process completed; $r"
    gate_cmp RT.gcc14_a32 "GCC 14 build: complex kinds == a32" "$WORK/ref/a32.txt" "$WORK/res/gcc14.txt" c1d c1d_small bluestein c2d c3d
    gate_cmp RT.gcc14_a32n "GCC 14 build: real 1-D == a32n" "$WORK/ref/a32n.txt" "$WORK/res/gcc14.txt" r1d
    gate_cmp RT.gcc14_e3 "GCC 14 build: real 1-D and real 2-D == e3" "$WORK/ref/e3.txt" "$WORK/res/gcc14.txt" r1d r2d
    st=0; r=$(cmph --bound "$WORK/res/gcc14.txt" c1d c1d_small bluestein c2d c3d r1d r2d 2>&1) || st=$?
    n=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r")
    verdict RT.gcc14_bound "${n:--}" "$st" "GCC 14 build: numeric error bound as in S6: $r"
    gate_cmp RT.gcc14_ip "GCC 14 build: in place == out of place, the four kinds" "$WORK/res/gcc14.txt" "$WORK/res/gcc14.txt" $IPPAIR
    if [ -f "$WORK/res/lut_s.txt" ]; then
        if cmp -s "$WORK/res/lut_s.txt" "$WORK/res/gcc14.txt"; then info "the GCC 14 hash file equals the GCC 13 one of S6 byte for byte"
        else info "the GCC 14 hash file differs from the GCC 13 one of S6: $(cmph "$WORK/res/lut_s.txt" "$WORK/res/gcc14.txt" $KIND12 2>&1 || true)"; fi
    fi
    # CMake 4: four configurations configure without a CMake warning; the library under test is the CMake 3 one
    cv=$("$CMAKE4" --version 2> /dev/null | sed -nE '1s/^cmake version ([^[:space:]]+).*/\1/p' || true)
    check RT.cmake4 1 "$CMAKE4 is CMake 4.x: ${cv:-unknown}" bash -c "[[ '$cv' == 4.* ]]"
    st=0; d=""
    for c in c4lut:rc c4a32:cfgrc c4x86:cfgrc c4ndk37:cfgrc; do
        n=${c%%:*}
        s=$(cat "$WORK/log/$n.${c#*:}" 2> /dev/null || echo missing)
        w=$(grep -cE '^CMake (Warning|Deprecation Warning|Error)' "$WORK/log/$n.cfg" 2> /dev/null || true)
        if [ "$s" != 0 ] || [ "${w:-0}" != 0 ] || ! grep -q '^-- Generating done' "$WORK/log/$n.cfg" 2> /dev/null; then st=1; fi
        d="$d, ${n#c4}: exit $s, ${w:-0} CMake warning(s)"
    done
    verdict RT.cmake4_configure 4 "$st" "CMake ${cv:-?} configures the library under test (and builds it), ARM32 config A, the x86-64 default and the NDK API 37 default${d}"
    nb=0; d=""
    for f in libffts.a libffts.so; do
        a=$(readlink -f "$WORK/b/lut/$f" 2> /dev/null || true); b=$(readlink -f "$WORK/b/c4lut/$f" 2> /dev/null || true)
        if [ -n "$a" ] && [ -n "$b" ] && [ -f "$a" ] && [ -f "$b" ] && cmp -s "$a" "$b"; then nb=$((nb + 1)); d="$d $f identical;"
        else d="$d $f differs or is missing;"; fi
    done
    check RT.cmake4_build 2 "the library under test built by CMake ${cv:-?} against the CMake $(cmake --version | sed -n '1s/.* //p') build of S6:${d%;}" [ "$nb" = 2 ]
    info "RT evaluation: $(since "$t")"
fi

# ==============================================================================================================
echo "== expect/$TIER.txt"
st=0; out=$(check_expect "$EXPECT" "$RECORD" "$STAGES") || st=$?
if [ "$st" = 0 ]; then
    NPASS=$((NPASS + 1))
    echo "PASS: EXPECT every criterion that expect/$TIER.txt lists for the stages $STAGES ran, with its pinned count ($(grep -c . "$RECORD") criteria)"
else
    printf '%s\n' "$out"
    NFAIL=$((NFAIL + $(grep -c '^FAIL: ' <<< "$out")))
fi
info "runtime: $(since "$T0") (tier $TIER)"
summary_line
[ "$NFAIL" = 0 ]
