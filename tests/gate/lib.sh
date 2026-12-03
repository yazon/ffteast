# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# lib.sh - helpers of the gate driver run_gate.sh (sourced by it; bash only).
#
# Criteria: pass/fail print exactly one "PASS: <id> ..." or "FAIL: <id> ..." line and record "<id> <count>" for the
# comparison with tests/gate/expect/<tier>.txt; info prints an "INFO: ..." line and records nothing.
# Callers set HERE (tests/gate), WORK (the work directory) and RECORD (the criteria record file) first.

GATE_BASE=b22d839b61c5bd8a993e24ae3e01f39d9b5084fb
NPASS=0
NFAIL=0
declare -A CNT=()
RECORD=

summary_line() { echo "SUMMARY $NPASS PASS $NFAIL FAIL"; }
# infrastructure error: exit 2 (the summary counts the error as one more failure)
die() { echo "ERROR: $*" >&2; NFAIL=$((NFAIL + 1)); summary_line; exit 2; }

rec() {
    local id=$1 n=$2
    if [ -n "${CNT[$id]+x}" ]; then echo "FAIL: $id ran twice"; NFAIL=$((NFAIL + 1)); fi
    CNT[$id]=$n
    if [ -n "$RECORD" ]; then printf '%s %s\n' "$id" "$n" >> "$RECORD"; fi
}
pass() { local id=$1 n=$2; shift 2; echo "PASS: $id $*"; NPASS=$((NPASS + 1)); rec "$id" "$n"; }
fail() { local id=$1 n=$2; shift 2; echo "FAIL: $id $*"; NFAIL=$((NFAIL + 1)); rec "$id" "$n"; }
# verdict <id> <count> <status> <description>: PASS if <status> is 0
verdict() { local id=$1 n=$2 st=$3; shift 3; if [ "$st" = 0 ]; then pass "$id" "$n" "$*"; else fail "$id" "$n" "$*"; fi; }
# check <id> <count> <description> <command...>: PASS if the command succeeds
check() { local id=$1 n=$2 d=$3 st=0; shift 3; "$@" || st=$?; verdict "$id" "$n" "$st" "$d"; }
info() { echo "INFO: $*"; }
indent() { sed 's/^/  | /'; }

cmph() { python3 -I -B "$HERE/e2e/cmp_hash.py" "$@"; }

# gate_cmp <id> <description> <A> <B> <kind or ref=test...>: one criterion from a hash comparison; its count is the
# number of runs compared
gate_cmp() {
    local id=$1 d=$2 r st=0 n
    shift 2
    r=$(cmph "$@" 2>&1) || st=$?
    n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
    verdict "$id" "${n:--}" "$st" "$d: $r"
}

# toolchain_emulator <file>: the value of the CMAKE_CROSSCOMPILING_EMULATOR line(s) of a toolchain file
toolchain_emulator() { sed -nE 's/^[[:space:]]*set\(CMAKE_CROSSCOMPILING_EMULATOR[[:space:]]+([^)]*)\)[[:space:]]*$/\1/p' "$1"; }
# toolchain_ok <file> <expected emulator>: exactly one emulator line, with exactly that value
toolchain_ok() { [ "$(toolchain_emulator "$1")" = "$2" ]; }

# verify_refs <dir>: the reference hash files in <dir> against e2e/ref.sha256 (sha256sum --check --strict);
# prints the check's lines indented; returns 0, or 3 on any difference (reference drift)
verify_refs() {
    local st=0 n
    n=$(grep -c . "$HERE/e2e/ref.sha256" || true)
    [ "$n" = 3 ] || { echo "  e2e/ref.sha256 must pin exactly three files (a32.txt, a32n.txt, e3.txt), it has $n lines"; return 3; }
    (cd "$1" && sha256sum --check --strict "$HERE/e2e/ref.sha256") 2>&1 | indent || st=$?
    [ "$st" = 0 ] || return 3
}

# patch_shape <patch>: "<files touched> <lines removed> <lines added>" of a unified diff (headers not counted)
patch_shape() {
    awk '/^\+\+\+ / { f[$2] = 1; next } /^--- / { next } /^-/ { m++ } /^\+/ { p++ }
         END { n = 0; s = ""; for (k in f) { n++; sub(/^b\//, "", k); s = s (s ? "," : "") k }; print s, m + 0, p + 0 }' "$1"
}

# check_expect <expect-file> <record-file> <stages>: every criterion of the expect file whose stage (the part of its
# ID before the first '.') is one of <stages> ran, with its pinned count ('-' = any count), and no other criterion of
# those stages ran. Prints one "FAIL: EXPECT.<id> ..." line per difference (sorted); returns 0 or 1.
check_expect() {
    local exp=$1 recf=$2 stages=" $3 " id cnt rest st name out
    local -A want=() got=()
    name=${exp##*/}
    while read -r id cnt rest; do
        case $id in '' | '#'*) continue ;; esac
        st=${id%%.*}
        case $stages in *" $st "*) want[$id]=$cnt ;; esac
    done < "$exp"
    while read -r id cnt; do
        [ -n "$id" ] || continue
        st=${id%%.*}
        case $stages in *" $st "*) got[$id]=$cnt ;; esac
    done < "$recf"
    out=$({
        for id in "${!want[@]}"; do
            if [ -z "${got[$id]+x}" ]; then echo "FAIL: EXPECT.$id is listed in $name and did not run"
            elif [ "${want[$id]}" != - ] && [ "${got[$id]}" != "${want[$id]}" ]; then
                echo "FAIL: EXPECT.$id ran with count ${got[$id]}, $name pins ${want[$id]}"
            fi
        done
        for id in "${!got[@]}"; do
            [ -n "${want[$id]+x}" ] || echo "FAIL: EXPECT.$id ran and is not listed in $name"
        done
    } | sort)
    if [ -n "$out" ]; then printf '%s\n' "$out"; fi
    [ -z "$out" ]
}

# allowed_diff <name-status file>: lines "<status><TAB><path>" of the source changes against the upstream base under
# src/, include/ and tests/test.c. Allowed: modifying the eight files the port changes, adding its five new files,
# and the build-system deletions of the cleanup (src/Makefile.am, src/Makefile.in, src/arch/**/Makefile.am).
# Everything else (in particular src/macros*.h, src/patterns.h, src/neon.s, src/neon_static.s, src/vfp.s,
# src/codegen*, include/ffts.h) must stay byte-identical. Prints each change outside the list; returns 0 or 1.
ALLOWED_MODIFY="src/ffts.c src/ffts_internal.h src/ffts_static.c src/ffts_transpose.c src/ffts_real.c src/neon.h src/ffts_trig.c tests/test.c"
ALLOWED_ADD="src/ffts_asm_offsets.h src/neon64_asm.h src/neon64_static_e.S src/neon64_static_o.S src/neon64_static_x.S"
allowed_diff() {
    awk -F'\t' -v mo="$ALLOWED_MODIFY" -v ad="$ALLOWED_ADD" '
        BEGIN { n = split(mo, a, " "); for (i = 1; i <= n; i++) M[a[i]] = 1
                n = split(ad, a, " "); for (i = 1; i <= n; i++) A[a[i]] = 1 }
        NF >= 2 { s = substr($1, 1, 1); p = $2; ok = 0
                  if (s == "M" && (p in M)) ok = 1
                  else if (s == "A" && (p in A)) ok = 1
                  else if (s == "D" && (p == "src/Makefile.am" || p == "src/Makefile.in" || p ~ /^src\/arch\/([^\/]+\/)*Makefile\.am$/)) ok = 1
                  if (!ok) { print "  outside the allowed-diff list: " s " " p; bad = 1 } }
        END { exit bad }' "$1"
}

# build <name> <source dir> <cmake args...>: configure and build in $WORK/b/<name>; status in $WORK/log/<name>.rc.
# The CMake executable is $BUILD_CMAKE (default cmake).
build() {
    local name=$1 src=$2 st=0 cm=${BUILD_CMAKE:-cmake}
    shift 2
    rm -rf "$WORK/b/$name"
    { "$cm" -S "$src" -B "$WORK/b/$name" "$@" > "$WORK/log/$name.cfg" 2>&1 &&
      "$cm" --build "$WORK/b/$name" -j "$BUILD_JOBS" > "$WORK/log/$name.build" 2>&1; } || st=$?
    echo "$st" > "$WORK/log/$name.rc"
}
built() { [ "$(cat "$WORK/log/$1.rc" 2>/dev/null)" = 0 ]; }

# configure <name> <source dir> <cmake args...>: configure only, in $WORK/b/<name>; status in $WORK/log/<name>.cfgrc.
# The CMake executable is $BUILD_CMAKE (default cmake).
configure() {
    local name=$1 src=$2 st=0 cm=${BUILD_CMAKE:-cmake}
    shift 2
    rm -rf "$WORK/b/$name"
    "$cm" -S "$src" -B "$WORK/b/$name" "$@" > "$WORK/log/$name.cfg" 2>&1 || st=$?
    echo "$st" > "$WORK/log/$name.cfgrc"
}

# build_k <name> <source dir> <cmake args...>: configure (status in $WORK/log/<name>.cfgrc) and build with make's
# keep-going option, so that a failing build still compiles every source it can and its log lists every compiler
# error; build status in $WORK/log/<name>.rc (the configure status if the configure failed)
build_k() {
    local name=$1 src=$2 st=0
    shift 2
    configure "$name" "$src" -G "Unix Makefiles" "$@"
    st=$(cat "$WORK/log/$name.cfgrc")
    : > "$WORK/log/$name.build"
    if [ "$st" = 0 ]; then
        "${BUILD_CMAKE:-cmake}" --build "$WORK/b/$name" -j "$BUILD_JOBS" -- -k > "$WORK/log/$name.build" 2>&1 || st=$?
    fi
    echo "$st" > "$WORK/log/$name.rc"
}

# cmake_clean <log>: a configure log without "CMake Warning", "CMake Deprecation Warning" or "CMake Error" messages
cmake_clean() { ! grep -qE '^CMake (Warning|Deprecation Warning|Error)' "$1"; }

# ndk_known_error <exit status> <build log> <build dir>: an NDK build (build_k) of the default configuration that
# stops only at the known upstream error: it failed, its log has exactly one compiler error, the undeclared
# 'cacheflush' at src/ffts.c:119 (bionic declares no cacheflush on arm64), and every other source that started
# compiling produced its object. Prints a one-line account; returns 0 or 1.
ndk_known_error() {
    local rc=$1 log=$2 dir=$3 ne nk ns no nf
    ne=$(grep -c 'error:' "$log" 2>/dev/null || true)
    nk=$(grep -cE "/src/ffts\.c:119:[0-9]+: error: call to undeclared function 'cacheflush'" "$log" 2>/dev/null || true)
    ns=$(grep -c 'Building C object' "$log" 2>/dev/null || true)
    no=$(find "$dir/CMakeFiles" -path '*.dir/*' -name '*.c.o' 2>/dev/null | wc -l)
    nf=$(find "$dir/CMakeFiles" -path '*.dir/*' -name 'ffts.c.o' 2>/dev/null | wc -l)
    echo "exit $rc, ${ne:-0} compiler error(s), ${nk:-0} of them 'cacheflush' undeclared at src/ffts.c:119, $no of $ns sources compiled"
    [ "$rc" != 0 ] && [ "$ne" = 1 ] && [ "$nk" = 1 ] && [ "$nf" = 0 ] && [ "$ns" -gt 1 ] && [ "$no" = $((ns - 1)) ]
}

# run_job "<name>|<q64|q32|native>|<binary>|<options>|<kind>": one harness process, from the work directory;
# output in $WORK/res/<name>.<kind>.{txt,err,rc}. Exported for xargs.
run_job() {
    local name emu bin opts kind st=0
    local -a E=()
    IFS='|' read -r name emu bin opts kind <<< "$1"
    case $emu in
        q64) E=(qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu) ;;
        q32) E=(qemu-arm -L /usr/arm-linux-gnueabihf) ;;
    esac
    cd "$WORK" || return 1
    # the outer redirection drops the shell's own report of a process killed by a signal (the exit status keeps it)
    # shellcheck disable=SC2086
    { timeout "$JOB_TIMEOUT" "${E[@]}" "$bin" $opts $kind > "res/$name.$kind.txt" 2> "res/$name.$kind.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/$name.$kind.rc"
}

# runs_done <name> <kind...>: every process of <name> finished: exit 0, or 1 (defects the harness reported), and
# its last line is the END line. Prints the problems; returns 0 or 1.
runs_done() {
    local name=$1 k st bad=0
    shift
    for k in "$@"; do
        st=$(cat "$WORK/res/$name.$k.rc" 2>/dev/null || echo missing)
        if { [ "$st" != 0 ] && [ "$st" != 1 ]; } || ! tail -n 1 "$WORK/res/$name.$k.txt" 2>/dev/null | grep -q '^END ffts_hash defects='; then
            echo "  $name $k: exit $st, last line '$(tail -n 1 "$WORK/res/$name.$k.txt" 2>/dev/null | cut -c1-60)', stderr '$(head -n 1 "$WORK/res/$name.$k.err" 2>/dev/null | cut -c1-80)'"
            bad=1
        fi
    done
    return $bad
}

# hash_file <name> <kind...>: concatenate the per-kind outputs of <name>, in the given order, to $WORK/res/<name>.txt
hash_file() {
    local name=$1 k
    shift
    for k in "$@"; do cat "$WORK/res/$name.$k.txt" 2>/dev/null || true; done > "$WORK/res/$name.txt"
}
