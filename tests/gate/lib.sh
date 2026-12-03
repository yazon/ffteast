# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# lib.sh - helpers of the gate driver run_gate.sh (sourced by it; bash only).
#
# Criteria: pass/fail print exactly one "PASS: <id> ..." or "FAIL: <id> ..." line and record "<id> <count>" for the
# comparison with tests/gate/expect/<tier>.txt; info prints an "INFO: ..." line and records nothing.
# Callers set HERE (tests/gate), WORK (the work directory) and RECORD (the criteria record file) first.

GATE_BASE=b22d839b61c5bd8a993e24ae3e01f39d9b5084fb
# ARM32 config A: NEON static assembly; a32_args <ARM32 toolchain file> sets the array A32 to the CMake options of
# the reference a32 (run_gate.sh) and of the golden vectors' generator (oracle/gen_golden.sh)
FL32="-march=armv7-a -mfpu=neon -mfloat-abi=hard -marm"
a32_args() {
    A32=(-DCMAKE_TOOLCHAIN_FILE="$1" -DCMAKE_BUILD_TYPE=Release -DENABLE_NEON=ON -DDISABLE_DYNAMIC_CODE=ON
         "-DCMAKE_C_FLAGS=$FL32" "-DCMAKE_ASM_FLAGS=$FL32" -DCMAKE_EXE_LINKER_FLAGS=-static)
}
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

# cmake_warnings <log>: "<other> <aarch64>" for a configure log: the number of "CMake Warning", "CMake Deprecation
# Warning" and "CMake Error" messages other than the expected AArch64 one, and the number of that one (CMakeLists.txt
# switches dynamic code off on AArch64 with the warning "Dynamic code is not supported on AArch64, disabling dynamic
# code.")
cmake_warnings() {
    awk 'function done() { if (inb) { if (known) a++; else o++ } inb = 0; known = 0 }
         /^CMake (Warning|Deprecation Warning|Error)/ { done(); inb = 1; next }
         inb && /^[^[:space:]]/ { done() }
         inb && index($0, "Dynamic code is not supported on AArch64, disabling dynamic code.") { known = 1 }
         END { done(); print o + 0, a + 0 }' "$1" 2>/dev/null || echo "1 0"
}

# ndk_linker_warnings <build log>: the number of linker warnings (lld) in a build log
ndk_linker_warnings() { grep -cE '(^|[/[:space:]])(ld|ld\.lld|lld)(\.exe)?: warning:' "$1" 2>/dev/null || true; }

# s2_scan <objdump> <file...>: disassemble the files (each member of an archive is one object) and print
# "<objects> <fused> <fpcr> <x18>": the number of objects, and the instructions that are fused multiply-adds (fmla
# fmls fmadd fmsub fnmadd fnmsub fmlal fmlal2 fmlsl fmlsl2 fcmla fcadd), that read or write FPCR or FPSR (mrs, msr),
# and that use x18 or w18. Prints "0 0 0 0" and returns 1 if the disassembler fails.
s2_scan() {
    local od=$1 out
    shift
    out=$("$od" -d --no-show-raw-insn "$@" 2>/dev/null) || { echo "0 0 0 0"; return 1; }
    awk -F'\t' '/ file format / { nobj++; next }
        /^[[:space:]]*[0-9a-f]+:\t/ { m = $2; o = $3
            if (m ~ /^(fmla|fmls|fmadd|fmsub|fnmadd|fnmsub|fmlal2?|fmlsl2?|fcmla|fcadd)$/) nf++
            if (m ~ /^(mrs|msr)$/ && o ~ /(^|[^a-z0-9_])(fpcr|fpsr)([^a-z0-9_]|$)/) nc++
            if (o ~ /(^|[^a-z0-9_])[xw]18([^0-9]|$)/) nx++ }
        END { print nobj + 0, nf + 0, nc + 0, nx + 0 }' <<< "$out"
}

# fused_count <objdump> <mnemonic regex> <file...>: the number of instructions whose mnemonic matches the regex
fused_count() {
    local od=$1 re=$2 out
    shift 2
    out=$("$od" -d --no-show-raw-insn "$@" 2>/dev/null) || { echo -; return 1; }
    awk -F'\t' -v re="$re" '/^[[:space:]]*[0-9a-f]+:\t/ && $2 ~ re { n++ } END { print n + 0 }' <<< "$out"
}

# The pinned compiler warning sets of the AArch64 builds ("<file>: <message> [<option>]", without line and column).
# GCC: the four unused double-precision constant tables of ffts_static.c and, in NEON builds, MULI_SIGN of ffts.c.
# Clang (NDK): the four unused tables.
WARN_GCC="src/ffts_static.c: 'ffts_constants_small_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_small_inv_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_inv_64f' defined but not used [-Wunused-const-variable=]
src/ffts.c: variable 'MULI_SIGN' set but not used [-Wunused-but-set-variable]"
WARN_CLANG="src/ffts_static.c: unused variable 'ffts_constants_small_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_small_inv_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_inv_64f' [-Wunused-const-variable]"

# warn_set <build log> <source dir>: the distinct compiler warnings of a build log, one "<file>: <message> [<option>]"
# per line (the source directory, line and column removed), sorted; any other line that contains "warning:" (a
# linker or driver warning, a warning without an option) is printed as "UNEXPECTED: <line>"
warn_set() {
    awk -v pre="$2/" '/warning:/ { l = $0; if (index(l, pre) == 1) l = substr(l, length(pre) + 1)
        if (l ~ /^[^: ]+:[0-9]+:[0-9]+: warning: .* \[-W[^]]+\]$/) { sub(/:[0-9]+:[0-9]+: warning: /, ": ", l); print l }
        else print "UNEXPECTED: " l }' "$1" 2>/dev/null | sort -u
}

# warn_check <build log> <source dir> gcc|clang: prints "<n> <m>": the n distinct warnings of the log, m of them
# outside the pinned set (or unexpected); then the m lines, indented. Returns 0 if m = 0 and the log exists.
warn_check() {
    local got pin bad
    [ -f "$1" ] || { echo "0 1"; echo "  missing build log"; return 1; }
    got=$(warn_set "$1" "$2")
    case $3 in gcc) pin=$WARN_GCC ;; *) pin=$WARN_CLANG ;; esac
    bad=$(comm -23 <(printf '%s\n' "$got" | sed '/^$/d') <(printf '%s\n' "$pin" | sort -u))
    echo "$(printf '%s\n' "$got" | grep -c . || true) $(printf '%s\n' "$bad" | grep -c . || true)"
    [ -z "$bad" ] || printf '%s\n' "$bad" | indent
    [ -z "$bad" ]
}

# api_funcs <ffts.h>: the names of the FFTS_API functions declared in the public header, sorted
api_funcs() { awk '/^FFTS_API / { if ((getline l) > 0) { sub(/\(.*/, "", l); gsub(/[^A-Za-z0-9_]/, "", l); print l } }' "$1" | sort -u; }
# dynsym_funcs <shared library>: the functions that its dynamic symbol table defines, sorted
dynsym_funcs() { readelf --dyn-syms -W "$1" 2>/dev/null | awk '$4 == "FUNC" && $7 != "UND" { sub(/@.*/, "", $8); print $8 }' | sort -u; }

# static_flags <build dir>: the C_DEFINES, C_INCLUDES and C_FLAGS with which a CMake build (Makefile generator)
# compiles the sources of its ffts_static target; empty if the build has no such file
static_flags() {
    local f=$1/CMakeFiles/ffts_static.dir/flags.make
    [ -f "$f" ] || return 0
    printf '%s ' "$(sed -n 's/^C_DEFINES = //p' "$f")" "$(sed -n 's/^C_INCLUDES = //p' "$f")" "$(sed -n 's/^C_FLAGS = //p' "$f")"
}

# plan_asserts <compiler and flags...> <source>: preprocesses the source (-E) and prints "<n> <m>": the number of
# _Static_assert in the translation unit and the number of distinct plan-layout messages in it ("plan offset:
# <field>", "offsets[] entries are ..."); prints "0 0" and returns 1 if the preprocessor fails
plan_asserts() {
    local out
    out=$("$@" -E 2> /dev/null) || { echo "0 0"; return 1; }
    echo "$(grep -o '_Static_assert' <<< "$out" | wc -l) $(grep -oE '"(plan offset: [A-Za-z0-9_]+|offsets\[\] entries are [a-z0-9 -]+)"' <<< "$out" | sort -u | wc -l)"
}

# plan_plus8 <macro>: copies src/ffts_asm_offsets.h from stdin to stdout with the number of every "#define <macro>
# <number>" line increased by 8 (the line of each architecture)
plan_plus8() {
    awk -v m="$1" '$1 == "#define" && $2 == m && $3 ~ /^[0-9]+$/ {
            match($0, /^#define[[:space:]]+[A-Za-z0-9_]+[[:space:]]+/); pre = substr($0, 1, RLENGTH); rest = substr($0, RLENGTH + 1)
            match(rest, /^[0-9]+/); $0 = pre (substr(rest, 1, RLENGTH) + 8) substr(rest, RLENGTH + 1) }
         { print }'
}

# text_diff <objdump> <build dir A> <build dir B>: compares the .text section (disassembly with relocations) of every
# object file under CMakeFiles/ of two build trees, matched by path; prints "<objects compared> <names of the objects
# that differ or exist in one tree only, comma-separated, or ->"
text_diff() {
    local od=$1 a=$2 b=$3 f n=0 diffs=
    while IFS= read -r f; do
        n=$((n + 1))
        if [ ! -f "$a/$f" ] || [ ! -f "$b/$f" ] ||
           ! cmp -s <("$od" -dr -j .text "$a/$f" 2>&1 | grep -v 'file format') <("$od" -dr -j .text "$b/$f" 2>&1 | grep -v 'file format'); then
            diffs="$diffs,$(basename "$f" .o)"
        fi
    done < <( { (cd "$a" && find CMakeFiles -name '*.o'); (cd "$b" && find CMakeFiles -name '*.o'); } 2>/dev/null | sort -u)
    diffs=${diffs#,}
    echo "$n ${diffs:--}"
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
