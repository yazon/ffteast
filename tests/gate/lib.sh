# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# lib.sh - helpers of the gate driver run_gate.sh (sourced by it; bash only).
#
# Criteria: pass/fail print exactly one "PASS: <id> ..." or "FAIL: <id> ..." line and record "<id> <count>" for the
# comparison with tests/gate/expect/<tier>.txt; info prints an "INFO: ..." line and records nothing.
# Callers set HERE (tests/gate), WORK (the work directory) and RECORD (the criteria record file) first.

GATE_BASE=b22d839b61c5bd8a993e24ae3e01f39d9b5084fb
# ARM32 config A: NEON static assembly; a32_args <ARM32 toolchain file> [<flags>] sets the array A32B to the CMake
# options of its build of the work tree, and A32 to those of the reference a32 (run_gate.sh) and of the golden vectors'
# generator (oracle/gen_golden.sh), which b22d839 needs to leave its run-time code generator out
FL32="-march=armv7-a -mfpu=neon -mfloat-abi=hard -marm"
a32_args() {
    local f=${2:-$FL32}
    A32B=(-DCMAKE_TOOLCHAIN_FILE="$1" -DCMAKE_BUILD_TYPE=Release -DENABLE_NEON=ON
          "-DCMAKE_C_FLAGS=$f" "-DCMAKE_ASM_FLAGS=$f" -DCMAKE_EXE_LINKER_FLAGS=-static)
    A32=("${A32B[@]}" -DDISABLE_DYNAMIC_CODE=ON)
}
NPASS=0
NFAIL=0
declare -A CNT=()
RECORD=

summary_line() { SUMMARY_DONE=1; echo "SUMMARY $NPASS PASS $NFAIL FAIL"; }
# infrastructure error: exit 2 (the summary counts the error as one more failure)
die() { echo "ERROR: $*" >&2; NFAIL=$((NFAIL + 1)); summary_line; exit 2; }
# gate_exit: the EXIT trap of run_gate.sh. Without a summary the script was stopped by a command that failed where none may:
# an error of the gate (exit 2) and not a verdict
gate_exit() {
    [ -z "${SUMMARY_DONE:-}" ] || return 0
    echo "INFO: last criterion before the stop: $(tail -n 1 "$RECORD" 2> /dev/null | cut -d' ' -f1)"
    die "the gate stopped by itself (${STOP_AT:-in a function}); what follows did not run"
}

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
# src/, include/ and tests/test.c. Allowed: modifying the files the library changes, adding its new files, and deleting
# what is gone: the build system (Makefile.am, Makefile.in), the run-time code generator with its src/arch/, the VFP and
# the AltiVec code, the portable C macros under their old name (now macros-generic.h) and the two assembly sources that
# moved to tools/upstream/. Everything else (in particular src/macros-sse.h, src/macros-neon.h, src/patterns.h,
# include/ffts.h) must stay byte-identical. Prints each change outside the list; returns 0 or 1.
ALLOWED_MODIFY="src/ffts.c src/ffts_chirp_z.c src/ffts_internal.h src/ffts_static.c src/ffts_static.h src/ffts_transpose.c src/ffts_nd.c src/ffts_real.c src/ffts_real_nd.c src/macros.h src/neon.h src/ffts_trig.c tests/test.c"
ALLOWED_ADD="src/ffts_asm_offsets.h src/ffts_mixed.c src/ffts_mixed.h src/ffts_small.c src/ffts_small.h src/macros-generic.h src/neon32_static.S src/neon64_asm.h src/neon64_static_e.S src/neon64_static_o.S src/neon64_static_x.S"
ALLOWED_DELETE="src/Makefile.am src/Makefile.in src/codegen.c src/codegen.h src/codegen_arm.h src/codegen_sse.h src/sequitur.h src/vfp.h src/vfp.s src/macros-alpha.h src/macros-altivec.h src/neon.s src/neon_static.s"
allowed_diff() {
    awk -F'\t' -v mo="$ALLOWED_MODIFY" -v ad="$ALLOWED_ADD" -v de="$ALLOWED_DELETE" '
        BEGIN { n = split(mo, a, " "); for (i = 1; i <= n; i++) M[a[i]] = 1
                n = split(ad, a, " "); for (i = 1; i <= n; i++) A[a[i]] = 1
                n = split(de, a, " "); for (i = 1; i <= n; i++) D[a[i]] = 1 }
        NF >= 2 { s = substr($1, 1, 1); p = $2; ok = 0
                  if (s == "M" && (p in M)) ok = 1
                  else if (s == "A" && (p in A)) ok = 1
                  else if (s == "D" && ((p in D) || p ~ /^src\/arch\//)) ok = 1
                  if (!ok) { print "  outside the allowed-diff list: " s " " p; bad = 1 } }
        END { exit bad }' "$1"
}

# build <name> <source dir> <cmake args...>: configure and build in $WORK/b/<name>; status in $WORK/log/<name>.rc, the
# CMake arguments, one per line, in $WORK/log/<name>.args. The CMake executable is $BUILD_CMAKE (default cmake).
build() {
    local name=$1 src=$2 st=0 cm=${BUILD_CMAKE:-cmake}
    shift 2
    rm -rf "$WORK/b/$name"
    printf '%s\n' "$@" > "$WORK/log/$name.args"
    { "$cm" -S "$src" -B "$WORK/b/$name" "$@" > "$WORK/log/$name.cfg" 2>&1 &&
      "$cm" --build "$WORK/b/$name" -j "$BUILD_JOBS" > "$WORK/log/$name.build" 2>&1; } || st=$?
    echo "$st" > "$WORK/log/$name.rc"
}
built() { [ "$(cat "$WORK/log/$1.rc" 2>/dev/null)" = 0 ]; }

# configure <name> <source dir> <cmake args...>: configure only, in $WORK/b/<name>; status in $WORK/log/<name>.cfgrc,
# the CMake arguments in $WORK/log/<name>.args. The CMake executable is $BUILD_CMAKE (default cmake).
configure() {
    local name=$1 src=$2 st=0 cm=${BUILD_CMAKE:-cmake}
    shift 2
    rm -rf "$WORK/b/$name"
    printf '%s\n' "$@" > "$WORK/log/$name.args"
    "$cm" -S "$src" -B "$WORK/b/$name" "$@" > "$WORK/log/$name.cfg" 2>&1 || st=$?
    echo "$st" > "$WORK/log/$name.cfgrc"
}

# cmake_warnings <log>: the number of "CMake Warning", "CMake Deprecation Warning" and "CMake Error" messages of a
# configure log; "-" if there is no log. CMakeLists.txt has no warning of its own for a supported target, and an option
# that it does not know (a removed one) gives one of CMake's
cmake_warnings() {
    if [ -f "$1" ]; then grep -cE '^CMake (Warning|Deprecation Warning|Error)' "$1" || true; else echo -; fi
}

# The options of CMakeLists.txt, by name, and the names that went with the removed code: options, the macros they
# defined, and calls that only a run-time code generator makes
OPTIONS="ENABLE_JNI ENABLE_NEON ENABLE_SHARED ENABLE_STATIC GENERATE_POSITION_INDEPENDENT_CODE"
REMOVED_RE='(ENABLE_VFP|HAVE_VFP|DISABLE_DYNAMIC_CODE|DYNAMIC_DISABLED|FFTS_LUT_LAYOUT_C|HAVE_SYS_MMAN_H|__ALTIVEC__|codegen|sequitur)'
# options_ok <tree>: its CMakeLists.txt has exactly the options OPTIONS, its README.md describes exactly these, and
# neither CMakeLists.txt nor a file under src/, include/ or java/ has a name of REMOVED_RE; prints "<options> <what it
# found>"; returns 0 or 1
options_ok() {
    local c r x
    c=$(sed -nE 's/^[[:space:]]*option\([[:space:]]*([A-Za-z0-9_]+).*/\1/p' "$1/CMakeLists.txt" | sort | tr '\n' ' ' | sed 's/ $//')
    r=$(sed -nE 's/^    ([A-Z][A-Z_]+)  +[A-Z].*/\1/p' "$1/README.md" | sort | tr '\n' ' ' | sed 's/ $//')
    x=$(cd "$1" && grep -rnoE "$REMOVED_RE" CMakeLists.txt src include java 2> /dev/null | sort -u | head -n 3 | tr '\n' ' ' | sed 's/ $//')
    echo "$(wc -w <<< "$c") CMakeLists.txt: $c; README.md: $([ "$r" = "$c" ] && echo the same || echo "${r:-none}"); removed names: ${x:-none}"
    [ "$c" = "$OPTIONS" ] && [ "$r" = "$OPTIONS" ] && [ -z "$x" ]
}

# src_used <tree> <build>:<compiler>...: the files under src/ of the tree that these builds use: the sources that each
# compiled into its libffts.a and what they include (-M with the flags of the build), one path per line, sorted
src_used() {
    local t=$1 p b f o flags
    shift
    for p in "$@"; do
        b=$WORK/b/${p%%:*}; flags=$(static_flags "$b")
        while IFS= read -r o; do
            f=$t/${o%.o}
            # shellcheck disable=SC2086
            "${p#*:}" $flags -M "$f" 2> /dev/null | tr -d '\\' | tr ' ' '\n' | sed '/^$/d' || true
        done < <(cd "$b/CMakeFiles/ffts_static.dir" 2> /dev/null && find src -name '*.o' | sort) |
            while IFS= read -r f; do if [ -f "$f" ]; then readlink -f "$f"; fi; done | sed -n "s|^$(readlink -f "$t")/\(src/.*\)|\1|p"
    done | sort -u
}
# src_unused <file list> <list of src_used>: the entries of the first that the second does not have, space-separated
src_unused() { comm -23 <(sort -u "$1") "$2" | tr '\n' ' ' | sed 's/ $//'; }

# The functions that only a program with run-time code calls: memory made executable, mapped or flushed
EXEC_RE='^_*(mprotect|mmap|mmap64|munmap|pkey_mprotect|memfd_create|cacheflush|clear_cache|sys_icache_invalidate)$'
# exec_imports <archive, object or shared library>: the undefined symbols among EXEC_RE in its symbol tables,
# space-separated; "no symbols" if it has none at all (a missing or stripped file)
exec_imports() {
    readelf -sW "$1" 2> /dev/null | awk -v re="$EXEC_RE" '$1 ~ /^[0-9]+:$/ { n++; s = $8; sub(/@.*/, "", s)
            if ($7 == "UND" && s ~ re && !(s in x)) { x[s] = 1; o = o " " s } }
        END { print n ? substr(o, 2) : "no symbols" }'
}
# imports_ok <file>...: none of them imports a function of EXEC_RE; prints "<files that do not> <the others with what
# they import>"; returns 0 or 1
imports_ok() {
    local f r n=0 d=""
    for f in "$@"; do
        r=$(exec_imports "$f")
        if [ -z "$r" ]; then n=$((n + 1)); else d="$d; ${f#"$WORK"/}: $r"; fi
    done
    echo "$n ${d:-none}"
    [ "$n" = $# ] && [ $# -gt 0 ]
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

# The pinned compiler warning sets of the AArch64 and Android builds, "<file>: <message> [<option>]", without positions.
# GCC: the four unused double-precision constant tables of ffts_static.c and, in NEON builds (the default AArch64
# configure), MULI_SIGN of ffts.c. Clang (NDK), generic C builds (-DENABLE_NEON=OFF): the four unused tables.
WARN_GCC="src/ffts_static.c: 'ffts_constants_small_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_small_inv_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_64f' defined but not used [-Wunused-const-variable=]
src/ffts_static.c: 'ffts_constants_inv_64f' defined but not used [-Wunused-const-variable=]
src/ffts.c: variable 'MULI_SIGN' set but not used [-Wunused-but-set-variable]"
WARN_CLANG="src/ffts_static.c: unused variable 'ffts_constants_small_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_small_inv_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_64f' [-Wunused-const-variable]
src/ffts_static.c: unused variable 'ffts_constants_inv_64f' [-Wunused-const-variable]"
# Clang (NDK), NEON builds (the default configure, arm64-v8a and armeabi-v7a): the four unused tables, MULI_SIGN of
# ffts.c, and the generic C passes of ffts_static.c that the NEON kernels replace (static functions, so clang reports
# them; GCC does not warn about them)
WARN_CLANG_NEON="$WARN_CLANG
src/ffts.c: variable 'MULI_SIGN' set but not used [-Wunused-but-set-variable]
src/ffts_static.c: unused function 'V4SF_X_4' [-Wunused-function]
src/ffts_static.c: unused function 'V4SF_X_8' [-Wunused-function]
src/ffts_static.c: unused function 'ffts_static_firstpass_odd_32f' [-Wunused-function]
src/ffts_static.c: unused function 'ffts_static_firstpass_even_32f' [-Wunused-function]"

# warn_set <build log> <source dir>: the distinct compiler warnings of a build log, one "<file>: <message> [<option>]"
# per line (the source directory, line and column removed), sorted; any other line that contains "warning:" (a
# linker or driver warning, a warning without an option) is printed as "UNEXPECTED: <line>"
warn_set() {
    awk -v pre="$2/" '/warning:/ { l = $0; if (index(l, pre) == 1) l = substr(l, length(pre) + 1)
        if (l ~ /^[^: ]+:[0-9]+:[0-9]+: warning: .* \[-W[^]]+\]$/) { sub(/:[0-9]+:[0-9]+: warning: /, ": ", l); print l }
        else print "UNEXPECTED: " l }' "$1" 2>/dev/null | sort -u
}

# warn_check <build log> <source dir> gcc|clang|clang_neon: prints "<n> <m>": the n distinct warnings of the log, m of
# them outside the pinned set (or unexpected); then the m lines, indented. Returns 0 if m = 0 and the log exists.
warn_check() {
    local got pin bad
    [ -f "$1" ] || { echo "0 1"; echo "  missing build log"; return 1; }
    got=$(warn_set "$1" "$2")
    case $3 in gcc) pin=$WARN_GCC ;; clang_neon) pin=$WARN_CLANG_NEON ;; *) pin=$WARN_CLANG ;; esac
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

# text_diff <objdump> <build dir A> <build dir B>: compares the code sections (.text and, in an NDK build, one
# .text.<function> each; disassembly with relocations) of every object file under CMakeFiles/ of two build trees, matched
# by path; prints "<objects compared> <names of the objects that differ or exist in one tree only, comma-separated, or ->"
text_diff() {
    local od=$1 a=$2 b=$3 f n=0 diffs=
    while IFS= read -r f; do
        n=$((n + 1))
        if [ ! -f "$a/$f" ] || [ ! -f "$b/$f" ] ||
           ! cmp -s <("$od" -dr "$a/$f" 2>&1 | grep -v 'file format') <("$od" -dr "$b/$f" 2>&1 | grep -v 'file format'); then
            diffs="$diffs,$(basename "$f" .o)"
        fi
    done < <( { (cd "$a" && find CMakeFiles -name '*.o'); (cd "$b" && find CMakeFiles -name '*.o'); } 2>/dev/null | sort -u)
    diffs=${diffs#,}
    echo "$n ${diffs:--}"
}

# pid32_prefix <bwrap> <pid_max>: the 32-bit C library of Android stops a program whose process id is above 65535
# ("32-bit pthread_mutex_t only supports pids <= 65535"). Prints the command that gives such a program a small process
# id: the given bwrap with a process id namespace, if it works; nothing, if the system's kernel.pid_max keeps every
# process id in the range; returns 1 if neither holds
pid32_prefix() {
    local -a p=("$1" --dev-bind / / --unshare-pid --proc /proc --die-with-parent)
    if [ "$("${p[@]}" echo works 2> /dev/null || true)" = works ]; then echo "${p[*]}"
    elif [[ $2 =~ ^[0-9]+$ ]] && [ "$2" -le 65535 ]; then echo
    else return 1; fi
}

# emulator <q64|q32|q32b|qmax|native>: sets the array E to the emulator command of a harness process: q64 qemu-aarch64
# -cpu cortex-a53 (the Armv8.0-A baseline), q32 qemu-arm, q32b the same for a program linked with the 32-bit C library
# of Android, behind $PID32 (pid32_prefix), qmax qemu-aarch64 -cpu max (BTI enforced on programs marked BTI; the BTI
# runs only), native none
emulator() {
    E=()
    case $1 in
        q64) E=(qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu) ;;
        q32) E=(qemu-arm -L /usr/arm-linux-gnueabihf) ;;
        # shellcheck disable=SC2206
        q32b) E=(${PID32:-} qemu-arm) ;;
        qmax) E=(qemu-aarch64 -cpu max -L /usr/aarch64-linux-gnu) ;;
    esac
}

# run_job "<name>|<q64|q32|q32b|qmax|native>|<binary>|<options>|<kind>": one harness process, from the work directory;
# output in $WORK/res/<name>.<kind>.{txt,err,rc}. Exported for xargs.
run_job() {
    local name emu bin opts kind st=0
    local -a E=()
    IFS='|' read -r name emu bin opts kind <<< "$1"
    emulator "$emu"
    cd "$WORK" || return 1
    # the outer redirection drops the shell's own report of a process killed by a signal (the exit status keeps it)
    # shellcheck disable=SC2086
    { timeout "$JOB_TIMEOUT" "${E[@]}" "$bin" $opts $kind > "res/$name.$kind.txt" 2> "res/$name.$kind.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/$name.$kind.rc"
}

# run_cmd "<name>|<q64|q32|q32b|qmax|native>|<binary>|<arguments>": one process of a helper program (the table dump, the
# golden-vector generator, the BTI programs), from the work directory; output in $WORK/res/x/<name>.{txt,err,rc}.
# Exported for xargs.
run_cmd() {
    local name emu bin args st=0
    local -a E=()
    IFS='|' read -r name emu bin args <<< "$1"
    emulator "$emu"
    cd "$WORK" || return 1
    # shellcheck disable=SC2086
    { timeout "$JOB_TIMEOUT" "${E[@]}" "$bin" $args > "res/x/$name.txt" 2> "res/x/$name.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/x/$name.rc"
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

# ab_done <file> [<program>]: a process of an A/B harness (ab/ab_hash.c, the default, or ab/ab_loops.c: program
# ab_loops; stage AB) completed: exit 0 ($WORK/res/x/<name>.rc next to its output) and its last line is the END line of
# the program with as many lines as it printed. Prints the problem; returns 0 or 1.
ab_done() {
    local f=$1 p=${2:-ab_hash} st e n
    st=$(cat "${f%.txt}.rc" 2>/dev/null || echo missing)
    e=$(tail -n 1 "$f" 2>/dev/null || true)
    n=$(grep -c ' chk=' "$f" 2>/dev/null || true)
    if [ "$st" = 0 ] && [[ $e =~ ^END\ $p\ lines=([0-9]+)\ flagged=[0-9]+$ ]] && [ "${BASH_REMATCH[1]}" = "$n" ]; then
        return 0
    fi
    echo "  ${f##*/}: exit $st, last line '$(cut -c1-60 <<< "$e")', stderr '$(head -n 1 "${f%.txt}.err" 2>/dev/null | cut -c1-80)'"
    return 1
}

# ab_cmp <reference> <file>: the configuration lines of an A/B harness output against the lines with the same key
# (kind, shape, sign, mode, offset, pattern) in the reference output; prints "<n> lines: <i> identical, <d> differing,
# <m> without a reference line" and, if some differ, "; differing by pattern: <pattern>=<count> ..."
ab_cmp() {
    awk 'NR == FNR { if ($1 != "END") ref[$1 " " $2 " " $3 " " $4 " " $5 " " $6] = $0; next }
         $1 == "END" { next }
         { n++; k = $1 " " $2 " " $3 " " $4 " " $5 " " $6
           if (!(k in ref)) miss++; else if (ref[k] != $0) { d++; dp[$6]++ } else same++ }
         END { printf "%d lines: %d identical, %d differing, %d without a reference line", n, same, d, miss
               np = split("p0 p1 p2 p3 p4 p5 p6 s0 s1 s2 s3 s4 s5 s6 n0 n1 pairs uni exact sparse sub inf nan groups allpairs tables dyadic words *", P, " "); s = ""
               for (i = 1; i <= np; i++) if (P[i] in dp) s = s " " P[i] "=" dp[P[i]]
               if (s != "") printf "; differing by pattern:%s", s
               print "" }' "$1" "$2"
}

# plans_eval <build...>: the runs plans_<build> of e2e/plan_args.c; prints "<calls with the right answer> <a summary per
# build>"; status 1 if a run is incomplete or a call is flagged
plans_eval() {
    local b f n=0 a x st=0 d=""
    for b in "$@"; do
        f=$WORK/res/x/plans_$b.txt
        a=$(grep -c ' chk=-$' "$f" 2> /dev/null || true); a=${a:-0}
        ab_done "$f" plan_args > /dev/null && [ "$a" -gt 0 ] && [ "$a" = "$(grep -c ' chk=' "$f")" ] || st=1
        x=$(grep -m 1 ' chk=[^-]' "$f" 2> /dev/null || true)
        n=$((n + a))
        d="$d; $b: $(tail -n 1 "$f" 2> /dev/null || echo missing), $(grep -c ' got=plan ' "$f" 2> /dev/null || true) plans, $(grep -c ' res=ok ' "$f" 2> /dev/null || true) equal to the DFT${x:+, first: $x}"
    done
    echo "$n ${d#; }"
    return $st
}

# lines_eval <name> <program> <build...>: the runs <name>_<build> of a helper program that flags what is wrong (chk=);
# prints "<lines without a flag> <a summary per build>"; status 1 if a run is incomplete or a line is flagged
lines_eval() {
    local b f n=0 a x st=0 d="" name=$1 prog=$2
    shift 2
    for b in "$@"; do
        f=$WORK/res/x/${name}_$b.txt
        a=$(grep -c ' chk=-$' "$f" 2> /dev/null || true); a=${a:-0}
        ab_done "$f" "$prog" > /dev/null && [ "$a" -gt 0 ] && [ "$a" = "$(grep -c ' chk=' "$f")" ] || st=1
        x=$(grep -m 1 ' chk=[^-]' "$f" 2> /dev/null || true)
        n=$((n + a)); d="$d; $b: $(tail -n 1 "$f" 2> /dev/null || echo missing)${x:+, first: $x}"
    done
    echo "$n ${d#; }"
    return $st
}
# c2d_eval <build...>: the complex 2-D transforms equal to the DFT, e2e/c2d_dft.c; alloc_eval <build...>: the constructor
# calls of e2e/alloc_fail.c that stand every failed allocation
c2d_eval() { lines_eval c2d c2d_dft "$@"; }
alloc_eval() { lines_eval alloc alloc_fail "$@"; }
# bufs_eval <build...>: the real 1-D transforms for every relation of their buffers, e2e/real_bufs.c
bufs_eval() { lines_eval bufs real_bufs "$@"; }
# diff_sizes <reference> <output> <kind>: the shapes of that kind with a run whose hash, counts or flags differ in two
# outputs of e2e/ffts_hash.c, in the order of the first, space-separated; "-" for none, "incomplete" if a run is missing
diff_sizes() {
    awk -v kd="$3" '$1 != kd || NF < 8 { next }
         { k = $2 " " $3 " " $4; v = $5 " " $6 " " $7 " " $8 }
         NR == FNR { r[k] = v; n++; if (!($2 in s)) { s[$2] = 0; w[++c] = $2 } next }
         { m++; if (!(k in r)) miss = 1; else if (r[k] != v) s[$2] = 1 }
         END { for (i = 1; i <= c; i++) if (s[w[i]]) o = o (o == "" ? "" : " ") w[i]
               print (!n || n != m || miss) ? "incomplete" : (o == "" ? "-" : o) }' "$1" "$2" 2> /dev/null || echo incomplete
}
# sizes_where <condition>: those of the numbers N on its input for which the condition holds, space-separated: an integer
# expression of N, M = N/2 and P = (M + 1)/2, the number of pairs in the loop of src/ffts_real.c; "=<list>" gives the list
sizes_where() {
    local N M P o=""
    if [ "${1#=}" != "$1" ]; then cat > /dev/null; echo "${1#=}"; return; fi
    while read -r N; do
        M=$((N / 2)); P=$(((M + 1) / 2))
        if (($1)); then o="$o $N"; fi
    done
    echo "${o# }"
}
# mixed_where <condition>: the same for the sizes N = 2^A * 3^B * 5^C of src/ffts_mixed.c, an integer expression of N, A, B,
# C and what they give there. For A < 2 the first step has S transforms of F points: F = 2^A * 5, or without a factor 5
# 2^A * 3, and 9 for N = 9, 27, ...; for A >= 2 F is 0 and S = N / 2^A. T passes follow, U of 5 and then V of 3, and the
# first K of them are done in parts: their results have at most 2048 values
mixed_where() {
    local N A B C F S T U V K L o=""
    if [ "${1#=}" != "$1" ]; then cat > /dev/null; echo "${1#=}"; return; fi
    while read -r N; do
        A=0; B=0; C=0; L=$N
        while ((L % 2 == 0)); do L=$((L / 2)); A=$((A + 1)); done
        while ((L % 3 == 0)); do L=$((L / 3)); B=$((B + 1)); done
        while ((L % 5 == 0)); do L=$((L / 5)); C=$((C + 1)); done
        F=0; U=$C; V=$B; L=$((1 << A))
        if ((A < 2)); then
            if ((C)); then F=$((5 * L)); U=$((C - 1))
            elif ((A == 0 && B > 1)); then F=9; V=$((B - 2))
            else F=$((3 * L)); V=$((B - 1)); fi
            L=$F
        fi
        S=$((N / L)); T=$((U + V)); K=0
        while ((K < T && L * (K < U ? 5 : 3) <= 2048)); do L=$((L * (K < U ? 5 : 3))); K=$((K + 1)); done
        if (($1)); then o="$o $N"; fi
    done
    echo "${o# }"
}
# chirp_len <N> <d> <c9> <c5> <c3>: the length M of the transforms inside Bluestein's algorithm for N values, if it must be
# 2N - d or more and may be 2^k, 9 * 2^k from c9 on, 5 * 2^k from c5 on and 3 * 2^k from c3 on, each 0 for never: the
# shortest one. CHIRP_RULE is the rule of the AArch64 NEON build; that of every other build is 1 0 0 0. Written apart from
# src/ffts_mixed.c, like the table in e2e/chirp.c
CHIRP_RULE="2 288 80 1536"
chirp_len() {
    local n=$((2 * $1 - $2)) b=1 q M
    shift
    while ((b < n)); do b=$((b * 2)); done
    set -- 9 "$2" 5 "$3" 3 "$4"
    while [ $# -gt 0 ]; do
        q=$1; M=$1
        while (($2 && (M < n || M < $2))); do M=$((M * 2)); done
        if (($2 && M < b)); then b=$M; fi
        shift 2
    done
    echo "$b"
}
# chirp_where <condition>: those of the sizes N of Bluestein's algorithm on its input for which the condition holds, as
# sizes_where: "-" none, "all", "=<list>", "<d> <c9> <c5> <c3>": the length by this rule is another one than by CHIRP_RULE,
# or the same with a "!" before it: it is the same one
chirp_where() {
    local N o="" same=0
    case $1 in -) cat > /dev/null; return ;; =*) cat > /dev/null; echo "${1#=}"; return ;; esac
    [ "${1#!}" = "$1" ] || same=1
    while read -r N; do
        # shellcheck disable=SC2086
        if [ "$1" = all ] || (($(chirp_len "$N" ${1#!}) == $(chirp_len "$N" $CHIRP_RULE) ? same : !same)); then o="$o $N"; fi
    done
    echo "${o# }"
}
# chirp_mixed <condition>: those of the sizes N on its input whose length M is no power of two and satisfies the condition
# as mixed_where takes it for N = M: the sizes at which a defect of src/ffts_mixed.c shows in Bluestein's algorithm
chirp_mixed() {
    local N M o="" s="" w
    local -A len=()
    while read -r N; do
        # shellcheck disable=SC2086
        M=$(chirp_len "$N" $CHIRP_RULE)
        if ((M & (M - 1))); then len[$N]=$M; s="$s $N"; fi
    done
    w=$(for N in $s; do echo "${len[$N]}"; done | sort -nu | mixed_where "$1")
    for N in $s; do case " $w " in *" ${len[$N]} "*) o="$o $N" ;; esac; done
    echo "${o# }"
}
# chirp_flags <output of e2e/chirp.c>: "<sizes with the case plan flagged>|<sizes with another one flagged>|<these
# cases:flags>|<S if a line without a plan is flagged, else ->"; a size with one sign only as in nd_flags
chirp_flags() {
    awk 'function add(l, w) { return index(" " l " ", " " w " ") ? l : l (l == "" ? "" : " ") w }
         function list(k,    n, i, s, o) {
             n = split(sh[k], s, " ")
             for (i = 1; i <= n; i++) o = add(o, s[i] (sg[k, s[i]] == "-1 +1" ? "" : ":" sg[k, s[i]]))
             return o }
         / chk=[^-]/ { f = substr($NF, 5)
                       if ($2 == "+0") { z = add(z, f); next }
                       k = $3 == "plan"; sh[k] = add(sh[k], $1); sg[k, $1] = add(sg[k, $1], $2)
                       if (k) { if (f != "M") z = add(z, f) } else { cs = add(cs, $3); n = length(f)
                                for (i = 1; i <= n; i++) fl = add(fl, substr(f, i, 1)) } }
         END { printf "%s|%s|%s|%s\n", list(1), list(0), cs (cs == "" ? "" : ":") fl, z == "" ? "-" : z }' "$1" 2> /dev/null
}
# chirp_eval <build...>: the lengths in Bluestein's algorithm and the buffers at both sides of their limits, e2e/chirp.c
chirp_eval() { lines_eval chirp chirp "$@"; }
# real_flags <output of e2e/real_bufs.c>: "<number of flagged cases> <kind> <sizes N>": dft, zero (the case zero alone),
# buffers or both. real_sizes <output>...: the sizes N of its lines (field 1; 2 in outputs of ab/ab_loops.c with -2)
real_flags() {
    awk '/ chk=[^-]/ { c = $3 == "dft" || $3 == "zero" ? $3 : "buffers"; k[c] = 1; if (!($1 in s)) o = o " " $1; s[$1] = 1; m++ }
         END { if ("zero" in k && length(k) > 1) { delete k["zero"]; k["buffers"] = 1 }
               c = "none"; for (o1 in k) c = o1; if (length(k) > 1) c = "both"
               printf "%d %s%s\n", m, c, o }' "$1" 2> /dev/null
}
real_sizes() {
    local f=1
    if [ "$1" = -2 ]; then f=2; shift; fi
    awk -v f="$f" '/ chk=/ && !($f in s) { s[$f] = 1; print $f }' "$@" 2> /dev/null || true
}
# nd_eval <build...>: the complex and real 2-D transforms for every relation of their buffers, e2e/nd_bufs.c. nd_flags
# <output>: "<shapes>|<cases>|<flags>" of its flagged lines: the shapes with both signs flagged ([r]<h>x<w>:<sign> with
# one), the kinds of case (apart: s.., after and before; inplace: i..; up; down) and the letters
nd_eval() { lines_eval nd nd_bufs "$@"; }
nd_flags() {
    awk 'function add(l, w) { return index(" " l " ", " " w " ") ? l : l (l == "" ? "" : " ") w }
         / chk=[^-]/ { c = $3 ~ /^(s..|after|before)$/ ? "apart" : $3 ~ /^i..$/ ? "inplace" : $3
                       sh = add(sh, $1); sg[$1] = add(sg[$1], $2); cs = add(cs, c); fl = add(fl, substr($4, 5)) }
         END { n = split(sh, s, " "); sh = ""
               for (i = 1; i <= n; i++) sh = add(sh, s[i] (sg[s[i]] == "-1 +1" ? "" : ":" sg[s[i]]))
               printf "%s|%s|%s\n", sh, cs, fl }' "$1" 2> /dev/null
}
# nd_ways <output> [<reference>]: "<shapes> <way>" for each way in which src/ffts_small.c did the columns, the shapes
# written as in nd_flags, comma-separated (the lines way= of e2e/nd_bufs.c, without those that begin with "-"). With the
# output of another library, which can have more shapes, "<shapes> <way there>><way>" for each way that is not the one
# there; "-" for none, "incomplete" without lines or if the reference lacks one
nd_ways() {
    awk -v two=$(($# - 1)) '
         $3 !~ /^way=/ { next }
         { c = substr($3, 5); k = $1 " " $2 }
         two && NR == FNR { r[k] = c; next }
         { n++ }
         two { if (!(k in r)) miss = 1; if (r[k] == c) next; c = r[k] ">" c }
         !two && c ~ /^-/ { next }
         { if (!(c in l)) o[++q] = c
           if (!((c, $1) in sg)) l[c] = l[c] " " $1
           sg[c, $1] = sg[c, $1] (sg[c, $1] == "" ? "" : " ") $2 }
         END { if (!n || miss) { print "incomplete"; exit }
               for (i = 1; i <= q; i++) {
                   if (i > 1) w = w ", "
                   z = split(l[o[i]], s, " ")
                   for (j = 1; j <= z; j++) w = w s[j] (sg[o[i], s[j]] == "-1 +1" ? "" : ":" sg[o[i], s[j]]) " "
                   w = w o[i]
               }
               print q ? w : "-" }' "${@:2}" "$1" 2> /dev/null || echo incomplete
}
# small_eval <build...>: the transforms of 32 and 64 points, e2e/small.c. small_flags <output without its suffix .txt>:
# "<sizes>;<cases>;<flags>" of its flagged lines, as nd_flags (the cases plan, table, abi, dft, words, apart, inplace, up
# and down), and behind them, if the program did not exit with 0, ";exit <status> after <its last line>".
# small_words <reference> <output>: the patterns of its lines "words" whose hash differs from that of the reference,
# comma-separated, "all" for all eight, "-" for none
small_eval() { lines_eval small small "$@"; }
small_flags() {
    local e
    e=$(cat "$1.rc" 2> /dev/null || echo missing)
    awk 'function add(l, w) { return index(" " l " ", " " w " ") ? l : l (l == "" ? "" : " ") w }
         / chk=[^-]/ { c = $3 ~ /^s..$/ ? "apart" : $3 ~ /^i..$/ ? "inplace" : $3
                       sh = add(sh, $1); sg[$1] = add(sg[$1], $2); cs = add(cs, c); fl = add(fl, substr($NF, 5)) }
         END { n = split(sh, s, " "); sh = ""
               for (i = 1; i <= n; i++) sh = add(sh, s[i] (sg[s[i]] == "-1 +1" ? "" : ":" sg[s[i]]))
               printf "%s;%s;%s", sh, cs, fl }' "$1.txt" 2> /dev/null || true
    if [ "$e" != 0 ]; then printf ';exit %s after %s' "$e" "$(tail -n 1 "$1.txt" 2> /dev/null | sed 's/ chk=.*//')"; fi
    echo
}
small_words() {
    awk '$3 != "words" { next }
         { split($4, q, "/"); if (!(q[1] in s)) { s[q[1]] = 0; p[++n] = q[1] } }
         NR == FNR { r[$1 " " $2 " " $4] = $5; next }
         r[$1 " " $2 " " $4] != $5 { s[q[1]] = 1 }
         END { for (i = 1; i <= n; i++) if (s[p[i]]) { o = o (o == "" ? "" : ",") p[i]; m++ }
               print !n ? "missing" : m == n ? "all" : o == "" ? "-" : o }' "$1" "$2" 2> /dev/null || echo missing
}

# same_runs <A> <B>: the run lines of the harness output B are those of A, byte for byte, up to the size limit of B (its
# line "LIMIT ffts_hash <points>"; without one every line)
same_runs() {
    local l
    l=$(sed -n 's/^LIMIT ffts_hash //p' "$2" 2> /dev/null | sort -n | head -n 1 || true)
    cmp -s <(runs_upto "$1" "${l:-0}") <(runs_upto "$2" 0)
}
runs_upto() { awk -v l="$2" '/ chk=/ { n = split($2, d, "x"); p = 1; for (i = 1; i <= n; i++) p *= d[i]; if (!l || p <= l) print }' "$1" 2> /dev/null; }

# hash_file <name> <kind...>: concatenate the per-kind outputs of <name>, in the given order, to $WORK/res/<name>.txt
hash_file() {
    local name=$1 k
    shift
    for k in "$@"; do cat "$WORK/res/$name.$k.txt" 2>/dev/null || true; done > "$WORK/res/$name.txt"
}

# --- the kernel gate (S1, S2, S3, S4, S8) ------------------------------------------------------------------------

# run_oracle "<name>|<binary>|<options>|<golden file>": one process of the kernel oracle (g1_check or g1_e2e) under
# qemu-aarch64 -cpu cortex-a53, from the work directory; output in $WORK/res/s3/<name>.{txt,err,rc}. Exported for
# xargs.
run_oracle() {
    local name bin opts g st=0
    IFS='|' read -r name bin opts g <<< "$1"
    cd "$WORK" || return 1
    # shellcheck disable=SC2086
    { timeout "$JOB_TIMEOUT" qemu-aarch64 -cpu cortex-a53 "$bin" $opts "$g" > "res/s3/$name.txt" 2> "res/s3/$name.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/s3/$name.rc"
}

# run_mut "<name>|<binary>|<arguments>": one AArch64 process of the S8 mutants (mutants/: the oracle or a union
# harness linked with a mutated kernel) under qemu-aarch64 -cpu cortex-a53, from the work directory, with the time
# limit MUT_TIMEOUT (status 124 when it expires); output in $WORK/res/m/<name>.{txt,err,rc}. Exported for xargs.
run_mut() {
    local name bin args st=0
    IFS='|' read -r name bin args <<< "$1"
    cd "$WORK" || return 1
    # shellcheck disable=SC2086
    { timeout "$MUT_TIMEOUT" qemu-aarch64 -cpu cortex-a53 "$bin" $args > "res/m/$name.txt" 2> "res/m/$name.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/m/$name.rc"
}

# run_s4 "<name>|<writer>|<writer arguments>|<label>:<checker>:<base offset>[:<mode>] ...": one job of the union
# harnesses (S4, and their special-value mode s5 for S5) or of their S8 controls, from the work directory. The ARM32
# writer runs under qemu-arm and writes the dump s4/<name>.bin; then every checker reads it under qemu-aarch64 -cpu
# cortex-a53 at its base offset (in its mode, if one is given), all of them in parallel. Output in
# $WORK/res/s4/<name>.<a32|label>.{txt,err,rc}; no checker runs if the writer failed. Exported for xargs.
run_s4() {
    local name w wa cks c lbl bin off mode st=0
    IFS='|' read -r name w wa cks <<< "$1"
    cd "$WORK" || return 1
    # shellcheck disable=SC2086
    { timeout "$JOB_TIMEOUT" qemu-arm "$w" "s4/$name.bin" $wa > "res/s4/$name.a32.txt" 2> "res/s4/$name.a32.err" || st=$?; } 2> /dev/null
    echo "$st" > "res/s4/$name.a32.rc"
    [ "$st" = 0 ] || return 0
    for c in $cks; do
        IFS=: read -r lbl bin off mode <<< "$c"
        { st=0
          # shellcheck disable=SC2086
          { timeout "$JOB_TIMEOUT" qemu-aarch64 -cpu cortex-a53 "$bin" "s4/$name.bin" "$off" $mode > "res/s4/$name.$lbl.txt" \
                2> "res/s4/$name.$lbl.err" || st=$?; } 2> /dev/null
          echo "$st" > "res/s4/$name.$lbl.rc"; } &
    done
    wait
}

# s4_sum <name>.<label> <harness o|e|x48>: the checker's SUMMARY line of the whole run (empty if there is none)
s4_sum() { grep -m 1 "^SUMMARY xh_$2: base offset " "$WORK/res/s4/$1.txt" 2> /dev/null || true; }
# s4_configs <SUMMARY line>: its number of configurations
s4_configs() { sed -nE 's/^SUMMARY xh_[a-z0-9]+: base offset [0-9]+ B, ([0-9]+) configs.*/\1/p' <<< "$1"; }
# s4_fails <SUMMARY line>: its number of failing configurations
s4_fails() { sed -nE 's/.*, failing configs ([0-9]+)$/\1/p' <<< "$1"; }
# s5_sum <name>.<label> <harness o|e|x48> <check fzdn|dn0|rm>: the SUMMARY line of one check of a checker run in the
# special-value mode s5 (empty if there is none)
s5_sum() { grep -m 1 "^SUMMARY xh_$2 S5 $3: base offset " "$WORK/res/s4/$1.txt" 2> /dev/null || true; }
# s5_nums <SUMMARY line of s5_sum>: its fields "<FPCR> <configs> <kernel runs> <words> <differing from ref.c>
# <canonicalised words> <canonicalised configs> <layout differences> <differing from ARM32> <their bits> <layout 0:
# both NaN> <layout 0: other> <configs differing from ARM32> <NaN in both> <failing configs>", or nothing
s5_nums() {
    local re='^SUMMARY [a-z0-9_]+ +S5 [a-z0-9]+: base offset [0-9]+ B, FPCR ([0-9a-f]+), ([0-9]+) configs, ([0-9]+) kernel runs, ([0-9]+) words, '
    re+='vs ref\.c ([0-9]+) differing \(canonicalised ([0-9]+) in ([0-9]+) configs\), layouts ([0-9]+) differing, vs ARM32 ([0-9]+) differing '
    re+='\(([0-9]+) bits; layout 0: both NaN ([0-9]+), other ([0-9]+), in ([0-9]+) configs\), NaN in both ([0-9]+), failing configs ([0-9]+)$'
    if [[ $1 =~ $re ]]; then echo "${BASH_REMATCH[*]:1}"; fi
}

# s3_check <name> <provider line> <records "e o x4 x8 x8_t"> <chain transforms> <canary line or ->: one g1_check run
# in $WORK/res/s3: exit 0, the provider line first, no CRASH: or CANARY: line, the SUMMARY line with exactly these
# counts, every record bit-exact and no provider violation, and the port provider's canary totals line; prints the
# SUMMARY (and canary) line; returns 0 or 1
s3_check() {
    local f=$WORK/res/s3/$1.txt kl=$2 ch=$4 can=$5 rc sum want st=0 e o x4 x8 x8t
    rc=$(cat "$WORK/res/s3/$1.rc" 2> /dev/null || echo missing)
    read -r e o x4 x8 x8t <<< "$3"
    want="SUMMARY iso: e $e/$e  o $o/$o  x4 $x4/$x4  x8 $x8/$x8  x8_t $x8t/$x8t | chain $ch/$ch transforms | "
    sum=$(grep '^SUMMARY ' "$f" 2> /dev/null | tail -n 1 || true)
    [ "$rc" = 0 ] || st=1
    [ "$(head -n 1 "$f" 2> /dev/null || true)" = "$kl" ] || st=1
    if grep -qE '^(CRASH|CANARY):' "$f" 2> /dev/null; then st=1; fi
    if [ "${sum#"$want"}" = "$sum" ] || [[ $sum != *' bytes compared | 0 provider violations | ALL BIT-EXACT' ]]; then st=1; fi
    if [ "$can" != - ] && [ "$(grep '^CANARY port:' "$f" 2> /dev/null || true)" != "$can" ]; then st=1; fi
    echo "exit $rc, ${sum:-no SUMMARY line}$([ "$can" = - ] || echo "; $(grep '^CANARY port:' "$f" 2> /dev/null || echo 'no canary line')")"
    return $st
}

# kplant <in.S> <out.S> <function> <insert|subst|delete|head> <argument>: a copy of a kernel source with one planted
# defect in one function: insert lines after its ffts_a64_func line; subst "<from>=><to>" in its first line that
# contains <from>; delete its first line that contains the argument; head: replace its ffts_a64_func line. Lines of
# the argument are separated by ';'. Returns 1 if the plant did not apply.
kplant() {
    awk -v fn="$3" -v op="$4" -v arg="$5" '
        BEGIN { if (op == "subst") { i = index(arg, "=>"); from = substr(arg, 1, i - 1); to = substr(arg, i + 2) } }
        $1 == "ffts_a64_func" && $2 == fn {
            infn = 1
            if (op == "head") { n = split(arg, a, ";"); for (k = 1; k <= n; k++) print "\t" a[k]; done = 1; next }
            print
            if (op == "insert") { n = split(arg, a, ";"); for (k = 1; k <= n; k++) print "\t" a[k]; done = 1 }
            next
        }
        $1 == "ffts_a64_endfunc" && $2 == fn { infn = 0 }
        infn && !done && op == "subst" && (i = index($0, from)) > 0 {
            $0 = substr($0, 1, i - 1) to substr($0, i + length(from)); done = 1
        }
        infn && !done && op == "delete" && index($0, arg) > 0 { done = 1; next }
        { print }
        END { exit !done }' "$1" > "$2"
}

# fused_ops <x kernel object>: the fmla and fmls of each kernel function, in the order of the object, "<x4_f>:<fmla>+<fmls>
# ..." (the fused form of the x kernels, S2)
fused_ops() {
    { aarch64-linux-gnu-objdump -d --no-show-raw-insn "$1" 2> /dev/null || true; } | awk -F'\t' '
        /^[0-9a-f]+ <neon_static_[a-z0-9_]+>:$/ { if (f != "") print f ":" a + 0 "+" s + 0; f = $0; sub(/.*<neon_static_/, "", f); sub(/>:$/, "", f); a = s = 0; next }
        /^[[:space:]]*[0-9a-f]+:\t/ { if ($2 == "fmla") a++; else if ($2 == "fmls") s++ }
        END { if (f != "") print f ":" a + 0 "+" s + 0 }' | tr '\n' ' ' | sed 's/ $//'
}
# fused_in <archive or ELF file>: the members with fused multiply-add instructions (those of s2_scan), "<member>:<number>
# ..."; for a file that is no archive, its own name (S2)
fused_in() {
    { aarch64-linux-gnu-objdump -d --no-show-raw-insn "$1" 2> /dev/null || true; } | awk -F'\t' '
        / file format / { m = $1; sub(/:[[:space:]]+file format .*/, "", m); sub(/.*\//, "", m); next }
        /^[[:space:]]*[0-9a-f]+:\t/ && $2 ~ /^(fmla|fmls|fmadd|fmsub|fnmadd|fnmsub|fmlal2?|fmlsl2?|fcmla|fcadd)$/ { if (!(m in n)) o[++k] = m; n[m]++ }
        END { for (i = 1; i <= k; i++) printf "%s%s:%d", (i > 1 ? " " : ""), o[i], n[o[i]] }'
}
# real_loop_c <libffts.a> <src/ffts_real.c of its tree> <C flags...>: "<n> <v> <l>", 0 0 0 for generic C real loops:
# the fused multiply-adds in the library's ffts_real.c.o (as fused_in), the vector ones among them (fmla, fmls and the
# like), and the lines of the source, preprocessed with the flags of its build, that name the AdvSIMD loop
# ffts_real_pairs_a64. The compiler inlines that function, so a missing symbol would prove nothing. "-" for a missing
# object or a failed preprocessor (S2, S8)
real_loop_c() {
    local a=$1 s=$2 r l=-
    shift 2
    r=$({ aarch64-linux-gnu-objdump -d --no-show-raw-insn "$a" 2> /dev/null || true; } | awk -F'\t' '
        / file format / { m = ($0 ~ /(^|\/)ffts_real\.c\.o:/); s += m; next }
        m && /^[[:space:]]*[0-9a-f]+:\t/ { if ($2 ~ /^(fmla|fmls|fmlal2?|fmlsl2?|fcmla|fcadd)$/) v++
                                           else if ($2 ~ /^(fmadd|fmsub|fnmadd|fnmsub)$/) n++ }
        END { if (s == 1) print n + v, v + 0; else print "- -" }')
    if aarch64-linux-gnu-gcc "$@" -E -P "$s" > "$WORK/log/real_loop_c.i" 2> /dev/null; then
        l=$(grep -c 'ffts_real_pairs_a64' "$WORK/log/real_loop_c.i" || true)
    fi
    echo "$r $l"
}
# asm_check <C source> <log> <C flags...>: elf/inline_asm.py on the source, preprocessed with these flags for AArch64:
# the registers of its inline assembly against the operands and the clobbers. Returns the script's status, or 2 (S2, S8)
asm_check() {
    local s=$1 log=$2
    shift 2
    aarch64-linux-gnu-gcc "$@" -E "$s" -o "$log.i" > "$log" 2>&1 || return 2
    python3 -I -B "$HERE/elf/inline_asm.py" "$log.i" "$s" > "$log" 2>&1
}
# asm_sum <log of asm_check>: "<asm statements>:<fmla and fmls>", or "0:-" when the log has no summary
asm_sum() {
    local r
    r=$(sed -nE '1s/^inline_asm: ([0-9]+) statements, [0-9]+ instructions, ([0-9]+) fmla\/fmls;.*/\1:\2/p' "$1" 2> /dev/null || true)
    echo "${r:-0:-}"
}

# plan_offsets <compiler> <include dir>: "<field> <offset>" lines of the FFTS_PLAN_* values of ffts_asm_offsets.h
# for the compiler's target, by offset (FFTS_PLAN_OE_WS gives oe_ws, FFTS_PLAN_N gives N)
plan_offsets() {
    "$1" -E -dM -I"$2" -include ffts_asm_offsets.h -x c /dev/null 2> /dev/null |
        awk '$1 == "#define" && $2 ~ /^FFTS_PLAN_/ { f = tolower(substr($2, 11)); if (f == "n") f = "N"; print f, $3 }' |
        sort -k2,2n
}

# ktext <object> <out>: "<size> <sha256>" of the object's .text section (objcopy -O binary -j .text into <out>), or
# "- -" if there is none
ktext() {
    if [ -f "$1" ] && aarch64-linux-gnu-objcopy -O binary -j .text "$1" "$2" 2> /dev/null; then
        echo "$(stat -c %s "$2") $(sha256sum < "$2" | cut -c1-64)"
    else echo "- -"; fi
}

# arch_ok <kernel source> <include dir> <log>: the preprocessed source selects the architecture once, with
# ".arch armv8-a", and has no other .arch, .arch_extension or .cpu directive; and it assembles with -march=armv8-a.
# GNU as then accepts only Armv8.0-A instructions, with its default extensions FP and AdvSIMD. Returns 0 or 1.
arch_ok() {
    local d
    d=$(aarch64-linux-gnu-gcc -E -P -I"$2" "$1" 2> "$3" |
        sed -nE 's/^[[:space:]]*(\.(arch|arch_extension|cpu)([[:space:]].*)?)$/\1/p' | sed 's/[[:space:]]*$//' | tr '\n' ';')
    echo "architecture directives: ${d:-none}" >> "$3"
    [ "$d" = '.arch armv8-a;' ] || return 1
    aarch64-linux-gnu-gcc -march=armv8-a -c -I"$2" "$1" -o "$3.o" >> "$3" 2>&1
}

# --- the NEON builds (S2, S6, S7, S8) ---------------------------------------------------------------------------

# rawform <header-form x kernel source> <out>: the same kernels in the raw form, without src/neon64_asm.h: the #include
# line dropped, each "ffts_a64_func f" written out as ".align 4", ".global f", ".type f, %function" and "f:", each
# "ffts_a64_endfunc f" as ".size f, .-f", and the ".note.GNU-stack" section of a plain assembly source appended. The
# instructions are unchanged; the result has no "bti c" landing pad, no .hidden and no GNU property note. Only for the x
# kernels, which read no plan field: a source that names an FFTS_ macro is refused. Prints the number of functions
# written out; returns 1 if there is none or the source is refused.
rawform() {
    RF_OUT=$2 awk '$0 == "#include \"neon64_asm.h\"" { inc++; next }
         $1 == "ffts_a64_func" && NF == 2 { printf "\t.align 4\n\t.global %s\n\t.type %s, %%function\n%s:\n", $2, $2, $2 > ENVIRON["RF_OUT"]; n++; next }
         $1 == "ffts_a64_endfunc" && NF == 2 { printf "\t.size %s, .-%s\n", $2, $2 > ENVIRON["RF_OUT"]; next }
         /FFTS_/ { bad++ }
         { print > ENVIRON["RF_OUT"] }
         END { print "\t.section .note.GNU-stack,\"\",%progbits" > ENVIRON["RF_OUT"]; print n + 0; exit (inc == 1 && n > 0 && !bad) ? 0 : 1 }' "$1"
}

# kobjs <libffts.a> <dir>: extracts the three kernel objects neon64_static_{e,o,x}.S.o of a NEON build's archive into
# <dir>; returns 1 if one is missing
kobjs() {
    local k
    mkdir -p "$2"
    (cd "$2" && aarch64-linux-gnu-ar x "$1" neon64_static_e.S.o neon64_static_o.S.o neon64_static_x.S.o) 2> /dev/null || return 1
    for k in e o x; do [ -f "$2/neon64_static_$k.S.o" ] || return 1; done
}

# bti_prop <ELF file>: its GNU property line ("AArch64 feature: BTI, PAC" and the like), or "none"
bti_prop() {
    local p
    p=$(readelf -n -W "$1" 2> /dev/null | sed -nE 's/.*[[:space:]]Properties: (AArch64 feature: .*)$/\1/p' | head -n 1)
    echo "${p:-none}"
}

# kern_pads <objdump output>: the number of the ten neon_static_* kernels whose first instruction is "bti c"
kern_pads() {
    awk -F'\t' '/^[0-9a-f]+ <neon_static_(e|o|x4|x8|x8_t)_[fi]>:$/ { f = 1; next }
         f && /^[[:space:]]*[0-9a-f]+:\t/ { if ($2 == "bti" && $3 == "c") n++; f = 0 }
         END { print n + 0 }' "$1"
}

# gnu_stack <ELF file>: the flags of its GNU_STACK program header (RW for a non-executable stack), or "none"
gnu_stack() {
    local f
    f=$(readelf -l -W "$1" 2> /dev/null | awk '$1 == "GNU_STACK" { print $(NF - 1) }' | head -n 1)
    echo "${f:-none}"
}

# --- the ARM32 builds (R, S7, S8) --------------------------------------------------------------------------------

# a32_kern_text <object...>: the instructions of the ten kernels and of neon_transpose8 in these ARM32 objects, one per
# line, "<function>+<number>: <instruction>", without addresses (a branch target is "<<function>+<offset>>") and
# without the nop padding between functions
a32_kern_text() {
    { arm-linux-gnueabihf-objdump -d --no-show-raw-insn "$@" 2> /dev/null || true; } | awk -F'\t' '
        /^[0-9a-f]+ <[^>]+>:$/ { f = $0; sub(/^[0-9a-f]+ <_?/, "", f); sub(/>:$/, "", f)
                                 k = (f ~ /^(neon_static_(e|o|x4|x8|x8_t)_[fi]|neon_transpose8)$/); n = 0; next }
        k && /^[[:space:]]*[0-9a-f]+:\t/ { i = $2 " " $3; sub(/[[:space:]]*@.*/, "", i); sub(/ [0-9a-f]+ <_?/, " <", i)
                                           if (i !~ /^nop/) print f "+" n ": " i; n++ }'
}

# a32_kern_cmp <object> <upstream object...>: these instructions of an object made from src/neon32_static.S against
# those of upstream's: "<functions> <instructions> <upstream's alignment hints> <alignment hints of the object>
# <instructions that differ apart from the hints, or that only one side has>"
a32_kern_cmp() {
    local new=$1
    shift
    awk 'NR == FNR { h += sub(/ :128\]/, "]"); old[$1] = $0; next }
         { hn += sub(/ :[0-9]+\]/, "]"); f = $1; sub(/\+.*/, "", f); fn[f] = 1; n++
           if (!($1 in old) || old[$1] != $0) d++; delete old[$1] }
         END { for (k in old) d++; for (f in fn) nf++; print nf + 0, n + 0, h + 0, hn + 0, d + 0 }' \
        <(a32_kern_text "$@") <(a32_kern_text "$new")
}

# a32_kern_syms <object>: "<n> <m>": the number of the eleven functions that its symbol table defines as hidden global
# functions in ARM state (an even address), and the number of its other global symbols
a32_kern_syms() {
    readelf -s -W "$1" 2> /dev/null | awk '$5 == "GLOBAL" && $7 != "UND" {
            if ($8 ~ /^(neon_static_(e|o|x4|x8|x8_t)_[fi]|neon_transpose8)$/ && $4 == "FUNC" && $6 == "HIDDEN" && $2 ~ /[02468ace]$/) n++
            else m++ }
        END { print n + 0, m + 0 }'
}

# a32_kern_ok <object> <upstream object...>: the object holds the eleven functions as a32_kern_syms wants them, with
# upstream's instructions and none of their alignment hints (A32_KERN: functions, instructions, upstream's hints);
# prints "<instructions> <what it found>" and returns 0 or 1
A32_KERN="11 1736 402"
a32_kern_ok() {
    local s c
    s=$(a32_kern_syms "$1"); c=$(a32_kern_cmp "$@")
    # shellcheck disable=SC2086
    set -- $c $s
    echo "$2 $1 functions, $2 instructions, $5 of them not upstream's; alignment hints: upstream $3, here $4; $6 hidden ARM functions, $7 other global symbols"
    [ "$c $s" = "$A32_KERN 0 0 11 0" ]
}

# a32_fused <objdump output>: the number of ARM32 fused multiply-adds in a disassembly
a32_fused() { awk -F'\t' '/^[[:space:]]*[0-9a-f]+:\t/ && $2 ~ /^v(fn?m[as]|fmal|fmsl)([bt])?\./ { n++ } END { print n + 0 }' "$1"; }

# a32_fpscr <objdump output>: the number of ARM32 instructions that write the FPSCR in a disassembly
a32_fpscr() { awk -F'\t' '/^[[:space:]]*[0-9a-f]+:\t/ && $2 ~ /^vmsr/ && $3 ~ /^fpscr/ { n++ } END { print n + 0 }' "$1"; }

# elf_textrel <ELF file>: the number of dynamic entries that announce text relocations (DT_TEXTREL, DF_TEXTREL)
elf_textrel() { readelf -d -W "$1" 2> /dev/null | grep -c 'TEXTREL' || true; }

# elf_ok <shared library or program>...: each file has a dynamic section, no text relocation and a non-executable stack;
# prints the number of files that do and what is wrong with the others; returns 0 or 1
elf_ok() {
    local f t s n=0 d=""
    for f in "$@"; do
        t=$(elf_textrel "$f"); s=$(gnu_stack "$f")
        if readelf -d -W "$f" 2> /dev/null | grep -q '(NEEDED)' && [ "$t" = 0 ] && [ "$s" = RW ]; then n=$((n + 1))
        else d="$d; ${f#"$WORK"/}: $t text relocation entries, GNU_STACK $s"; fi
    done
    echo "$n$d"
    [ "$n" = $# ]
}

# api_state <shared library>: the instruction set of ffts_execute, "Thumb" or "ARM" (bit 0 of its address), or "none"
api_state() {
    readelf --dyn-syms -W "$1" 2> /dev/null |
        awk '$8 ~ /^ffts_execute(@|$)/ && $7 != "UND" { s = ($2 ~ /[13579bdf]$/) ? "Thumb" : "ARM" } END { print s == "" ? "none" : s }'
}

# The twiddle-table layout (R.layout, S8.layout): the 6 preprocessor configurations, one per line,
# "<label>|<compiler and flags>|<defines>|<layout of the work tree>|<layout of b22d839>"; each adds LAYOUT_DEFS, and
# those of b22d839 also LAYOUT_DEFS_P. Layouts: A for the NEON kernels, B for portable C and the SSE kernels. b22d839 has
# a third one, C, that of its VFP code: for every ARM32 build without NEON, which its generic C cannot read; and it has B
# on AArch64 with HAVE_NEON.
LAYOUT_CFG="ARM32 NEON|arm-linux-gnueabihf-gcc $FL32|-DHAVE_NEON|A|A
ARM32 none|arm-linux-gnueabihf-gcc $FL32||B|C
AArch64 NEON|aarch64-linux-gnu-gcc|-DHAVE_NEON|A|B
AArch64 none|aarch64-linux-gnu-gcc||B|B
x86-64 SSE|gcc|-DHAVE_SSE|B|B
x86-64 none|gcc||B|B"
LAYOUT_DEFS="-DFFTS_BUILD -DHAVE_STDLIB_H -DHAVE_STDINT_H -DHAVE_POSIX_MEMALIGN -DHAVE_STRING_H"
LAYOUT_DEFS_P="-DDYNAMIC_DISABLED"

# layout_macro <tree> <compiler and flags...>: the letters of the FFTS_LUT_LAYOUT_* macros that
# <tree>/src/ffts_internal.h defines (-E -dM), sorted and joined; "-" if it defines none, "E" if the preprocessor fails
layout_macro() {
    local t=$1 out
    shift
    out=$("$@" -E -dM -I"$t/include" -I"$t/src" "$t/src/ffts_internal.h" 2> /dev/null) || { echo E; return 0; }
    out=$(sed -nE 's/^#define FFTS_LUT_LAYOUT_([A-Z])( .*)?$/\1/p' <<< "$out" | sort -u | tr -d '\n')
    echo "${out:--}"
}

# layout_sites <tree> <compiler and flags...>: the layout that the three layout sites of <tree>/src/ffts.c select,
# from ffts.c preprocessed with -fdirectives-only (the surviving branches keep their macro names; only the lines of
# ffts.c itself count). Prints "<layout> <lut_size> <level 0> <levels 1+>": the table size half (layout C) or full
# (A, B); each table loop A (V4SF2 split stores), B (V4SF re/im duplicates) or C (scalar); "-" where none survives,
# "+" where more than one does. <layout> is the loops' letter when the three sites agree, "?" otherwise, "E" if the
# preprocessor fails.
layout_sites() {
    local t=$1 out
    shift
    out=$("$@" -E -fdirectives-only -I"$t/include" -I"$t/src" "$t/src/ffts.c" 2> /dev/null) || { echo "E - - -"; return 0; }
    awk 'function one(a, b, c, s) { s = (a ? "A" : "") (b ? "B" : "") (c ? "C" : ""); return length(s) == 1 ? s : (s == "" ? "-" : "+") }
         /^# [0-9]+ "/ { me = ($3 ~ /\/src\/ffts\.c"$/); next }
         !me { next }
         index($0, "lut_size = leaf_N") { if (index($0, "sizeof(ffts_cpx_32f) / 2;")) h++; else if (index($0, "sizeof(ffts_cpx_32f);")) f++ }
         index($0, "V4SF2_STORE_SPR(fw + j*2, temp0)") { a0++ }
         index($0, "V4SF_ST(fw + j*4 + 4, im)") { b0++ }
         index($0, "fw[j*2+1] = (sign < 0)") { c0++ }
         index($0, "V4SF2_STORE_SPR(fw + j*2*3, temp0)") { a1++ }
         index($0, "V4SF_ST(fw + j*2*6+4, im)") { b1++ }
         index($0, "fw[j*6+1] = (sign < 0)") { c1++ }
         END { l = (h == 1 && !f) ? "half" : ((f == 1 && !h) ? "full" : (h + f ? "+" : "-"))
               s0 = one(a0 == 1, b0 == 1, c0 == 1); if (a0 + b0 + c0 > 1) s0 = "+"
               s1 = one(a1 == 1, b1 == 1, c1 == 1); if (a1 + b1 + c1 > 1) s1 = "+"
               ok = (s0 == s1 && s0 ~ /^[ABC]$/ && ((l == "half" && s0 == "C") || (l == "full" && s0 != "C")))
               print (ok ? s0 : "?"), l, s0, s1 }' <<< "$out"
}

# layout_table <tree> <b22d839 tree>: one line per configuration of LAYOUT_CFG, "<label> (<define>): macro <m>, ffts.c
# sites <layout> (lut_size .., level 0 .., levels 1+ ..); b22d839 sites <layout>; want <w>, b22d839 <b>: ok|WRONG".
# A line is ok when the macro and the sites of <tree> both give the work-tree layout and the sites of the b22d839 tree
# give b22d839's. Returns the number of WRONG lines.
layout_table() {
    local t=$1 p=$2 lb cc d w b m s l0 l1 l2 bs bad=0 r
    while IFS='|' read -r lb cc d w b; do
        # shellcheck disable=SC2086
        m=$(layout_macro "$t" $cc $d $LAYOUT_DEFS)
        # shellcheck disable=SC2086
        read -r s l0 l1 l2 <<< "$(layout_sites "$t" $cc $d $LAYOUT_DEFS)"
        # shellcheck disable=SC2086
        read -r bs _ <<< "$(layout_sites "$p" $cc $d $LAYOUT_DEFS $LAYOUT_DEFS_P)"
        if [ "$m" = "$w" ] && [ "$s" = "$w" ] && [ "$bs" = "$b" ]; then r=ok; else r=WRONG; bad=$((bad + 1)); fi
        echo "$lb (${d:-no SIMD define}): macro $m, ffts.c sites $s (lut_size $l0, level 0 $l1, levels 1+ $l2); b22d839 sites $bs; want $w, b22d839 $b: $r"
    done <<< "$LAYOUT_CFG"
    return "$bad"
}

# layout_mutate <file> <out> <from> <to> [<from> <to> ...]: copies <file> to <out> with every line equal to a <from>
# replaced by its <to> (an empty <to> deletes the line); prints the number of lines replaced or deleted
layout_mutate() {
    local in=$1 out=$2
    shift 2
    : > "$out"
    LM_OUT=$out awk 'BEGIN { for (i = 2; i + 1 < ARGC; i += 2) { F[ARGV[i]] = ARGV[i + 1]; ARGV[i] = ""; ARGV[i + 1] = "" } }
         ($0 in F) { n++; if (F[$0] != "") print F[$0] > ENVIRON["LM_OUT"]; next }
         { print > ENVIRON["LM_OUT"] }
         END { print n + 0 }' "$in" "$@"
}
