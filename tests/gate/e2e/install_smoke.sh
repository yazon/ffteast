#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# install_smoke.sh - install smoke test of the gate (stage S6): install a configured and built FFTS tree into its
# staging prefix with "cmake --install", then compile a small program with the flags pkg-config reads from the staged
# ffts.pc, link it against the staged libffts, run it and check its result.
#
#   bash install_smoke.sh <build-dir> <stage-dir> <cc> [<emulator> <args>...]
#        <build-dir>  a CMake build tree configured with -DCMAKE_INSTALL_PREFIX=<stage-dir> and built
#                     (CMakeLists.txt makes the install directories absolute at configure time, so the prefix cannot
#                     be changed at install time); <stage-dir> is emptied first
#        <cc>         the C compiler of the build's target; the emulator words run the target's executables
# Output: indented detail lines; the last line is the result. Exit 0 the test passed, 1 it failed, 2 usage.
#
# The ffts.pc that CMakeLists.txt generates from ffts.pc.cmake.in defines exec_prefix, libdir and includedir in terms
# of themselves, so a plain "pkg-config --cflags --libs ffts" resolves them to empty strings ("-I/ffts -L -lffts
# -lm"). The test reports that, and then reads the same Cflags and Libs with the four path variables defined on the
# pkg-config command line (--define-variable) as the staged prefix. When the plain query resolves to the staged
# directories, the plain flags are used and the report says so.
set -euo pipefail
export LC_ALL=C

[ $# -ge 3 ] || { echo "usage: install_smoke.sh <build-dir> <stage-dir> <cc> [<emulator> <args>...]" >&2; exit 2; }
BLD=$1 S=$2 CC=$3
shift 3
EMU=("$@")
fail() { echo "  $*"; echo "install smoke test: FAILED"; exit 1; }

prefix=$(sed -n 's/^CMAKE_INSTALL_PREFIX:[A-Z]*=//p' "$BLD/CMakeCache.txt" 2>/dev/null) || prefix=
[ "$prefix" = "$S" ] || fail "the build tree is not configured with CMAKE_INSTALL_PREFIX=<stage-dir> (it has '$prefix')"
rm -rf "$S"
cmake --install "$BLD" > "$BLD/install.log" 2>&1 || fail "cmake --install failed (see install.log in the build tree)"
for f in include/ffts/ffts.h lib/libffts.a lib/libffts.so lib/pkgconfig/ffts.pc; do
    [ -e "$S/$f" ] || fail "not installed: <stage>/$f"
done
echo "  installed: include/ffts/ffts.h, lib/libffts.a, lib/libffts.so -> $(readlink "$S/lib/libffts.so"), lib/pkgconfig/ffts.pc ($(find "$S" -type f | wc -l) files)"

export PKG_CONFIG_LIBDIR="$S/lib/pkgconfig" PKG_CONFIG_PATH=
PC=(pkg-config)
plain=$(pkg-config --cflags --libs ffts 2>&1) || fail "pkg-config --cflags --libs ffts failed: $plain"
want="-I$S/include/ffts -L$S/lib -lffts -lm"
if [ "$(echo $plain)" = "$want" ]; then
    echo "  pkg-config: the plain query resolves to the staged prefix"
else
    echo "  pkg-config: the plain query gives '$(echo $plain | sed "s|$S|<stage>|g")' (ffts.pc defines exec_prefix, libdir and includedir in terms of themselves); using --define-variable for prefix, exec_prefix, libdir and includedir"
    PC=(pkg-config --define-variable=prefix="$S" --define-variable=exec_prefix="$S"
        --define-variable=libdir="$S/lib" --define-variable=includedir="$S/include")
fi
cflags=$("${PC[@]}" --cflags ffts 2>&1) || fail "pkg-config --cflags failed: $cflags"
libs=$("${PC[@]}" --libs ffts 2>&1) || fail "pkg-config --libs failed: $libs"
[ "$(echo $cflags $libs)" = "$want" ] || fail "Cflags and Libs of ffts.pc are not '-I\${includedir}/ffts' and '-L\${libdir} -lffts -lm': '$cflags' '$libs'"
echo "  version: $(pkg-config --modversion ffts); cflags '$(echo $cflags | sed "s|$S|<stage>|g")', libs '$(echo $libs | sed "s|$S|<stage>|g")'"

W=$(mktemp -d "${TMPDIR:-/tmp}/ffts-install-smoke.XXXXXX")
trap 'rm -rf "$W"' EXIT
cat > "$W/smoke.c" << 'EOF'
#include <ffts.h>
#include <stdio.h>
#include <stdlib.h>
int main(void)
{
    enum { N = 64 };
    float *in, *out;
    int i, bad = 0;
    ffts_plan_t *p;
    if (posix_memalign((void **) &in, 32, 2 * N * sizeof *in) || posix_memalign((void **) &out, 32, 2 * N * sizeof *out))
        return 2;
    for (i = 0; i < 2 * N; i++) in[i] = 0.0f;
    in[0] = 1.0f;                       /* an impulse at 0: every output bin is exactly 1 + 0i */
    if (!(p = ffts_init_1d(N, FFTS_FORWARD))) return 3;
    ffts_execute(p, in, out);
    for (i = 0; i < N; i++) bad += out[2 * i] != 1.0f || out[2 * i + 1] != 0.0f;
    ffts_free(p);
    printf("ffts %d-point forward transform of an impulse: %s\n", N, bad ? "WRONG" : "ok");
    return bad != 0;
}
EOF
# shellcheck disable=SC2086
"$CC" -O2 $cflags "$W/smoke.c" $libs -Wl,-rpath,"$S/lib" -o "$W/smoke" > "$W/cc.log" 2>&1 || fail "compile and link failed: $(head -n 3 "$W/cc.log")"
needed=$(readelf -d "$W/smoke" | sed -n 's/.*(NEEDED).*\[\(libffts[^]]*\)\].*/\1/p')
[ -n "$needed" ] || fail "the program does not load a shared libffts (the staged libffts.so was not used)"
out=$(cd "$W" && "${EMU[@]}" ./smoke 2>&1) && st=0 || st=$?
echo "  program: linked against $needed from <stage>/lib; run: $out"
[ "$st" = 0 ] || fail "the program exited $st"
echo "install smoke test: ok"
