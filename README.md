<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

# ffteast

ffteast is a C library that computes complex and real discrete Fourier transforms in single precision, in one or
more dimensions. It has SIMD code for x86 (SSE), 32-bit ARM (NEON) and AArch64 (NEON), and portable C code.

ffteast is derived from FFTS at commit `b22d839`.

The library, its header and its pkg-config file keep their names: `libffts`, `ffts.h` and `ffts.pc`.

## Status

An AArch64 port of the NEON code is in progress. It targets the ARMv8.0-A baseline, Linux and Android first. See
"AArch64 Linux and Android" below.

## Build

The build uses CMake:

    mkdir build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    cmake --build .

The options are listed at the top of `CMakeLists.txt`: `ENABLE_NEON`, `ENABLE_VFP`, `DISABLE_DYNAMIC_CODE`,
`GENERATE_POSITION_INDEPENDENT_CODE`, `ENABLE_SHARED` and `ENABLE_STATIC`. For a cross build, pass a toolchain file
with `-DCMAKE_TOOLCHAIN_FILE=<file>`.

## AArch64 Linux and Android

On AArch64 Linux (glibc) and Android, the default configure builds the AArch64 NEON code. It uses Armv8.0-A
instructions only. `tests/gate/README.md` describes how it is tested.

In the commands below, `SRC` is the source tree and `BUILD` a new build directory.

### Cross build for Linux (glibc)

On an x86-64 Linux host with the GNU cross compiler for AArch64 (Ubuntu: `sudo apt-get install gcc-aarch64-linux-gnu
libc6-dev-arm64-cross`), with the toolchain file of the test gate:

    cmake -S "$SRC" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$SRC/tests/gate/toolchains/aarch64-gnu.cmake" \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD"

The build directory then holds `libffts.a` and the test program `ffts_test`. `qemu-aarch64` (Ubuntu: `qemu-user`) runs
AArch64 programs on the host. `-cpu cortex-a53` keeps them to Armv8.0-A instructions, because qemu's default CPU also
runs newer ones:

    qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu "$BUILD/ffts_test"

### Android (NDK)

With the Android NDK r30 in `ANDROID_NDK_ROOT` and the minimum API level of the app in `ANDROID_API`:

    cmake -S "$SRC" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-$ANDROID_API -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD"

The lowest supported API level is 21. The gate builds and tests levels 21 and 37, the lowest and the highest of NDK
r30.

### Build options on AArch64

* `ENABLE_NEON` is on by default on AArch64 Linux and Android. `-DENABLE_NEON=OFF` builds the portable C code
  instead, with the same API. On the other AArch64 targets, Apple and Windows included, `ENABLE_NEON` is off by
  default: the AArch64 NEON sources use ELF assembler directives only.
* `-DENABLE_SHARED=ON` builds `libffts.so` as well.
* Dynamic code generation is not supported on AArch64. CMake switches it off and prints the warning "Dynamic code is
  not supported on AArch64, disabling dynamic code."; `-DDISABLE_DYNAMIC_CODE=ON` gives the same build without the
  warning.
* With GCC or Clang, CMake adds `-ffp-contract=off` to the C flags, so that the compiler fuses no multiplication with
  an addition and the results do not depend on its default. It stops with an error if `CMAKE_C_FLAGS` or the C flags
  of the build type (for example `CMAKE_C_FLAGS_RELEASE`) contain `-ffast-math`, `-Ofast`, `-fno-signed-zeros`,
  `-funsafe-math-optimizations`, `-ffp-contract=fast` or `-ffp-contract=on`. With them the library gives wrong results
  (for example, inverse transforms that compute forward ones) or results that change with the compiler. Flags that
  reach the compiler another way, such as the compile options of a parent CMake project, are not checked: keep them
  away from the library too. The check and `-ffp-contract=off` apply to AArch64 builds only.
* Branch protection (BTI and PAC): add `-mbranch-protection=standard`, or another `-mbranch-protection=` value, to the
  C flags, for example `-DCMAKE_C_FLAGS=-mbranch-protection=standard` in either configure above. CMake copies the
  option to the assembler flags unless they have one already. The AArch64 kernels then start with BTI landing pads,
  and every object of the library carries the GNU property note that marks it compatible with BTI and PAC. A linker
  keeps that marking for a library or a program only if all its objects carry it. Cores without BTI execute the
  landing pads as no-ops.

### Using the library on AArch64

* Alignment: input and output buffers aligned to 16 bytes are recommended, not required. On AArch64 any buffer
  aligned to 4 bytes (a float) gives the same results, bit for bit. The 32-bit ARM NEON code can fault on a buffer
  that is not aligned to 16 bytes. `ffts_execute` does not check alignment.
* In place: `ffts_execute(p, buf, buf)` gives the out-of-place result, bit for bit, for complex 1-D transforms with
  N ≤ 16 or N not a power of two, real 1-D transforms (`buf` holds N + 2 floats) and complex 2-D transforms. Complex
  1-D transforms with a power-of-two N ≥ 32 do not work in place: their result is wrong, in every build. In-place use
  of the other transforms is not tested.
* Floating-point environment: the library computes under the caller's floating-point control register (FPCR) and
  never reads or changes it, so flush-to-zero and the default NaN are the caller's choice. Under the default FPCR
  (IEEE mode) subnormal numbers are kept, whereas the 32-bit ARM NEON code always flushes them to zero. A program
  linked by GCC with `-ffast-math` or `-Ofast` starts with flush-to-zero on.

### Limits inherited from FFTS

These limits of FFTS are not fixed:

* Real transforms, 1-D and N-D, are correct for power-of-two sizes only. Other sizes give wrong results without an
  error.
* Real N-D transforms work for rank 2 only (`ffts_init_2d_real`, or `ffts_init_nd_real` with rank 2). Rank 3 and
  higher give wrong results in both directions, and the forward transform writes past the end of the output buffer.
  `ffts_free` leaks part of an inverse 2-D real plan with N1 = N2, and frees part of some rank-3 plans twice.
* Real 2-D transforms work on AArch64, but crash in 32-bit ARM NEON builds and in the default x86-64 build.
* `sign` must be exactly `FFTS_FORWARD` (-1) or `FFTS_BACKWARD` (+1). For complex 1-D transforms with N = 4 or 8,
  another value gives a plan without a transform function, and `ffts_execute` crashes on it.
* Complex sizes that are not a power of two, in any dimension, must not exceed 2^29: on 64-bit targets the next power
  of two of 2N - 1 is computed with a shift that is undefined behaviour in C, and GCC and Clang on AArch64 get it right
  only up to that size.
* On AArch64, a complex 1-D plan of a power-of-two N ≥ 32 allocates 24N - 320 bytes for its twiddle table. The NEON
  code reads about a quarter of it and the portable C code about half.
* Some allocations of the plan constructors are not checked: when memory runs out, a constructor can crash instead of
  returning NULL, and `ffts_init_nd` does not notice a sub-plan that failed.
* 32-bit ARM builds without NEON (the portable C code or VFP) give wrong results, or crash, for transforms that use a
  power-of-two plan of 32 points or more.

## Licence

BSD 3-Clause, see `LICENSE`. The files under `src/arch/` keep their MIT licence (`src/arch/LICENSE`).
