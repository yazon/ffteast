<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

ffteast
=======

ffteast is a C library for fast Fourier transforms in single precision. It continues FFTS, the Fastest Fourier
Transform in the South, from commit `b22d839`, and ports its NEON code to AArch64.

* Complex transforms of any size N ≥ 2, in one, two or more dimensions.
* Real transforms in one dimension, of any even size N ≥ 4, and in two, N1 × N2 with any N1 ≥ 2 and any even N2 ≥ 4.
* SIMD code for x86 (SSE), 32-bit ARM (NEON, Linux and Android) and AArch64 (NEON, Armv8.0-A, Linux and Android);
  portable C code elsewhere. No build generates code at run time.
* A Java class with its native library, for Android and for a Linux JVM.
* The AArch64 kernels for powers of two from 128 on are generated from the 32-bit ARM assembly by `tools/neon64` and
  checked against it; those for 32 and 64 are written in C. These and the generated ones of the passes after the first use
  fused multiply-add, so the results differ from those of the 32-bit ARM NEON build in the last bits.

The library, its header and its pkg-config file keep the FFTS names: `libffts`, `ffts.h` and `ffts.pc`. Not kept are the
code generator of FFTS, which wrote the transforms at run time, its VFP code for 32-bit ARM and its AltiVec macros.


Building
--------

ffteast builds with CMake. The default build type is Release.

    cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/usr/local
    cmake --build build
    cmake --install build

The install prefix is fixed at configure time; `cmake --install --prefix` does not change it. The install puts
`lib/libffts.a`, `include/ffts/ffts.h` and, if CMake finds pkg-config, `lib/pkgconfig/ffts.pc` under the prefix.

Options, `-D<option>=ON` or `OFF`:

    ENABLE_NEON                         NEON code. Default ON on AArch64 Linux and on ARM Android, OFF elsewhere.
    ENABLE_STATIC                       Build libffts.a. Default ON.
    ENABLE_SHARED                       Build libffts.so. Default OFF.
    GENERATE_POSITION_INDEPENDENT_CODE  Position-independent code. Default OFF.
    ENABLE_JNI                          Build libffts_jni.so for the Java class. Default OFF.

On a 32-bit ARM Linux machine whose CPU has NEON, a native build has the NEON code by default. A cross build for 32-bit
ARM Linux needs `-DENABLE_NEON=ON` and the compiler flags for NEON, such as `-march=armv7-a -mfpu=neon -mfloat-abi=hard`,
in `CMAKE_C_FLAGS` and `CMAKE_ASM_FLAGS`.

AArch64 Linux, cross build on an x86-64 host with the GNU cross compiler (Debian and Ubuntu:
`gcc-aarch64-linux-gnu libc6-dev-arm64-cross`) and a test run under qemu (`qemu-user`):

    cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$PWD/tests/gate/toolchains/aarch64-gnu.cmake
    cmake --build build
    qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu build/ffts_test

`-cpu cortex-a53` keeps qemu to Armv8.0-A instructions; its default CPU runs newer ones too.

Android, with NDK r30 in `$ANDROID_NDK_ROOT`, API level 21 or later:

    cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-21
    cmake --build build

The other ABIs are `armeabi-v7a`, for 32-bit ARM devices, and `x86_64`, for emulators.

In the CMake project of a program or of an Android application (AGP `externalNativeBuild`), for every ABI:

    set(ENABLE_JNI ON)                                 # only for the Java class
    add_subdirectory(ffteast)
    target_link_libraries(program PRIVATE ffts_static) # only for C code that calls the library

BTI and PAC branch protection on AArch64: add `-DCMAKE_C_FLAGS=-mbranch-protection=standard` to the configure. CMake
copies the option to the assembler flags. The kernels then start with BTI landing pads, and every object of the
library carries the GNU property note that marks it compatible with BTI and PAC.


Using
-----

    #include <ffts.h>

    ffts_plan_t *p = ffts_init_1d(N, FFTS_FORWARD);    /* NULL on failure */
    ffts_execute(p, in, out);
    ffts_free(p);

`in` and `out` hold N complex values as interleaved float pairs (re, im). Multi-dimensional data is one contiguous
block in row-major order. A real forward transform of N floats gives N/2 + 1 complex values. Transforms are not
normalised: a backward transform after a forward one gives N times the input. Compile and link with
`pkg-config --cflags --libs ffts`.


Java
----

The class `nz.ac.waikato.ffts.FFTS` in `java/src` calls the library through JNI, on Android and on a Linux JVM (Java 8 or
later). Configure with `-DENABLE_JNI=ON`, which builds `libffts_jni.so` with the library inside, and add `java/src` to the
Java sources of the program. In an Android application the class needs a keep rule if the code is shrunk with R8:

    -keep class nz.ac.waikato.ffts.FFTS { native <methods>; }

    try (FFTS plan = FFTS.complex(FFTS.FORWARD, N)) {
        plan.execute(in, out);                         // two float arrays of 2 * N elements
    }

`FFTS.complex` and `FFTS.real` make plans of one and of two dimensions; `inputLength()` and `outputLength()` give the array
lengths. `execute` also takes offsets into the arrays, and direct `FloatBuffer`s. A plan keeps native memory until
`close()`. It runs one transform at a time; different plans run in parallel. Sizes that are not supported throw
`IllegalArgumentException`.


Performance
-----------

The AArch64 NEON build against the 32-bit ARM NEON code of FFTS (`b22d839`), both run natively on the same CPU. Each
figure is how many times more transforms per second the AArch64 build computes (above 1: faster), against the faster
of the two 32-bit builds: the static NEON code and the default build, which generates its code at run time. Ranges
over the sizes shown, out of place: the real 1-D and the power-of-two complex 1-D transforms in both directions, the
others forward only.

| Transform | Cortex-A76 (Raspberry Pi 5) | Neoverse-N1 |
|---|---|---|
| complex 1-D, N = 96, 480, 960, 1000 and 1536 | 5.44–8.32 | 5.43–8.37 |
| complex 1-D, N = 257 and 1031 (Bluestein) | 1.85–2.97 | 1.87–2.97 |
| real 1-D, N = 64 … 65536 | 1.68–2.61 | 1.67–2.61 |
| complex 1-D, N = 1009 and 4093 (Bluestein) | 1.46–1.51 | 1.44–1.52 |
| complex 1-D, N = 32 and 64 | 1.28–1.53 | 1.28–1.54 |
| complex 2-D, 32 × 32 … 512 × 512 | 1.21–1.86 | 1.23–1.81 |
| complex 1-D, N = 128 … 131072 | 1.11–1.26 | 1.12–1.23 |
| complex 1-D, N = 262144 … 1048576 | 0.83–0.98 | 0.99–1.16 |

The first row is a change of method: FFTS uses Bluestein's algorithm for every size that is not a power of two, ffteast
only for sizes with a prime factor above 5. For some of these, such as 257 and 1031, its transforms inside are shorter
than those of FFTS; for 1009 and 4093 they are as long. Real transforms of sizes that are no power of two are not in the
table, because FFTS has none.
From 2^18 complex points on, the data no longer fit in the caches of the Cortex-A76, and there the 32-bit code is
faster.

Many Android phones have cores that cannot run 32-bit code. On the Cortex-A520, Cortex-A725 and Cortex-X4, the NEON
build is this many times faster than the portable C build of the same library (`-DENABLE_NEON=OFF`):

| Transform | Cortex-A520 | Cortex-A725 | Cortex-X4 |
|---|---|---|---|
| complex 1-D, N = 257 and 1031 (Bluestein) | 7.8–11.9 | 10.4–13.8 | 8.8–12.4 |
| complex 1-D, N = 32 … 1048576 | 5.6–10.4 | 5.8–8.3 | 5.2–8.1 |
| real 1-D, N = 64 … 65536 | 5.6–7.0 | 5.1–7.5 | 4.6–6.9 |
| complex 1-D, N = 1009 and 4093 (Bluestein) | 5.5–5.8 | 6.2–7.1 | 6.2–6.5 |
| complex 2-D, 32 × 32 … 512 × 512 | 5.3–9.8 | 6.1–8.4 | 6.0–7.6 |
| real 2-D, 64 × 64 and 512 × 512, both directions | 5.0–7.0 | 5.4–7.2 | 5.6–6.0 |
| complex 1-D, N = 96, 480, 960, 1000 and 1536 | 2.3–5.4 | 3.6–6.3 | 3.4–5.6 |
| real 1-D, N = 96, 480, 960 and 1000, forward | 2.0–4.4 | 2.5–4.8 | 2.3–3.9 |

Method: one thread pinned to one core, single precision, medians of three to five rounds; static libraries in Release
mode. Against 32-bit ARM: GCC 13 (32-bit: `-march=armv7-a -mfpu=neon -mfloat-abi=hard -marm`). On Android: NDK r30
clang, API level 37.


Notes
-----

* The x86 SSE code needs buffers aligned to 16 bytes and can fault on others. All other code needs the alignment of a
  float, 4 bytes, and gives the same results for any such buffer; 16 bytes are recommended there too.
* In place, `ffts_execute(p, buf, buf)` gives the out-of-place result for complex 1-D, real 1-D (`buf` holds N + 2
  floats) and complex 2-D transforms, except complex 1-D of a power-of-two N ≥ 32, which is not supported and can give
  wrong results. Other transforms are not tested in place.
* The constructors of the real transforms return NULL for a size or rank that is not supported: 1-D sizes that are odd or
  smaller than 4, a last 2-D size N2 that is, and any rank but 2 in `ffts_init_nd_real`.
* The AArch64 NEON build uses fused multiply-add in the twiddle products of every pass after the first, in the kernels for
  32 and 64 points, which have passes of their own, in the passes of 3 and of 5 for the other sizes 2^a · 3^b · 5^c, and
  in the loop that the real transforms add to a complex one. That loop also computes two outputs together, which the
  other builds do not. The results of the build are the same for every compiler, core and buffer alignment; only a NaN
  can have another payload, in a transform of 32 or 64 points or of those other sizes, in one that contains such a
  transform, and in a real one of N = 4. The portable C build and the 32-bit ARM NEON build round differently, so their
  results differ from these in the last bits.
* For the sizes with a prime factor above 5, Bluestein's algorithm does two complex transforms of a larger size. The AArch64
  NEON build takes the smallest one of at least 2N − 2 points among 2^k, 9 · 2^k from 288 on, 5 · 2^k from 80 on and 3 · 2^k
  from 1536 on, every other build the smallest power of two of at least 2N − 1. This is one more reason why the results
  differ in the last bits. With a transform that is no power of two they have a slightly larger rounding error, about that of
  the sizes N just below a power of two.
* On AArch64 the library runs under the caller's FPCR and never changes it. In the default IEEE mode subnormals are
  kept, whereas the 32-bit ARM NEON code always flushes them to zero. A program linked by GCC with `-ffast-math` or
  `-Ofast` starts with flush-to-zero on.
* AArch64 and Android builds with GCC or Clang use `-ffp-contract=off`, and CMake stops if the C flags contain
  `-ffast-math`, `-Ofast`, `-fno-signed-zeros`, `-funsafe-math-optimizations` or `-ffp-contract=fast|on`: with them the
  results are wrong or depend on the compiler. Flags from a parent project are not checked; keep them away from the
  library.
* A complex dimension of size 2^a · 3^b · 5^c, powers of two included, can be as large as 2^28. Every other size uses
  Bluestein's algorithm and can be as large as 2^27. On 32-bit targets the limits are 2^26 and 2^25. A real dimension N is
  allowed if N/2 is within these limits. The constructors return NULL for larger sizes.


Testing
-------

The test gate, `tests/gate/run_gate.sh`, runs in CI on every pull request; see `tests/gate/README.md`.


Licence
-------

BSD 3-Clause, see `LICENSE`.
