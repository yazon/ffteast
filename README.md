<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

# ffteast

ffteast is a C library that computes complex and real discrete Fourier transforms in single precision, in one or
more dimensions. It has SIMD code for x86 (SSE) and 32-bit ARM (NEON), and portable C code.

ffteast is derived from FFTS at commit `b22d839`.

The library, its header and its pkg-config file keep their names: `libffts`, `ffts.h` and `ffts.pc`.

## Status

An AArch64 port of the NEON code is in progress. It targets the ARMv8.0-A baseline, Linux and Android first. The
default AArch64 configure, for Linux (glibc) and for Android (NDK), builds the AArch64 NEON code: `ENABLE_NEON` is on
by default on AArch64 Linux and Android and off elsewhere, Apple and Windows included. `-DENABLE_NEON=OFF` builds the
portable C code instead. Dynamic code generation is switched off on AArch64, because it is not supported there.

## Build

The build uses CMake:

    mkdir build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    cmake --build .

The options are listed at the top of `CMakeLists.txt`: `ENABLE_NEON`, `ENABLE_VFP`, `DISABLE_DYNAMIC_CODE`,
`GENERATE_POSITION_INDEPENDENT_CODE`, `ENABLE_SHARED` and `ENABLE_STATIC`. For a cross build, pass a toolchain file
with `-DCMAKE_TOOLCHAIN_FILE=<file>`.

## Licence

BSD 3-Clause, see `LICENSE`. The files under `src/arch/` keep their MIT licence (`src/arch/LICENSE`).
