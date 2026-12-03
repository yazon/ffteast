<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

# The gate

`tests/gate/run_gate.sh` is the test gate of ffteast. Its exit status is the verdict. CI runs it on every pull request
and push (`.github/workflows/gate.yml`), and the same command runs it locally.

## Prerequisites (Ubuntu 24.04, x86-64)

- The cross toolchains and tools:

      sudo apt-get install gcc-aarch64-linux-gnu gcc-arm-linux-gnueabihf binutils-aarch64-linux-gnu \
          binutils-arm-linux-gnueabihf libc6-dev-arm64-cross libc6-dev-armhf-cross \
          qemu-user cmake python3 pkg-config

  The gate pins GCC 13.x for both cross compilers and qemu 8.2 or newer, as Ubuntu 24.04 ships them. It runs the
  distribution's `cmake` (3.28).
- The Android NDK r30 (`30.0.16248370`), with the Android SDK's `sdkmanager`:

      sdkmanager --install "ndk;30.0.16248370"

  The gate looks for it in `ANDROID_NDK_ROOT`, then `ANDROID_NDK_HOME`, then in `ndk/30.0.16248370` under
  `ANDROID_HOME` or `ANDROID_SDK_ROOT`.
- A clone with the full history: the reference builds and stage H need the upstream base `b22d839`.
- For the full and release tiers: an x86-64 host with AVX2 and FMA, because stage R runs an x86-64 `-march=haswell`
  build natively.
- For the release tier only: GCC 14 for AArch64 (`sudo apt-get install gcc-14-aarch64-linux-gnu`, or set `GATE_GCC14`
  to another GCC 14 cross compiler) and CMake 4 (set `GATE_CMAKE4` to its `cmake` executable). CMake 4 is not put on
  `PATH`: everything else runs with the distribution's CMake.

## Running it

    bash tests/gate/run_gate.sh --tier quick <work-dir>
    bash tests/gate/run_gate.sh --tier full <work-dir>
    GATE_CMAKE4=<cmake 4 executable> bash tests/gate/run_gate.sh --tier release <work-dir>

Run it with bash. `--stages H,S0,...` runs a subset of the stages; stages that others need are added.

The work directory must lie outside every git work tree. The gate replaces its own subdirectories there and writes
nothing into the repository. It builds a copy of the work tree, so uncommitted changes are tested; stage H checks
committed content only.

Each criterion prints one `PASS:`, `FAIL:` or `INFO:` line, and the run ends with `SUMMARY <n> PASS <m> FAIL`.

| Exit status | Meaning |
|---|---|
| 0 | every criterion passed |
| 1 | a criterion failed |
| 2 | infrastructure: a missing tool (the NDK; GCC 14 or CMake 4 in the release tier), a failed reference build, a usage error |
| 3 | reference drift: a reference hash file differs from `e2e/ref.sha256`; nothing is compared |

Environment: `GATE_JOBS` (parallel harness processes, default the number of CPUs), `GATE_JOB_TIMEOUT` (seconds per
harness process, default 1800), the NDK variables above, `GATE_GCC14` and `GATE_CMAKE4`.

## Tiers

| Tier | CI | Content |
|---|---|---|
| quick | every push to `main`; job `gate (quick tier)` | H; S0; S2 (static checks of the AArch64 objects, glibc and NDK API 37); S6 (end to end, static and shared, numeric bound, in-place kinds); S7 (NDK builds, API 37); R (ARM32 config A, x86-64 default, `.text` of the ARM32 objects, allowed changes); the S8 controls of these stages |
| full | every pull request into `main` and nightly; job `gate (full tier)` | quick + the build guards (S2); S5 (special values against e3 under both FPCR modes); the offset replays and the install smoke test (S6); API 21 as well and the bionic end to end (S7); x86-64 `-march=haswell` and ARM32 `-mfpu=neon-vfpv4` (R); the contraction and Android allocator controls (S8) |
| release | manual dispatch; job `gate (release tier)` | full + RT: the library built with GCC 14 and its end-to-end comparison, and CMake 4 configures and builds |

`expect/<tier>.txt` pins the criteria of each tier and their counts. A criterion that is listed and does not run,
runs with another count, or runs without being listed is a FAIL, so coverage cannot shrink silently. A change that
adds, removes or re-counts a criterion updates the expect files in the same commit.

Without GCC 14 or CMake 4 the release tier stops with exit 2 before any stage runs: it never passes without them.

The library under test (S2, S5, S6) is the work tree built with the default AArch64 configure. On AArch64,
`CMakeLists.txt` switches dynamic code off with a warning, which the configure checks expect, and adds
`-ffp-contract=off`. The Android stage S7 builds the same default configuration with the NDK. In the full tier, the
end-to-end harness, linked statically against bionic, must print the glibc hash file under qemu.

## Stage H and the deny-list

Stage H (`hygiene.sh`) checks everything a push would publish: local paths, names of private documents, e-mail
addresses, commit identities, the one-line commit message form and the SPDX headers. `bash tests/gate/hygiene.sh
--install-hook` installs the clone's pre-push and commit-msg hooks.

H also reads a private deny-list from `.git/info/hygiene-deny` (one string per line). The list stays local: no commit
carries it, because naming its strings in a public file would publish them. Without it a local run stops with exit 2.
CI has no list, and the rule reports INFO there.
