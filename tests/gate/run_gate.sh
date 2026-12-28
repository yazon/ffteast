#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# run_gate.sh - the gate of ffteast. Its exit status is the verdict.
#
#   bash tests/gate/run_gate.sh [--tier quick|full|release] [--stages H,S0,S1,S2,S3,S4,S5,S6,S7,AB,R,J,S8,RT] <work-dir>
#        --tier     quick (default; CI: every push to main), full (CI: every pull request into main) or
#                   release (CI: nightly and manual dispatch; full plus stage RT, and the transforms of 2^17 to 2^20
#                   points in every variant instead of the main comparisons only). The criteria of each tier are
#                   pinned in tests/gate/expect/<tier>.txt.
#        --stages   run only these stages (comma-separated); S2, S3, S4, S5, S6, S7, R and J add S0 (references and
#                   tool checks), S2, S3 and S4 add S1 (the checked kernel objects), S5 adds S4 and S6, S2, S8, AB and
#                   RT (release tier only) add S6 and S7, S8 adds R, S3 and S4; S5 and AB are in the full and release
#                   tiers only. Only the expect entries of the stages that ran are checked.
#        <work-dir> build, run and log directory; it must not lie inside a git work tree. Its subdirectories of
#                   earlier runs are replaced. Nothing is written into the repository.
#   Internal entry points of the stage S8 controls (they run the same code as the main flow):
#   bash tests/gate/run_gate.sh --check-refs <dir>                          (exit 0, or 3 on reference drift)
#   bash tests/gate/run_gate.sh --check-expect <expect> <record> <stages>   (exit 0 or 1)
#
# Roles. The library under test, the default AArch64 configure, fuses the twiddle products of the x kernels (x4, x8 and
# x8_t, src/neon64_static_x.S), products of the passes of 3 and 5 for the sizes 2^a * 3^b * 5^c (src/ffts_mixed.c) and
# products of the real 1-D loops (src/ffts_real.c), which also add in another order than the generic C ones, and it does
# 32 and 64 points with other passes, fused too (src/ffts_small.c), and Bluestein's algorithm with shorter transforms
# inside, so its results are not those of the ARM32 assembly in the last bits. Three links prove it, and the names of the criteria say which one a criterion belongs to:
#   plain   the plain form, every product rounded: a library built in the work directory from the committed e and o
#           kernels, the x source of "gen_x48.py --form plain" (PXS; its sha256 is pinned, it is never committed), the
#           generic C real loops, the passes of 3 and 5 with every product rounded, and the assembly kernels for 32 and
#           64 points as well, with powers of two only inside Bluestein's algorithm (patches/plain.patch). It equals the
#           ARM32 references bit for bit
#   fused   the rule: the committed x kernels compute what the plain ones compute, with each twiddle sum fused at its
#           place. check_x48.py --form fused proves it (S1); S8.fused.* are the controls of the checks of this form
#   model   the C model: oracle/ref.c built with -DREF_FUSED behind scaffold/ref_kernels.c, and the real loops in plain C
#           with fmaf (patches/model.patch on top of plain.patch), written from the rules and not from the assembly, and
#           scaffold/mixed_model.c and scaffold/small_model.c, the same for the sizes 2^a * 3^b * 5^c and for 32 and 64
#           points, in the place of src/ffts_mixed.c and src/ffts_small.c. Without
#           fused operations mixed_model.c also gives the references a32, e3 and e3z these sizes, for which b22d839 takes
#           Bluestein's algorithm. scaffold/real_model.c gives them, and a32n, the real transforms of the even sizes that
#           are no power of two, which b22d839 does not have
#   kern   the library under test. It equals the model bit for bit, and keeps every check that needs no reference
#   scaf    the C stand-ins with oracle/ref.c as it is and the sources of plain (full tier): equals the ARM32 references
#
# Stages (each criterion prints one PASS:, FAIL: or INFO: line; the run ends with "SUMMARY <n> PASS <m> FAIL"):
#   H   publication hygiene: hygiene.sh on b22d839..HEAD, and its self-test (the negative control of H)
#   S0  tools (GCC 13.x for aarch64 and armhf, qemu >= 8.2 with the cortex-a53 and max CPUs, the Android NDK r30 with
#       clang 21.0.0); the upstream base b22d839 is in the repository; the test-only patches apply and change exactly
#       their lines; the toolchain emulators; the references a32, a32n and e3, rebuilt every run from "git archive
#       b22d839" + patches/ (never from the work tree), whose hash files must equal e2e/ref.sha256 (else exit 3;
#       nothing is compared); the oracle's C model of the kernels, oracle/ref.c and ref.h, equals its pinned sha256
#         a32   ARM32 config A: NEON static assembly, -march=armv7-a -mfpu=neon -mfloat-abi=hard -marm, static, qemu-arm
#         a32n  a32 + patches/a32n.patch (the real-transform reference)
#         e3    AArch64 generic C, -DDISABLE_DYNAMIC_CODE=ON -ffp-contract=off, static, qemu-aarch64 -cpu cortex-a53
#   S1  the committed kernels src/neon64_static_{e,o,x}.S ("the S1 kernels" below; every later stage uses them):
#       tools/neon64/regen.sh of the work tree with its default include directory src/ regenerates the three AArch64
#       kernel sources into the work directory, each checker (check_eo.py for e and o; check_x48.py for x: its
#       final-state mode with --form fused on the six functions) reports EQUIVALENT, and each source equals its pinned
#       sha256 (REGEN_SHA below); each committed source equals the regenerated one byte for byte (cmp), and each checker
#       reports EQUIVALENT on the committed source itself: check_x48.py in its final-state mode the x source, to the
#       fused form of the A32 source under exactly the preconditions XFS_PRE and with the pinned number of fused values,
#       and check_eo.py the e and o sources under exactly EOFS_PRE (every (i0, i1) in {1..5} x {0..4}); the .text of
#       each committed kernel, assembled without branch protection, has its pinned size and sha256 (TEXT_SHA); the
#       sources of the generators, tools/upstream/neon_static.s and neon.s, equal b22d839's byte for byte. plain: the
#       generated plain x source equals its pinned sha256 (PLAIN_SHA) and the one regen.sh --plain writes; check_x48.py
#       --form plain proves it equivalent to the A32 source in its final-state mode on the six functions and in its trace
#       mode on x4, which keeps the A32 access order; its .text is pinned. ARM32: src/neon32_static.S equals, byte for
#       byte, what tools/neon32/derive.py writes from these sources
#   S2  static checks of the AArch64 objects of the generic C builds (-DENABLE_NEON=OFF: glibc and the NDK; static and
#       shared libraries): no fused multiply-add, no FPCR/FPSR access, no x18 in the NDK objects; the compiler warnings
#       of these builds are within the pinned sets (lib.sh) and they have no linker warning; each shared library exports
#       exactly the API functions of include/ffts.h. The plan-layout asserts of src/ffts_static.c compile for AArch64
#       with the flags of the library under test (which define HAVE_NEON), and the generic C build's flags have none; a
#       stub kernel source that includes src/neon64_asm.h carries the GNU property note (BTI, PAC) and a BTI landing pad
#       only when GCC or the NDK's clang builds it with -mbranch-protection=standard. The kernels of S1, assembled
#       without and with -mbranch-protection=standard: tools/neon64/static_check_eo.py and static_check_x48.py (no fused
#       op in e and o, the pinned number of fmla and fmls in each x function; no system register, no x18; e/o: d8-d15
#       saved before their first write and reloaded last, SP only -64/+64, exactly the plan fields of
#       src/ffts_asm_offsets.h they need, the four-leaf vocabulary (FP on .2s and .4s vectors only, the permutes
#       trn1/trn2/zip1/zip2 and dup .2d, no other arrangement); x: GPRs x0-x8 and x12, V registers v0-v7 and v16-v23
#       (x4) or v16-v31 (x8, x8_t), no frame, .4s only; both: every symbol FUNC GLOBAL HIDDEN, a bti c landing pad
#       exactly when the object carries the BTI note); the instruction scan of lib.sh on the six objects; each source
#       selects only ".arch armv8-a" and assembles with -march=armv8-a, so GNU as accepted only Armv8.0-A instructions
#       (with FP and AdvSIMD). The NEON builds of the S1 kernels, which are the default AArch64 configure (the library
#       under test of S6, the default NDK builds of S7; full tier also the BTI builds): each was configured without
#       -DENABLE_NEON and has ENABLE_NEON ON, HAVE_NEON, the default FFTS_A64_NEON_SOURCES (no override) and the three
#       kernel objects compiled from src/ of the work tree; nm of libffts.a finds the ten kernels defined in
#       neon64_static_{e,o,x}.S.o and nothing of oracle/ref.c or the scaffold; the two kernel scans on the kernel
#       objects CMake built (GCC, the NDK's clang), and their .text without branch protection equal to the S1 pins; the
#       instruction scan, with the exact number of fused multiply-adds in the x object (FUSED_OPS) and in that of
#       src/ffts_real.c (FUSED_REAL) and src/ffts_mixed.c (FUSED_MIXED) and none in any other; the warning sets; every shared library of a NEON build
#       exports exactly the API, and libffts.so and ffts_test have a non-executable stack. The inline assembly of the
#       library under test (elf/inline_asm.py on every C source of its libffts.a, preprocessed with its flags): each
#       register that an asm statement writes is in its clobber list, none is v8-v15, x18 or sp, "memory" is there, a
#       written operand is read-write, and a branch is one loop; the number of statements and of their fmla and fmls is
#       pinned (ASM_STMTS). Full
#       tier: the guards stop the build: the AArch64 configure with each refused floating-point flag (CMake
#       FATAL_ERROR), and the #error of ffts.c under -ffast-math and under -fno-signed-zeros.
#       plain: the static scan of the plain x object with the rules of that form, no fused operation in the plain and
#       the scaffold library, the Armv8.0-A vocabulary. model: fused operations in the four fused parts of the library
#       and nowhere else; the real loops of the model and of plain are C (REAL_LOOP_C): in ffts_real.c.o the pinned
#       number of fused operations (model 1, plain 0) and no vector one, and in the preprocessed source no trace of the
#       AdvSIMD loop
#   S3  the per-pass kernel oracle (oracle/): oracle/gen_golden.sh regenerates the golden vectors from b22d839 on ARM32
#       and they must equal oracle/SHA256SUMS (else exit 3; nothing is compared). plain: g1_check, with the committed e
#       and o and the plain x kernels as provider "port" and every port call through the ABI and FPCR canary
#       (canary64.S), under qemu-aarch64 -cpu cortex-a53, on golden_n32-1024 and golden_big (full tier also
#       golden_huge): every kind "port" in both modes, then one kind at a time in iso mode, and every kind "ref"
#       (oracle/ref.c) in both modes: bit-exact, the pinned record counts (S3_PIN), the provider line, no canary
#       violation; e3 end to end equals the last golden pass. kern: the golden files recorded again with the fused
#       model (oracle/g1_rerec.c, pins MODEL_REFS; the unfused build of that program gives the golden files back),
#       and the same replays on them with the S1 kernels and the fused model
#   S4  the union harnesses of the kernels (kernels/): for e, o and x4/x8/x8_t, a writer linked against a32 runs the
#       pristine ARM32 kernels under qemu-arm with 64-byte aligned buffers on the harness's test data (real plans of
#       a32, synthetic e plans with i1 = 0 and with i0 != i1, the parity grid of e and o: every (i0, i1) in
#       {1..5} x {0..4} on a synthetic plan of N = 16*(i0 + 1 + 2*i1) whose offsets[] permute the output blocks,
#       poisoned unused plan fields, eo_ws and oe_ws with different contents, eight input patterns, three or four
#       twiddle sets) and writes the plan data and every output word; a checker with the committed e or o or the plain x
#       kernels runs each configuration in two memory layouts (every buffer flush against a PROT_NONE page after it,
#       then before it), through the ABI and FPCR canary (canary64.S), at base offsets 64, 16 and 4 bytes of in/out
#       (data for x), and compares every word with the ARM32 output and with oracle/ref.c: 0 differing bits, canary
#       clean, no fault and no byte changed outside the buffers (red zones, gaps, guard pages), no output word left
#       unwritten, inputs, twiddles and plan copy unchanged, in every configuration; the configuration counts are
#       pinned. Full tier: N, n = 2^5...2^18 (o 1536, e 1744, x 5824 configurations per offset); quick tier: N, n <= 2^13
#       (o 1440, e 1504, x 5248); the grid in both. kern: the x checker built with -DREF_FUSED and the committed x
#       kernels, on the same dump and at the same offsets, with the words of the fused model in the place of the ARM32
#       output; the two must differ in some configurations of each kernel
#   S5  special values (full tier). The kernels (kern as in S4): each union harness of S4 in its special-value mode
#       (s5), at base offset 64 B, on the S4 dump: the special-value patterns (subnormals, +-0, +-Inf, quiet and
#       signalling NaNs with payloads, tiny and huge values) under FPCR = FZ|DN bit-identical to the ARM32 dump and to
#       oracle/ref.c under FZ|DN; the same patterns under FPCR = 0 identical to oracle/ref.c under FPCR = 0 after NaN
#       canonicalisation (every NaN becomes one pattern; ref.c may choose other NaN payloads), with nothing else
#       differing and the two layouts bit-identical; the FP-safe patterns P4, P5 and P7 under RMode = RM bit-identical
#       to oracle/ref.c under RM; in every check two layouts, the canary clean, nothing outside the buffers changed, the
#       FPCR the harness set in force at each kernel call and after each ref.c call; under FPCR = 0 and RM some words
#       differ from ARM32 (the mode took effect). End to end: the harness's special-value patterns (-s) on the generic C
#       build (-DENABLE_NEON=OFF) and on e3 give identical hash files, under FPCR = 0 and under FZ|DN (-f), every run clean;
#       the same for plain against e3z (e3 with the zero signs of the assembly kernels) and for kern, the library under
#       test, against the model, NaNs canonicalised under FPCR = 0; kern equals the model under RMode = RM too, with
#       the ordinary patterns
#   S6  end to end, static and shared, of two configures of the work tree, each with -ffp-contract=off (CMakeLists.txt on
#       AArch64): the generic C build (-DENABLE_NEON=OFF) and the NEON builds. e2e/ffts_hash.c runs through the public
#       API under qemu-aarch64 -cpu cortex-a53, and its output is compared run by run. The generic C build:
#       complex kinds = a32, real 1-D = a32n, real 1-D and 2-D = e3; every check clean; the shared
#       library gives the static hash file; the numeric error bound; in place = out of place (N <= 16, Bluestein, the
#       sizes 2^a * 3^b * 5^c, real 1-D, complex 2-D; also on a32 and e3); full tier: every out-of-place run again with the buffers 4 and 16 bytes
#       after a 64-byte boundary. The NEON builds, each with the same checks: kern, the library under test, which is the
#       default AArch64 configure (NEON is the default on AArch64 Linux and Android: the S1 kernels through the default
#       kernel list FFTS_A64_NEON_SOURCES) and equals the model in every one of these kinds, the seven in-place ones
#       included; plain and, in the full tier, scaf, through the test-only override of that list, with the comparisons
#       of the generic C build. A pinned number of runs of kern differs from plain. Full tier, for each NEON build: the
#       plan-table dump of lut/lutdump.c equals a32's byte for byte (a32's equals its pinned sha256, else exit 3),
#       lut/lutspec.c finds layout A in every plan, oracle/g1_gen.c with ld --wrap on the ten kernels writes the four
#       files of oracle/SHA256SUMS (kern: the references of S3 for it, and the same calls) without a footprint
#       violation, and oracle/g1_e2e.c equals the last golden pass (kern: of those references); these four on kern from
#       N = 128 on, because its 32 and 64 points have no tables and call no assembly kernel; the install smoke test
#       of the library under test. e2e/plan_args.c: the constructors of the real transforms accept exactly the sizes and
#       ranks that give right results (compared with a double-precision DFT) and return NULL for every other one, in the
#       library under test and the generic C build. e2e/symmetry.c: nine exact identities of the transform hold in
#       plain, and in the library under test those that it keeps: seven from 128 points on, three at 32 and 64 (SYM_EXACT,
#       SYM_SMALL); every one holds there up to the numeric error bound. e2e/small.c: the transforms of 32 and 64 points of
#       the library under test: the plan, the constant tables, the error, the registers, every relation of the buffers, and
#       the words of the model for zeros of both signs, impulses, subnormals, NaNs and infinities. e2e/chirp.c: the length of the
#       transforms inside Bluestein's algorithm on both sides of every place where it changes, in the library under test and its
#       model and, with powers of two only, in the generic C build and plain; there the error and every relation of the
#       buffers, also on a build of the portable C with the sanitizers and the lengths of the library under test, on which
#       e2e/plan_mem.c runs too. e2e/plan_mem.c on an x86-64 build of the
#       portable C with the address and leak sanitizers (e2e/portable.h): plans of every kind are made, run and freed
#       without an access outside an object and without a lost block, and a complex size of 1 is refused; the same on
#       the SSE code. e2e/c2d_dft.c: complex 2-D transforms of every shape up to 24 x 24 equal a DFT, in the library under
#       test and the generic C build. e2e/real_bufs.c: real 1-D transforms of the library under test are right, and give
#       the same words, for every relation of their buffers: apart, in place, overlapping in part; with the argument even,
#       without the powers of two, on the generic C build too (S7 and R: on their builds). e2e/nd_bufs.c: the
#       same for its complex and real 2-D transforms, on both sides of the limits of the batches of columns and of the
#       columns of 32 and 64 values four at a time, and which shapes go this second way (NF_WAYS), against
#       1-D transforms of every row and column, and for complex 1-D transforms of the sizes 2^a * 3^b * 5^c, these on the
#       generic C build too (S7 and R: on their builds). e2e/alloc_fail.c lets
#       every allocation of every constructor fail in turn, in the library under test and the generic C build:
#       NULL and no lost block, or a plan with the right results. No library imports a function that maps, protects or
#       flushes code memory. S7 and R check the last two on their builds
#   S7 Android: the work tree configured with the NDK r30 toolchain file and the shared library on (arm64-v8a; API 37,
#       full tier also API 21), with -DENABLE_NEON=OFF (generic C) and with default options (NEON, the S1 kernels):
#       libffts.a, libffts.so and ffts_test build, linked with -Wl,--fatal-warnings and without a linker warning.
#       e2e/small.c gives the lines of S6 on the default build at API 37, and e2e/chirp.c runs there. Full tier: the harness linked statically against bionic runs under qemu-aarch64 -cpu cortex-a53, prints the glibc
#       hash file of the same configure in S6 and logs no aligned_alloc failure; the default builds also equal the
#       model of S6, and e2e/plan_args.c, e2e/real_bufs.c and e2e/nd_bufs.c give the lines
#       of S6 against the default build at API 37. 32-bit ARM (armeabi-v7a): the default configure at API 21, whose C
#       code is Thumb, full tier also at API 37, in ARM mode and with -DENABLE_NEON=OFF. The default configure has
#       ENABLE_NEON ON without any option; libffts.a, libffts.so and ffts_test build without a
#       linker warning and with the pinned compiler warnings; libffts.so exports exactly the API; the ten kernels and
#       neon_transpose8 of src/neon32_static.S are hidden functions in ARM state with the instructions of a32; no text
#       relocation, no executable stack, no fused operation, no FPSCR write. Programs linked statically against the
#       32-bit bionic run under qemu-arm: the harness equals a32 (complex kinds, real 1-D) and, for real 2-D, ARM32
#       config A of the work tree (R), with -DENABLE_NEON=OFF a32, a32n (real 1-D) and e3 (real 2-D), also with the
#       buffers 4 and 8 bytes after a 64-byte boundary (quick tier: the
#       short kinds); every transpose of ab/ab_loops.c equals its definition; e2e/plan_args.c, real 2-D included, and
#       e2e/plan_mem.c, without sanitizers, are clean. Full tier: each refused floating-point flag stops the configure.
#       x86-64 Android at API 21, generic C, runs on this host and equals a32, a32n and e3.
#       That C library stops a program whose process id is above 65535, so these programs run in a process id namespace
#       (bwrap) or, where kernel.pid_max is at most 65535, directly; else exit 2. Full tier, BTI (API 37, the default
#       configure: the S1 kernels): btik with -mbranch-protection=standard on the C and ASM flags, btic on the C flags
#       only (CMakeLists.txt copies it to the ASM flags), linked with -z force-bti; every kernel object, libffts.so and
#       program carries the property BTI, PAC, the ten entries start with bti c; under qemu-aarch64 -cpu max (BTI
#       enforced) the harness gives the model's complex 1-D, Bluestein, mixed and 2-D, and elf/bti_ind.c calls every kernel through
#       BLR with the output of a direct call; negative control: elf/bti_probe.c with elf/bti_nolp.S stops with SIGILL
#       (exit 77)
#   AB  A/B identity (full tier): base, the library of the release tag AB_TAG, which has no fused operation, built from
#       "git archive" into the work directory, and cand, the plain library of S6; the .text of every object of plain but
#       those of src/ffts_real.c, of src/ffts_mixed.c and the x object equals the one of the library under test, with GCC and with the NDK's
#       clang, so plain speaks for it there. Both have the same toolchain file and options but for the kernel list of
#       plain; ab/ab_hash.c linked against each runs one corpus under qemu-aarch64 -cpu
#       cortex-a53 (complex 1-D N = 2...2^20 and a Bluestein sample, real 1-D, complex 2-D and 3-D, real 2-D, both
#       directions; in place for N <= 16, Bluestein, real 1-D and complex 2-D; buffers 16 and 4 bytes after a 64-byte
#       boundary; the gate's input patterns and NaN-payload patterns, and NaN-pair sweeps; split into processes by
#       AB_GROUPS) under FPCR = 0, FZ|DN and RMode = RM, and the outputs of each mode must be identical byte for byte,
#       raw bit patterns hashed (NaN payloads and zero signs included). Self-test: the plain x kernels with one planted
#       defect, assembled and put into a copy of cand's libffts.a in place of its x kernel object, run on a subset of
#       the corpus (AB_PLANT) against base: the unchanged plain kernels (the null control) give base's lines, one lane of
#       one sum made one ulp larger (AB_ULP) and the operands of one fadd swapped (mutant lib02 of mutants/mutants.txt,
#       a NaN-payload-only defect) differ from them. The same comparison, under FPCR = 0 only, of base and cand built with
#       the NDK r30 (API 37; cand is a build of the plain library), the harness linked statically against
#       bionic: clang compiles the C paths and may order the operands of commutative operations otherwise. The loop
#       harness ab/ab_loops.c, built with each library's definitions and flags, isolates the real 1-D pre- and
#       post-processing loops (the inner transform replaced by a copy, which flags an output that overlaps its input; for
#       the forward transforms with N a multiple of 32 a second time by ld --wrap, where the library under test calls the
#       transform with split output and no other library does; the powers of two N = 4...4096 and, but for base, 36 other even sizes (-e), both directions, in place, out of place
#       and with buffers that overlap in part, ordinary patterns and NaN-pair sweeps over every pair of inputs of each output word) and the transposes (w, h = 1...40 and larger shapes, checked word by word
#       against their definition), every buffer next to a PROT_NONE page, so an over-read faults: no line flagged, under
#       FPCR = 0, FZ|DN and RM (glibc; the transposes FPCR = 0) and FPCR = 0 (NDK), and byte-identical, NaN payloads
#       included: the real loops of the library under test to those of the model, under FPCR = 0 also with NaNs in the
#       plan's tables, the real loops of plain and the transposes of the library under test to those of base; every
#       transpose equal to its definition in base and in the library under test, both compilers. With tables and inputs
#       for which no operation rounds, the real loops of the model and of the library under test give the numbers of
#       those of plain, the generic C ones, which add in another order; with one sign of the model wrong (ABX_PLANTS)
#       they do not. The forward transform of the library under test goes straight to the output exactly for N <= 256
#       out of place, and its inner transform is the split one exactly where the plan has ffts_static_transform_f_32f,
#       as it has for every power of two N >= 256. Its self-test: copies of
#       src/ffts_real.c and src/ffts_transpose.c with exact lines replaced (ABL_PLANTS), compiled with the flags of the
#       library under test into a copy of its libffts.a: each unchanged copy (the library's own object) gives the lines
#       of the model or of base; 37 defects of the real transforms (the wrong product rounded, a product not fused,
#       fmls for fmla, an operand of the other group, a wrong order of lanes in tbl, a pointer of c that is not stepped, of
#       the overlapped iterations a step missing after the first one, the middle piece run once too seldom, once too often
#       or although there is one iteration only, which both end in a fault, a wrong register at the start of the last piece
#       and a store over elements that the next iteration still has to load, of the loop for split input a wrong ext, the
#       block that goes from one iteration to the
#       next not updated or wrong at the start, the middle output written too early and the loop taken for the wrong
#       inner transform, one defect each in the groups of four and of two lanes, in the single pair and in the code that only N = 4
#       runs, the single pair not fused, a wrong number of pairs, no single pair, a wrong place of the groups or of their
#       table, swapped factors, in an fmls, where only
#       the sign of a NaN changes, and in an fmla, where only NaNs in the table show it, the wrong layout, sign or angles
#       of the table, the middle output not conjugated, missing, or written where there is none, a copy that is short at
#       its end or its begin, and the direct path with buffers that overlap, in general or by
#       one float) differ from the model at exactly their sizes N, pinned as a condition on N; the odd last column skipped in the last h mod 8 rows and a zip2 result stored for a zip1 result differ
#       in the transposes and fail their definition check. The transpose of the library under test also runs with words
#       between the rows of the input and of the output, against its definition; each of its strides replaced by the length
#       of the row (TS_PLANTS) fails there and only there
#   R   regression and ARM32: the work tree's ARM32 config A and x86-64 default builds equal b22d839 (+ the double_t
#       fix; on x86-64 its run-time code, the default there) run by run in every kind but real 2-D, with as many fused
#       multiply-adds; the .text of the ARM32 config A
#       objects equals b22d839's except in the six objects that inline the aligned allocator, in ffts_transpose.c, in
#       the new ffts_mixed.c and in the assembly, where src/neon32_static.S takes the place of src/neon.s and src/neon_static.s with the same
#       instructions, without their alignment hints; the source changes against b22d839 are within the allowed list; the
#       ARM32 config A build compiles the plan-layout asserts of src/ffts_static.c. The code that b22d839 has and ffteast
#       has not (run-time code generation, VFP, AltiVec) stays out: the options of CMakeLists.txt are those of README.md,
#       no name of that code is left in the sources, each file under src/ is compiled or included by one of the builds,
#       and no library imports a function that maps, protects or flushes code memory. What b22d839 cannot do on ARM32:
#       real 2-D equals e3 (and real 1-D a32n) in a config A build whose real loops are the C ones; config A gives the
#       same output with the buffers 4 and 8 bytes after a 64-byte boundary (quick tier: the short kinds); generic C
#       (the default configure, the toolchain file alone) equals a32, a32n and e3 in every kind; every transpose of
#       ab/ab_loops.c equals its definition in both. e2e/plan_args.c, real 2-D included, and e2e/c2d_dft.c hold on both
#       ARM32 builds and on x86-64. The twiddle-table layout of 6 preprocessor configurations (ARM32 and AArch64 with NEON
#       or not, x86-64 with SSE or not): the FFTS_LUT_LAYOUT_* macro of
#       src/ffts_internal.h (-E -dM) and the layout the three layout sites of src/ffts.c select (-fdirectives-only)
#       equal their pins, and the sites of b22d839 select the pinned upstream layout (unchanged except AArch64 with
#       NEON, which gets A, and generic C on ARM32, which gets B). The ARM32 and x86-64 default builds leave
#       ENABLE_NEON OFF and HAVE_NEON undefined, as b22d839 did, and so do two AArch64 configures
#       (configure only, the GNU cross compiler, try_compile as static libraries) that CMake treats as Apple and as Windows targets, where the kernels' ELF form does not apply. Full tier: the x86-64
#       -march=haswell and ARM32 -mfpu=neon-vfpv4 builds
#       equal b22d839's run by run, with as many fused multiply-adds, but for the sizes 2^a * 3^b * 5^c and the real
#       transforms of the even sizes that are no power of two, whose code the compiler may fuse there: these keep the
#       numeric error bound
#   J  Java: java/src and java/jni. libffts_jni.so (-DENABLE_JNI=ON) for this host exports the native methods of the class
#       and nothing else; java/test/FFTSTest.java runs against it on the JVM with -Xcheck:jni: results against a
#       double-precision DFT, every documented exception, offsets, direct buffers, threads and closed plans; the same
#       with every allocation of the library and of the JNI layer failing in turn (java/test/alloc_hooks.c). The
#       libraries of the three Android ABIs export the same methods, need only the C and math libraries, and have
#       segments aligned to 16 KiB. A project with add_subdirectory builds them too. Controls: four
#       planted defects, each refused by the test
#   S8  negative controls, each a planted defect that must turn its check red: a changed byte in a reference hash
#       file (exit 3), wrong and missing expect entries, a harness that stops cleanly after half its runs, a planted
#       numeric error, five defects of the plan code (MEM_PLANTS, for the sanitizer build of S6), changes outside the
#       allowed-diff list, a removed option, a macro of the removed code, an unused file under src/ and calls of mmap and
#       mprotect (R's checks of what is gone), four defects of the twiddle-table layout selector (AArch64 or ARM32 with
#       NEON not on A, ARM32 without NEON on A, the table loops of src/ffts.c back on the upstream gate; each red in
#       exactly its configurations of R's table), the defaults of ENABLE_NEON swapped in a
#       copy of CMakeLists.txt (its default AArch64 build fails the default-is-NEON check of S2, its four default
#       configures of R the default-is-OFF check of R), the Apple and Windows exclusions removed from the condition of
#       the default in another copy (its Apple and Windows AArch64 configures fail the check of R). The ARM32 checks:
#       src/neon32_static.S with a changed byte (S1), with a changed instruction, an alignment hint, without its .type
#       or its .hidden lines (the check of R and S7), and three sources that derive.py must refuse; config A with
#       b22d839's assembly, whose hints stop it at offsets 4 and 8; three weaker conditions of neon_transpose8, which
#       the transposes and real 2-D see; real 1-D with the inline assembly, which differs from a32n; the
#       Thumb build of Android with an assembly object without .type, which stops at once; planted objects for the
#       static checks of S7; copies of CMakeLists.txt whose armeabi-v7a configure has no NEON
#       and, in the full tier, accepts -ffast-math; the rule for the process ids. A toolchain emulator
#       without -cpu cortex-a53, planted
#       objects with a fused multiply-add, an FPCR access and an x18 use and a shared library with an extra exported
#       function (S2), a planted compiler and a planted linker warning (S2, S7), each plan offset of
#       src/ffts_asm_offsets.h changed by 8 (the AArch64 compile of S2 and the ARM32 config A compile of R stop with
#       that field's assert), and 4-byte offsets[] entries in the plan (the AArch64 compile stops with the stride
#       assert, which is the only assert that sees them). The kernel gate: a misspelt kind and other bad arguments of
#       g1_check (fatal), a changed byte in a golden file (exit 3), one planted defect per rule of the two kernel
#       scans in copies of the S1 kernels and of the plain x kernels (among them an FPCR access, a missing bti c landing
#       pad, a symbol that is not hidden and, in e and plain x, a fused op), an Armv8.1 instruction and an Armv8.1
#       directive, a changed instruction (.text of S1 for both forms of x, and the data checks of S3), a changed byte in
#       copies of oracle/ref.c (S0) and of the files of tools/upstream (S1), a
#       changed byte in a copy of a committed kernel source (S1's comparison with the regenerated source), the
#       order table of the x8 and x8_t loop bodies in both forms (gen_x48.py --order: the order read off a source gives
#       that source; a table that is not a permutation of the body or breaks a dependency is refused), the
#       fixtures and plants of the final-state mode of check_x48.py (xfs/variants.py, derived from the plain x
#       source and from its 1:1 form, the A32 order with the spills, which gen_x48.py --one-to-one writes, ONE_SHA: the
#       1:1 form EQUIVALENT in both modes, both forms with reordered stores EQUIVALENT and refused by the trace mode; a
#       stale register and the wrong pair instead of a kept value, a reload above its spill, a spill into another row, a
#       lost store, swapped operands, fadd made fsub, a write past the rows, an unplaced load and an x4 swap refused
#       with their pinned findings, and hidden instructions, .if 0, .inst, #ifdef __aarch64__ and a macro named fadd,
#       refused by their statements in both modes, XFS_CASES), the fixtures and plants of
#       check_eo.py (eofs/variants.py, derived from the committed e and o sources: reordered stores, the scatter's
#       stp q as two str q and the dup .2d as an element insert, and every tail run first EQUIVALENT and refused by
#       gen_dsplit.py --check-asm; in the four-leaf bodies zip1 made zip2, the block addresses of iterations k and k+1
#       swapped, an unwidened ld2, swapped fadd operands, a lost store and a store past its block, the dup of ee_ws
#       missing or as a 32-bit broadcast, a tail that reads lanes 2-3, swapped fsub operands in a tail, the no-tail
#       exit removed, d8 not restored, eo_ws for oe_ws and an unplaced load refused at their pinned plans with their
#       pinned findings, and .inst, #ifdef __aarch64__ and a macro named fadd refused by their statements, EOFS_CASES), a
#       plan offset changed by 8 (the plan-field cross-check of S2), and kernels that write d9, set FPCR.FZ (S2 scan
#       and canary), read past their region (iso: fault, named) and write past it (chain: blamed on that call). The
#       union harnesses, on small dumps of their own: an o kernel that loads eo_ws for oe_ws (data, through the
#       distinct contents), an e kernel with i0 and i1 swapped (only the synthetic plans see it), one e or o plant per
#       loop on a path that no real plan takes (o's OO and EE2 tails, the no-tail exits of e's three loops and of o's
#       EE: only the parity grid sees them, at their parity), an x4 kernel that
#       rounds its data pointer down to 16 bytes (passes at base offsets 64 and 16, fails at 4), e, o and x4 kernels
#       that write d9 (the harness canary), and an x4 kernel that writes 16 bytes past its data (the guard page at
#       base offset 64, the gap check at 16). Full tier: the special-value mode (S5) on the same small dumps, with
#       checkers built so that the FZ|DN check runs under FPCR = 0 (it fails with NaN payload and flushing
#       differences from ARM32) and so that the FPCR = 0 check compares without NaN canonicalisation (it fails in
#       exactly the configurations the unchanged checker canonicalises); the library under test built without CMake's
#       -ffp-contract=off (GCC's default contraction: more fused operations than pinned, other results than the
#       model), and the work tree without the aligned_alloc size rounding on
#       Android (the default configure): NULL plans and bionic log lines at API 37, none at API 21. The mutants
#       (mutants/; quick tier: the subset marked quick): each defect of mutants/mutants.txt, an anchored edit of the
#       committed e or o or of the plain x source, assembled and judged, with S1's comparisons with the pinned and the
#       regenerated sources left out, by the symbolic checker of
#       S1, the static checks of S2, the oracle of S3 on golden_n32-1024 and golden_big (the mutated source's kinds as
#       provider port) and the union harness at base offset 64 B and in its special-value mode, on dumps of its own
#       (N, n <= 2^13, x4 with 16 repetitions; the same in every tier): every verdict equals its pin in
#       mutants/verdicts.txt; the null controls (unmutated kernels) pass every stage, the equivalent rewrite every
#       semantic check; a mutant whose anchor matches no line or two lines is refused, and a refused mutant fails its
#       pins. The x kernels in the raw form (lib.sh rawform: the same instructions without src/neon64_asm.h),
#       assembled with branch protection: no GNU property note, symbols not hidden (static_check_x48.py). Full tier: the
#       raw form linked into the NDK API 37 build with branch protection: the object note, the libffts.so property,
#       the export check and HIDDEN go red, and -z force-bti refuses the link; the default-list check of S2 goes red on
#       the four NEON builds that override FFTS_A64_NEON_SOURCES (plain, the model, scaf and the raw-form build); the
#       layout selector forced to B on AArch64 with NEON in a copy of the work tree: the plan-table dump differs from
#       a32's, lut/lutspec.c fails, complex 1-D differs from the model. The committed x kernels, the fused form: the
#       mutants of mutants/fused.txt, edits of the committed x source (the wrong product rounded, fmla and fmls
#       exchanged, a sum left unfused, a reader not changed, one ulp, a fused op too many) against fused_verdicts.txt;
#       the checks of each form refuse the other; a changed byte in the plain source and in a re-recorded reference;
#       each form fails on the other's references; a model that is not fused, which only the count of differences to
#       ARM32 shows; the mutant round01 in the library under test breaks the identities of e2e/symmetry.c and differs
#       from the model; full tier: the two controls of the special-value mode. The fused real loops: the model and the
#       plain library built without patches/plain.patch, so with the AdvSIMD loop, fail each number of S2; defects of
#       the inline assembly of src/ffts_real.c (ASM_PLANTS: v8 used, undeclared and declared, v0-v7, v28 or "memory"
#       missing from the clobbers, a pointer that is only an input, x18 or sp written, a register read before it is written,
#       in every case or only if the loop is left out, an instruction outside the vocabulary, a loop without its branch or
#       without the one that leaves it out, a statement missing) are refused by
#       elf/inline_asm.py. Twelve defects of the pairs, the table, the middle output, the copy, the path and the layout of
#       the split transform (RB_PLANTS) are
#       seen by e2e/real_bufs.c, and five of the real transforms of the SSE, ARM32 and portable code at the even sizes that
#       are no power of two (EV_PLANTS) by it and by the comparison with the references. The library under test that takes
#       odd real sizes is seen by e2e/plan_args.c. The defects of the results of the loops are in AB. The complex and real 2-D transforms in
#       batches of columns (NB_PLANTS): fifteen defects of the choice of the path, the batches, their two buffers and the
#       transpose with strides are seen by e2e/nd_bufs.c, two equivalent changes of the conditions are not. The columns of 32
#       and 64 values four at a time (NF_PLANTS): 41 changes of the kernels, the rest of one to three columns, the way
#       and its limits, the rows one by one where the buffers overlap, seen there by the results or, where these stay the
#       same, by the way that the shapes take. The sizes
#       2^a * 3^b * 5^c (MX_PLANTS): 33 defects of src/ffts_mixed.c, 19 of them in its path for a < 2, each seen at its
#       sizes N by the comparison with the model, by the kind bluestein or by e2e/nd_bufs.c, and one of its SSE code. The
#       lengths inside Bluestein's algorithm (CH_PLANTS): 18 changes of the rule, the zeros, the scale and the largest size,
#       one of them in the generic C build, each seen by the comparison with the model, by e2e/chirp.c or by both.
#       The transforms of 32 and 64 points (SM_PLANTS): defects of src/ffts_small.c, each seen by the comparison with the
#       model, by e2e/small.c or by both, as pinned, and two of them by e2e/symmetry.c
#   RT release toolchains (release tier only; outside the S0 pins, installed only where the release tier runs):
#       the library under test (NEON) and the generic C build (-DENABLE_NEON=OFF) built with GCC 14 for AArch64
#       (-ffp-contract=off, the fused instructions of S2 in the former and none in the latter), each with its end to end
#       as in S6, against the model and against the references; CMake 4
#       configures the library under test, ARM32 config A, the x86-64 default and the NDK API 37 default without a CMake
#       warning, and builds a library under test that is byte-identical to the CMake 3 build of S6
# Exit status: 0 every criterion passed, 1 a criterion failed, 2 infrastructure (a missing tool, among them the NDK
# and, in the release tier, GCC 14 and CMake 4; no small process ids for the 32-bit Android programs; a failed reference
# build; a usage error), 3 reference drift (a reference hash file or a golden file differs from its pin).
# Environment: GATE_JOBS (parallel harness processes, default nproc), GATE_JOB_TIMEOUT (seconds per harness process,
# default 1800), GATE_MUTANT_TIMEOUT (seconds per process of a mutant, default 300); ANDROID_NDK_ROOT or
# ANDROID_NDK_HOME (the NDK directory; otherwise ndk/30.0.16248370 under ANDROID_HOME or ANDROID_SDK_ROOT); release
# tier: GATE_GCC14 (default aarch64-linux-gnu-gcc-14), GATE_CMAKE4 (the CMake 4 executable; required). Host: x86-64
# Linux with the Ubuntu 24.04 cross toolchains, qemu-user, cmake, python3, pkg-config, the Android NDK r30, and
# bubblewrap or a kernel.pid_max of at most 65535 (S7); the full tier runs an x86-64 -march=haswell build, so its host
# needs AVX2 and FMA.
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
umask 022
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=tests/gate/lib.sh
. "$HERE/lib.sh"

usage() {
    echo "usage: bash tests/gate/run_gate.sh [--tier quick|full|release] [--stages H,S0,S1,S2,S3,S4,S5,S6,S7,AB,R,J,S8,RT] <work-dir>" >&2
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
    quick) FULL=0; ALL_STAGES="H S0 S1 S2 S3 S4 S6 S7 R J S8" ;;
    full) FULL=1; ALL_STAGES="H S0 S1 S2 S3 S4 S5 S6 S7 AB R J S8" ;;
    release) FULL=1; ALL_STAGES="H S0 S1 S2 S3 S4 S5 S6 S7 AB R J S8 RT" ;;
    *) usage ;;
esac
if [ -z "$STAGE_ARG" ]; then
    STAGES=$ALL_STAGES
else
    sel=" ${STAGE_ARG//,/ } "
    for s in $sel; do case " $ALL_STAGES " in *" $s "*) ;; *) usage ;; esac; done
    case $sel in *" S2 "* | *" S8 "* | *" RT "*) sel="$sel S6 S7 " ;; esac
    case $sel in *" S8 "*) sel="$sel R S3 S4 " ;; esac
    case $sel in *" S5 "*) sel="$sel S4 S6 " ;; esac
    case $sel in *" AB "*) sel="$sel S6 S7 " ;; esac
    case $sel in *" S2 "* | *" S3 "* | *" S4 "*) sel="$sel S1 " ;; esac
    case $sel in *" S2 "* | *" S3 "* | *" S4 "* | *" S5 "* | *" S6 "* | *" S7 "* | *" R "* | *" J "*) sel="$sel S0 " ;; esac
    STAGES=
    for s in $ALL_STAGES; do case $sel in *" $s "*) STAGES="$STAGES $s" ;; esac; done
    STAGES=${STAGES# }
fi
# The transforms of up to 2^20 points take most of the time under qemu. Every tier runs them in the main comparisons; the
# variants of a build (shifted buffers, special values, rounding modes, the shared library, further toolchain options) and
# the corpus of stage AB stop at 2^16 points, above which the library takes no other path, except in the release tier,
# which CI runs every night. LIM is the option of e2e/ffts_hash.c and of ab/ab_hash.c.
LIM="-m 65536"; [ "$TIER" != release ] || LIM=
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
for d in src b h res ref log stage s1 s2 s3 s4 s6 s7 s8 rt ab j h-selftest g k m; do rm -rf "${WORK:?}/$d"; done
mkdir -p src b h res/s3 res/s4 res/m res/x ref log s1 s2 s3 s4 s6 s7 s8 rt ab j k m
RECORD=$WORK/criteria.txt
: > "$RECORD"
# a command that fails where none may (set -e) ends the script: say so, because the criteria after it did not run
trap 'STOP_AT="line $LINENO, $BASH_COMMAND"' ERR
trap gate_exit EXIT
ulimit -c 0
NPROC=$(nproc 2>/dev/null || echo 4)
JOBS=${GATE_JOBS:-$NPROC}
JOB_TIMEOUT=${GATE_JOB_TIMEOUT:-1800}
MUT_TIMEOUT=${GATE_MUTANT_TIMEOUT:-300}
BUILD_JOBS=4
export WORK JOB_TIMEOUT MUT_TIMEOUT
export -f emulator run_job run_cmd run_oracle run_s4 run_mut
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
# Stage J: a JDK that has jni.h and compiles for Java 8 with --release (version 9 or later): JAVA_HOME, else that of the
# javac on the PATH, else the first one under /usr/lib/jvm
JDK=
if on J; then
    for d in "${JAVA_HOME:-/nonexistent}" "$(dirname "$(dirname "$(readlink -f "$(command -v javac || echo /nonexistent/bin/javac)")")")" /usr/lib/jvm/*; do
        if [ -f "$d/include/jni.h" ] && [ -x "$d/bin/java" ] && "$d/bin/javac" --release 8 -version > /dev/null 2>&1; then JDK=$d; break; fi
    done
    [ -n "$JDK" ] || die "stage J needs a JDK of version 9 or later with jni.h: set JAVA_HOME or install openjdk-21-jdk-headless"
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
# Stage AB builds its base from a release tag of the repository.
AB_TAG=v0.10.0
if on AB; then
    git -C "$REPO" rev-parse -q --verify "refs/tags/$AB_TAG^{commit}" > /dev/null ||
        die "stage AB builds its base from the tag $AB_TAG: it is not in the repository (fetch the tags)"
fi
# Stage R of the full tier runs an x86-64 -march=haswell build natively.
if on R && [ "$FULL" = 1 ]; then
    grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo ||
        die "stage R of the full tier runs an x86-64 -march=haswell build natively: the host needs AVX2 and FMA"
fi
# Stage S7 runs programs linked with the 32-bit C library of Android, which stops a process whose id is above 65535:
# PID32 is the command that gives them a small process id, or empty where the system has no larger ones (lib.sh)
PID32=
if on S7; then
    pm=$(cat /proc/sys/kernel/pid_max 2> /dev/null || echo unknown)
    PID32=$(pid32_prefix bwrap "$pm") ||
        die "stage S7 runs programs of 32-bit Android, whose C library stops a process whose id is above 65535, and here kernel.pid_max is $pm and no process id namespace can be made: install bubblewrap and allow unprivileged user namespaces, or lower the limit (sysctl -w kernel.pid_max=65535)"
    info "process ids of the 32-bit Android programs: ${PID32:-kernel.pid_max is $pm, they run directly}"
fi
export PID32

# mixed and mixed_2d: the sizes 2^a * 3^b * 5^c (src/ffts_mixed.c), in 2-D with a >= 3. b22d839 takes Bluestein's algorithm for
# them, so the harnesses of the references are linked with scaffold/mixed_model.c, a model of this method in scalar C
# that takes the power-of-two transforms of b22d839 (hlr). r1d_even and r2d_even: the real transforms of the even sizes
# that are no power of two, which b22d839 does not have: there the harnesses have those of scaffold/real_model.c
KIND_OLDC="c1d c1d_small bluestein c2d c3d"                # the complex kinds out of place that b22d839 has as they are
KIND_OOPC="$KIND_OLDC mixed mixed_2d"                      # the complex kinds out of place
KIND_R1="r1d r1d_even"                                     # real 1-D out of place
KIND_R2="r2d r2d_even"                                     # real 2-D
KIND_NEW="mixed mixed_2d r1d_even r2d_even"                # those of sizes for which the references need a model
KIND_OOP="$KIND_OOPC $KIND_R1 $KIND_R2"                    # the out-of-place kinds
KIND_NOR2D="$KIND_OOPC $KIND_R1 c1d_ip"                    # real 2-D faults in b22d839 on x86-64 and on ARM32
KIND_STD="$KIND_OOP c1d_ip"
IPKINDC="c1d_small_ip bluestein_ip mixed_ip c2d_ip mixed_2d_ip"    # in place, the complex ones
IPKIND="$IPKINDC r1d_ip r1d_even_ip"
IPPAIR="c1d_small=c1d_small_ip bluestein=bluestein_ip mixed=mixed_ip r1d=r1d_ip r1d_even=r1d_even_ip c2d=c2d_ip mixed_2d=mixed_2d_ip"
KIND_ALL="$KIND_STD $IPKIND"
KIND_GATED="$KIND_OOP $IPKIND"                             # every kind but the unsupported in-place pow2 N >= 32
KIND_A32="$KIND_NOR2D $IPKIND"
FL32V4="-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard -marm"
# the objects of ARM32 config A that may differ from b22d839's (R): the six that inline ffts_aligned_malloc
# (src/ffts_internal.h), ffts_transpose.c, the new ffts_mixed.c, and the assembly objects: src/neon32_static.S in the
# place of src/neon.s and src/neon_static.s
A32_TEXT="ffts.c,ffts_chirp_z.c,ffts_mixed.c,ffts_nd.c,ffts_real.c,ffts_real_nd.c,ffts_transpose.c,ffts_trig.c,neon.s,neon32_static.S,neon_static.s"
A32_OBJ=CMakeFiles/ffts_static.dir/src
# the runs of the ARM32 builds (R, S7) with the buffers 4 and 8 bytes after a 64-byte boundary: every out-of-place kind
# in the full tier, the short ones in the quick tier
OFFK="c1d_small bluestein mixed c2d mixed_2d c3d r1d_even r2d r2d_even"; [ "$FULL" = 0 ] || OFFK=$KIND_OOP
# 32-bit ARM Android (S7), the NDK builds of armeabi-v7a: v7a21 the default configure at API 21, whose C code is Thumb;
# full tier also v7a37 at API 37, v7am in ARM mode (ANDROID_ARM_MODE=arm) and v7ag generic C (-DENABLE_NEON=OFF), both
# at API 21; V7N those with the NEON code. V7K the kinds that are compared with a32
V7N=v7a21; V7B=v7a21; V7K="$KIND_OOPC $KIND_R1"
if [ "$FULL" = 1 ]; then V7N="v7a21 v7a37 v7am"; V7B="$V7N v7ag"; V7K="$V7K $IPKIND"; fi
v7api() { case $1 in v7a37) echo 37 ;; *) echo 21 ;; esac; }
# defects of src/ffts_transpose.c on ARM32 (S8): <name>|<condition of the assembly>, in the place of the one that asks
# for multiples of 8 in both sizes
A32_COND='    if (!(w % 8) && !(h % 8)) {'
A32_TRANS='any|    if (1) {
width|    if (!(w % 8)) {
height|    if (!(h % 8)) {'
# the sanitizer build (S6, S8) and its controls: <name>|<source>|<line>|<replacement>, exact lines of a copy of the work
# tree, each of which must occur once. leak: ffts_free tells shared real plans by their sizes, which the constructor
# changes; overread: the real table generator reads past the end of its table; nullplan: the complex constructor returns
# a plan although the plan of one dimension is missing; places: the sizes 2^a * 3^b * 5^c with fewer than four transforms
# in the first step have no place for the others; pad: the copy of three transforms of 10 points is too large for its array
MEM_FLAGS="-g -O1 -fsanitize=address -fno-omit-frame-pointer -include $HERE/e2e/portable.h"
MEM_FLAGS_SSE=${MEM_FLAGS%% -include*}
MEM_PLANTS='leak|ffts_real_nd.c|                if (p->plans[i] == p->plans[j]) {|                if (p->Ns[i] == p->Ns[j]) {
overread|ffts_trig.c|    for (i = 0; i < log_2 - 1; i++) {|    for (i = 0; i <= log_2; i++) {
nullplan|ffts_nd.c|            if (!p->plans[i]) {|            if (!p->plans) {
places|ffts_mixed.c|    p->is = (ptrdiff_t*) malloc(places * sizeof(*p->is));|    p->is = (ptrdiff_t*) malloc(S * sizeof(*p->is));
pad|ffts_mixed.c|    float pad[2 * 4 * 10];|    float pad[2 * 4 * 9];'
# the controls of e2e/alloc_fail.c (S8), the same way: unchecked, unchecked_z, unchecked_m: a missing block is used; lost:
# a block is left when its neighbour is missing; lost_m: one is never freed. The replacement of the last two is nothing
ALLOC_PLANTS='unchecked|ffts.c|            if (!w0 !! !w1 !! !w2) {|            if (!w0 !! !w1) {
unchecked_z|ffts_chirp_z.c|    if (!p->buf)|    if (!p->B)
unchecked_m|ffts_mixed.c|    if (!p->is)|    if (!p->ws)
lost|ffts.c|                ffts_aligned_free(w2);|
lost_m|ffts_mixed.c|        free(p->is);|        ;'
ALLOC_WRAP="-Wl,--wrap=malloc,--wrap=calloc,--wrap=aligned_alloc,--wrap=memalign,--wrap=posix_memalign,--wrap=free"
# the floating-point flags that CMakeLists.txt refuses on AArch64 and on 32-bit ARM Android
GUARDS="-ffast-math -Ofast -fno-signed-zeros -funsafe-math-optimizations -ffp-contract=fast -ffp-contract=on"
# the sha256 of the three kernel sources that tools/neon64/regen.sh writes from tools/upstream/neon_static.s (S1); x is
# the fused form, whose twiddle products use fmla and fmls
REGEN_SHA="c6d7cb1f2b44537cab18d5cd41435e3e29340ebe8c96b59bb6606a59e5919ce6  neon64_static_e.S
a9ca4c59909464d4c48e018339a30369dd706090edb2ad7b42a2d437feae2d52  neon64_static_o.S
e54ad7e653ca2407a2a6a4253ce040865b31aa16436de5d947cb572bbfaf97f6  neon64_static_x.S"
# the plain form of the x kernels (gen_x48.py --form plain, regen.sh --plain: the A32 operations, each product rounded):
# the sha256 of its source, which the gate generates in its work directory and never commits; it is the committed x
# source of the release v0.13.0, but for the comment that names the A32 source
PLAIN_SHA=70bc8254f2acbc1d942f08817f6a8feb1da3d749b3f4cac767839dd24db27e88
# the sha256 of the 1:1 form of the x kernels (gen_x48.py --one-to-one: the plain form in the A32 order, with the spills
# of x8 and x8_t), the base of some fixtures and plants of S8; it is the x kernel source of the releases v0.10.0 to
# v0.12.0, but for that comment
ONE_SHA=acc0c108473e8e6cfe6cd039ce37bd1fd8ea22bf9279e9dbfcab4cf2d83d06d8
# the fused operations of the library under test (S2): FUSED_FN fmla and as many fmls in each function of the x object,
# FUSED_OPS in all; FUSED_REAL in the object of src/ffts_real.c, with 4 for a group of pairs in the forward transform and 2
# in the inverse one. Its loops of two groups have the fused operations in the second part of an iteration, which is in two
# pieces of the loop, the middle and the last one, so 2 * 2 groups each: 16 forward, 16 forward for split input and 8
# inverse, together 40. The pairs that are left have a group of four, one of two and a single pair in each direction:
# 3 * (4 + 2) = 18. Each loop is there once, because the loops are inlined into both callers with
# one direction, the same number with GCC and with the NDK's clang; none in any other object but those of
# src/ffts_small.c and src/ffts_mixed.c. FUSED_SMALL is in the former, in each direction: for 32 points 2 for each of the
# 2 * 3 twiddle products and 8 in the butterfly of 8, together 20; for 64 points 2 for each of 7 products and 8 in the
# butterfly of step 1, whose loop over the two halves stays a loop, and 2 * 8 in step 2, whose loop both compilers unroll,
# together 38. FUSED_SMALL_64 are the other numbers for 64 points that a compiler could make of these two loops, for GCC 14
# (RT). FUSED_FOUR of them are those of four columns at a time, in each direction and with the loops over the n and the k
# kept, as the source tells every compiler: for 32 points 2 for each of 3 products in step 1 and 8 in step 2, together 14,
# for 64 points 8 + 2 * 7 and 8, together 30. The object of src/ffts_mixed.c has
#   FUSED_PASS, the passes: 10 in a pass of 3 (2 in each of 2 twiddle products, 6 in the butterfly) and 20 in a pass of 5
#   (2 in each of 4 products, 12 in the butterfly), each in place and from one buffer to another, and each of these in
#   four forms, one for each kind of loads and stores: 2 * 4 * (10 + 20), with both compilers;
#   the first step for a < 2, with the butterflies of all its outputs: 6 for 3 points, 12 for 5, 4 + 2 * 6 for 6, 8 + 6 * 6
#   for 9 and 8 + 2 * 12 for 10, together FUSED_FIRST = 110, once for a single transform and once for four at a time. A
#   compiler may keep a loop and has fewer then. In the second form both keep the one over the 2 outputs of 5 points (12
#   less), and GCC also the one over the 3 outputs of 3 points (2 * 6 and the 4 of one output's twiddles less).
# FUSED_OBJ as lib.sh fused_in prints them, FUSED_LIB in one library, both with GCC 13 (g) and the NDK's clang (c)
FUSED_FN="x4_f:2 x4_i:2 x8_f:6 x8_i:6 x8_t_f:6 x8_t_i:6"
FUSED_OPS=56
FUSED_REAL=58
FUSED_FOUR=$((2 * (14 + 30)))
FUSED_SMALL=$((2 * (20 + 38) + FUSED_FOUR))
FUSED_SMALL_64="30 38 52 60"
FUSED_PASS=240
FUSED_FIRST=110
declare -A FUSED_MIXED=([g]=$((FUSED_PASS + 2 * FUSED_FIRST - 12 - 16)) [c]=$((FUSED_PASS + 2 * FUSED_FIRST - 12)))
declare -A FUSED_OBJ FUSED_LIB
for c in g c; do
    FUSED_OBJ[$c]="ffts_mixed.c.o:${FUSED_MIXED[$c]} ffts_real.c.o:$FUSED_REAL ffts_small.c.o:$FUSED_SMALL neon64_static_x.S.o:$FUSED_OPS"
    FUSED_LIB[$c]=$((FUSED_MIXED[$c] + FUSED_REAL + FUSED_SMALL + FUSED_OPS))
done
# the fused operations of the model in its objects of src/ffts_real.c, src/ffts_mixed.c and src/ffts_small.c each: the fmaf
# of patches/model.patch, of scaffold/mixed_model.c and of scaffold/small_model.c, which GCC compiles into one scalar
# fmadd of a function of its own;
# and what lib.sh real_loop_c must say about the model and the plain library, whose real loops are plain C (S2):
# "<build>|<tree>|<fused operations> <vector ones> <lines of the source that name the AdvSIMD loop>"
FUSED_MODEL=1
REAL_LOOP_C="nmodel|model|$FUSED_MODEL 0 0
nplain|plain|0 0 0"
# the inline assembly of the library under test (S2, elf/inline_asm.py), "<source>:<asm statements>:<fmla and fmls>" of
# every source of libffts.a that has any; src/ffts_real.c has one for each of the four kinds of loops and groups in each
# direction and one for split input
ASM_STMTS="ffts_real.c:9:$FUSED_REAL ffts_transpose.c:1:0"
# the .text of the three kernel objects and of the plain x kernels (px): size in bytes and sha256 of "objcopy -O binary
# -j .text" of the source assembled by aarch64-linux-gnu-gcc -c without branch protection
TEXT_SHA="5720 51d31f3780ca2deb2ada822029c3b90690976535d517a6a22bfb59b39670a59d e
5760 dacd3c61c3c2f28b12470c6ce200c58a3f010fc6cb2110d42dca0f5569f3b39c o
1716 1afeee2b865f505370b39c9351acba7c64b3cde5459110b89fa4a7b83346db91 x
1940 42633fb02c9e92f889430429dc8121f709ee4eb93e956074f1ff78a1fad6f7c2 px"
# the oracle's C model of the kernels, with its licence header (S0)
REF_SHA="ff6390f60e73bc1c5eaad0be1f47726a7b2bf1ea3371011bef780a95e3dbb960  ref.c
a92300e8c41f8182b3081996697ea33ef79311ae6df2e4b2e6cfd400fd7d1f37  ref.h"
# the per-pass oracle (S3): the golden files and their records per kind (e o x4 x8 x8_t) and transforms
declare -A S3_GOLDEN=([small]=golden_n32-1024.g1v [big]=golden_big.g1v [huge]=golden_huge.g1v)
declare -A S3_PIN=([small]="6 6 114 96 12 12" [big]="12 12 7284 7248 24 24" [huge]="2 2 21846 21840 4 4")
S3_FILES="small big"; [ "$FULL" = 0 ] || S3_FILES="small big huge"
S3_KINDS="e o x4 x8 x8_t"
S3_ALL="e=port,o=port,x4=port,x8=port,x8t=port"
# the references of the committed kernels (S3): the same golden files recorded again by oracle/g1_rerec.c with the fused
# C model of the x kernels, oracle/ref.c built with -DREF_FUSED, into g/model: the ARM32 kernels are not fused, so their
# output is no reference for the committed x kernels. The records per kind and the transforms are those of S3_PIN
MODEL_REFS="8e64150e38cbbd1983f10352715ceda04a8741459714fae952307d26ab77c451  golden_n32-1024.g1v
2ecf9a3fa8265ff93ebae3f1a65b0194eab87b97169c03a31d7866845b0cce77  golden_big.g1v
a2b02a3b1065be2557562c4bffdf0b62da28270338c1243b91b42ad91cacf2a4  golden_huge.g1v"
# the union harnesses (S4): source (kernels/<name>.c), ARM32 writer arguments (the sizes: full tier N, n = 2^5...2^18 as
# the harnesses' defaults, quick tier N, n <= 2^13), and the base offsets of the checkers. The x harness runs twice on
# its dump: with the plain x kernels, and built with -DREF_FUSED with the committed ones
S4_HARN="o e x"
declare -A S4_SRC=([o]=xh_o [e]=xh_e [x]=xh_x48)
if [ "$FULL" = 1 ]; then declare -A S4_ARGS=([o]=17 [e]=18 [x]="17 18 64")
else declare -A S4_ARGS=([o]=13 [e]=13 [x]="13 13 64"); fi
S4_OFFS="64 16 4"
# the S8 controls of S4 run on small dumps of their own: these writer arguments
declare -A S4_CARGS=([o]=7 [e]=8 [x]="6 6 4")
# S5 runs the union harnesses' special-value mode on the S4 dump at base offset 64 B only: the floating-point results
# do not depend on the address, and S4 already replays the special-value patterns under FZ|DN at 64, 16 and 4 B
S5_OFF=64
# the checks of the special-value mode (S5): name, FPCR as the harness reports it
S5_CHECKS="fzdn:03000000 dn0:00000000 rm:00800000"
# the mutants of S8 (mutants/mutants.txt; quick tier: the subset marked quick). Every mutant runs on the same data in
# every tier, so its pinned verdicts (mutants/verdicts.txt) hold in each: the union harnesses on dumps of their own
# (writer arguments M_ARGS: N, n <= 2^13, x4 with 16 repetitions) at base offset 64 B, the oracle on golden_n32-1024 and
# golden_big. The mutated kernel source's kinds are the oracle's port provider (M_KINDS), every other kind is ref. The
# mutants of the x kernels are edits of the plain x source, judged by the checks of the plain form.
declare -A M_ARGS=([o]=13 [e]=13 [x]="13 13 16")
declare -A M_KINDS=([o]=o=port [e]=e=port [x]=x4=port,x8=port,x8t=port)
MTIER=quick; [ "$FULL" = 0 ] || MTIER=full
MUTPY=(python3 -I -B "$HERE/mutants/mutants.py")
MTAB=$HERE/mutants/mutants.txt
MVER=$HERE/mutants/verdicts.txt
# the mutants of the committed, fused x kernels: the same driver, stages and data with the committed x source as the
# kernel source, the fused model as the C model and MODEL_REFS as the golden files
FTAB=$HERE/mutants/fused.txt
FVER=$HERE/mutants/fused_verdicts.txt
# the plan fields each leaf kernel loads (S2), and their byte offsets as pinned for the AArch64 plan
PLAN_E="offsets eo_ws ee_ws i0 i1 N"; PLAN_E_OFFS="0 24 32 56 64 80"
PLAN_O="offsets oe_ws ee_ws i0 i1 N"; PLAN_O_OFFS="0 16 32 56 64 80"
# planted defects of the kernel scans (S8), one line each: <name>|<build: plain or bti>|<function>|<operation: insert,
# subst (<from>=><to>), delete or head (replaces the ffts_a64_func line)>|<argument; ';' separates lines>|<the
# violation the scan must report>
KPLANT_EO="fused|plain|neon_static_e_f|subst|fmul v10.4s, v2.4s, v17.4s=>fmla v10.4s, v2.4s, v17.4s|fused op
fpcr|plain|neon_static_e_f|insert|mrs x9, fpcr|system register access
x18|plain|neon_static_e_f|insert|mov x18, x1|x18 used
restore|plain|neon_static_e_f|delete|ldp d14, d15, [sp, #48]|without save/restore: [14, 15]
sp|plain|neon_static_e_f|subst|[sp, #-64]!=>[sp, #-80]!|SP adjustment other than -64/+64
field|plain|neon_static_e_f|subst|[x0, #PLAN_EO_WS]=>[x0, #PLAN_OE_WS]|plan fields loaded
ldp|plain|neon_static_e_f|insert|ldp x9, x10, [x0, #16]|plan fields loaded
copy|plain|neon_static_e_f|insert|mov x9, x0|plan pointer x0 used outside a memory operand
wide|plain|neon_static_e_f|insert|fadd v0.2d, v0.2d, v0.2d|FP instructions on an arrangement other than .2s or .4s
element|plain|neon_static_e_f|insert|fmul v0.2s, v1.2s, v2.s[1]|scalar or by-element
permute|plain|neon_static_e_f|subst|dup v16.2d, v16.d[0]=>dup v16.4s, v16.s[0]|permutes other than trn1, trn2, zip1, zip2
arrangement|plain|neon_static_e_f|insert|eor v0.16b, v0.16b, v0.16b|vector operands other than .2s or .4s
inner_bti|bti|neon_static_e_f|insert|hint #34|bti outside the function entry
pad|bti|neon_static_e_f|head|.global neon_static_e_f;.hidden neon_static_e_f;.type neon_static_e_f, %function;neon_static_e_f:|no bti c landing pad
hidden|bti|neon_static_e_f|head|.global neon_static_e_f;.type neon_static_e_f, %function;neon_static_e_f:;hint #34|not a FUNC GLOBAL HIDDEN"
KPLANT_X="fused|plain|neon_static_x4_f|subst|fmul v0.4s, v21.4s, v3.4s=>fmla v0.4s, v21.4s, v3.4s|S1 fused op
fpcr|plain|neon_static_x4_f|insert|msr fpcr, xzr|S2 system register access
x18|plain|neon_static_x4_f|insert|mov x18, x0|S3 x18 operand
frame|plain|neon_static_x4_f|insert|sub sp, sp, #16|S3 sp operand
gpr|plain|neon_static_x4_f|insert|mov x9, x0|GPRs written outside x0-x8, x12
image|plain|neon_static_x4_f|insert|fadd v24.4s, v0.4s, v0.4s|neon_static_x4_f: V registers outside v0-v7/v16-v23: [24]
callee_saved|plain|neon_static_x8_f|insert|fadd v8.4s, v0.4s, v0.4s|neon_static_x8_f: V registers outside v0-v7/v16-v31: [8]
arrangement|plain|neon_static_x4_f|insert|fadd v0.2s, v0.2s, v0.2s|neon_static_x4_f: arrangements
inner_bti|bti|neon_static_x4_f|insert|hint #34|mnemonic outside the allowed set: neon_static_x4_f+0x0 bti c
pad|bti|neon_static_x4_f|head|.global neon_static_x4_f;.hidden neon_static_x4_f;.type neon_static_x4_f, %function;neon_static_x4_f:|no bti c landing pad
hidden|bti|neon_static_x4_f|head|.global neon_static_x4_f;.type neon_static_x4_f, %function;neon_static_x4_f:;hint #34|neon_static_x4_f: not a FUNC GLOBAL HIDDEN"
# planted defects of the inline assembly of src/ffts_real.c (S8), one line each: <name>|<what elf/inline_asm.py must
# print>{|<line>|<replacement>}..., exact lines of a copy of the source, each of which must occur once. v8: the loop of
# two groups keeps one of its values in v8, otherwise right, so no result changes and only the caller's v8 is lost;
# v8_declared: v8 written and in the clobber list; clobbers: v0-v7 not in it; reverse: v28, which has the lanes for tbl in
# one loop, not in it; input: the pointer of c an input operand; stale: v16 used without its load; skip: a register read
# behind the loop that only the loop has written; vocabulary: another instruction with the same result; loop: no branch
# back, so one iteration only; cbz: no branch around the loop, so one iteration becomes many; single: v8
# in the load of the single pair, which has instructions of its own; lost: the two statements of the single pair missing,
# which only the pinned number of statements shows. null: no change
ASM_PLANTS='null|0 finding(s)
v8|: v8 is written|    SECOND("fmul  v6.4s, v4.4s, v31.4s")                      /* hs1 = sr1*h */ \|    SECOND("fmul  v8.4s, v4.4s, v31.4s") \|    SECOND("fadd  v16.4s, v6.4s, v18.4s")                     /* or1 = hs1 + p1 */ \|    SECOND("fadd  v16.4s, v8.4s, v18.4s") \|    SECOND("fsub  v6.4s, v6.4s, v18.4s")                      /* ur1 = hs1 - p1 */ \|    SECOND("fsub  v6.4s, v8.4s, v18.4s") \
v8_declared|: v8 is written|    SECOND("fmul  v6.4s, v4.4s, v31.4s")                      /* hs1 = sr1*h */ \|    SECOND("fmul  v8.4s, v4.4s, v31.4s") \|    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"|    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v8"
clobbers|: v0 is written and not in the clobber list|    "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \|    "memory", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
reverse|: v28 is written and not in the clobber list|    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"|    "v24", "v25", "v26", "v27", "v29", "v30", "v31"
memory|: "memory" is not in the clobber list|    "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \|    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
input|: %[xc] is written and its constraint is "r", not "+r"|        : [xb] "+r" (xb), [xc] "+r" (xc), [pt] "+r" (pt), [po] "+r" (po), [pm] "+r" (pm), [n] "+r" (n) \|        : [xb] "+r" (xb), [pt] "+r" (pt), [po] "+r" (po), [pm] "+r" (pm), [n] "+r" (n) \|        : \|        : [xc] "r" (xc) \
x18|: x18 is written|    FIRST("ldp   q5, q30, [%[xc], #-32]")                     /* fr, fi */ \|    FIRST("sub   x18, %[xc], #32") FIRST("ldp   q5, q30, [x18]") \
sp|: sp is written|    FIRST("ldp   q5, q30, [%[xc], #-32]")                     /* fr, fi */ \|    FIRST("ldp   q5, q30, [%[xc], #-32]") FIRST("sub   sp, sp, #32") \
stale|: v16 is read before the statement writes it|    FIRST("ldp   q16, q17, [%[pt]]")                          /* tr0, ti0 */ \|    "" \
skip|: v6 is read before the statement writes it if the loop is left out|        "2:\n\t" \|        "2:\n\t" "mov   v6.16b, v6.16b\n\t" \
vocabulary|: outside the vocabulary: movi v7.4s, #63, lsl #24|#define FFTS_REAL_INIT_FWD "fmov  v7.4s, #0.5\n\t"|#define FFTS_REAL_INIT_FWD "movi  v7.4s, #63, lsl #24\n\t"
loop|: not one loop: label 1 in 1 place(s), cbnz in 0, cbz in 0, label 2 in 0|        "cbnz  %[n], 1b\n\t" \|        "" \
cbz|: not one loop: label 1 in 1 place(s), cbnz in 1, cbz in 0, label 2 in 1|        "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t"                     /* there is none */ \|        "sub   %[n], %[n], #1\n\t" \
single|: v8 is written|#define FFTS_REAL_LD_1(RE, IM) "ldp   s" RE ", s" IM ", "|#define FFTS_REAL_LD_1(RE, IM) "ldp   s8, s" IM ", "
lost|inline_asm: 7 statements, |        FFTS_REAL_RUN(1, 1);|        ;'
# the preconditions that the final-state mode of check_x48.py must print in its EQUIVALENT line (S1, S8)
XFS_PRE="x4: ws[0,32) disjoint from data[0,128); x8, x8_t: n >= 32 and n = 0 mod 32, the eight rows data + k*n + [0,n) (k = 0..7) pairwise disjoint, ws[0,3n) disjoint from data[0,8n)"
# the fixtures and plants of that mode (S8), each derived from the plain x source or from the 1:1 form (ONE_SHA) by
# tests/gate/xfs/variants.py, one line each: <name>|<EQUIVALENT (a fixture), or a finding of the whole-function walk at
# n = 32>|<a finding of the induction step, or ->. The third field of a fixture is the verdict of the trace mode, proven
# or refused; the third field "trace" of a plant (the hidden instructions) says that the trace mode must report the same
# finding. Every variant must assemble.
XFS_CASES="one_to_one|EQUIVALENT|proven
one_to_one_reorder|EQUIVALENT|refused
reorder|EQUIVALENT|refused
stale|neon_static_x8_f (n = 32): 4 output word(s) end with a different value; first data + 32: |neon_static_x8_f (iteration j): 4 output word(s) end with a different value; first data + n + 32*j:
wrong_pair|neon_static_x8_t_f (n = 32): 4 output word(s) end with a different value; first data + 32: |neon_static_x8_t_f (iteration j): 4 output word(s) end with a different value; first data + n + 32*j:
early_reload|neon_static_x8_f (n = 32): 16 output word(s) end with a different value; first data + 96: |neon_static_x8_f (iteration j): 16 output word(s) end with a different value; first data + 3*n + 32*j:
lost|neon_static_x8_t_f (n = 32): 8 output word(s) written by the A32 source are not written by the A64 code|neon_static_x8_t_f (iteration j): 8 output word(s) written by the A32 source are not written by the A64 code
swap_fsub|neon_static_x8_t_i (n = 32): 4 output word(s) end with a different value|neon_static_x8_t_i (iteration j): 4 output word(s) end with a different value
swap_fadd|neon_static_x8_i (n = 32): 4 output word(s) end with a different value|neon_static_x8_i (iteration j): 4 output word(s) end with a different value
fadd_fsub|neon_static_x8_f (n = 32): 4 output word(s) end with a different value|neon_static_x8_f (iteration j): 4 output word(s) end with a different value
outside|neon_static_x8_f (n = 32): A64: 8 write(s) outside the output rows|neon_static_x8_f (induction): A64: 8 store(s) outside the chunks of iteration j: aliasing cannot be decided
alias|neon_static_x8_f (n = 32): 16 output word(s) end with a different value|neon_static_x8_f (iteration j): 16 output word(s) end with a different value
undecided|neon_static_x8_i (n = 32): A64: 8 load(s) outside data[0,256) and ws[0,96) at n = 32: aliasing cannot be decided|neon_static_x8_i (induction): A64: 8 load(s) outside the chunks of iteration j: aliasing cannot be decided
x4_swap|neon_static_x4_i: 16 output word(s) end with a different value|-
hide_if0|neon_static_x8_f: directive inside the function (only alignment directives are allowed): .if 0|trace
hide_inst|neon_static_x8_f: directive inside the function (only alignment directives are allowed): .inst 0x4eb2d661|trace
hide_ifdef|preprocessor line (only #include \"neon64_asm.h\" is allowed): #ifdef __aarch64__|trace
hide_macro|statement outside the functions (only .arch armv8-a and .text are allowed): .macro fadd a, b, c|trace"
# the preconditions that tools/neon64/check_eo.py, the final-state checker of the e and o kernels, must print in its
# EQUIVALENT line (S1, S8)
EOFS_PRE="N = 16*(i0 + 1 + 2*i1), i0 >= 1; the N/8 output blocks out + 4*offsets[k] + [0,64) (k < N/8) pairwise disjoint; in[0,8N), the plan, offsets[0,N/8) and the leaf constants ee_ws[0,16), eo_ws[0,16), oe_ws[0,16) disjoint from every output block; the stack below the entry SP disjoint from all of them"
# the fixtures and plants of check_eo.py (S8), each derived from the committed e or o source by
# tests/gate/eofs/variants.py, one line each: <name>|<EQUIVALENT (a fixture), or the line naming the plans that refuse
# the plant, or, for hidden instructions, the finding on the text>|<a finding of the first refusing plan, or ->. A
# fixture must also be refused by gen_dsplit.py --check-asm (which checks the two-leaf D-split form only) and assemble.
EOFS_CASES="e_reorder|EQUIVALENT|-
o_reorder|EQUIVALENT|-
e_forms|EQUIVALENT|-
o_forms|EQUIVALENT|-
e_tailfirst|EQUIVALENT|-
o_tailfirst|EQUIVALENT|-
zip_swap|neon_static_e_f: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_e_f (i0 = 2, i1 = 0, N = 48): A64: 4 output word(s) end with a different value
dest_swap|neon_static_o_i: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_o_i (i0 = 2, i1 = 0, N = 48): A64: 64 output word(s) end with a different value
unwidened|neon_static_e_i: refused at 15 of 25 plans: (i0, i1) = (1,2) (1,3) (1,4) (2,2) (2,3) (2,4) (3,2) (3,3) (3,4) (4,2) (4,3) (4,4) (5,2) (5,3) (5,4)|neon_static_e_i (i0 = 1, i1 = 2, N = 96): A64: 80 output word(s) end with a different value
nodup|neon_static_e_f: refused at 15 of 25 plans: (i0, i1) = (1,2) (1,3) (1,4) (2,2) (2,3) (2,4) (3,2) (3,3) (3,4) (4,2) (4,3) (4,4) (5,2) (5,3) (5,4)|neon_static_e_f (i0 = 1, i1 = 2, N = 96): A64: 16 output word(s) end with a different value
dup32|neon_static_o_i: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_o_i (i0 = 2, i1 = 0, N = 48): A64: 16 output word(s) end with a different value
tail_lanes|neon_static_o_f: refused at 10 of 25 plans: (i0, i1) = (1,1) (1,3) (2,1) (2,3) (3,1) (3,3) (4,1) (4,3) (5,1) (5,3)|neon_static_o_f (i0 = 1, i1 = 1, N = 64): A64: 8 output word(s) end with a different value
noexit|neon_static_e_i: refused at 10 of 25 plans: (i0, i1) = (1,2) (1,4) (2,2) (2,4) (3,2) (3,4) (4,2) (4,4) (5,2) (5,4)|neon_static_e_i (i0 = 1, i1 = 2, N = 96): A64: 4 load(s) outside in[0,8N): aliasing cannot be decided
swap_fsub|neon_static_e_f: refused at 15 of 25 plans: (i0, i1) = (1,0) (1,1) (1,2) (1,3) (1,4) (3,0) (3,1) (3,2) (3,3) (3,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_e_f (i0 = 1, i1 = 0, N = 32): A64: 16 output word(s) end with a different value
swap_fadd|neon_static_o_i: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_o_i (i0 = 2, i1 = 0, N = 48): A64: 16 output word(s) end with a different value
lost|neon_static_e_i: refused at 15 of 25 plans: (i0, i1) = (1,2) (1,3) (1,4) (2,2) (2,3) (2,4) (3,2) (3,3) (3,4) (4,2) (4,3) (4,4) (5,2) (5,3) (5,4)|neon_static_e_i (i0 = 1, i1 = 2, N = 96): A64: 8 output word(s) written by the A32 source are not written by the A64 code
outside|neon_static_o_f: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_o_f (i0 = 2, i1 = 0, N = 48): A64: 8 write(s) outside the output blocks (outside the 64-byte block of offsets[3])
d8|neon_static_e_f: refused at 25 of 25 plans: (i0, i1) = all|neon_static_e_f (i0 = 1, i1 = 0, N = 32): A64: the low half of v8 (d8) is not preserved
field|neon_static_o_f: refused at 25 of 25 plans: (i0, i1) = all|neon_static_o_f (i0 = 1, i1 = 0, N = 32): A64: 16 output word(s) end with a different value
undecided|neon_static_e_f: refused at 20 of 25 plans: (i0, i1) = (2,0) (2,1) (2,2) (2,3) (2,4) (3,0) (3,1) (3,2) (3,3) (3,4) (4,0) (4,1) (4,2) (4,3) (4,4) (5,0) (5,1) (5,2) (5,3) (5,4)|neon_static_e_f (i0 = 2, i1 = 0, N = 48): A64: 8 load(s) at an address that no region of the preconditions places: aliasing cannot be decided
hide_inst|neon_static_o_i: directive inside the function (only alignment directives are allowed): .inst 0x4ebed400|-
hide_ifdef|preprocessor line (only #include \"neon64_asm.h\" is allowed): #ifdef __aarch64__|-
hide_macro|statement outside the functions (only .arch armv8-a, .text and .equ PLAN_X are allowed): .macro fadd a, b, c|-"
# text_ok <object> <e|o|x|px>: the object's .text has that kernel's pinned size and sha256 (TEXT_SHA); prints
# "<size> B, sha256 <first 16 digits>"
text_ok() {
    local want got
    want=$(awk -v k="$2" '$3 == k { print $1, $2 }' <<< "$TEXT_SHA")
    got=$(ktext "$1" "$1.text")
    echo "${got% *} B, sha256 $(cut -c1-16 <<< "${got#* }")"
    [ -n "$want" ] && [ "$got" = "$want" ]
}
# scan_eo <object> <e|o> <log>: tools/neon64/static_check_eo.py of the work tree on a leaf-kernel object, with the
# plan fields of the kernel (PLAN_E, PLAN_O), the plan offsets of $WORK/s2/plan_offsets.txt, the four-leaf rule, the
# 64-byte frame and the ELF checks; returns its status
scan_eo() {
    local fields
    case $2 in e) fields=$PLAN_E ;; *) fields=$PLAN_O ;; esac
    aarch64-linux-gnu-objdump -d --no-show-raw-insn "$1" > "$3.dis" 2>&1 || return 1
    python3 -I -B "$WORK/src/b/tools/neon64/static_check_eo.py" "$3.dis" "$WORK/s2/plan_offsets.txt" \
        "expect=${fields// /,}" fourleaf sp=64 "obj=$1" > "$3" 2>&1
}
# scan_x <object> <log> <fused|plain>: tools/neon64/static_check_x48.py of the work tree on an x-kernel object, with the
# rules of that form; returns its status
scan_x() { python3 -I -B "$WORK/src/b/tools/neon64/static_check_x48.py" --form "$3" "$1" > "$2" 2>&1; }
# the S1 kernels: the committed kernel sources src/neon64_static_{e,o,x}.S, in the copy of the work tree
KSRC=$WORK/src/b/src
# upstream's assembly sources, which the generators and checkers of tools/ read; A32SRC, that of the static kernels
UPSTREAM=$WORK/src/b/tools/upstream
A32SRC=$UPSTREAM/neon_static.s
# the plain x source, which the gate generates before the builds (PLAIN_SHA)
PXS=$WORK/s1/plain/neon64_static_x.S
# kern_cmp <dir>: <dir>/neon64_static_{e,o,x}.S against the sources that S1 regenerated, byte for byte (cmp); prints
# the number of identical sources, then "; <e|o|x> differs at <first difference>" or "; <e|o|x> missing" for each other
kern_cmp() {
    local k n=0 d="" a b
    for k in e o x; do
        a=$1/neon64_static_$k.S; b=$WORK/s1/gen/neon64_static_$k.S
        if cmp -s "$a" "$b"; then n=$((n + 1))
        elif [ -f "$a" ] && [ -f "$b" ]; then
            d="$d; $k differs at $(cmp "$a" "$b" 2>&1 | sed -nE 's/.* differ: (.*)/\1/p; s/^cmp: EOF on .* after (.*)/EOF after \1/p' || true)"
        else d="$d; $k missing"; fi
    done
    echo "$n$d"
}
# kcheck <kernel source> <e|o|x> <log>: the symbolic checker of the work tree's tools/neon64 on that committed source
# (check_eo.py for e and o, under exactly the preconditions EOFS_PRE; fcheck fused for x) against A32SRC, with the
# include directory src/ of the work tree, as regen.sh runs it; returns 0 if it exits 0 and its first line reports
# EQUIVALENT
kcheck() {
    local st=0
    case $2 in
        x) fcheck fused "$1" "$3" || st=$? ;;
        *) eocheck "$1" "$2" "$3" || st=$? ;;
    esac
    [ "$st" = 0 ] && head -n 1 "$3" | grep -qE "^check-asm ${1##*/} .*: EQUIVALENT "
}
# fcheck <fused|plain> <x kernel source> <log>: check_x48.py of the work tree's tools/neon64 in its final-state mode on
# that source (against A32SRC, include directory src/): plain, it must compute what the A32 source computes; fused, the
# fused form of the A32 source, which the checker derives itself. Returns its exit status, or 1 if it exits 0 and its
# first line does not report EQUIVALENT to that form under exactly the preconditions XFS_PRE
fcheck() {
    local s=$WORK/src/b/src st=0 to=""
    [ "$1" = plain ] || to=" to the fused form of the A32 source"
    python3 -I -B "$WORK/src/b/tools/neon64/check_x48.py" --mode final-state --form "$1" --src "$A32SRC" --asm "$2" \
        --include-dir "$s" --cpp gcc > "$3" 2>&1 || st=$?
    if [ "$st" = 0 ] && ! head -n 1 "$3" | grep -qF "check-asm ${2##*/} neon_static_{x4,x8,x8_t}_{f,i}: EQUIVALENT in the final state$to under the preconditions $XFS_PRE ("; then st=1; fi
    return "$st"
}
# plain_sha <file>: its sha256 is PLAIN_SHA; prints its first 16 digits, or "missing" (S1, S8)
plain_sha() {
    local h=missing
    [ ! -f "$1" ] || h=$(sha256sum < "$1" | cut -c1-64)
    echo "${h:0:16}"
    [ "$h" = "$PLAIN_SHA" ]
}
# model_refs <dir>: the files of S3_FILES in <dir> against their pins MODEL_REFS; prints "<n> of <m> files equal their
# pins", returns 0 only if all do (S3, S6, S8)
model_refs() {
    local f n=0 m=0 w
    for f in $S3_FILES; do
        m=$((m + 1)); w=$(awk -v f="${S3_GOLDEN[$f]}" '$2 == f { print $1 }' <<< "$MODEL_REFS")
        if [ -n "$w" ] && [ "$(sha256sum < "$1/${S3_GOLDEN[$f]}" 2> /dev/null | cut -c1-64)" = "$w" ]; then n=$((n + 1)); fi
    done
    echo "$n of $m files equal their pins"
    [ "$n" = "$m" ] && [ "$n" -gt 0 ]
}
# model_diffs <name>.<label>: from the line "SUMMARY fused form" of a checker of the x harness built with -DREF_FUSED: in
# how many configurations of x4, x8 and x8_t the model differs from the ARM32 output in the dump; prints
# "<x4> <x8> <x8_t>" (S4, S8)
model_diffs() {
    sed -nE 's/^SUMMARY fused form: the model differs from ARM32 in x4 ([0-9]+) of [0-9]+, x8 ([0-9]+) of [0-9]+, x8_t ([0-9]+) of [0-9]+ configs$/\1 \2 \3/p' \
        "$WORK/res/s4/$1.txt" 2> /dev/null || true
}
# sym_bad <file> <SYM|SMALL> [<identity>...]: of these identities, by default all, those with a violation in a run of
# e2e/symmetry.c ($WORK/res/x/<name>.txt), as " <name>=<n>" each, "" if there is none, or "incomplete" unless the run
# exited 0 with the lines of its nine identities, each with comparisons made, and its END line. SYM: the transforms from
# the size given with -n on, SMALL: those below it (S6, S8)
sym_bad() {
    local f=$1 g=$2 l
    shift 2
    l=" ${*:-$SYM_ALL} "
    if [ "$(cat "${f%.txt}.rc" 2> /dev/null)" = 0 ] && [ "$(tail -n 1 "$f")" = 'END symmetry identities=9' ] &&
       [ "$(grep -cE "^$g [a-z0-9]+ +violations=[0-9]+ of [1-9][0-9]* rms=[0-9.]+\$" "$f")" = 9 ]; then
        awk -v g="$g" -v l="$l" '$1 == g && index(l, " " $2 " ") && $3 != "violations=0" { sub(/.*=/, "", $3); printf " %s=%s", $2, $3 }' "$f"
    else echo incomplete; fi
}
# sym_count <file> <SYM|SMALL> [<identity>...]: the number of comparisons of these identities, 0 for none given
sym_count() {
    local f=$1 g=$2
    shift 2
    awk -v g="$g" -v l=" $* " '$1 == g && index(l, " " $2 " ") { t += $5 } END { print t + 0 }' "$f" 2> /dev/null || echo 0
}
# sym_rms <file>: "<lines within the bound rms <= 1> <the others, <name>:<rms> each, or -> <the largest value within it>"
sym_rms() {
    awk '/^(SYM|SMALL) / { v = substr($6, 5); if (v ~ /^[0-9.]+$/ && v + 0 <= 1) { n++; if (v + 0 > m) m = v + 0 } else o = o "," $1 "." $2 ":" v }
        END { printf "%d %s %.3f\n", n, (o == "" ? "-" : substr(o, 2)), m }' "$1" 2> /dev/null || echo "0 missing 0"
}
# GENX: gen_x48.py of the work tree's tools/neon64 on A32SRC, include directory src/ (S8; add --out)
GENX=(python3 -I -B "$WORK/src/b/tools/neon64/gen_x48.py" --src "$A32SRC" --include-dir "$WORK/src/b/src" --cpp gcc)
# xtrace <x kernel source> <log> <kernels>: check_x48.py of the work tree's tools/neon64 in its trace mode (the A32
# order of the word accesses) on these kernels of that source; returns its exit status
xtrace() {
    local s=$WORK/src/b/src
    python3 -I -B "$WORK/src/b/tools/neon64/check_x48.py" --mode trace --kernels "$3" --src "$A32SRC" --asm "$1" \
        --include-dir "$s" --cpp gcc > "$2" 2>&1
}
# xcheck <x kernel source> <log>: the symbolic checks of a plain x source: the final-state mode on the six functions
# (fcheck) and, if it passes, the trace mode on x4, which keeps the A32 access order (its report in <log>.x4, copied to
# <log> if it refuses x4); returns the exit status of the last check run
xcheck() {
    local st=0
    fcheck plain "$1" "$2" || return $?
    xtrace "$1" "$2.x4" x4 || { st=$?; cp "$2.x4" "$2"; }
    return "$st"
}
# eocheck <e or o kernel source> <e|o> <log>: tools/neon64/check_eo.py of the work tree on that source
# (against A32SRC, include directory src/); returns its exit status, or 1 if it exits 0 and its first line does not
# report EQUIVALENT under exactly the preconditions EOFS_PRE
eocheck() {
    local s=$WORK/src/b/src st=0
    python3 -I -B "$WORK/src/b/tools/neon64/check_eo.py" --src "$A32SRC" --func "$2" --asm "$1" \
        --include-dir "$s" --cpp gcc > "$3" 2>&1 || st=$?
    if [ "$st" = 0 ] && ! head -n 1 "$3" | grep -qF "check-asm ${1##*/} neon_static_$2_{f,i}: EQUIVALENT in the final state under the preconditions $EOFS_PRE ("; then st=1; fi
    return "$st"
}
# neon_cfg <build>: "<value of ENABLE_NEON in its CMakeCache.txt, or -> <number of its ffts_static and ffts_shared
# flags.make that define HAVE_NEON>"
neon_cfg() {
    local v
    v=$(sed -n 's/^ENABLE_NEON:[A-Z]*=//p' "$WORK/b/$1/CMakeCache.txt" 2> /dev/null || true)
    echo "${v:--} $(grep -l -- '-DHAVE_NEON' "$WORK/b/$1"/CMakeFiles/ffts_{static,shared}.dir/flags.make 2> /dev/null | wc -l)"
}
# neon_off <build>: its configure left ENABLE_NEON OFF and HAVE_NEON undefined (the default outside AArch64 Linux and
# Android); prints what it found and returns 0 or 1
neon_off() {
    local v h
    read -r v h <<< "$(neon_cfg "$1")"
    echo "ENABLE_NEON $v, -DHAVE_NEON in $h flags.make"
    [ "$v" = OFF ] && [ "$h" = 0 ]
}
# neon_default <build>: the default AArch64 configure built the NEON library: no -DENABLE_NEON among its CMake arguments
# (log/<build>.args), ENABLE_NEON ON in its CMakeCache.txt, HAVE_NEON defined in its flags.make, the default kernel list
# (FFTS_A64_NEON_SOURCES in CMakeCache.txt is NV_DEFAULT) and the three kernel objects compiled from src/ of its source
# tree; prints what it found and returns 0 or 1
neon_default() {
    local c k n=0 a v h
    a=$(grep -c -- '^-DENABLE_NEON[:=]' "$WORK/log/$1.args" 2> /dev/null || true)
    read -r v h <<< "$(neon_cfg "$1")"
    c=$(sed -n 's/^FFTS_A64_NEON_SOURCES:[A-Z]*=//p' "$WORK/b/$1/CMakeCache.txt" 2> /dev/null || true)
    for k in e o x; do
        if [ -f "$WORK/b/$1/CMakeFiles/ffts_static.dir/src/neon64_static_$k.S.o" ]; then n=$((n + 1)); fi
    done
    printf 'ENABLE_NEON %s (%s on the command line), HAVE_NEON in %s flags.make, ' "$v" "$([ "${a:-0}" = 0 ] && echo 'not given' || echo given)" "$h"
    if [ "$c" = "$NV_DEFAULT" ]; then printf 'the default list'
    elif [ -n "$c" ]; then printf 'a list of %s entries, not the default' "$(tr ';' '\n' <<< "$c" | grep -c .)"
    else printf 'no list in CMakeCache.txt'; fi
    echo ", $n of 3 kernel objects compiled from src/"
    [ "${a:-0}" = 0 ] && [ -f "$WORK/log/$1.args" ] && [ "$v" = ON ] && [ "$h" -gt 0 ] && [ "$c" = "$NV_DEFAULT" ] && [ "$n" = 3 ]
}
# upstream_ok <dir>: neon_static.s and neon.s in <dir> are, byte for byte, the files of these names in src/ of b22d839;
# prints "<files that are> <the first digits of the sha256 of neon_static.s>"; returns 0 or 1. The checkers of
# tools/neon64 and derive.py read them, so what they prove is about b22d839's assembly (S1, S8)
upstream_ok() {
    local f n=0
    for f in neon_static.s neon.s; do
        if git -C "$REPO" cat-file blob "$GATE_BASE:src/$f" 2> /dev/null | cmp -s - "$1/$f"; then n=$((n + 1)); fi
    done
    echo "$n $(sha256sum < "$1/neon_static.s" 2> /dev/null | cut -c1-16)"
    [ "$n" = 2 ]
}
# a32_derive <upstream dir> <output file>: the work tree's tools/neon32/derive.py; prints its exit status and message, if
# any, and returns 0 if it wrote the file
a32_derive() {
    local s=0 r
    rm -f "$2"
    r=$(python3 -I -B "$WORK/src/b/tools/neon32/derive.py" "$1" "$2" 2>&1) || s=$?
    echo "derive.py exit $s${r:+, '$(head -n 1 <<< "$r")'}"
    [ "$s" = 0 ] && [ -f "$2" ]
}
# v7a_cfg <build>: "<ENABLE_NEON> <flags.make with HAVE_NEON> <neon32_static.S objects> <objects of other assembly
# sources>" of an armeabi-v7a build, static and shared library
v7a_cfg() {
    local b=$WORK/b/$1
    echo "$(neon_cfg "$1") $(find "$b/CMakeFiles" -name 'neon32_static.S.o' 2> /dev/null | wc -l)" \
        "$(find "$b/CMakeFiles" -name '*.[sS].o' ! -name 'neon32_static.S.o' 2> /dev/null | wc -l)"
}
# v7a_default <build>: the default armeabi-v7a configure built the NEON library: no -DENABLE_NEON among its CMake
# arguments, the probe for 32-bit ARM Android true, ENABLE_NEON ON, HAVE_NEON defined for both libraries,
# src/neon32_static.S in both and no other assembly; prints what it found and returns 0 or 1
v7a_default() {
    local a p c
    a=$(grep -cE -- '^-DENABLE_NEON[:=]' "$WORK/log/$1.args" 2> /dev/null || true)
    p=$(sed -n 's/^FFTS_TARGET_ANDROID_ARM32:INTERNAL=//p' "$WORK/b/$1/CMakeCache.txt" 2> /dev/null || true)
    c=$(v7a_cfg "$1")
    # shellcheck disable=SC2086
    set -- "$1" $c
    echo "ENABLE_NEON $2 ($([ "${a:-0}" = 0 ] && echo 'not given' || echo given)), probe ${p:-0}, HAVE_NEON in $3 flags.make, $4 neon32_static.S and $5 other assembly objects"
    [ "${a:-0}" = 0 ] && [ -f "$WORK/log/$1.args" ] && [ "${p:-0}" = 1 ] && [ "$c" = 'ON 2 2 0' ] && [ -f "$WORK/b/$1/libffts.so" ]
}
# v7a_guards <configure name>: the configures <name>1... (one per flag of GUARDS) and <name>cfg (-ffast-math in the
# release flags) of armeabi-v7a stopped with CMakeLists.txt's error for that flag; prints "<number that did> <exit
# statuses>"; returns 0 if all did
v7a_guards() {
    local g i=0 n=0 c d="" b
    for g in $GUARDS -ffast-math; do
        i=$((i + 1)); b=$1$i; [ $i -le 6 ] || b=${1}cfg
        c=$(cat "$WORK/log/$b.cfgrc" 2> /dev/null || echo missing)
        if [ "$c" = 1 ] && grep -qF "FFTS: '$g' is not supported on 32-bit ARM Android" "$WORK/log/$b.cfg"; then n=$((n + 1)); fi
        d="$d, $g$([ $i -le 6 ] || echo ' (release flags)'): exit $c"
    done
    echo "$n ${d#, }"
    [ $n = 7 ]
}
# tr_ok <name>...: the runs tr_<name> of ab/ab_loops.c, part tr, complete, every transpose equal to its definition and
# no line flagged; prints "<lines without a flag> <a summary per run>"; returns 0 or 1
tr_ok() {
    local b f a n=0 st=0 d=""
    for b in "$@"; do
        f=$WORK/res/x/tr_$b.txt
        a=$(grep -c '^tr .* bad=0 chk=-$' "$f" 2> /dev/null || true); a=${a:-0}
        ab_done "$f" ab_loops > /dev/null && [ "$a" -gt 0 ] && [ "$a" = "$(grep -c ' chk=' "$f")" ] || st=1
        n=$((n + a)); d="$d; $b: $(tail -n 1 "$f" 2> /dev/null | cut -c1-60 || true)$(head -n 1 "${f%.txt}.err" 2> /dev/null | cut -c1-80 || true)"
    done
    echo "$n ${d#; }"
    return $st
}
TC64=$HERE/toolchains/aarch64-gnu.cmake
TC32=$HERE/toolchains/arm32-gnueabihf.cmake
EMU64="qemu-aarch64;-cpu;cortex-a53;-L;/usr/aarch64-linux-gnu"
EMU32="qemu-arm;-L;/usr/arm-linux-gnueabihf"
HASH=$HERE/e2e/ffts_hash.c
# the NEON builds of S6 (and S2, S5, S7, S8): the work tree with the default AArch64 configure, in which ENABLE_NEON is
# ON (on Linux and Android). kern (every tier, build lut) = the library under test: the S1 kernels through the default of
# the CMake cache variable FFTS_A64_NEON_SOURCES (NV_DEFAULT) and the fused real loop. Its results are not ARM32's in the
# last bits, so the other builds prove it, each with a test-only override of that list:
#   plain (every tier, build nplain)  the committed e and o kernels with the plain x source PXS, and the generic C real
#         loops (patches/plain.patch): no fused operation, ARM32's results bit for bit. It takes every comparison with
#         the ARM32 references, the golden files and the release AB_TAG
#   model (every tier, build nmodel)  the C stand-ins scaffold/ref_kernels.c with oracle/ref.c built with -DREF_FUSED,
#         and the real loops in plain C with fmaf (patches/model.patch): the C model that kern must equal bit for bit
#   scaf  (full tier, build nscaf)    the C stand-ins with oracle/ref.c as it is, and the sources of plain
NVARS="plain kern"; [ "$FULL" = 0 ] || NVARS="scaf plain kern"
nvbuild() { case $1 in kern) echo lut ;; *) echo "n$1" ;; esac; }   # nvbuild <variant>: the variant's build
NV_DEFAULT="src/neon64_static_e.S;src/neon64_static_o.S;src/neon64_static_x.S"
NV_SCAF="$WORK/src/b/tests/gate/scaffold/ref_kernels.c;$WORK/src/b/tests/gate/oracle/ref.c"
NV_PLAIN="src/neon64_static_e.S;src/neon64_static_o.S;$PXS"
# the override of the raw-form builds of S8: the committed e and o kernels with the x kernels in the raw form (lib.sh
# rawform: no src/neon64_asm.h, so no .hidden, no landing pad and no GNU property note)
NV_RAW="src/neon64_static_e.S;src/neon64_static_o.S;$WORK/s8/raw/neon64_static_x.S"
BP=-mbranch-protection=standard
KERN10="e_f e_i o_f o_i x4_f x4_i x8_f x8_i x8_t_f x8_t_i"
# the plan-table dump of the reference a32 (lut/lutdump.c: every table of ffts_init_1d, N = 2^5...2^20, both signs;
# S6, full tier): size in bytes and sha256
LUT_PIN="62916800 2ef34c3e04334db126986e68c2dc68ebe94f8256d0d32d581131167aecc2ed42"
# The library under test does N = 32 and 64 with src/ffts_small.c: no tables and no call of an assembly kernel. The checks
# that look at these begin with KERN_LG there, N = 2^7, and leave out what the reference has of the two sizes, which comes
# first in each file: LUT_SMALL bytes of the plan-table dump, G1_SMALL bytes behind the header of a golden file. The plain
# library has no such kernels and passes the same checks from N = 32 on; AB.objects says that the rest of its code is that
# of the library under test
KERN_LG=7
LUT_SMALL=3056
G1_SMALL=9368
nv_lg() { case $1 in kern) echo $KERN_LG ;; *) echo 5 ;; esac; }     # nv_lg <variant>: log2 of its first N in these checks
# g1_large <golden file>: the file without its transforms of N = 32 and 64; nothing, if it does not begin with them
g1_large() {
    local n
    n=$(for o in 16 $((16 + G1_SMALL)); do od -An -tu4 -j "$o" -N 4 "$1" 2> /dev/null | tr -d ' '; done | tr '\n' ' ')
    [ "$n" = "32 128 " ] || return 1
    head -c 16 "$1"; tail -c +$((17 + G1_SMALL)) "$1"
}
# The exact identities of e2e/symmetry.c in the library under test: SYM_EXACT for the transforms whose dimensions all have
# at least SYM_FROM points, as the fused form of the x kernels keeps them, and SYM_SMALL for the others, which contain a
# transform of src/ffts_small.c. Its steps multiply the outputs k and R - k by factors that are not conjugates of each
# other, so real, imag, herm, conj and real2 do not hold exactly at 32 and 64. Every identity, exact or not, keeps the
# bound rms <= 1 at every size. For the same identities everywhere: SYM_FROM=32, SYM_SMALL="". The plain library keeps
# all of them, SYM_ALL, at every size
SYM_ALL="real imag herm conj neg real2 rot ends swap"
SYM_EXACT="real imag herm conj neg real2 ends"
SYM_FROM=128
SYM_SMALL="neg ends swap"
# the A/B identity stage (AB): the FPCR modes of ab/ab_hash.c for the glibc builds (the NDK builds run FPCR = 0 only),
# its kinds split into processes (one per mode, group and library; the groups of a mode are concatenated in this
# order), and the self-test: the corpus subset of the planted libraries (AB_PLANT) and the one-ulp plant (AB_ULP: a
# mutants.txt edit line, applied by mutants/mutants.py)
AB_MODES="0 fzdn rm"
AB_GROUPS="c1d r1d r1d_ip bluestein,c2d,c3d,r2d,c1d_small_ip,bluestein_ip,c2d_ip,c1d_pairs,r1d_pairs"
AB_PLANT="-f 0 -m 4096 c1d c1d_pairs"
AB_ULP="ulp01 | neon_static_x4_f | 858 | fadd v23.4s, v0.4s, v20.4s | fadd v23.4s, v0.4s, v20.4s;mov w9, #1;fmov s24, w9;add v23.4s, v23.4s, v24.4s"
# the loop harness of AB (ab/ab_loops.c): the real loops under every mode of AB_MODES (glibc) and FPCR = 0 (NDK), with
# NaNs in their tables (part tab), on data without a rounding error (part dya) and the transposes, pure moves, under
# FPCR = 0 only; its self-test: copies of a source of src/ with exact lines replaced (each line must occur once),
# compiled with the flags of the library under test into a copy of its libffts.a in place of its object, and run on one
# part of the harness under FPCR = 0, the real loops at both corpora of N, the powers of two and the other even sizes (-e)
# (ABL_PLANTS: <name>|<source>|<part>|<the sizes N of the real loops that must differ, those and no other: a condition as
# lib.sh sizes_where takes it, with M = N/2 and the number of pairs P = (M + 1)/2, or "fault <line>", the line of the
# harness in which the program must stop with a fault, or ->{|<line>|<replacement>}...; the null controls replace no line). The defects of the real transforms, "two groups" being the loop of P >= 8, whose P/8
# iterations leave the last three bits of P to a group of four pairs, one of two and a single pair. There are three such
# loops, forward, inverse and forward for split input, which the harness runs for every N that is a multiple of 32:
#   round   two groups, forward: q0 with dr*ti rounded and di*tr fused
#   unfused two groups, split input: di*ti rounded too, then subtracted
#   sign    two groups, inverse: dr*ti subtracted from q1 (fmls for fmla)
#   group   two groups, forward: dr*ti of the second group with the dr of the first one
#   reverse the vector for tbl that turns four lanes around has two of them exchanged, for all three loops
#   ext     two groups, split input: xr0 taken from the two blocks one element too late
#   carry   the same loop: the next block not updated after an iteration (the first iteration stays right)
#   carry0  the same loop: the next block of the first iteration is the last one of the input and not the first one
#   early   the same loop: the output M/2 written before it, where output and input are one buffer (N <= 256) over an input
#           of the last iteration
#   path    the loop for split input for every N >= 256, whatever the inner transform is
#   cstep   two groups, not split: one of the two pointers of c not stepped (one iteration stays right)
# and of the pieces of these loops, the first part of the first iteration, the middle piece of two iterations and the
# second part of the last one:
#   prestep no step of the input pointers after the first piece, so the first iteration is loaded twice
#   seldom  the middle piece once too seldom
#   often   the middle piece once too often: it loads behind the end of the table, a fault where the table ends at an
#           inaccessible page
#   noskip  the middle piece not left out for one iteration: the counter passes 0 and the loop runs into a fault
#   post    a register that the first part has left for the second one changed before the last piece only
#   ahead   a store in the middle piece, before its loads, to the place of the first output of the next iteration, which is
#           right in the end: it destroys an element that is still to be loaded where output and input are one buffer
#           (N <= 256). The stores that the loop has are no such plants wherever they are in the middle piece, because
#           what an iteration stores and what the next one loads have no place in common
#   group4  the group of four lanes without the exchange of the halves of c and its outputs
#   group2  the group of two lanes with that exchange, which it must not have
#   group1  the single pair: re and im of b, c and t exchanged when they are loaded
#   single  the single pair in C with both products of each sum rounded: no error, only another rounding
#   pairs   M/2 pairs, one too few for an odd M
#   last    no single pair
#   next    the pairs after the group of four begin two too early
#   tindex  the table read from the place k and not 2k floats on: right for the first group only
#   block4  the scalar code (N = 4 alone runs it): di*ti added instead of subtracted
#   nan     two groups, split input: the factors of one fmls swapped, so the table value is negated and not di: only the
#           sign of a NaN can differ
#   factors two groups, inverse: the factors of dr*ti swapped in its fmla: only NaNs of both, so of the table too, show it
#   split   the table split for the group of four too, which reads it interleaved
#   conj    the table of a size that is no power of two with the other sign of the sine
#   angle   the same table with the angles of N + 2
#   middle  the output M/2 of the forward transform, which only an even M has, not conjugated, for split input too
#   nomiddle  that output missing, in both directions, but not for split input
#   oddmiddle it is written for an odd M too: in place, where the forward transform is direct, that changes an input of the
#           last pair; elsewhere a right value takes its place later
#   copy    the copy of the upper half two floats short (one float is no defect: the last one is set to zero after it)
#   first   the copy begins at M + 2 and not M + 1 for an odd M
#   overlap the forward transform straight to the output although the buffers overlap
#   edge    the same only for an output that begins at the last word of the input
# and of the transposes: tr_col: the last h mod 8 rows without the last column of an odd w (only an odd w with
# h mod 8 != 0 reaches it, which no transform shape of the corpus has); tr_zip: one stp of the 8 x 2 block stores a zip2
# result in the place of a zip1 result
ABL_PLANTS='null|ffts_real.c|real|-
round|ffts_real.c|real|P >= 8|    SECOND("fmul  v25.4s, v0.4s, v1.4s")                      /* q0 = di0*tr0 */ \|    SECOND("fmul  v25.4s, v21.4s, v20.4s") \|    SECOND("fmla  v25.4s, v21.4s, v20.4s")                    /* q0 += dr0*ti0 */ \|    SECOND("fmla  v25.4s, v0.4s, v1.4s") \
unfused|ffts_real.c|real|N % 32 == 0|    SECOND("fmls  v24.4s, v4.4s, v17.4s")                     /* p0 -= di0*ti0 */ \|    SECOND("fmul  v4.4s, v4.4s, v17.4s") SECOND("fsub  v24.4s, v24.4s, v4.4s") \
sign|ffts_real.c|real|P >= 8|    SECOND("fmla  v21.4s, v22.4s, v7.4s")                     /* q1 += dr1*ti1 */ \|    SECOND("fmls  v21.4s, v22.4s, v7.4s") \
group|ffts_real.c|real|P >= 8|    SECOND("fmla  v17.4s, v29.4s, v26.4s")                    /* q1 += dr1*ti1 */ \|    SECOND("fmla  v17.4s, v21.4s, v26.4s") \
reverse|ffts_real.c|real|P >= 8|static const FFTS_ALIGN(16) uint8_t ffts_real_reverse[16] = { 12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3 };|static const FFTS_ALIGN(16) uint8_t ffts_real_reverse[16] = { 12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7 };
ext|ffts_real.c|real|N % 32 == 0|    FIRST("ext   v4.16b, v26.16b, v7.16b, #4")                /* xr0 = er[1], er[2], er[3], nr[0] */ \|    FIRST("ext   v4.16b, v26.16b, v7.16b, #8") \
carry|ffts_real.c|real|N % 32 == 0 && N >= 64|    FIRST("mov   v1.16b, v30.16b")                            /* ni = fi, for the next iteration */ \||    FIRST("mov   v7.16b, v5.16b")                             /* nr = fr, for the next iteration */|
carry0|ffts_real.c|real|N % 32 == 0|    "ldp   q7, q1, [%[xb]]\n\t"                               /* nr, ni */|    "ldp   q7, q1, [%[xc]]\n\t"
prestep|ffts_real.c|real|P >= 16|        FFTS_REAL_STEP_##IN                                                 /* to the input of the second one */ \|
seldom|ffts_real.c|real|P >= 16|        "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t"                     /* there is none */ \|        "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t" "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t" \
often|ffts_real.c|real|fault real 32 -1 f=0 o=e uni|        "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t"                     /* there is none */ \|        "cbz   %[n], 2f\n\t" \
noskip|ffts_real.c|real|fault real 32 -1 f=0 o=0 uni|        "sub   %[n], %[n], #1\n\t" "cbz   %[n], 2f\n\t"                     /* there is none */ \|        "sub   %[n], %[n], #1\n\t" \
post|ffts_real.c|real|P >= 8|        "2:\n\t" \|        "2:\n\t" "mov   v4.16b, v0.16b\n\t" \
ahead|ffts_real.c|real|P >= 16 && N <= 256|        FFTS_REAL_TWO_##IN##_##DIR(FFTS_REAL_KEEP, FFTS_REAL_KEEP)          /* one iteration and the next one */ \|        "stp   q0, q0, [%[po], #64]\n\t" FFTS_REAL_TWO_##IN##_##DIR(FFTS_REAL_KEEP, FFTS_REAL_KEEP) \
early|ffts_real.c|real|N % 32 == 0 && N <= 256|    const float mi = z[M + 4];|    const float mi = z[M + 4]; lo[M + 0] = mr; lo[M + 1] = -mi;|    lo[M + 1] = -mi;|
path|ffts_real.c|real|N >= 256|    if (inner->transform == ffts_static_transform_f_32f) {|    if (N >= 256) {
cstep|ffts_real.c|real|P >= 16|    "add   %[xb2], %[xb2], #64\n\t"  "sub   %[xc2], %[xc2], #64\n\t"|    "add   %[xb2], %[xb2], #64\n\t"
group4|ffts_real.c|real|P & 4|#define FFTS_REAL_EXT_4(V) "ext   " V ".16b, " V ".16b, " V ".16b, #8\n\t"|#define FFTS_REAL_EXT_4(V) ""
group2|ffts_real.c|real|P & 2|#define FFTS_REAL_EXT_2(V) ""|#define FFTS_REAL_EXT_2(V) "ext   " V ".16b, " V ".16b, " V ".16b, #8\n\t"
group1|ffts_real.c|real|P & 1 && N > 4|#define FFTS_REAL_LD_1(RE, IM) "ldp   s" RE ", s" IM ", "|#define FFTS_REAL_LD_1(RE, IM) "ldp   s" IM ", s" RE ", "
single|ffts_real.c|real|P & 1 && N > 4|        FFTS_REAL_RUN(1, 1);|        { const float *b = x + 2*k, *c = x + 2*(M - k), *w = t + 2*k; const float h = inv ? 1.0f : 0.5f, sr = h*(b[0] + c[0]), si = h*(b[1] - c[1]), dr = b[0] - c[0], di = b[1] + c[1], p = dr*w[0] - di*w[1], q = di*w[0] + dr*w[1]; lo[2*k] = sr + p; lo[2*k + 1] = q + si; hi[2*(M - k)] = sr - p; hi[2*(M - k) + 1] = q - si; }
pairs|ffts_real.c|real|M & 1|#define FFTS_REAL_PAIR_COUNT(M) (((M) + 1) / 2)|#define FFTS_REAL_PAIR_COUNT(M) ((M) / 2)
last|ffts_real.c|real|P & 1 && N > 4|    if (pairs & 1) {|    if (0) {
next|ffts_real.c|real|P & 4 && P & 3|        k += 4;|        k += 2;
tindex|ffts_real.c|real|P & 7 && P & (P - 1)|        const float *xb = x + 2 * k, *xc = x + 2 * (M - k - (L) + 1), *pt = t + 2 * k; \|        const float *xb = x + 2 * k, *xc = x + 2 * (M - k - (L) + 1), *pt = t + k; \
block4|ffts_real.c|real|N == 4|        const float p  = dr * t[0] - di * t[1];|        const float p  = dr * t[0] + di * t[1];
nan|ffts_real.c|real|N % 32 == 0|    SECOND("fmls  v29.4s, v31.4s, v0.4s")                     /* p1 -= di1*ti1 */ \|    SECOND("fmls  v29.4s, v0.4s, v31.4s") \
factors|ffts_real.c|tab|P >= 8|    SECOND("fmla  v6.4s, v20.4s, v0.4s")                      /* q0 += dr0*ti0 */ \|    SECOND("fmla  v6.4s, v0.4s, v20.4s") \
split|ffts_real.c|real|P & 4|    for (k = 0; k < 2 * FFTS_REAL_PAIR_SPLIT(N/2); k += 8) {|    for (k = 0; k < 2 * (pairs & ~(size_t) 3); k += 8) {
conj|ffts_real.c|real|N & (N - 1)|            t[2*k + 1] = -t[2*k + 1];|
angle|ffts_real.c|real|N & (N - 1)|            if (ffts_cexp_32f(k, N, t + 2*k)) {|            if (ffts_cexp_32f(k, N + 2, t + 2*k)) {
middle|ffts_real.c|real|!(M & 1)|        lo[M + 1] = inv ? -2.0f * mi : -mi;|        lo[M + 1] = inv ? -2.0f * mi : mi;|    lo[M + 1] = -mi;|    lo[M + 1] =  mi;
nomiddle|ffts_real.c|real|!(M & 1)|    if (M % 2 == 0) {|    if (0) {
oddmiddle|ffts_real.c|real|M & 1 && N <= 256|    if (M % 2 == 0) {|    if (1) {
copy|ffts_real.c|real|1|        memcpy(out + first, z + first, (N + 2 - first) * sizeof(float));|        memcpy(out + first, z + first, (N - first) * sizeof(float));
first|ffts_real.c|real|M & 1|        const size_t first = 2 * (N/4 + 1);|        const size_t first = N/2 + 2;
overlap|ffts_real.c|real|N <= 256|    const uintptr_t out_begin = (uintptr_t) output;|    const uintptr_t out_begin = 0;
edge|ffts_real.c|real|N <= 256|    const uintptr_t in_begin  = (uintptr_t) input;|    const uintptr_t in_begin  = (uintptr_t) input - sizeof(float);
tr_null|ffts_transpose.c|tr|-
tr_col|ffts_transpose.c|tr|-|        for (i = 0; i < w; i++) {|        for (i = 0; i < (w & ~1); i++) {
tr_zip|ffts_transpose.c|tr|-|                "stp  q16, q17, [%[o0]]\n\t"|                "stp  q20, q17, [%[o0]]\n\t"'
# the controls of AB.strides_self (AB.cplant_strides): one row stride of the transpose with strides replaced by the length
# of the row, <name>|<line>|<replacement>. The part tr, whose rows are next to each other, must not see any of them
TS_PLANTS='in|    const size_t r1 = in_stride * 8, r2 = 2 * r1, r3 = 3 * r1, r4 = 4 * r1, r5 = 5 * r1, r6 = 6 * r1, r7 = 7 * r1;|    const size_t r1 = (size_t) w * 8, r2 = 2 * r1, r3 = 3 * r1, r4 = 4 * r1, r5 = 5 * r1, r6 = 6 * r1, r7 = 7 * r1;
out|    const size_t os = out_stride * 16;      /* two output rows, in bytes */|    const size_t os = (size_t) h * 16;
block|        const uint64_t *p = in + j * in_stride;|        const uint64_t *p = in + j * w;
second|        uint64_t *o0 = out + j, *o1 = out + out_stride + j;|        uint64_t *o0 = out + j, *o1 = out + h + j;
column|                o0[k] = p[k * in_stride];|                o0[k] = p[k * w];
tail_in|        const uint64_t *row = in + j * in_stride;|        const uint64_t *row = in + j * w;
tail_out|            out[i * out_stride + j] = row[i];|            out[i * h + j] = row[i];'
# the controls of AB.model_exact and AB.real_exact: one line of the formulas of the model (patches/model.patch) replaced,
# <name>|<sign of the transforms that must differ, then the sizes N that must not>|<what is wrong>|<line>|<replacement>
ABX_PLANTS='exact_fwd|-1 4|si/2 subtracted in the imaginary part of output k, forward (N = 4 has the pair 0 only, where si is 0)|    yk[1] = model_fma(q, si, 0.5f, N);|    yk[1] = model_fma(q, -si, 0.5f, N);
exact_inv|+1|p subtracted in the real part of output k, inverse|    yk[0] = model_add(sr, p);|    yk[0] = model_sub(sr, p);'
# the defects of the paths and the copy of the forward transform that e2e/real_bufs.c must see (S8.real_bufs, every
# tier), names of ABL_PLANTS, each with the cases that must be flagged: the sizes N (lib.sh sizes_where), then what kind
# of case: dft, zero, every other one (buffers) or both. x8_t is not in ABL_PLANTS, whose harness replaces the inner
# transform, and has a source and its line here: the split transform with x8_t as its last pass, so its output is not
# split. (split, conj, middle and x8_t are wrong in every case alike, so only dft shows them; what is missing in an output has the value that was there. The copy runs out of place for N > 256, else only
# where the buffers overlap. The direct path with buffers that overlap is wrong only where the complex transform inside
# does not work in place: N/2 = 128, because the kernels of src/ffts_small.c for N/2 = 32 and 64 do. AB.cplant_overlap and
# AB.cplant_edge see the path itself at every N <= 256)
RB_PLANTS='split|P & 4|dft
conj|N & (N - 1)|dft
pairs|M & 1|both
last|P & 1 && N > 4|both
middle|!(M & 1)|dft
oddmiddle|M & 1 && N <= 256|both
copy|1|both
first|M & 1|both
overlap|N == 256|buffers
edge|N == 256|buffers
early|N == 256|both
x8_t|N >= 256 && !(N & (N - 1))|dft|ffts_static.c|    ffts_static_forward_neon(p, (const float*) in, (float*) out, neon_static_x8_f);|    ffts_static_forward_neon(p, (const float*) in, (float*) out, neon_static_x8_t_f);'
# defects of the real transforms of the other builds at the even sizes that are no power of two (S8.even, every tier),
# <name>|<build>|<the sizes N of the kind r1d_even of e2e/ffts_hash.c whose runs differ from the reference>|<those of
# e2e/real_bufs.c even with a flagged case>|<what kind of case, as in RB_PLANTS>|<line>|<replacement>, exact lines of a
# copy of src/ffts_real.c, each of which must occur once:
#   sse     x86-64: the last two outputs of an odd M missing, in both directions
#   a32fwd  the same in the inline assembly of ARM32, forward
#   a32inv  the same, inverse
#   zero    portable C: the rounding error left in the imaginary part of output 0, at the sizes where there is one
#   table   the tables that these builds share: the sum with the sine in B made a difference
EV_PLANTS='sse|x86b|M & 1|M & 1|both|    for (; i < N; i += 4) {|    for (; i + 4 <= N; i += 4) {
a32fwd|ra32|M & 1|M & 1|both|    for (i = 0; i < N; i += 4) {|    for (i = 0; i + 4 <= N; i += 4) {
a32inv|ra32|M & 1|M & 1|dft|    for (i = 0; i < N/2; i += 2) {|    for (i = 0; i + 2 <= N/2; i += 2) {
zero|gen|=10 12 14 18 22 24 26 30 34 36 40 42 44 48 56 62 66 90 92 98 100 194 254 960 1000 1246 1920 2046 3000 4500 15360|=14 18 22 26 28 34 38 42 44 46 52 54 56 58 62 66 68 70 92 98 194 254 258 502 2046|zero|        out[1] = 0.0f;|
table|gen|1|1|dft|        b0 = (float) (h * (1.0 + z[1]));|        b0 = (float) (h * (1.0 - z[1]));'
# defects of the complex and real 2-D transforms in batches of columns that e2e/nd_bufs.c must see (S8.nd_bufs, every
# tier), <name>|<source>|<what lib.sh nd_flags must print: shapes|cases|flags>|<line>|<replacement>, exact lines of a copy
# of the source, each of which must occur once. The shapes that take the batches are NB_ALL (complex) and NR_ALL (real,
# forward only). Of the complex transform:
#   rows     the first row of the output missing: every shape that takes the batches, and no other, so this pins the
#            choice of the path
#   up       the output may begin at the last value of the input
#   down     the output may begin one value or more before the input
#   equal    the output may end with the first value of the input. No defect: a row that is written touches only input
#            rows that have been read as soon as the output begins one row or more before the input. No flag
# of the batches, which both have, 16 columns in the complex transform and 8 in the real one:
#   short    the last batch left out if it is not a full one
#   odd      the last column of an odd last batch left out
#   second   the second part of the buffer begins at the last column of the first one; the parts then need less room, so
#            one more shape takes the batches
#   fit      the batches although the second part ends behind the buffer. The limits of the real transform leave out
#            every shape whose parts do not fit, so only a complex one shows it
#   mix      the second part placed for 8 columns: wrong for batches of 16, unless h is so small (16, 64) that they fit
#            into the space between the parts
#   mix_fit  the room for batches of 8 asked for, batches of 16 done: as fit
# of the real transform:
#   r_rows   as rows: pins the limits of h * m and h / m
#   r_up     as up
#   r_down   as down; the output of the wide shape begins far enough before the input
#   r_equal  the lengths of the two arrays exchanged. No defect: the one of the input is then too large, and the one of
#            the output too small by h values, so the last h of the output may lie in the input. The rows of the input
#            there have been read, as in equal. No flag
# and of the transpose between rows that are not next to each other (on the way back to the output its rows are the
# columns of the batch, so the last ones are left there if the batch is not full):
#   tail_in  the last h mod 8 input rows read as if they were
#   tail_out the same written as if they were
#   column   the last column of an odd width read as if they were
# The shapes with 32 and 64 rows take them only where they are too wide for src/ffts_small.c: the last two of NB_ALL and the last one of NR_ALL.
# They run once, so they show nothing of buffers that overlap. The others with so many rows never come to this code
# (S6.kern.nd_ways), and the controls leave them out
NB_SHIFT="128x128 127x130 100x183 72x300 16x1024 512x256 4096x33 135x150"      # those that run with every relation
NB_ALL="$NB_SHIFT 32x3072 64x3072"
NB_COND='    if (in_begin + bytes > out_begin && out_begin + bytes > in_begin) {'
# of the real shapes the first four have w = 2^k, so one column in the last batch, the others 5, 1, 2, 3, 4, 6, 7, 8 and 2
NR_POW2="r256x1024:-1 r16x16384:-1 r511x512:-1 r1032x256:-1"
NR_LEFT="$NR_POW2 r300x1000:-1 r288x960:-1 r300x962:-1 r288x964:-1 r300x966:-1 r288x1002:-1 r288x1004:-1"
NR_ALL="$NR_LEFT r288x1006:-1 r32x8194:-1"
NR_SHORT="$NR_LEFT r32x8194:-1"                            # the shapes with a last batch that is not full
NR_ODD="$NR_POW2 r300x1000:-1 r288x960:-1 r288x964:-1 r288x1004:-1"     # with an odd number of columns in it
NR_COND='    if (in_begin + h * w * sizeof(float) > out_begin && out_begin + h * m * sizeof(uint64_t) > in_begin) {'
NB_PLANTS="rows|ffts_nd.c|$NB_ALL|apart|B|    for (j = 0; j < h; j++) {|    for (j = 1; j < h; j++) {
up|ffts_nd.c|$NB_SHIFT|up|B|$NB_COND|    if (in_begin + bytes - sizeof(uint64_t) > out_begin && out_begin + bytes > in_begin) {
down|ffts_nd.c|128x128 16x1024 512x256|down|B|$NB_COND|    if (in_begin + bytes > out_begin && out_begin + sizeof(uint64_t) > in_begin) {
equal|ffts_nd.c||||$NB_COND|    if (in_begin + bytes > out_begin && out_begin + bytes - sizeof(uint64_t) > in_begin) {
short|ffts_nd.c|127x130 100x183 72x300 4096x33 135x150 $NR_SHORT|apart|B|    for (i = 0; i < w; i += batch) {|    for (i = 0; i + batch <= w; i += batch) {
odd|ffts_nd.c|100x183 4096x33 $NR_ODD|apart|B|        const size_t n = (w - i < batch) ? w - i : batch;|        const size_t n = (w - i < batch) ? (w - i) & ~(size_t) 1 : batch;
second|ffts_nd.c|4096x32 $NB_ALL $NR_ALL|apart|B|    return ((batch * ffts_nd_column_stride(h) + 511) & ~(size_t) 511) + 264;|    return (batch - 1) * ffts_nd_column_stride(h);
fit|ffts_nd.c|4096x32|apart|M|        ffts_nd_second_buffer(h, batch) + batch * ffts_nd_column_stride(h) <= w * h;|        ffts_nd_second_buffer(h, batch) <= w * h;
mix|ffts_nd.c|128x128 127x130 100x183 512x256 4096x33 135x150|apart|B|    uint64_t *buf2 = buf1 + ffts_nd_second_buffer(h, batch);|    uint64_t *buf2 = buf1 + ffts_nd_second_buffer(h, 8);
mix_fit|ffts_nd.c|4096x32|apart|M|    if (rank == 2 && ffts_nd_use_columns(p->Ns[0], p->Ms[0], FFTS_ND_BATCH,|    if (rank == 2 && ffts_nd_use_columns(p->Ns[0], p->Ms[0], 8,
r_rows|ffts_real_nd.c|$NR_ALL|apart|B|        plan->transform(plan, din + (j * w), dout + (j * m));|        if (j) plan->transform(plan, din + (j * w), dout + (j * m));
r_up|ffts_real_nd.c|r256x1024:-1 r16x16384:-1 r511x512:-1 r300x1000:-1|up|B|$NR_COND|    if (in_begin + h * w * sizeof(float) - sizeof(uint64_t) > out_begin && out_begin + h * m * sizeof(uint64_t) > in_begin) {
r_down|ffts_real_nd.c|r256x1024:-1 r511x512:-1 r300x1000:-1|down|B|$NR_COND|    if (in_begin + h * w * sizeof(float) > out_begin && out_begin + sizeof(uint64_t) > in_begin) {
r_equal|ffts_real_nd.c||||$NR_COND|    if (in_begin + h * m * sizeof(uint64_t) > out_begin && out_begin + h * w * sizeof(float) > in_begin) {
tail_in|ffts_transpose.c|127x130 100x183 72x300 135x150 r511x512:-1 r300x1000:-1 r300x962:-1 r288x964:-1 r300x966:-1 r288x1002:-1 r288x1004:-1 r32x8194:-1|apart|B|        const uint64_t *row = in + j * in_stride;|        const uint64_t *row = in + j * w;
tail_out|ffts_transpose.c|127x130 100x183 72x300 4096x33 135x150 $NR_SHORT|apart|B|            out[i * out_stride + j] = row[i];|            out[i * h + j] = row[i];
column|ffts_transpose.c|127x130 100x183 4096x33 135x150 $NR_ODD|apart|B|                o0[k] = p[k * in_stride];|                o0[k] = p[k * w];"
# defects of the 2-D transforms with 32 or 64 rows, whose columns src/ffts_small.c does four at a time, that e2e/nd_bufs.c
# must see at these shapes (S8.nd_four, every tier), <name>|<source>|<the parts of the program that run>|<what lib.sh
# nd_flags must print: shapes|cases|flags>|<what lib.sh nd_ways must print against the library under test: the shapes that
# go another way and how, *: not compared>|<line>|<replacement>. If the program stops, the flags have "!exit <status> after
# <its last line>" behind them. The way of the columns, the limits of the width and the number of columns from which on
# overlapping buffers go row by row change no result; only the ways show them.
# NF_C and NF_R are the complex and the real shapes of the part narrow, NF_CR and NF_RR those of them with a rest of one to
# three columns; NF_RW the real shapes of the part wide that go this way; NF_CL and NF_RL those of the part rows that go
# row by row. nf <list> <sign> gives a list with that sign alone. Of the kernels:
#   lane      the four columns exchanged in pairs, in the real parts between the two steps
#   factor    the factors of the neighbouring row
#   one       the outputs of step 1 for n = 0 not multiplied by 1 - 0*i, as the 1-D transforms do: only zeros and infinities
#             show it, and not where Bluestein's algorithm does the rows, of 7 values and, after the columns of an inverse
#             real transform, of 7 and 17: with an infinity it gives NaNs alone
#   exchange  one store of the inverse transform without the exchange of the parts
#   early     a write to row 7 before it is read. Columns that go to another place stand it (the inverse real transform, and
#             all others where the buffers overlap), the rest of one to three in its buffer does not
# of the function for all columns:
#   stride    the rows of the matrix one column too short. At least four columns show it
#   rest_few  the last column of the rest not written back
#   rest_more one column more than the rest written back, from the unused place in the buffer to the begin of the next row
#   overread  the first two floats behind the matrix read: stops at an inaccessible page
#   overwrite the same written
# of the way, for the complex transform:
#   rows      the first row missing: every shape that goes this way
#   up, down  as in NB_PLANTS. Only rows of 128 values show down: a transform of the other widths stands an output that
#             begins in the middle of its input. Shifts for which the wrong condition holds go another way than the others
#   buffer    the rows always through the buffer: slower, the same words
#   limit_lo, limit_hi  the first width that is too large, 3072, one smaller or larger
#   off       src/ffts_small.c says that it has no columns: the way is not taken, at any shape
#   order_up  row by row always from the first row: wrong for an output that begins after the input
#   order_down  always from the last one: wrong for one that begins before it. In place both orders are right
#   copy      the last value of a row not copied to the output
#   by_lo, by_hi  row by row from 511 or from 513 columns on
# and for the real one, where the forward transform has a condition and the inverse none:
#   r_rows, r_up, r_down, r_buffer   as above. An output row is one value longer than an input row, so an output that begins
#             in the middle of the row before overtakes the input after h/2 rows of up to 2h values. r_down shows there
#   i_rows    the first row of the output missing
#   i_input   the columns done in the input: the words are right, but the input is changed
#   i_late    the input read again after the first row is written: wrong if the buffers have anything in common
#   r_max_lo, r_max_hi  the largest number of columns, 4097, one smaller or larger
#   r_far_lo, r_far_hi  the number from which on no multiple of 512 goes this way, 2048: 1536, and one larger. Every number
#             from 1537 to 2048 means the same
#   r_step_lo, r_step_hi  multiples of 256 left out, and only those of 1024
#   r_order   row by row from the first row: an output row is longer, so this is wrong in place too
#   r_copy, r_by_lo, r_by_hi  as above
#   r_before  row by row also where the output begins before the input. (By one value more it would be right: the last row
#             still to be read then ends where the output row begins, so a condition that much looser is no defect)
#   r_place   in place not row by row: slower, the same words
nf() { sed -E "s/([^ ]+)/\1:$2/g" <<< "$1"; }
NF_C="32x32 32x2 32x5 32x7 32x128 64x64 64x3 64x6 64x9 64x300"
NF_R="r32x32 r32x4 r32x10 r32x12 r32x14 r64x6 r64x64 r64x34 r64x36"
NF_RW="r32x3070 r32x4606 r32x8192 r64x8192"
NF_CR="32x2 32x5 32x7 64x3 64x6 64x9"
NF_RR="r32x32 r32x4 r32x10 r32x12 r64x64 r64x34 r64x36"
NF_CL="32x512 64x625"
NF_RL="$(nf "r32x1022 r64x1024" -1)"
# the shapes of each way, in the order in which the ways first occur: with every relation of the buffers through the buffer
# if they overlap, one execution, row by row if they overlap, the inverse real transform; one execution of it; and row by
# row but where the output begins before the input
NF_OBBB="$NF_C 32x511 $(nf "$NF_R r32x1020" -1)"
NF_O="32x3071 $(nf "$NF_RW" -1)"
NF_BBBB="$(nf "$NF_R r32x1020 r32x1022 r64x1024" +1)"
NF_B="$(nf "$NF_RW" +1)"
NF_WAYS="$NF_OBBB obbb, $NF_O o..., $NF_CL oooo, $NF_BBBB bbbb, $NF_B b..., $NF_RL ooob"        # what lib.sh nd_ways must print
NF_EVERY="apart inplace up down special zeros"
NF_EARLY="$NF_C r32x32 r32x4 r32x10 r32x12 r32x14:-1 r64x6:-1 r64x64 r64x34 r64x36"
NF_COND='    if ((uintptr_t) in + bytes > (uintptr_t) out && (uintptr_t) out + bytes > (uintptr_t) in) {'
NF_RCOND='    if ((uintptr_t) in + in_bytes > (uintptr_t) out && (uintptr_t) out + out_bytes > (uintptr_t) in) {'
NF_ROW='                const size_t row = ((uintptr_t) out > (uintptr_t) in) ? h - 1 - i : i;'
NF_RROW='        if (m >= FFTS_REAL_ND_FOUR_ROW_BY_ROW && (uintptr_t) out >= (uintptr_t) in) {'
NF_PLANTS="lane|ffts_small.c|narrow|$NF_C $NF_R|$NF_EVERY|B|-|            V4SF_ST(buf + 64 * k + 8 * n, x[k].re);|            V4SF_ST(buf + 64 * k + 8 * n, vrev64q_f32(x[k].re));
factor|ffts_small.c|narrow|$NF_C $NF_R|$NF_EVERY|B|-|        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4;|        const float *w = ws + 8 * (R - 1) * (n / 4) + (n ^ 1) % 4;
one|ffts_small.c|narrow|32x32 32x2 32x5 32x128 64x64 64x3 64x6 64x9 64x300 r32x32 r32x4 r32x10 r32x12 r32x14:-1 r64x6 r64x64 r64x34:-1 r64x36|special zeros|B|-|            x[k] = ffts_small_mul1(x[k], w + 8 * (k - 1));|            x[k] = n ? ffts_small_mul1(x[k], w + 8 * (k - 1)) : x[k];
exchange|ffts_small.c|narrow|$(nf "$NF_C $NF_R" +1)|$NF_EVERY|B|-|            ffts_small_store(out + 2 * stride * (R * n + k), x[n], inv);|            ffts_small_store(out + 2 * stride * (R * n + k), x[n], inv && n + k);
early|ffts_small.c|narrow|$NF_EARLY|apart special zeros inplace up down|B|-|        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4;|        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4; if (!n) V4SF_ST(out + 2 * stride * 7, V4SF_LD(ws));
stride|ffts_small.c|narrow|32x32 32x5 32x7 32x128 64x64 64x6 64x9 64x300 r32x32 r32x10 r32x12 r32x14 r64x6 r64x64 r64x34 r64x36|$NF_EVERY|B|-|        four(din + 2 * i, dout + 2 * i, w, ws);|        four(din + 2 * i, dout + 2 * i, w - 1, ws);
rest_few|ffts_small.c|narrow|$NF_CR $NF_RR|$NF_EVERY|B|-|                vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i));|                if (i + 1 < rest) vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i));
rest_more|ffts_small.c|narrow|$NF_CR $NF_RR|$NF_EVERY|B|-|                vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i));|                { vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i)); if (i + 1 == rest && j + 1 < p->N) vst1_f32(dout + 2 * (w * j + w), vld1_f32(buf + 8 * j + 2 * rest)); }
overread|ffts_small.c|narrow|||!exit 139 after 32x2 -1 i1<|*|                vst1_f32(buf + 8 * j + 2 * i, vld1_f32(din + 2 * (w * j + w - rest + i)));|                { vst1_f32(buf + 8 * j + 2 * i, vld1_f32(din + 2 * (w * j + w - rest + i))); (void) *(const volatile float*) (din + 2 * (w * j + w) + 1); }
overwrite|ffts_small.c|narrow|32x2:-1|apart inplace|G!exit 139 after 32x2 -1 i1<|*|                vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i));|                { vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i)); if (j + 1 == p->N) vst1_f32(dout + 2 * (w * j + w), vdup_n_f32(0)); }
rows|ffts_nd.c|narrow|$NF_C|$NF_EVERY|B|-|        plan->transform(plan, din + (i * w), rows + (i * w));|        if (i) plan->transform(plan, din + (i * w), rows + (i * w));
up|ffts_nd.c|narrow|$NF_C|up|B|$NF_C obbb>obxb|$NF_COND|    if ((uintptr_t) in + bytes - sizeof(uint64_t) > (uintptr_t) out && (uintptr_t) out + bytes > (uintptr_t) in) {
down|ffts_nd.c|narrow|32x128|down|B|32x32 64x3 obbb>obbx, 32x2 32x5 32x7 32x128 64x64 64x6 64x9 64x300 obbb>obbo|$NF_COND|    if ((uintptr_t) in + bytes > (uintptr_t) out && (uintptr_t) out + sizeof(uint64_t) > (uintptr_t) in) {
buffer|ffts_nd.c|narrow||||$NF_C obbb>bbbb|    uint64_t *rows = (uint64_t*) out;|    uint64_t *rows = p->buf;
limit_lo|ffts_nd.c|wide||||32x3071 o...>-...|#define FFTS_ND_FOUR_LIMIT ((size_t) 3072)|#define FFTS_ND_FOUR_LIMIT ((size_t) 3071)
limit_hi|ffts_nd.c|wide||||32x3072 64x3072 -...>o...|#define FFTS_ND_FOUR_LIMIT ((size_t) 3072)|#define FFTS_ND_FOUR_LIMIT ((size_t) 3073)
off|ffts_small.c|narrow rows wide||||$NF_OBBB obbb>----, $NF_O o...>-..., $NF_CL oooo>----, $NF_BBBB bbbb>----, $NF_B b...>-..., $NF_RL ooob>----|    return ffts_small_four_of(p) != NULL;|    return 0;
order_up|ffts_nd.c|rows|$NF_CL|up|B|-|$NF_ROW|                const size_t row = i;
order_down|ffts_nd.c|rows|$NF_CL|down|B|-|$NF_ROW|                const size_t row = h - 1 - i;
copy|ffts_nd.c|rows|$NF_CL|inplace up down|B|-|                memcpy(rows + (row * w), p->buf, w * sizeof(uint64_t));|                memcpy(rows + (row * w), p->buf, (w - 1) * sizeof(uint64_t));
by_lo|ffts_nd.c|rows||||32x511 obbb>oooo|#define FFTS_ND_FOUR_ROW_BY_ROW ((size_t) 512)|#define FFTS_ND_FOUR_ROW_BY_ROW ((size_t) 511)
by_hi|ffts_nd.c|rows||||32x512 oooo>obbb|#define FFTS_ND_FOUR_ROW_BY_ROW ((size_t) 512)|#define FFTS_ND_FOUR_ROW_BY_ROW ((size_t) 513)
r_rows|ffts_real_nd.c|narrow|$(nf "$NF_R" -1)|$NF_EVERY|B|-|        plan->transform(plan, din + (i * w), rows + (i * m));|        if (i) plan->transform(plan, din + (i * w), rows + (i * m));
r_up|ffts_real_nd.c|narrow|$(nf "$NF_R" -1)|up|B|$(nf "$NF_R" -1) obbb>obxb|$NF_RCOND|    if ((uintptr_t) in + in_bytes - sizeof(uint64_t) > (uintptr_t) out && (uintptr_t) out + out_bytes > (uintptr_t) in) {
r_down|ffts_real_nd.c|narrow|$(nf "$NF_R" -1)|down|B|$(nf "r32x32 r64x6" -1) obbb>obbx, $(nf "r32x4 r32x10 r32x12 r32x14 r64x64 r64x34 r64x36" -1) obbb>obbo|$NF_RCOND|    if ((uintptr_t) in + in_bytes > (uintptr_t) out && (uintptr_t) out + sizeof(uint64_t) > (uintptr_t) in) {
r_buffer|ffts_real_nd.c|narrow||||$(nf "$NF_R" -1) obbb>bbbb|    uint64_t *rows = (uint64_t*) out;|    uint64_t *rows = p->buf;
i_rows|ffts_real_nd.c|narrow|$(nf "$NF_R" +1)|$NF_EVERY|B|-|        plan->transform(plan, rows + (i * m), dout + (i * w));|        if (i) plan->transform(plan, rows + (i * m), dout + (i * w));
i_input|ffts_real_nd.c|narrow|$(nf "$NF_R" +1)|$NF_EVERY|I|$(nf "$NF_R" +1) bbbb>oooo|    ffts_small_columns(p->plans[0], in, p->buf, m);|    ffts_small_columns(p->plans[0], in, (void*) in, m); __builtin_memcpy(p->buf, in, h * m * sizeof(uint64_t));
i_late|ffts_real_nd.c|narrow|$(nf "$NF_R" +1)|inplace up down|B|-|        plan->transform(plan, rows + (i * m), dout + (i * w));|        { if (i == 1) ffts_small_columns(p->plans[0], in, p->buf, m); plan->transform(plan, rows + (i * m), dout + (i * w)); }
r_max_lo|ffts_real_nd.c|wide||||r32x8192:-1 r64x8192:-1 o...>-..., r32x8192:+1 r64x8192:+1 b...>-...|#define FFTS_REAL_ND_FOUR_MAX ((size_t) 4097)|#define FFTS_REAL_ND_FOUR_MAX ((size_t) 4096)
r_max_hi|ffts_real_nd.c|wide||||r32x8194:-1 -...>o..., r32x8194:+1 -...>b...|#define FFTS_REAL_ND_FOUR_MAX ((size_t) 4097)|#define FFTS_REAL_ND_FOUR_MAX ((size_t) 4098)
r_far_lo|ffts_real_nd.c|wide||||r32x3070:-1 o...>-..., r32x3070:+1 b...>-...|#define FFTS_REAL_ND_FOUR_FAR ((size_t) 2048)|#define FFTS_REAL_ND_FOUR_FAR ((size_t) 1536)
r_far_hi|ffts_real_nd.c|wide||||r32x4094:-1 -...>o..., r32x4094:+1 -...>b...|#define FFTS_REAL_ND_FOUR_FAR ((size_t) 2048)|#define FFTS_REAL_ND_FOUR_FAR ((size_t) 2049)
r_step_lo|ffts_real_nd.c|wide||||r32x4606:-1 o...>-..., r32x4606:+1 b...>-...|#define FFTS_REAL_ND_FOUR_STEP 512|#define FFTS_REAL_ND_FOUR_STEP 256
r_step_hi|ffts_real_nd.c|wide||||r32x5118:-1 -...>o..., r32x5118:+1 -...>b...|#define FFTS_REAL_ND_FOUR_STEP 512|#define FFTS_REAL_ND_FOUR_STEP 1024
r_order|ffts_real_nd.c|rows|$NF_RL|inplace up|B|-|            for (i = h; i-- > 0; ) {|            for (i = 0; i < h; i++) {
r_copy|ffts_real_nd.c|rows|$NF_RL|inplace up|B|-|                memcpy(rows + (i * m), p->buf, m * sizeof(uint64_t));|                memcpy(rows + (i * m), p->buf, (m - 1) * sizeof(uint64_t));
r_by_lo|ffts_real_nd.c|rows||||r32x1020:-1 obbb>ooob|#define FFTS_REAL_ND_FOUR_ROW_BY_ROW ((size_t) 512)|#define FFTS_REAL_ND_FOUR_ROW_BY_ROW ((size_t) 511)
r_by_hi|ffts_real_nd.c|rows||||r32x1022:-1 ooob>obbb|#define FFTS_REAL_ND_FOUR_ROW_BY_ROW ((size_t) 512)|#define FFTS_REAL_ND_FOUR_ROW_BY_ROW ((size_t) 513)
r_before|ffts_real_nd.c|rows|$NF_RL|down|B|$NF_RL ooob>oooo|$NF_RROW|        if (m >= FFTS_REAL_ND_FOUR_ROW_BY_ROW) {
r_place|ffts_real_nd.c|rows||||$NF_RL ooob>obob|$NF_RROW|        if (m >= FFTS_REAL_ND_FOUR_ROW_BY_ROW && (uintptr_t) out > (uintptr_t) in) {"
# defects of the sizes 2^a * 3^b * 5^c, one line of src/ffts_mixed.c each (S8.mixed, every tier), <name>|<the sizes N of
# the kind mixed whose runs differ from the model, a condition as lib.sh mixed_where takes it, * if the run says
# nothing>|<ok or over: the numeric error bound of these runs, *>|<the 1-D sizes N of e2e/nd_bufs.c that are flagged, a
# condition, or *>|<their cases:flags, or ->|<line>|<replacement>, with !! for two bars. The kind bluestein must
# differ from the model at exactly the sizes whose transforms inside have a length that satisfies the first condition (lib.sh
# chirp_mixed), but for path, which it must see in any way, and nothing is said about it with ws and buf. For every a:
#   digits   the digits of the sequence number not reversed: every size with two passes or more after the first step
#   order    reversed, but with the factors in the wrong order: every size with passes of 3 and of 5 there
#   lane     two of the four lanes of the twiddles computed for the other two outputs
#   pass3    the sign of one product in the butterfly of 3
#   pass5    the same in that of 5
#   unfused  both products of the real part of a twiddle sum rounded: no error, so only the model sees it. 3 and 5 points have
#            no twiddles, and the two of 6 points, with the real parts 1/2 and -1/2, change no word of these inputs
#   round    the wrong product of the imaginary part rounded: the same, but it shows at 6 points too
#   path     the sizes with one factor 7 too, which no pass takes
#   narrow   the odd sizes left to Bluestein's algorithm: right, but not this method, and with a larger error
#   ws, buf  a block of the plan 32 bytes short: the harness, without the zones, can do anything. The buffer program gives
#            a zone its value back, so the last twiddles are lost too. The first step of 3, 5 and 6 points alone leaves room
#            in ws, and a single transform does not use buf
# For a >= 2:
#   column   one word of the last column of the gather taken from the row before: only a = 2 uses this loop
#   kind     the first pass after those of the parts taken for the first one of all, so it reads the values as interleaved:
#            the sizes with passes in parts and after them
#   early    a write to the output before the input is read
# For a < 2, the first step:
#   single   a single transform reads its first value only
#   s_place  the results of a single one in the order of the transforms inside it
#   f_twid   the twiddles of the output before
#   f_one    the output 0 times 1: the same number, but an infinity becomes a NaN. So this one runs with the special values
#            (-s -z), and where a later pass makes a NaN of the infinity anyway, nothing shows. These sizes are those at
#            which scaffold/mixed_model.c differs from itself with that product
#   seq      the last vector begins one transform too early, so the last transform is missing
#   scatter  the value of one lane written for another one too
#   pad      the results of the fourth transform, that of zeros, in the place of the first one
#   pad_room no room for these results
#   place    the sequence for each place in the plan, not the place for each sequence: the same where the order of the
#            factors does not matter
#   early_s  as early. With three transforms the input has been copied by then
# and the passes after it:
#   overlap  the last vector begins one output too early, so the last output is missing, in the first step too
#   table    the twiddles of the last vector not those of its outputs
#   advance  the twiddles of the next pass looked for where they would be without that overlap
#   kind_s   as kind
#   half1    the passes after the parts begin with the first half of the buffer, wrong after an odd number of passes
#   half2    they begin with the second half, wrong after an even one
#   part     the passes in parts always on the first part
#   second   no second half of the buffer for two passes
#   last     the last one of two passes or more writes to the buffer and not to the output
# FFTS_MIXED_PART is no defect at any value: it changes the order of the work and no word of the result
MX_PLANTS='digits|T >= 2|over|0|-|            seq += rest / size * step;|            seq += rest / size * size;
order|U && V|over|0|-|        for (k = passes; k-- > p->i1; ) {|        for (k = p->i1; k < passes; k++) {
lane|T|over|0|-|            ffts_cexp_32f((i + j * step) * r, L * R, z);|            ffts_cexp_32f((i + (j & 1) * step) * r, L * R, z);
pass3|B|over|0|-|    b->re = V4SF_MLS(mr, di, s);|    b->re = V4SF_MLA(mr, di, s);
pass5|C|over|0|-|    V4SF nr2 = V4SF_MLS(V4SF_MUL(dr1, s2), dr2, s1);|    V4SF nr2 = V4SF_MLA(V4SF_MUL(dr1, s2), dr2, s1);
unfused|N > 6|ok|0|-|    z.re = V4SF_MLS(V4SF_MUL(a.re, re), a.im, im);|    z.re = V4SF_SUB(V4SF_MUL(a.re, re), V4SF_MUL(a.im, im));
round|N > 5|ok|0|-|    z.im = V4SF_MLA(V4SF_MUL(a.re, im), a.im, re);|    z.im = V4SF_MLA(V4SF_MUL(a.im, re), a.re, im);
path|0|ok|0|-|    return N == 1;|    return N == 1 !! N == 7;
narrow|A == 0|over|0|-|    if (!(N & (N - 1)))|    if (!(N & (N - 1)) !! N % 2)
ws|*|*|T !! F > 6|apart inplace up down:M B|    p->ws = ffts_aligned_malloc(room * sizeof(float));|    p->ws = ffts_aligned_malloc((room - 8) * sizeof(float));
buf|*|*|S > 1|apart inplace up down:M|    p->buf = ffts_aligned_malloc(2 * room * sizeof(float));|    p->buf = ffts_aligned_malloc(2 * (room - 4) * sizeof(float));
column|A == 2|over|0|-|        o[7] = in3[2 * i + 1];|        o[7] = in2[2 * i + 1];
kind|A >= 2 && K && K < T|over|0|-|            const int kind = 2 * (k == 0) + (k + 1 == passes);|            const int kind = 2 * (k == from) + (k + 1 == passes);
early|0|ok|A >= 2|inplace up down:B|    ffts_mixed_gather(in, buf, P, N / P);|    out[2] = 0.0f; ffts_mixed_gather(in, buf, P, N / P);
single|A < 2 && S == 1|over|0|-|            z[i] = (S == 1) ? ffts_mixed_load1(in + 2 * i) : ffts_mixed_load(in + 2 * (at + S * i), 0);|            z[i] = (S == 1) ? ffts_mixed_load1(in) : ffts_mixed_load(in + 2 * (at + S * i), 0);
s_place|S == 1 && F > 5|over|0|-|                    ffts_mixed_store1(buf + 2 * (r * L + i), v[r]);|                    ffts_mixed_store1(buf + 2 * (i * R + r), v[r]);
f_twid|F > 5|over|0|-|            ffts_mixed_twiddles(w + 8 * (R - 1) * (i - 1), i, 0, L / R, R, sign);|            ffts_mixed_twiddles(w + 8 * (R - 1) * (i - 1), i - 1, 0, L / R, R, sign);
f_one|=3 5 6 9 10 15 18 27 30 25 45 50 54 75 81 90 125 150 243 270 625|*|0|-|            for (r = 1; r < R && i; r++, w += 8)|            for (r = 1; r < R && !i; r++) { static const FFTS_ALIGN(16) float one[2][8] = { { 1, 1, 1, 1, -0.0f, -0.0f, -0.0f, -0.0f }, { 1, 1, 1, 1 } }; v[r] = ffts_mixed_mul(v[r], one[inv]); } for (r = 1; r < R && i; r++, w += 8)
seq|A < 2 && S > 3|over|*|*|        const size_t at = (S == 1) ? 0 : FFTS_MIXED_AT(s, S);|        const size_t at = (S == 1) ? 0 : (s + 4 <= S) ? s : S - 5;
scatter|A < 2 && S > 1|over|0|-|    vst1_f32(p + is[1], vget_high_f32(t.val[0]));|    vst1_f32(p + is[1], vget_low_f32(t.val[0]));
pad|A < 2 && S == 3|over|0|-|        p->is[i] = 2 * L * i;|        p->is[i] = 0;
pad_room|*|*|A < 2 && S == 3|apart inplace up down:M|        room = L * places;|        room = L * S;
place|A < 2 && U && V|over|0|-|            p->is[seq] = 2 * L * i;|            p->is[i] = 2 * L * seq;
early_s|0|ok|A < 2 && S != 3|inplace up down:B|    switch (first) {|    out[2] = 0.0f; switch (first) {
overlap|A < 2 && T|over|*|*|#define FFTS_MIXED_AT(i, L) ((i) + 4 <= (L) ? (i) : (L) - 4)|#define FFTS_MIXED_AT(i, L) ((i) + 4 <= (L) ? (i) : (L) - 5)
table|A < 2 && T|over|0|-|            ffts_mixed_twiddles(w, FFTS_MIXED_AT(i, L), 1, L, R, sign);|            ffts_mixed_twiddles(w, i, 1, L, R, sign);
advance|A < 2 && T >= 2|over|0|-|        w += FFTS_MIXED_PASS_WS(L, R);|        w += 2 * L * (R - 1);
kind_s|A < 2 && K < T|over|0|-|            const int kind = 2 * (k == p->i1) + (k + 1 == passes);|            const int kind = 2 * (k == from) + (k + 1 == passes);
half1|A < 2 && K < T && K % 2|over|0|-|    if ((k - p->i1) % 2) {|    if (0) {
half2|A < 2 && K < T && K % 2 == 0|over|0|-|    if ((k - p->i1) % 2) {|    if (1) {
part|A < 2 && K < T|over|*|*|        ffts_mixed_run_steps(p, a + 2 * i, b + 2 * i, out + 2 * i, part, p->i1, k, inv);|        ffts_mixed_run_steps(p, a, b, out + 2 * i, part, p->i1, k, inv);
second|*|*|A < 2 && T == 2|apart inplace up down:M|        if (p->i1 + 1 < passes)|        if (p->i1 + 2 < passes)
last|A < 2 && T > 1|over|*|*|            step(a, (kind & 1) ? out : b, w, L, n / (R * L), inv);|            step(a, (kind == 3) ? out : b, w, L, n / (R * L), inv);'
# defects of the length M of the transforms inside Bluestein's algorithm and of what depends on it, one line of
# src/ffts_mixed.c or src/ffts_chirp_z.c each (S8.chirp, every tier), <name>|<build>|<source>|<how often the line occurs>|
# <the sizes N of the kind bluestein whose runs change, a condition as lib.sh chirp_where takes it, * if the run says
# nothing>|<ok or over: the numeric error bound of these runs, *>|<the sizes N of e2e/chirp.c with another length than the
# table, a condition>|<those with a flag in another case, a condition>|<these cases:flags>|<the flag of the lines that are not
# for a size of the table: S other lengths, L the largest size, - none>|<line>|<replacement>. The runs are compared with those of the model (lut) or of the unchanged build (gen).
#   long     M >= 2N - 1: right, but longer than necessary wherever 2N - 2 is a length of the rule. So only the length and the
#            last bits show it
#   short    M >= 2N - 4: the ends of the two sequences overlap wherever that is a length of the rule. (M >= 2N - 3 is the
#            rule itself, because every M is even)
#   nine_lo, nine_hi, five_lo, five_hi, three_lo, three_hi   the smallest length of each kind halved and doubled, and
#   nine, five, three   the kind left out: right too, so only the length and the last bits show it
#   pad      one zero too few behind the input; pad0: none at all. In both directions of the transform
#   mid      one zero too few in the middle of the chirp, where there are any, from M = 2N on; mid0: none. A block of the C
#            library can hold zeros by chance, so only e2e/chirp.c, which fills every block, says something
#   scale    the results divided by the power of two of the other builds and not by M
#   limit    no check of the largest size, so that 2^27 + 1 has a length that ffts_init_1d takes
#   generic  the lengths of the AArch64 NEON build in the generic C build
CH_PLANTS='long|lut|ffts_mixed.c|1|1 288 80 1536|ok|1 288 80 1536|-||S|    const size_t n = 2 * N - 2;|    const size_t n = 2 * N - 1;
short|lut|ffts_mixed.c|1|4 288 80 1536|over|4 288 80 1536|=34 42 66 82 130 146 258 290 322 514 578 642 770 1026 1154 1282|dft:D|S|    const size_t n = 2 * N - 2;|    const size_t n = 2 * N - 4;
nine_lo|lut|ffts_mixed.c|1|2 144 80 1536|ok|2 144 80 1536|-||S|    {  9,  288 },|    {  9,  144 },
nine_hi|lut|ffts_mixed.c|1|2 576 80 1536|ok|2 576 80 1536|-||S|    {  9,  288 },|    {  9,  576 },
nine|lut|ffts_mixed.c|1|2 0 80 1536|ok|2 0 80 1536|-||S|    {  9,  288 },|    {  9, (size_t) -1 },
five_lo|lut|ffts_mixed.c|1|2 288 40 1536|ok|2 288 40 1536|-||S|    { 10,   80 },|    { 10,   40 },
five_hi|lut|ffts_mixed.c|1|2 288 160 1536|ok|2 288 160 1536|-||S|    { 10,   80 },|    { 10,  160 },
five|lut|ffts_mixed.c|1|2 288 0 1536|ok|2 288 0 1536|-||S|    { 10,   80 },|    { 10, (size_t) -1 },
three_lo|lut|ffts_mixed.c|1|2 288 80 768|ok|2 288 80 768|-||S|    { 12, 1536 }|    { 12,  768 }
three_hi|lut|ffts_mixed.c|1|2 288 80 3072|ok|2 288 80 3072|-||S|    { 12, 1536 }|    { 12, 3072 }
three|lut|ffts_mixed.c|1|2 288 80 0|ok|2 288 80 0|-||S|    { 12, 1536 }|    { 12, (size_t) -1 }
pad|lut|ffts_chirp_z.c|2|all|over|-|all|dft again apart inplace overlap:D B|-|    for (; i < M; ++i)|    for (; i < M - 1; ++i)
pad0|lut|ffts_chirp_z.c|2|all|over|-|all|dft again apart inplace overlap:D B|-|    for (; i < M; ++i)|    for (; i < N; ++i)
mid|lut|ffts_chirp_z.c|1|*|*|-|!1 288 80 1536|dft:D|-|    for (; i <= M - N; ++i)|    for (; i < M - N; ++i)
mid0|lut|ffts_chirp_z.c|1|*|*|-|!1 288 80 1536|dft:D|-|    for (; i <= M - N; ++i)|    for (; i < N; ++i)
scale|lut|ffts_chirp_z.c|1|1 0 0 0|over|-|1 0 0 0|dft:D|-|    reciprocal_M = 1.0f / M;|    reciprocal_M = 1.0f / ffts_next_power_of_2(2*N-1);
limit|lut|ffts_chirp_z.c|1|-|ok|-|-||L|    if (N > FFTS_MAX_N / 2) {|    if (0) {
generic|gen|ffts_mixed.c|1|1 0 0 0|ok|1 0 0 0|-||S|#define FFTS_MIXED_CHIRP 0|#define FFTS_MIXED_CHIRP 1'
# defects of the transforms of 32 and 64 points, one line of src/ffts_small.c each (S8.small, every tier), <name>|<the
# sizes N of the kind c1d whose runs differ from the model, - for none, * if the run says nothing>|<ok or over: the numeric
# error bound of these runs, *>|<what lib.sh small_flags must print for e2e/small.c>|<the patterns of that program whose
# words differ from those of the library under test, as lib.sh small_words prints them, *>|<line>|<replacement>
#   sign4, sign8  a wrong sign in the butterfly of 4 and in that of 8
#   lane       the imaginary parts of the factors with the lanes of each half exchanged
#   transpose  two lanes exchanged in one vector of the transposed four
#   unfused    both products of the real part of a product with a factor rounded: no error, so only the model sees it
#   round      the wrong product of the imaginary part rounded: the same
#   unfused_h  the real part of a product with sqrt(1/2) rounded before it is added: the same; an impulse shows nothing
#   half       sqrt(1/2) one unit in the last place too large: the same
#   ulp32, ulp64  the same for one value of each table, which the check of the table sees too
#   minus0     the sine of 0 with the other sign: only an input of zeros shows it, and the check of the table
#   one        the values n = 0 not multiplied by 1 - 0*i: the same number, but the sign of a zero, and an infinity becomes a
#              NaN. Only inputs of zeros and those with infinities show it
#   order32, order64  neighbouring vectors of the output exchanged
#   exchange   one store of the inverse transform without the exchange of the parts
#   early32, early64  a write to the output before all of the input is read
#   align      the input read from the address below that is a multiple of 16
#   overread   four bytes behind the 32 input values read: stops at the inaccessible page behind the input
#   overwrite  the same written behind the output, for 32 points
#   fpcr       the FPCR changed
#   abi        x28 changed; what follows is undefined, so only the first flagged line counts
#   fpcr4, abi4  the FPCR changed in the kernels for four columns, and v8 in the function that calls them, which itself does
#              not save it. Only the 2-D transforms call them; their other defects are in NF_PLANTS
#   tables     a table in the plan
SM_PLANTS='sign4|32|over|32;dft;D|all|    x[1] = ffts_small_subi(b, d);|    x[1] = ffts_small_addi(b, d);
sign8|32 64|over|32 64;dft;D|all|    x[3] = ffts_small_mls(b2, u, h);|    x[3] = ffts_small_mla(b2, u, h);
lane|32 64|over|32 64;dft;D|all|    V4SF im = V4SF_LD(w + 4);|    V4SF im = vrev64q_f32(V4SF_LD(w + 4));
transpose|32 64|over|32 64;dft;D|all|    *b = vreinterpretq_f32_f64(vtrn1q_f64(t, v));|    *b = vreinterpretq_f32_f64(vtrn1q_f64(v, t));
unfused|32 64|ok|;;|uniform,wide,sparse,impulse,tiny,huge,special|    z.re = vfmsq_f32(V4SF_MUL(a.re, re), a.im, im);|    z.re = V4SF_SUB(V4SF_MUL(a.re, re), V4SF_MUL(a.im, im));
round|32 64|ok|;;|uniform,wide,sparse,impulse,tiny,huge,special|    z.im = vfmaq_f32(V4SF_MUL(a.re, im), a.im, re);|    z.im = vfmaq_f32(V4SF_MUL(a.im, re), a.re, im);
unfused_h|32 64|ok|;;|uniform,wide,sparse,tiny,huge,special|    z.re = vfmaq_f32(a.re, b.re, c);|    z.re = V4SF_ADD(a.re, V4SF_MUL(b.re, c));
half|32 64|ok|;;|uniform,wide,sparse,impulse,tiny,huge,special|    const V4SF h = vdupq_n_f32(0.707106781186547524f);|    const V4SF h = vdupq_n_f32(0.70710683f);
ulp32|32|ok|32;table;T|uniform,wide,sparse,impulse,tiny,huge,special|    -0.707106781186547524f, -0.195090322016128268f, 0.382683432365089772f, 0.831469612302545237f|    -0.707106781186547524f, -0.195090322016128268f, 0.382683432365089772f, 0.83146966f
ulp64|64|ok|64;table;T|uniform,wide,sparse,impulse,tiny,huge,special|    1.0f, 0.995184726672196886f, 0.980785280403230449f, 0.956940335732208865f,|    1.0f, 0.99518478f, 0.980785280403230449f, 0.956940335732208865f,
minus0|-|ok|64;table;T|zeros|    -0.0f, -0.098017140329560602f, -0.195090322016128268f, -0.290284677254462368f,|    0.0f, -0.098017140329560602f, -0.195090322016128268f, -0.290284677254462368f,
one|-|ok|;;|zeros,special|            x[k] = ffts_small_mul(x[k], ws + 56 * g + 8 * (k - 1));|            { ffts_small_cpx y = x[k]; x[k] = ffts_small_mul(y, ws + 56 * g + 8 * (k - 1)); if (!g) { x[k].re = vcopyq_laneq_f32(x[k].re, 0, y.re, 0); x[k].im = vcopyq_laneq_f32(x[k].im, 0, y.im, 0); } }
order32|32|over|32;dft;D|all|        ffts_small_store(out + 8 * k, x[k], inv);|        ffts_small_store(out + 8 * (k ^ 1), x[k], inv);
order64|64|over|64;dft;D|all|            ffts_small_store(out + 16 * k + 8 * g, x[k], inv);|            ffts_small_store(out + 16 * (k ^ 1) + 8 * g, x[k], inv);
exchange|64|over|64:+1;dft;D|uniform,wide,sparse,impulse,tiny,huge,special|            ffts_small_store(out + 16 * k + 8 * g, x[k], inv);|            ffts_small_store(out + 16 * k + 8 * g, x[k], inv && k + g);
early32|-|ok|32;inplace up down;B|-|        ffts_small_cpx *y = x + 4 * g;|        ffts_small_cpx *y = x + 4 * g; if (g) V4SF_ST(out + 8, y[-4].re);
early64|-|ok|64;inplace up down;B|-|            x[k] = ffts_small_load(in + 16 * k + 8 * g, inv);|            { x[k] = ffts_small_load(in + 16 * k + 8 * g, inv); if (k == 7 && !g) V4SF_ST(out + 8, x[0].re); }
align|-|ok|32 64;apart inplace up down;B|-|    V4SF2 t = V4SF2_LD(p);|    V4SF2 t = V4SF2_LD((const float*) ((uintptr_t) p & ~(uintptr_t) 15));
overread|-|ok|;;;exit 139 after 32 -1 i3<|*|    ffts_small_butterfly8(x);|    ffts_small_butterfly8(x); (void) *(const volatile float*) (in + 64);
overwrite|*|*|32:-1;apart inplace;G;exit 139 after 32 -1 i3<|*|        ffts_small_store(out + 8 * k, x[k], inv);|        { ffts_small_store(out + 8 * k, x[k], inv); if (k == 7) out[64] = 1.0f; }
fpcr|*|*|32 64;abi abi2d words;A C|*|    const V4SF h = vdupq_n_f32(0.707106781186547524f);|    const V4SF h = vdupq_n_f32(0.707106781186547524f); __asm__ __volatile__ ("msr fpcr, %0" : : "r" ((uint64_t) 1 << 24));
abi|*|*|first 64 -1 abi chk=A|*|            float *b = buf + 32 * g + 8 * k;|            float *b = buf + 32 * g + 8 * k; __asm__ __volatile__ ("mov x28, #0");
fpcr4|-|ok|32 64;abi2d;A|-|        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4;|        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4; __asm__ __volatile__ ("msr fpcr, %0" : : "r" ((uint64_t) 1 << 24));
abi4|-|ok|32 64;abi2d;A|-|    const size_t rest = w % 4;|    const size_t rest = w % 4; __asm__ __volatile__ ("fmov d8, xzr");
tables|-|ok|64;plan;F|-|        p->ee_ws = (void*) ffts_small_ws64;|        p->ee_ws = (void*) ffts_small_ws64; p->is = (ptrdiff_t*) calloc(1, sizeof(*p->is));'
# two of them in e2e/symmetry.c at the small sizes (S8.small_symmetry), <name>|<the identities of SYM_SMALL that it
# breaks>|<one that must be above the bound rms <= 1>. Only the bound sees the second one
SM_SYM='exchange|ends swap|swap
lane||real'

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
                patch sha256sum timeout xargs readelf objdump aarch64-linux-gnu-objdump arm-linux-gnueabihf-objdump; do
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
    st=0; r=$(cd "$HERE/oracle" && printf '%s\n' "$REF_SHA" | sha256sum --check --strict 2>&1) || st=$?
    verdict S0.oracle_ref 2 "$st" "the oracle's C model of the kernels (oracle/ref.c, ref.h, with their licence header) equals its pinned sha256: $(tr '\n' ' ' <<< "$r")"
    info "S0 checks: $(since "$t")"
fi

# ==============================================================================================================
# sources of the work tree, builds, harness binaries, runs (all stages at once, in parallel)
if on S0 || on S1 || on S3 || on S4 || on S6 || on S7 || on R || on S8 || on RT; then
echo "== builds and harness runs"
t=$(date +%s)
if on J || on S1 || on S6 || on S7 || on R; then
    mkdir -p "$WORK/src/b"
    (cd "$REPO" && git ls-files -z --cached --others --exclude-standard |
        while IFS= read -r -d '' f; do if [ -e "$f" ] || [ -L "$f" ]; then printf '%s\0' "$f"; fi; done |
        tar --null --no-recursion -T - -cf -) | tar -x -C "$WORK/src/b" || die "cannot copy the work tree"
fi
if on AB; then
    # the base of stage AB: the release tag, never the work tree
    git -C "$REPO" archive "$AB_TAG" | tar -x -C "$WORK/src" --one-top-level=ab0 || die "git archive $AB_TAG"
fi
if on S1 || on S6; then
    # the plain form of the x kernels, before the builds that contain it: PXS, a copy of the generator's x48.S under the
    # name of the kernel source. If the generator fails there is no PXS, and every criterion of the plain form fails
    mkdir -p "$WORK/s1/plain"
    { "${GENX[@]}" --form plain --out "$WORK/s1/plain/gen" > "$WORK/log/s1_plain.txt" 2>&1 &&
        cp "$WORK/s1/plain/gen/x48.S" "$PXS"; } || info "gen_x48.py --form plain failed: $(tail -n 1 "$WORK/log/s1_plain.txt" 2> /dev/null | cut -c1-160)"
fi
PATCH_PLAIN=-; PATCH_MODEL=-
if on S6 || on AB; then
    # the sources of the plain and of the model library: copies of the work tree with the real loops of src/ffts_real.c
    # and the fused operations of src/ffts_mixed.c patched and, in the plain one, the kernels of src/ffts_small.c and the
    # lengths of src/ffts_mixed.c for Bluestein's algorithm off,
    # each patch with --fuzz=0 (S6.plain.patch, S6.model.patch). A patch that does not apply leaves its tree out, so its builds and every criterion on them fail. The model has
    # scaffold/mixed_model.c in the place of src/ffts_mixed.c and scaffold/small_model.c in that of src/ffts_small.c
    ptree() {   # ptree <tree> <patch>...: src/<tree> = the work tree with these patches/ applied; prints ok or failed
        local t=$WORK/src/$1 p
        cp -a "$WORK/src/b" "$t"
        for p in "${@:2}"; do
            if ! patch -s -d "$t" -p1 --fuzz=0 < "$HERE/patches/$p.patch" >> "$WORK/log/patch.$1.log" 2>&1; then
                mv "$t" "$WORK/src/failed.$1"; echo failed; return
            fi
        done
        echo ok
    }
    PATCH_PLAIN=$(ptree plain plain); PATCH_MODEL=$(ptree model plain model)
    if [ "$PATCH_MODEL" = ok ]; then
        for f in mixed small; do cp "$HERE/scaffold/${f}_model.c" "$WORK/src/model/src/ffts_$f.c"; done
    fi
fi
if on S1; then
    # the kernel regeneration of S1 (the copy's regen.sh, so its default include directory is the copy's src/), in the
    # background while the builds run; no build uses its output, S1 compares the committed sources with it, and PXS with
    # the plain source it writes (--plain)
    { st=0; bash "$WORK/src/b/tools/neon64/regen.sh" "$WORK/s1/gen" --plain > "$WORK/log/s1_regen.txt" 2>&1 || st=$?
      echo "$st" > "$WORK/log/s1_regen.rc"; } &
fi
if on S3 || { on S6 && [ "$FULL" = 1 ]; }; then
    # the golden vectors of S3 and of the full tier's S6 (gen_golden.sh builds its own a32 from b22d839), in the
    # background while the builds run
    { st=0; bash "$HERE/oracle/gen_golden.sh" "$WORK/g" > "$WORK/log/s3_golden.txt" 2>&1 || st=$?
      echo "$st" > "$WORK/log/s3_golden.rc"; } &
fi
EDIT_A32R=-
if on R; then
    # ARM32 with the C real loops: a copy of the work tree with the four ARM32 inline assembly blocks of src/ffts_real.c
    # turned off, as patches/a32n.patch does it in the reference a32n, so that its real transforms have references, and
    # with the zero in the imaginary part of output 0 that the C loops need, as in patches/plain.patch
    cp -a "$WORK/src/b" "$WORK/src/a32r"
    # Without exactly five edited lines there is no such tree, and every criterion on it fails
    EDIT_A32R=$(layout_mutate "$WORK/src/b/src/ffts_real.c" "$WORK/src/a32r/src/ffts_real.c" \
        '#if defined(HAVE_NEON) && defined(__arm__)' '#if 0' '#if !defined(HAVE_NEON) && !HAVE_SSE3' '#if 1')
    [ "$EDIT_A32R" = 5 ] || mv "$WORK/src/a32r" "$WORK/src/failed.a32r"
fi
PLANT_CONTRACT=-; PLANT_ALLOC=-; PLANT_LAYOUTB=-; PLANT_NDEF=-; PLANT_NELF=-; PLANT_NFP=-
if on S8; then
    # full tier, a copy of CMakeLists.txt for the S8 control of 32-bit ARM Android: its floating-point policy for AArch64
    # only
    if [ "$FULL" = 1 ]; then
        cp -a "$WORK/src/b" "$WORK/src/nfp"
        PLANT_NFP=$(layout_mutate "$WORK/src/b/CMakeLists.txt" "$WORK/src/nfp/CMakeLists.txt" \
            'if((FFTS_TARGET_AARCH64 OR ANDROID) AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")' \
            'if(FFTS_TARGET_AARCH64 AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")')
    fi
    # x86t: the SSE transpose, which moves whole blocks of 8 x 8, for every shape
    cp -a "$WORK/src/b" "$WORK/src/x86t"
    PLANT_X86T=$(LC_ALL=C layout_mutate "$WORK/src/b/src/ffts_transpose.c" "$WORK/src/x86t/src/ffts_transpose.c" \
        '    if (!(w % TSIZE) && !(h % TSIZE)) {' '    if (w > 0 && h > 0) {')
    # x86mx: the power-of-two transforms of the sizes 2^a * 3^b * 5^c straight to an output without alignment
    cp -a "$WORK/src/b" "$WORK/src/x86mx"
    PLANT_X86MX=$(LC_ALL=C layout_mutate "$WORK/src/b/src/ffts_mixed.c" "$WORK/src/x86mx/src/ffts_mixed.c" \
        '            if ((uintptr_t) out % 16) {' '            if (0) {')
    PLANT_ALLOCF=
    while IFS='|' read -r p f a b; do
        cp -a "$WORK/src/b" "$WORK/src/af_$p"
        PLANT_ALLOCF=$PLANT_ALLOCF$(LC_ALL=C layout_mutate "$WORK/src/b/src/$f" "$WORK/src/af_$p/src/$f" "${a//!!/||}" "${b//!!/||}")
    done <<< "$ALLOC_PLANTS"
    # the copies of the work tree for the controls of the sanitizer build
    PLANT_MEM=""
    while IFS='|' read -r p s f1 t1; do
        cp -a "$WORK/src/b" "$WORK/src/mem_$p"
        PLANT_MEM="$PLANT_MEM$(LC_ALL=C layout_mutate "$WORK/src/b/src/$s" "$WORK/src/mem_$p/src/$s" "$f1" "$t1")"
    done <<< "$MEM_PLANTS"
    # copies of the work tree's CMakeLists.txt for the S8 controls of the default checks of S2 and R: the defaults of
    # ENABLE_NEON swapped (OFF on AArch64 Linux and on Android, ON elsewhere), and the condition of the default without
    # its Apple and Windows exclusions (ON on every AArch64 target)
    cp -a "$WORK/src/b" "$WORK/src/ndef"; cp -a "$WORK/src/b" "$WORK/src/nelf"
    PLANT_NDEF=$(layout_mutate "$WORK/src/b/CMakeLists.txt" "$WORK/src/ndef/CMakeLists.txt" \
        '  set(FFTS_ENABLE_NEON_DEFAULT ON)' '  set(FFTS_ENABLE_NEON_DEFAULT OFF)' \
        '  set(FFTS_ENABLE_NEON_DEFAULT OFF)' '  set(FFTS_ENABLE_NEON_DEFAULT ON)')
    PLANT_NELF=$(layout_mutate "$WORK/src/b/CMakeLists.txt" "$WORK/src/nelf/CMakeLists.txt" \
        'if(FFTS_TARGET_AARCH64 AND NOT APPLE AND NOT WIN32)' 'if(FFTS_TARGET_AARCH64)' \
        'endif(FFTS_TARGET_AARCH64 AND NOT APPLE AND NOT WIN32)' 'endif(FFTS_TARGET_AARCH64)')
fi
# the toolchain files of the AArch64 configures that CMake treats as Apple (Darwin) and Windows targets (R, S8): the GNU
# cross compiler of aarch64-gnu.cmake, try_compile as static libraries (no link), configure only
if on R; then
    for s in mac:Darwin:arm64 win:Windows:ARM64; do
        IFS=: read -r sb sn sp <<< "$s"
        printf 'set(CMAKE_SYSTEM_NAME %s)\nset(CMAKE_SYSTEM_PROCESSOR %s)\nset(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)\nset(CMAKE_ASM_COMPILER aarch64-linux-gnu-gcc)\nset(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)\n' \
            "$sn" "$sp" > "$WORK/log/tc64_$sb.cmake"
    done
fi
if on R; then
    # a build on a 32-bit ARM machine, as CMake sees it: not a cross build, and its test programs run (under qemu-arm)
    printf '%s\n' 'set(CMAKE_SYSTEM_NAME Linux)' 'set(CMAKE_SYSTEM_PROCESSOR armv7l)' 'set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc)' \
        'set(CMAKE_ASM_COMPILER arm-linux-gnueabihf-gcc)' 'set(CMAKE_CROSSCOMPILING FALSE)' \
        'set(CMAKE_CROSSCOMPILING_EMULATOR qemu-arm -L /usr/arm-linux-gnueabihf)' > "$WORK/log/tc32_native.cmake"
fi
if on S8 && [ "$FULL" = 1 ]; then
    # planted defects of the full-tier S8 controls, in copies of the work tree: CMakeLists.txt without its
    # -ffp-contract=off line, and ffts_aligned_malloc without the aligned_alloc size rounding (as upstream)
    cp -a "$WORK/src/b" "$WORK/src/contract"; cp -a "$WORK/src/b" "$WORK/src/noalloc"
    sed -i '/^  set(CMAKE_C_FLAGS "\${CMAKE_C_FLAGS} -ffp-contract=off")$/d' "$WORK/src/contract/CMakeLists.txt"
    sed -i 's/^\(    p = \)(size > (size_t) -1 - 31) ? NULL : aligned_alloc(32, (size + 31) & ~(size_t) 31);$/\1aligned_alloc(32, size);/' \
        "$WORK/src/noalloc/src/ffts_internal.h"
    PLANT_CONTRACT=$(diff "$WORK/src/b/CMakeLists.txt" "$WORK/src/contract/CMakeLists.txt" | grep -c '^[<>]' || true)
    PLANT_ALLOC=$(diff "$WORK/src/b/src/ffts_internal.h" "$WORK/src/noalloc/src/ffts_internal.h" | grep -c '^[<>]' || true)
    # the twiddle-table selector forced to layout B on AArch64 with HAVE_NEON (the layout of generic C), for the NEON
    # build of S8
    cp -a "$WORK/src/b" "$WORK/src/layoutb"
    PLANT_LAYOUTB=$(layout_mutate "$WORK/src/b/src/ffts_internal.h" "$WORK/src/layoutb/src/ffts_internal.h" \
        '#if defined(HAVE_NEON) && (defined(__arm__) || defined(__aarch64__))' '#if defined(HAVE_NEON) && defined(__arm__)')
fi
# a32_args (lib.sh) sets A32, the options of b22d839's builds, and A32B, those of the work tree's
a32_args "$TC32" "$FL32V4"; A32V4=("${A32[@]}"); A32V4B=("${A32B[@]}")
a32_args "$TC32"
E3=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DCMAKE_BUILD_TYPE=Release -DDISABLE_DYNAMIC_CODE=ON "-DCMAKE_C_FLAGS=-ffp-contract=off"
    -DCMAKE_EXE_LINKER_FLAGS=-static)
# the library under test: the default AArch64 configure (NEON: the S1 kernels through the default kernel list), plus
# the shared library and the staging prefix of the install smoke test
LUT=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DENABLE_SHARED=ON "-DCMAKE_INSTALL_PREFIX=$WORK/stage")
# the generic C build: the AArch64 configure with -DENABLE_NEON=OFF, plus the shared library
GEN=(-DCMAKE_TOOLCHAIN_FILE="$TC64" -DENABLE_SHARED=ON -DENABLE_NEON=OFF)
CONTRACT=(-DCMAKE_TOOLCHAIN_FILE="$TC64")
NDKA=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a)   # + -DANDROID_PLATFORM
NDKX=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=x86_64 -DANDROID_PLATFORM=android-21)
NDKCC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
NDK_APIS=37; [ "$FULL" = 0 ] || NDK_APIS="21 37"
NDK32=("${NDKA[0]}" -DANDROID_ABI=armeabi-v7a)   # + -DANDROID_PLATFORM: 32-bit ARM Android
if on RT; then
    # the AArch64 toolchain file with GCC 14 as C and assembler compiler, nothing else changed
    TC14=$WORK/rt/aarch64-gnu-gcc14.cmake
    g14=$(printf '%s' "$GCC14" | sed 's/[&#\\]/\\&/g')
    sed -E "s#^(set\(CMAKE_(C|ASM)_COMPILER[[:space:]]+)aarch64-linux-gnu-gcc\)\$#\1$g14)#" "$TC64" > "$TC14"
    c14=$(sed -nE 's/^set\(CMAKE_(C|ASM)_COMPILER[[:space:]]+(.*)\)$/\2/p' "$TC14" | sort | uniq -c | awk '{ print $1, $2 }')
    [ "$c14" = "2 $GCC14" ] && [ "$(diff "$TC64" "$TC14" | grep -c '^>' || true)" -le 2 ] ||
        die "cannot derive the GCC 14 toolchain file from aarch64-gnu.cmake"
    GCC14_LUT=(-DCMAKE_TOOLCHAIN_FILE="$TC14" "${LUT[@]:1}")
    GCC14_GEN=(-DCMAKE_TOOLCHAIN_FILE="$TC14" "${GEN[@]:1}")
fi
BUILDS=()
if on S0; then build a32 "$WORK/src/p" "${A32[@]}" & build a32n "$WORK/src/a32n" "${A32[@]}" & build e3 "$WORK/src/p" "${E3[@]}" &
               BUILDS+=(a32 a32n e3); fi
# the builds whose logs S2 reads for compiler warnings run one compiler at a time, so their messages never interleave:
# glibc, the library under test (lut: the default configure, NEON) and the generic C build (gen: -DENABLE_NEON=OFF);
# the NDK at each API level of the tier, the default configure (ndk<API>: NEON) and -DENABLE_NEON=OFF (ng<API>)
if on S6; then
    BUILD_JOBS=1 build lut "$WORK/src/b" "${LUT[@]}" & BUILD_JOBS=1 build gen "$WORK/src/b" "${GEN[@]}" & BUILDS+=(lut gen)
fi
# AB: the base, with the toolchain file and the options of the library under test (LUT without its staging prefix), and
# with those of the default NDK build at API 37 of S7; the plain library with the latter (the glibc one is nplain of S6)
if on AB; then
    build ab0 "$WORK/src/ab0" "${LUT[@]:0:2}" &
    build ab0n "$WORK/src/ab0" "${NDKA[@]}" -DANDROID_PLATFORM=android-37 -DENABLE_SHARED=ON &
    build nplain37 "$WORK/src/plain" "${NDKA[@]}" -DANDROID_PLATFORM=android-37 -DENABLE_SHARED=ON "-DFFTS_A64_NEON_SOURCES=$NV_PLAIN" &
    BUILDS+=(ab0 ab0n nplain37)
fi
if on S7; then
    for api in $NDK_APIS; do
        BUILD_JOBS=1 build "ndk$api" "$WORK/src/b" "${NDKA[@]}" -DANDROID_PLATFORM=android-$api -DENABLE_SHARED=ON &
        BUILD_JOBS=1 build "ng$api" "$WORK/src/b" "${NDKA[@]}" -DANDROID_PLATFORM=android-$api -DENABLE_SHARED=ON -DENABLE_NEON=OFF &
        BUILDS+=("ndk$api" "ng$api")
    done
    # 32-bit ARM Android, with nothing but the ABI and the API level, and in the full tier the ARM mode and generic C
    for b in $V7B; do
        F=(); case $b in v7am) F=(-DANDROID_ARM_MODE=arm) ;; v7ag) F=(-DENABLE_NEON=OFF) ;; esac
        BUILD_JOBS=1 build "$b" "$WORK/src/b" "${NDK32[@]}" -DANDROID_PLATFORM=android-"$(v7api "$b")" -DENABLE_SHARED=ON "${F[@]}" &
        BUILDS+=("$b")
    done
    if [ "$FULL" = 1 ]; then
        i=0
        for g in $GUARDS; do
            i=$((i + 1)); configure "v7guard$i" "$WORK/src/b" "${NDK32[@]}" -DANDROID_PLATFORM=android-21 "-DCMAKE_C_FLAGS=$g" & BUILDS+=("v7guard$i")
        done
        configure v7guardcfg "$WORK/src/b" "${NDK32[@]}" -DANDROID_PLATFORM=android-21 "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -ffast-math" &
        BUILDS+=(v7guardcfg)
    fi
fi
if on S2 && [ "$FULL" = 1 ]; then
    i=0
    for g in $GUARDS; do i=$((i + 1)); configure "guard$i" "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$TC64" "-DCMAKE_C_FLAGS=$g" & BUILDS+=("guard$i"); done
    configure guardcfg "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$TC64" "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -ffast-math" & BUILDS+=(guardcfg)
fi
# ARM32 on Linux: ra32 config A of the work tree (R; S7 compares the real 2-D transforms of Android with it), ra32n the
# same with the C real loops, ra32g the default configure, the toolchain file alone: generic C (R)
if on R || on S7; then build ra32 "$WORK/src/b" "${A32B[@]}" & BUILDS+=(ra32); fi
# R: x86p, b22d839 for x86-64 with its default options, so with its run-time code, and x86b, the default configure of the
# work tree: the SSE code; for the default of ENABLE_NEON, the AArch64 configures of the work tree as an Apple and as a
# Windows target; R64, the default AArch64 build of the work tree: lut of S6, or one of its own if S6 does not run
R64=lut
if on R; then build ra32n "$WORK/src/a32r" "${A32B[@]}" & build x86p "$WORK/src/p" &
              build ra32g "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$TC32" &
              for s in mac win; do configure "ra64$s" "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$WORK/log/tc64_$s.cmake" & done
              BUILDS+=(ra32n ra32g x86p ra64mac ra64win)
              if ! on S6; then R64=ra64; build ra64 "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$TC64" & BUILDS+=(ra64); fi; fi
if on R || on S7; then build x86b "$WORK/src/b" & BUILDS+=(x86b); fi
# more ways to build for x86-64 Linux (R): with clang, the NDK's, in Release (x86c) and Debug (x86cd), with GCC in Debug
# (x86d) and without the static library (x86o)
if on R; then
    CLX=(-DCMAKE_C_COMPILER="$NDKCC" -DCMAKE_ASM_COMPILER="$NDKCC" -DCMAKE_C_FLAGS=--target=x86_64-linux-gnu)
    build x86c "$WORK/src/b" "${CLX[@]}" -DENABLE_SHARED=ON & build x86cd "$WORK/src/b" "${CLX[@]}" -DCMAKE_BUILD_TYPE=Debug &
    build x86d "$WORK/src/b" -DCMAKE_BUILD_TYPE=Debug & build x86o "$WORK/src/b" -DENABLE_SHARED=ON -DENABLE_STATIC=OFF &
    BUILDS+=(x86c x86cd x86d x86o)
    # as on a 32-bit ARM machine: the default, configured twice, and NEON switched off
    { configure n32d "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$WORK/log/tc32_native.cmake"
      cmake -S "$WORK/src/b" -B "$WORK/b/n32d" >> "$WORK/log/n32d.cfg" 2>&1 || echo again > "$WORK/log/n32d.cfgrc"; } &
    configure n32o "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$WORK/log/tc32_native.cmake" -DENABLE_NEON=OFF &
    BUILDS+=(n32d n32o)
fi
# x86-64 Android, for the emulator: the default configure at API 21. S7 compares its real transforms with x86b
if on S7; then build x64a "$WORK/src/b" "${NDKX[@]}" -DENABLE_SHARED=ON & BUILDS+=(x64a); fi
if on S8; then build x86t "$WORK/src/x86t" & build x86mx "$WORK/src/x86mx" & BUILDS+=(x86t x86mx); fi
# with -march=haswell the compiler fuses multiply-adds in the static code of both trees; the code that b22d839 generates
# at run time has none, so its build leaves it out (x86hp)
if on R && [ "$FULL" = 1 ]; then
    build ra32v4 "$WORK/src/b" "${A32V4B[@]}" & build a32v4p "$WORK/src/p" "${A32V4[@]}" &
    build x86hb "$WORK/src/b" -DCMAKE_C_FLAGS=-march=haswell &
    build x86hp "$WORK/src/p" -DCMAKE_C_FLAGS=-march=haswell -DDISABLE_DYNAMIC_CODE=ON &
    BUILDS+=(ra32v4 a32v4p x86hb x86hp)
fi
if on S8; then
    # the copy with the defaults of ENABLE_NEON swapped: its default AArch64 build, and the default configures of R
    # (ARM32, x86-64, AArch64 as Apple and as Windows); the copy without the Apple and Windows exclusions: its AArch64
    # configures as Apple and as Windows
    build ndef64 "$WORK/src/ndef" -DCMAKE_TOOLCHAIN_FILE="$TC64" & configure ndefa32 "$WORK/src/ndef" -DCMAKE_TOOLCHAIN_FILE="$TC32" &
    configure ndefx86 "$WORK/src/ndef" & BUILDS+=(ndef64 ndefa32 ndefx86)
    # 32-bit ARM Android: the swapped defaults, full tier: -ffast-math without its policy
    configure ndefv7a "$WORK/src/ndef" "${NDK32[@]}" -DANDROID_PLATFORM=android-21 -DENABLE_SHARED=ON & BUILDS+=(ndefv7a)
    if [ "$FULL" = 1 ]; then
        configure nfpv7a "$WORK/src/nfp" "${NDK32[@]}" -DANDROID_PLATFORM=android-21 -DCMAKE_C_FLAGS=-ffast-math & BUILDS+=(nfpv7a)
    fi
    while IFS='|' read -r p _; do
        build "mem_$p" "$WORK/src/mem_$p" "-DCMAKE_C_FLAGS=$MEM_FLAGS" & BUILDS+=("mem_$p")
    done <<< "$MEM_PLANTS"
    while IFS='|' read -r p _; do build "af_$p" "$WORK/src/af_$p" & BUILDS+=("af_$p"); done <<< "$ALLOC_PLANTS"
    for s in mac win; do
        configure "ndef$s" "$WORK/src/ndef" -DCMAKE_TOOLCHAIN_FILE="$WORK/log/tc64_$s.cmake" &
        configure "nelf$s" "$WORK/src/nelf" -DCMAKE_TOOLCHAIN_FILE="$WORK/log/tc64_$s.cmake" &
        BUILDS+=("ndef$s" "nelf$s")
    done
fi
if on S8 && [ "$FULL" = 1 ]; then
    build contract "$WORK/src/contract" "${CONTRACT[@]}" & BUILDS+=(contract)
    for api in 21 37; do build "noalloc$api" "$WORK/src/noalloc" "${NDKA[@]}" -DANDROID_PLATFORM=android-$api & BUILDS+=("noalloc$api"); done
fi
if on RT; then
    # GCC 14: the library under test (gcc14) and the generic C build (gcc14g)
    build gcc14 "$WORK/src/b" "${GCC14_LUT[@]}" & build gcc14g "$WORK/src/b" "${GCC14_GEN[@]}" &
    BUILD_CMAKE=$CMAKE4 build c4lut "$WORK/src/b" "${LUT[@]}" &
    BUILD_CMAKE=$CMAKE4 configure c4a32 "$WORK/src/b" "${A32B[@]}" &
    BUILD_CMAKE=$CMAKE4 configure c4x86 "$WORK/src/b" &
    BUILD_CMAKE=$CMAKE4 configure c4ndk37 "$WORK/src/b" "${NDKA[@]}" -DANDROID_PLATFORM=android-37 &
    BUILDS+=(gcc14 gcc14g c4lut c4a32 c4x86 c4ndk37)
fi
# the other NEON builds, all configured without -DENABLE_NEON (NEON is the default on AArch64 Linux and Android): glibc
# nplain, nmodel (S6) and nscaf (S6, full tier), static and shared, through the override of the kernel list, from the
# patched copies of the work tree; with the default kernel list, the
# BTI builds (S7, full tier: NDK API 37, -mbranch-protection=standard on the C and ASM flags (btik), and on the C flags
# only, linked with -z force-bti (btic)) and the layout-B copy of the work tree (S8, full tier: its own copy of the S1
# kernels); the raw-form builds (S8, full tier), which override the list with NV_RAW: with branch protection (rawb) and
# also linked with -z force-bti (rawf). The reference e3z (S5).
if on S6 && [ "$FULL" = 1 ]; then
    build nscaf "$WORK/src/plain" -DCMAKE_TOOLCHAIN_FILE="$TC64" -DENABLE_SHARED=ON "-DFFTS_A64_NEON_SOURCES=$NV_SCAF" & BUILDS+=(nscaf)
fi
if on S6; then
    build nplain "$WORK/src/plain" -DCMAKE_TOOLCHAIN_FILE="$TC64" -DENABLE_SHARED=ON "-DFFTS_A64_NEON_SOURCES=$NV_PLAIN" &
    build nmodel "$WORK/src/model" -DCMAKE_TOOLCHAIN_FILE="$TC64" -DENABLE_SHARED=ON -DCMAKE_C_FLAGS=-DREF_FUSED "-DFFTS_A64_NEON_SOURCES=$NV_SCAF" &
    build mem_b "$WORK/src/b" "-DCMAKE_C_FLAGS=$MEM_FLAGS" &
    build mem_sse "$WORK/src/b" "-DCMAKE_C_FLAGS=$MEM_FLAGS_SSE" &
    build mem_chirp "$WORK/src/b" "-DCMAKE_C_FLAGS=$MEM_FLAGS -DFFTS_MIXED_CHIRP=1" &
    BUILDS+=(nplain nmodel mem_b mem_sse mem_chirp)
fi
if on S5; then build e3z "$WORK/src/e3z" "${E3[@]}" & BUILDS+=(e3z); fi
if on S8; then
    mkdir -p "$WORK/s8/raw"
    RAWN=$(rawform "$KSRC/neon64_static_x.S" "$WORK/s8/raw/neon64_static_x.S" 2> /dev/null) || RAWN=-
fi
NBTI=(-DANDROID_PLATFORM=android-37 -DENABLE_SHARED=ON "-DCMAKE_C_FLAGS=$BP")
FBTI=("-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,force-bti" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-z,force-bti")
if on S7 && [ "$FULL" = 1 ]; then
    build btik "$WORK/src/b" "${NDKA[@]}" "${NBTI[@]}" "-DCMAKE_ASM_FLAGS=$BP" &
    build btic "$WORK/src/b" "${NDKA[@]}" "${NBTI[@]}" "${FBTI[@]}" &
    BUILDS+=(btik btic)
fi
if on S8 && [ "$FULL" = 1 ]; then
    build rawb "$WORK/src/b" "${NDKA[@]}" "${NBTI[@]}" "-DCMAKE_ASM_FLAGS=$BP" "-DFFTS_A64_NEON_SOURCES=$NV_RAW" &
    build rawf "$WORK/src/b" "${NDKA[@]}" "${NBTI[@]}" "-DCMAKE_ASM_FLAGS=$BP" "${FBTI[0]}" "-DFFTS_A64_NEON_SOURCES=$NV_RAW" &
    build lutb "$WORK/src/layoutb" -DCMAKE_TOOLCHAIN_FILE="$TC64" &
    BUILDS+=(rawb rawf lutb)
fi
wait
info "builds: ${BUILDS[*]} ($(since "$t"))"
for r in a32 a32n e3 x86p a32v4p x86hp ab0 ab0n; do
    case $r in x86p) on R || continue ;; a32v4p | x86hp) on R && [ "$FULL" = 1 ] || continue ;; ab0*) on AB || continue ;; *) on S0 || continue ;; esac
    if ! built $r; then tail -n 5 "$WORK/log/$r.build" 2> /dev/null | indent || true; die "reference build $r failed (log/$r.cfg, log/$r.build)"; fi
done
if on S3; then
    # the golden vectors: reference drift stops the gate here, before anything is compared
    echo "== S3 golden vectors"
    rc=$(cat "$WORK/log/s3_golden.rc" 2> /dev/null || echo missing)
    indent < "$WORK/log/s3_golden.txt" 2> /dev/null || true
    case $rc in
        0) pass S3.golden 4 "oracle/gen_golden.sh (b22d839 + the double_t fix as ARM32 config A, g1_gen with --wrap on the ten neon_static_* kernels under qemu-arm, N = 2^5...2^18): the four files equal oracle/SHA256SUMS; the pin of golden_n32-1024.g1v is the oracle's reference copy" ;;
        3) fail S3.golden 4 "reference drift: a golden file differs from oracle/SHA256SUMS; nothing is compared"
           summary_line
           exit 3 ;;
        *) die "oracle/gen_golden.sh failed (exit $rc, log/s3_golden.txt)" ;;
    esac
fi
if on S1; then
    # the S1 kernels (the committed sources), assembled without and with branch protection (S1 .text, S2, S3, S4, S8)
    for k in e o x; do
        for b in plain bti; do
            F=(); [ "$b" = plain ] || F=(-mbranch-protection=standard)
            aarch64-linux-gnu-gcc "${F[@]}" -c -I"$WORK/src/b/src" "$KSRC/neon64_static_$k.S" -o "$WORK/k/$k.$b.o" \
                > "$WORK/log/k.$k.$b.log" 2>&1 || rm -f "$WORK/k/$k.$b.o"
        done
    done
    # the plain x kernels, the same way (S1, S2, S3, S4, S8)
    for b in plain bti; do
        F=(); [ "$b" = plain ] || F=(-mbranch-protection=standard)
        aarch64-linux-gnu-gcc "${F[@]}" -c -I"$WORK/src/b/src" "$PXS" -o "$WORK/k/px.$b.o" > "$WORK/log/k.px.$b.log" 2>&1 || rm -f "$WORK/k/px.$b.o"
    done
fi
ORC=$HERE/oracle
# the oracle's C objects: its own -O2 -ffp-contract=off, the work tree's headers (the plan layout the kernels assume)
OCF=(-O2 -ffp-contract=off -Wall -Wextra -DHAVE_STDINT_H -DHAVE_STDLIB_H -DHAVE_MALLOC_H
     -DHAVE_POSIX_MEMALIGN -DHAVE_STRING_H -DFFTS_BUILD -include math.h
     -I"$ORC" -I"$WORK/src/b/include" -I"$WORK/src/b/src")
g1c() {  # g1c <name> <kernel objects...>: link g1_check with the provider port and the canary; log in log/link.<name>
         # G1C_FLAGS=-DREF_FUSED: provider ref is the fused model of the x kernels
    local name=$1; shift
    aarch64-linux-gnu-gcc "${OCF[@]}" ${G1C_FLAGS:-} -DKUT_PORT "$ORC/g1_check.c" "$ORC/g1v.c" "$ORC/g1_model.c" "$ORC/kut_ref.c" \
        "$ORC/kut_port.c" "$ORC/ref.c" "$WORK/k/canary64.o" "$@" -static -o "$WORK/h/$name" > "$WORK/log/link.$name" 2>&1 ||
        { rm -f "$WORK/h/$name"; return 1; }
}
if on S3 || on S4; then
    aarch64-linux-gnu-gcc -c "$ORC/canary64.S" -o "$WORK/k/canary64.o" > "$WORK/log/k.canary64.log" 2>&1 || die "cannot assemble oracle/canary64.S"
fi
if on S3; then
    # g1c_plain: the committed e and o kernels with the plain x kernels, and ref.c; g1c_kern: the S1 kernels and the model
    g1c g1c_plain "$WORK/k/e.plain.o" "$WORK/k/o.plain.o" "$WORK/k/px.plain.o" || true
    G1C_FLAGS=-DREF_FUSED g1c g1c_kern "$WORK/k/e.plain.o" "$WORK/k/o.plain.o" "$WORK/k/x.plain.o" || true
    aarch64-linux-gnu-gcc -O2 -ffp-contract=off -Wall -Wextra -I"$WORK/src/p/include" -I"$ORC" "$ORC/g1_e2e.c" "$ORC/g1v.c" \
        "$WORK/b/e3/libffts.a" -lm -static -o "$WORK/h/g1e2e" > "$WORK/log/link.g1e2e" 2>&1 || die "cannot link oracle/g1_e2e.c against e3"
    info "oracle binaries: g1_check with the committed e and o and the plain x kernels $([ -x "$WORK/h/g1c_plain" ] && echo linked || echo 'NOT linked'), with the S1 kernels and the fused model $([ -x "$WORK/h/g1c_kern" ] && echo linked || echo 'NOT linked'), g1_e2e with e3 linked; compiler warnings: $(cat "$WORK/log/link.g1c_plain" "$WORK/log/link.g1c_kern" "$WORK/log/link.g1e2e" 2> /dev/null | grep -c 'warning:' || true)"
fi
if on S3 || { on S6 && [ "$FULL" = 1 ]; }; then
    # the references of the S1 kernels (S3, S6): the verified golden files recorded again with the fused model into
    # g/model (g1rerec_model), and, as the control of the recording itself, with ref.c as it is (g1rerec_c), whose output
    # must be the golden file byte for byte; s3/rerec.<file>.{model,c}.{rc,txt}, s3/rerec.<file>.same
    mkdir -p "$WORK/g/model"
    for b in model c; do
        F=(); [ "$b" = c ] || F=(-DREF_FUSED)
        aarch64-linux-gnu-gcc "${OCF[@]}" "${F[@]}" "$ORC/g1_rerec.c" "$ORC/g1v.c" "$ORC/g1_model.c" "$ORC/kut_ref.c" "$ORC/ref.c" -static \
            -o "$WORK/h/g1rerec_$b" > "$WORK/log/link.g1rerec_$b" 2>&1 || die "cannot link oracle/g1_rerec.c (log/link.g1rerec_$b)"
    done
    rerec() {   # rerec <model|c> <small|big|huge> <output file>
        local s=0
        timeout "$JOB_TIMEOUT" qemu-aarch64 -cpu cortex-a53 "$WORK/h/g1rerec_$1" "$WORK/g/${S3_GOLDEN[$2]}" "$3" > "$WORK/s3/rerec.$2.$1.txt" 2>&1 || s=$?
        echo "$s" > "$WORK/s3/rerec.$2.$1.rc"
    }
    for f in $S3_FILES; do
        rerec model "$f" "$WORK/g/model/${S3_GOLDEN[$f]}" &
        { rerec c "$f" "$WORK/s3/control.$f.g1v"
          s=0; cmp -s "$WORK/g/${S3_GOLDEN[$f]}" "$WORK/s3/control.$f.g1v" || s=1
          echo "$s" > "$WORK/s3/rerec.$f.same"; rm -f "$WORK/s3/control.$f.g1v"; } &
    done
    wait
fi
if on S8; then
    # the runtime controls of the kernel gate: the plain x kernels with one planted defect, linked into g1_check
    for p in "d9|neon_static_x4_f|insert|movi d9, #0" "fz|neon_static_x8_f|insert|mrs x9, fpcr;orr x9, x9, #0x1000000;msr fpcr, x9" \
             "overread|neon_static_x4_f|insert|add x9, x0, #128;ld1 {v16.4s}, [x9]" \
             "oorwrite|neon_static_x4_f|insert|add x9, x0, #128;st1 {v16.4s}, [x9]" \
             "text|neon_static_x4_f|subst|fadd v21.4s, v21.4s, v22.4s=>fsub v21.4s, v21.4s, v22.4s"; do
        IFS='|' read -r nm fn op ins <<< "$p"
        if kplant "$PXS" "$WORK/s8/x_$nm.S" "$fn" "$op" "$ins" &&
           aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$WORK/s8/x_$nm.S" -o "$WORK/s8/x_$nm.o" > "$WORK/log/s8_x_$nm.log" 2>&1; then
            g1c "g1c_$nm" "$WORK/k/e.plain.o" "$WORK/k/o.plain.o" "$WORK/s8/x_$nm.o" || true
        fi
    done
fi
# the union harnesses (S4): the ARM32 writer of each, linked against a32 with the compile flags of that build, and the
# AArch64 checker with the committed e or o or the plain x kernels, the canary and oracle/ref.c, compiled like the oracle
# (the work tree's headers)
KRN=$HERE/kernels
declare -A S4_OBJ=([o]=$WORK/k/o.plain.o [e]=$WORK/k/e.plain.o [x]=$WORK/k/px.plain.o)      # its kernel object
declare -A S4_KSRC=([o]=$KSRC/neon64_static_o.S [e]=$KSRC/neon64_static_e.S [x]=$PXS)       # and that object's source
xh32() {  # xh32 <harness o|e|x>: link the ARM32 writer h/xh_<harness>32; log in log/link.xh_<harness>32
    local F
    F=$(static_flags "$WORK/b/a32")
    # shellcheck disable=SC2086
    arm-linux-gnueabihf-gcc $F "$KRN/${S4_SRC[$1]}.c" "$WORK/b/a32/libffts.a" -lm -static -o "$WORK/h/xh_${1}32" \
        > "$WORK/log/link.xh_${1}32" 2>&1 || { rm -f "$WORK/h/xh_${1}32"; return 1; }
}
xh64() {  # xh64 <name> <harness o|e|x> <kernel object> [<flags>...]: link an AArch64 checker h/<name>; log in log/link.<name>
    local name=$1 h=$2 obj=$3
    shift 3
    aarch64-linux-gnu-gcc "${OCF[@]}" "$@" "$KRN/${S4_SRC[$h]}.c" "$ORC/ref.c" "$WORK/k/canary64.o" "$obj" -static \
        -o "$WORK/h/$name" > "$WORK/log/link.$name" 2>&1 || { rm -f "$WORK/h/$name"; return 1; }
}
if on S4; then
    nl=""
    for h in $S4_HARN; do
        xh32 "$h" || nl="$nl xh_${h}32"
        xh64 "xh_${h}64" "$h" "${S4_OBJ[$h]}" || nl="$nl xh_${h}64"
    done
    # xh_kern64: the x checker with the committed x kernels and the fused model, which it also puts in the place of the
    # ARM32 output of the dump (kernels/xh_x48.c, REF_FUSED)
    xh64 xh_kern64 x "$WORK/k/x.plain.o" -DREF_FUSED || nl="$nl xh_kern64"
    info "union harnesses: ARM32 writers (a32) and AArch64 checkers (committed e and o, plain and committed x kernels) of kernels/{xh_o,xh_e,xh_x48}.c: ${nl:+NOT linked:}${nl:-all linked}; compiler warnings: $(for h in $S4_HARN; do cat "$WORK/log/link.xh_${h}32" "$WORK/log/link.xh_${h}64"; done 2> /dev/null | grep -c 'warning:' || true) (the a32 objects' executable-stack notes included)"
fi
if on S8; then
    # the S8 controls of the union harnesses: copies of the committed e and o and of the plain x kernels with planted
    # defects, linked into the checkers
    s4plant() {   # s4plant <name> <harness o|e|x> {<function> <operation> <argument>}...: kplant applied in turn
        local nm=$1 h=$2 src dst i=0
        shift 2
        src=${S4_KSRC[$h]}
        while [ $# -ge 3 ]; do
            i=$((i + 1)); dst=$WORK/s8/s4_$nm.$i.S
            kplant "$src" "$dst" "$1" "$2" "$3" || return 1
            src=$dst; shift 3
        done
        cp "$src" "$WORK/s8/s4_$nm.S"
        aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$WORK/s8/s4_$nm.S" -o "$WORK/s8/s4_$nm.o" > "$WORK/log/s8_s4_$nm.log" 2>&1 &&
            xh64 "xh_s4_$nm" "$h" "$WORK/s8/s4_$nm.o"
    }
    s4plant eows o neon_static_o_f subst '[x0, #PLAN_OE_WS]=>[x0, #PLAN_EO_WS]' || true
    s4plant i0i1 e neon_static_e_f subst '[x0, #PLAN_I0]=>[x0, #PLAN_SWAPPED]' neon_static_e_f subst '[x0, #PLAN_I1]=>[x0, #PLAN_I0]' \
        neon_static_e_f subst '[x0, #PLAN_I1]=>[x0, #PLAN_I0]' neon_static_e_f subst '[x0, #PLAN_SWAPPED]=>[x0, #PLAN_I1]' || true
    # the parity grid: one plant per loop of e and o on the path that no real plan takes, the two-leaf tails of o's OO
    # and EE2 (odd i1; the EE2 anchor's first copy, in EE's tail, is masked by a second blank and restored) and the
    # no-tail exits of e's three loops and of o's EE (even i0 or i1)
    s4plant g_o_oo_tail o neon_static_o_f subst 'fadd v22.2s, v18.2s, v16.2s=>fsub v22.2s, v18.2s, v16.2s' || true
    s4plant g_o_ee2_tail o neon_static_o_f subst 'fadd v0.2s, v0.2s, v30.2s=>fadd  v0.2s, v0.2s, v30.2s' \
        neon_static_o_f subst 'fadd v0.2s, v0.2s, v30.2s=>fsub v0.2s, v0.2s, v30.2s' \
        neon_static_o_f subst 'fadd  v0.2s, v0.2s, v30.2s=>fadd v0.2s, v0.2s, v30.2s' || true
    s4plant g_o_ee_exit o neon_static_o_f subst 'tbz x11, #0, 12f=>nop' || true
    s4plant g_e_ee_exit e neon_static_e_f subst 'tbz x11, #0, 12f=>nop' || true
    s4plant g_e_oo_exit e neon_static_e_f subst 'tbz x11, #0, 22f=>nop' || true
    s4plant g_e_ee2_exit e neon_static_e_f subst 'tbz x11, #0, 32f=>nop' || true
    s4plant align x neon_static_x4_f insert 'and x0, x0, #-16' || true
    s4plant d9_o o neon_static_o_f insert 'movi d9, #0' || true
    s4plant d9_e e neon_static_e_f insert 'movi d9, #0' || true
    s4plant d9_x x neon_static_x4_f insert 'movi d9, #0' || true
    s4plant oob x neon_static_x4_f insert 'add x9, x0, #128;st1 {v16.4s}, [x9]' || true
fi
if on S8 && [ "$FULL" = 1 ]; then
    # the S8 controls of the special-value mode (S5): the checkers with the unchanged kernels, built so that the FZ|DN
    # check runs under FPCR = 0 (s5_fpcr0) and so that the FPCR = 0 check compares without NaN canonicalisation (s5_raw)
    for h in $S4_HARN; do
        xh64 "xh_s5_fpcr0_$h" "$h" "${S4_OBJ[$h]}" -DXH_PLANT_FPCR0 || true
        xh64 "xh_s5_raw_$h" "$h" "${S4_OBJ[$h]}" -DXH_PLANT_RAW || true
    done
    # the same two controls of the checker of the committed x kernels
    xh64 xh_s5_fpcr0_kern x "$WORK/k/x.plain.o" -DREF_FUSED -DXH_PLANT_FPCR0 || true
    xh64 xh_s5_raw_kern x "$WORK/k/x.plain.o" -DREF_FUSED -DXH_PLANT_RAW || true
fi
MLIST=; FLIST=
if on S8; then
    # the mutants of S8 (mutants/): each mutant of the tier applied to its kernel source (mutants.py apply), the committed e
    # or o or the plain x source, assembled, and linked into g1_check (with the unchanged objects of the other two) and
    # into its union harness; the C objects of both are compiled once, like the oracle. res/m/<name>.prep: ok, refused
    # (an anchor did not match), noasm (it did not assemble) or err (not linked); a mutant that is not ok is judged so in
    # every stage. The mutants of the committed x source (FTAB) go through the same steps, with the fused model in the
    # place of ref.c
    MLIST=$("${MUTPY[@]}" list "$MTAB" "$MTIER" 2> "$WORK/log/m_list.txt") || die "mutants/mutants.txt: $(head -n 1 "$WORK/log/m_list.txt")"
    FLIST=$("${MUTPY[@]}" list "$FTAB" "$MTIER" 2> "$WORK/log/m_flist.txt") || die "mutants/fused.txt: $(head -n 1 "$WORK/log/m_flist.txt")"
    r=$(printf '%s\n%s\n' "$MLIST" "$FLIST" | cut -d' ' -f1 | sort | uniq -d | tr '\n' ' ')
    [ -z "$r" ] || die "mutants/mutants.txt and mutants/fused.txt share the name(s) $r"
    mkdir -p "$WORK/m/obj" "$WORK/h/m"
    for f in g1_check g1v g1_model kut_ref kut_port ref; do
        aarch64-linux-gnu-gcc "${OCF[@]}" -DKUT_PORT -c "$ORC/$f.c" -o "$WORK/m/obj/$f.o" >> "$WORK/log/m_obj.txt" 2>&1 ||
            die "cannot compile oracle/$f.c for the mutants (log/m_obj.txt)"
    done
    for h in $S4_HARN; do
        aarch64-linux-gnu-gcc "${OCF[@]}" -c "$KRN/${S4_SRC[$h]}.c" -o "$WORK/m/obj/${S4_SRC[$h]}.o" >> "$WORK/log/m_obj.txt" 2>&1 ||
            die "cannot compile kernels/${S4_SRC[$h]}.c for the mutants (log/m_obj.txt)"
    done
    { aarch64-linux-gnu-gcc "${OCF[@]}" -DREF_FUSED -c "$ORC/ref.c" -o "$WORK/m/obj/ref_fused.o" &&
        aarch64-linux-gnu-gcc "${OCF[@]}" -DREF_FUSED -c "$KRN/xh_x48.c" -o "$WORK/m/obj/xh_x48_fused.o"; } >> "$WORK/log/m_obj.txt" 2>&1 ||
        die "cannot compile oracle/ref.c or kernels/xh_x48.c with -DREF_FUSED for the mutants (log/m_obj.txt)"
    mprep() {   # mprep <name> <kernel source e|o|x> [fused]: a mutant of mutants.txt, or, with fused, of fused.txt
        local nm=$1 f=$2 st=ok tab=$MTAB src=${S4_KSRC[$2]} sf=${3:+_$3}
        local -A ko=([e]="${S4_OBJ[e]}" [o]="${S4_OBJ[o]}" [x]="${S4_OBJ[x]}")
        [ -z "$sf" ] || { tab=$FTAB; src=$KSRC/neon64_static_x.S; }
        if ! "${MUTPY[@]}" apply "$tab" "$nm" "$src" "$WORK/m/$nm.S" > "$WORK/res/m/$nm.apply.txt" 2>&1; then
            st=refused
        elif ! aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$WORK/m/$nm.S" -o "$WORK/m/$nm.o" > "$WORK/res/m/$nm.as.txt" 2>&1; then
            st=noasm
        else
            ko[$f]=$WORK/m/$nm.o
            { aarch64-linux-gnu-gcc "$WORK"/m/obj/{g1_check,g1v,g1_model,kut_ref,kut_port}.o "$WORK/m/obj/ref$sf.o" "$WORK/k/canary64.o" "${ko[e]}" \
                  "${ko[o]}" "${ko[x]}" -static -o "$WORK/h/m/g1c_$nm" &&
              aarch64-linux-gnu-gcc "$WORK/m/obj/${S4_SRC[$f]}$sf.o" "$WORK/m/obj/ref$sf.o" "$WORK/k/canary64.o" "$WORK/m/$nm.o" -static \
                  -o "$WORK/h/m/xh_$nm"; } > "$WORK/res/m/$nm.link.txt" 2>&1 || st=err
        fi
        echo "$st" > "$WORK/res/m/$nm.prep"
    }
    while read -r nm f _; do mprep "$nm" "$f" & done <<< "$MLIST"
    while read -r nm f _; do mprep "$nm" "$f" fused & done <<< "$FLIST"
    wait
    # S8.fused.model: the x checker of the committed kernels with a model that is not fused (ref.c without REF_FUSED) and
    # the plain x kernels
    aarch64-linux-gnu-gcc "$WORK/m/obj/xh_x48_fused.o" "$WORK/m/obj/ref.o" "$WORK/k/canary64.o" "$WORK/k/px.plain.o" -static \
        -o "$WORK/h/xh_unfused_model" > "$WORK/log/link.xh_unfused_model" 2>&1 || rm -f "$WORK/h/xh_unfused_model"
    # S8.fused.symmetry and S8.fused.e2e: a copy of the library under test with the mutant round01 (the wrong product
    # rounded in one sum of x4_f) in the place of its x kernels, s8/round01/libffts.a
    if built lut && [ "$(cat "$WORK/res/m/round01.prep")" = ok ]; then
        mkdir -p "$WORK/s8/round01"
        { cp "$WORK/b/lut/libffts.a" "$WORK/s8/round01/libffts.a" && cp "$WORK/m/round01.o" "$WORK/s8/round01/neon64_static_x.S.o" &&
            (cd "$WORK/s8/round01" && aarch64-linux-gnu-ar r libffts.a neon64_static_x.S.o) &&
            [ "$(aarch64-linux-gnu-ar t "$WORK/s8/round01/libffts.a")" = "$(aarch64-linux-gnu-ar t "$WORK/b/lut/libffts.a")" ]; } \
            > "$WORK/log/s8_round01.log" 2>&1 || rm -f "$WORK/s8/round01/libffts.a"
    fi
    # the union harnesses' dumps of the mutants (writer arguments M_ARGS), written before the harness runs read them
    for h in $S4_HARN; do
        { st=0
          # shellcheck disable=SC2086
          timeout "$JOB_TIMEOUT" qemu-arm "$WORK/h/xh_${h}32" "$WORK/s4/m_$h.bin" ${M_ARGS[$h]} > "$WORK/res/m/dump_$h.txt" 2>&1 || st=$?
          echo "$st" > "$WORK/res/m/dump_$h.rc"; } &
    done
    wait
    info "S8 mutants ($MTIER tier): $(grep -c . <<< "$MLIST") of mutants.txt and $(grep -c . <<< "$FLIST") of fused.txt prepared:$(cat "$WORK"/res/m/*.prep 2> /dev/null | sort | uniq -c | awk '{ printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2 }'); dumps of the union harnesses: exit $(cat "$WORK"/res/m/dump_{o,e,x}.rc 2> /dev/null | tr '\n' ' ')"
fi

# harness binaries
hl() {   # hl <name> <compiler and flags...>: link e2e/ffts_hash.c; log in log/link.<name>
    local name=$1; shift
    "$@" -o "$WORK/h/$name" > "$WORK/log/link.$name" 2>&1 || { rm -f "$WORK/h/$name"; return 1; }
}
CC64=(aarch64-linux-gnu-gcc -O2 -ffp-contract=off)
CC32=(arm-linux-gnueabihf-gcc $FL32 -O2 -ffp-contract=off)
CCX=(gcc -O2 -ffp-contract=off)
hlr() {  # hlr <name> <build of b22d839> <order> <compiler and flags...>: the harness of a reference, e2e/ffts_hash.c
         # against a library of b22d839 whose ffts_init_1d and ffts_init_1d_real give the plans of scaffold/mixed_model.c
         # and scaffold/real_model.c for the sizes of these models. The order is that of the sums in the real loop with
         # which the reference is compared (REAL_SUMS): 0 portable C, 1 SSE3, 2 the inline assembly of ARM32
    local name=$1 b=$2 o=$3 F
    shift 3
    F=$(static_flags "$WORK/b/$b")
    # shellcheck disable=SC2086
    hl "$name" "$@" $F -ffp-contract=off -DMIXED_WRAP -DREAL_SUMS="$o" "$HASH" "$HERE/scaffold/mixed_model.c" "$HERE/scaffold/real_model.c" \
        "$WORK/b/$b/libffts.a" -lm -Wl,--wrap=ffts_init_1d,--wrap=ffts_init_1d_real
}
if on S0; then
    hlr a32 a32 2 "${CC32[@]}" -static || die "cannot link the a32 harness"
    hlr a32n a32n 0 "${CC32[@]}" -static || die "cannot link the a32n harness"
    hlr e3 e3 0 "${CC64[@]}" -static || die "cannot link the e3 harness"
fi
# the generic C build (S5, S6), static and shared; the library under test's harnesses are those of the NEON build kern
if on S6 && built gen; then
    hl gen_s "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/gen/libffts.a" -lm -static || true
    hl gen_d "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" -L"$WORK/b/gen" -lffts -lm -Wl,-rpath,"$WORK/b/gen" || true
fi
# the constructor checks (e2e/plan_args.c): the library under test and the generic C build (S6), the NDK API 37 default
# build (S7), the ARM32 config A and x86-64 builds of the work tree (R); the control on e3, b22d839 without checks (S8)
PLANS=$HERE/e2e/plan_args.c
if on S6 || on S8; then
    for l in lut gen; do
        if built $l; then hl plans_$l "${CC64[@]}" -I"$WORK/src/b/include" "$PLANS" "$WORK/b/$l/libffts.a" -lm -static || true; fi
    done
fi
if on S7 && [ "$FULL" = 1 ] && built ndk37; then
    hl plans_ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static -I"$WORK/src/b/include" "$PLANS" \
        "$WORK/b/ndk37/libffts.a" -lm || true
fi
if on R; then
    for b in ra32 ra32g; do
        if built $b; then hl plans_$b "${CC32[@]}" -I"$WORK/src/b/include" "$PLANS" "$WORK/b/$b/libffts.a" -lm -static || true; fi
    done
    if built x86b; then hl plans_x86b "${CCX[@]}" -I"$WORK/src/b/include" "$PLANS" "$WORK/b/x86b/libffts.a" -lm || true; fi
fi
# complex 2-D transforms of every small shape against a DFT (e2e/c2d_dft.c)
C2D=$HERE/e2e/c2d_dft.c
if on S6; then for b in lut gen; do if built $b; then hl c2d_$b "${CC64[@]}" -I"$WORK/src/b/include" "$C2D" "$WORK/b/$b/libffts.a" -lm -static || true; fi; done; fi
if on R; then
    for b in ra32 ra32g; do if built $b; then hl c2d_$b "${CC32[@]}" -I"$WORK/src/b/include" "$C2D" "$WORK/b/$b/libffts.a" -lm -static || true; fi; done
    if built x86b; then hl c2d_x86b "${CCX[@]}" -I"$WORK/src/b/include" "$C2D" "$WORK/b/x86b/libffts.a" -lm || true; fi
fi
if on S8 && built x86t; then hl c2d_x86t "${CCX[@]}" -I"$WORK/src/b/include" "$C2D" "$WORK/b/x86t/libffts.a" -lm || true; fi
# x86-64 Android: static programs of the NDK's clang, which run on this host
if on S7 && built x64a; then
    X64CC=("$NDKCC" --target=x86_64-linux-android21 -O2 -ffp-contract=off -static -I"$WORK/src/b/include")
    hl x64a "${X64CC[@]}" "$HASH" "$WORK/b/x64a/libffts.a" -lm || true
    hl plans_x64a "${X64CC[@]}" "$PLANS" "$WORK/b/x64a/libffts.a" -lm || true
    hl c2d_x64a "${X64CC[@]}" "$C2D" "$WORK/b/x64a/libffts.a" -lm || true
fi
# every allocation of the constructors fails in turn (e2e/alloc_fail.c)
hla() {   # hla <build> <compiler and flags...>
    local b=$1; shift
    if built "$b"; then hl "alloc_$b" "$@" -I"$WORK/src/b/include" "$HERE/e2e/alloc_fail.c" "$WORK/b/$b/libffts.a" -lm "$ALLOC_WRAP" || true; fi
}
if on S6; then for b in lut gen; do hla $b "${CC64[@]}" -static; done; fi
if on R; then for b in ra32 ra32g; do hla $b "${CC32[@]}" -static; done; hla x86b "${CCX[@]}"; fi
if on S7; then
    hla x64a "$NDKCC" --target=x86_64-linux-android21 -O2 -ffp-contract=off -static
    hla v7a21 "$NDKCC" --target=armv7a-linux-androideabi21 -O2 -ffp-contract=off -static
    if [ "$FULL" = 1 ]; then hla ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static; fi
fi
if on S8; then for p in $(cut -d'|' -f1 <<< "$ALLOC_PLANTS"); do hla "af_$p" "${CCX[@]}"; done; fi
# the memory check of the plans (e2e/plan_mem.c) on the sanitizer builds: the work tree (S6) and the controls (S8)
for p in b sse chirp $(cut -d'|' -f1 <<< "$MEM_PLANTS"); do
    if built "mem_$p"; then hl "mem_$p" "${CCX[@]}" -g -fsanitize=address -I"$WORK/src/b/include" "$HERE/e2e/plan_mem.c" "$WORK/b/mem_$p/libffts.a" -lm || true; fi
done
if on S8; then hl plans_e3 "${CC64[@]}" -I"$WORK/src/p/include" "$PLANS" "$WORK/b/e3/libffts.a" -lm -static || true; fi
if on S8 && built lut; then
    hl plant_stop "${CC64[@]}" -DFFTS_HASH_PLANT_STOP=28 -I"$WORK/src/b/include" "$HASH" "$WORK/b/lut/libffts.a" -lm -static || true
    hl plant_err "${CC64[@]}" -DFFTS_HASH_PLANT_ERROR -I"$WORK/src/b/include" "$HASH" "$WORK/b/lut/libffts.a" -lm -static || true
fi
hlb() {  # hlb <name> <API level> <libffts.a>: link e2e/ffts_hash.c statically against bionic with the NDK's clang
    hl "$1" "$NDKCC" --target=aarch64-linux-android"$2" -O2 -ffp-contract=off -static -I"$WORK/src/b/include" "$HASH" "$3" -lm
}
if on S7 && [ "$FULL" = 1 ]; then
    for api in $NDK_APIS; do if built "ng$api"; then hlb "bionic$api" "$api" "$WORK/b/ng$api/libffts.a" || true; fi; done
fi
if on S8 && [ "$FULL" = 1 ]; then
    if built contract; then hl contract "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/contract/libffts.a" -lm -static || true; fi
    for api in 21 37; do if built "noalloc$api"; then hlb "noalloc$api" "$api" "$WORK/b/noalloc$api/libffts.a" || true; fi; done
fi
if on RT; then
    for b in gcc14 gcc14g; do
        if built $b; then hl $b "$GCC14" -O2 -ffp-contract=off -I"$WORK/src/b/include" "$HASH" "$WORK/b/$b/libffts.a" -lm -static || true; fi
    done
fi
# hl32 <name> <libffts.a> [<source>] [<C flags...>]: a program of ARM32 Linux, e2e/ffts_hash.c by default
hl32() {
    local n=$1 l=$2 s=${3:-$HASH}
    shift $(($# < 3 ? $# : 3))
    hl "$n" "${CC32[@]}" -I"$WORK/src/b/include" "$@" "$s" "$l" -lm -static
}
# hl32b <name> <API level> <libffts.a> [<source>] [<C flags...>]: the same linked statically with the C library of
# 32-bit ARM Android, by the NDK's clang
hl32b() {
    local n=$1 api=$2 l=$3 s=${4:-$HASH}
    shift $(($# < 4 ? $# : 4))
    hl "$n" "$NDKCC" --target=armv7a-linux-androideabi"$api" -O2 -ffp-contract=off -static -I"$WORK/src/b/include" "$@" "$s" "$l" -lm
}
if { on R || on S7; } && built ra32; then hl32 ra32 "$WORK/b/ra32/libffts.a" || true; fi
if on R; then
    # the transposes alone (ab/ab_loops.c, part tr), with the definitions of each library: ffts_transpose is hidden
    for b in ra32n ra32g; do if built $b; then hl32 $b "$WORK/b/$b/libffts.a" || true; fi; done
    for b in ra32 ra32g; do
        # shellcheck disable=SC2046
        if built $b; then hl32 tr_$b "$WORK/b/$b/libffts.a" "$HERE/ab/ab_loops.c" $(static_flags "$WORK/b/$b") || true; fi
    done
fi
if on S7; then
    # 32-bit ARM Android: the end-to-end harness, the constructor checks, the memory check without sanitizers, the
    # transposes
    for b in $V7B; do
        built "$b" || continue
        a=$(v7api "$b"); l=$WORK/b/$b/libffts.a
        hl32b "$b" "$a" "$l" || true
        hl32b "plans_$b" "$a" "$l" "$PLANS" || true
        hl32b "pmem_$b" "$a" "$l" "$HERE/e2e/plan_mem.c" || true
        # shellcheck disable=SC2046
        hl32b "tr_$b" "$a" "$l" "$HERE/ab/ab_loops.c" $(static_flags "$WORK/b/$b") || true
    done
fi
PREP_A32=
if on S8; then
    # the controls of the ARM32 checks: programs linked with a copy of a build's libffts.a in which one object is
    # replaced. a32_lib <name> <build> <object to take out> <object>...: the copy s8/a32/<name>/libffts.a; PREP_A32
    # collects the names of the controls that could not be prepared
    a32_lib() {
        local d=$WORK/s8/a32/$1 b=$WORK/b/$2/libffts.a o=$3 n
        shift 3
        mkdir -p "$d"
        n=$(arm-linux-gnueabihf-ar t "$b" 2> /dev/null | grep -cxF "$o" || true)
        [ "$n" = 1 ] && cp "$b" "$d/libffts.a" && arm-linux-gnueabihf-ar d "$d/libffts.a" "$o" && arm-linux-gnueabihf-ar r "$d/libffts.a" "$@" 2> /dev/null
    }
    # hints: config A with upstream's assembly objects, so with the alignment hints
    { a32_lib hints ra32 neon32_static.S.o "$WORK/b/a32/$A32_OBJ/neon.s.o" "$WORK/b/a32/$A32_OBJ/neon_static.s.o" &&
        hl32 a32_hints "$WORK/s8/a32/hints/libffts.a"; } || PREP_A32="$PREP_A32 hints"
    # the condition of the assembly transpose (A32_TRANS): each form in config A, without any condition also in the
    # build with the C real loops
    while IFS='|' read -r p to; do
        d=$WORK/s8/a32/$p; mkdir -p "$d"
        # shellcheck disable=SC2046
        { [ "$(layout_mutate "$KSRC/ffts_transpose.c" "$d/ffts_transpose.c" "$A32_COND" "$to")" = 1 ] &&
            arm-linux-gnueabihf-gcc $(static_flags "$WORK/b/ra32") -c "$d/ffts_transpose.c" -o "$d/ffts_transpose.c.o" 2> "$WORK/log/s8_a32_$p.txt" &&
            a32_lib "$p" ra32 ffts_transpose.c.o "$d/ffts_transpose.c.o" &&
            hl32 "tr_a32_$p" "$d/libffts.a" "$HERE/ab/ab_loops.c" $(static_flags "$WORK/b/ra32"); } || PREP_A32="$PREP_A32 $p"
    done <<< "$A32_TRANS"
    { a32_lib r2d ra32n ffts_transpose.c.o "$WORK/s8/a32/any/ffts_transpose.c.o" && hl32 a32_r2d "$WORK/s8/a32/r2d/libffts.a"; } || PREP_A32="$PREP_A32 r2d"
    # type: the default Android build (Thumb) with an assembly object whose symbols have no type; the linker only warns
    mkdir -p "$WORK/s8/a32/type"
    grep -v '^  \.type ' "$KSRC/neon32_static.S" > "$WORK/s8/a32/type/neon32_static.S" || true
    # shellcheck disable=SC2046
    { [ "$(diff "$KSRC/neon32_static.S" "$WORK/s8/a32/type/neon32_static.S" | grep -c '^<')" = 11 ] &&
        "$NDKCC" --target=armv7a-linux-androideabi21 $(sed -n 's/^ASM_FLAGS = //p' "$WORK/b/v7a21/CMakeFiles/ffts_static.dir/flags.make") \
            -c "$WORK/s8/a32/type/neon32_static.S" -o "$WORK/s8/a32/type/neon32_static.S.o" 2> "$WORK/log/s8_a32_type.txt" &&
        a32_lib type v7a21 neon32_static.S.o "$WORK/s8/a32/type/neon32_static.S.o" && hl32b v7a_type 21 "$WORK/s8/a32/type/libffts.a"; } || PREP_A32="$PREP_A32 type"
fi
if on R; then
    if built x86p; then hlr x86p x86p 1 "${CCX[@]}" || die "cannot link the pristine x86-64 harness"; fi
    for b in x86b x86c; do if built $b; then hl $b "${CCX[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/$b/libffts.a" -lm || true; fi; done
fi
if on R && [ "$FULL" = 1 ]; then
    hl a32v4p "${CC32[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/a32v4p/libffts.a" -lm -static || die "cannot link the pristine ARM32 neon-vfpv4 harness"
    hl x86hp "${CCX[@]}" -I"$WORK/src/p/include" "$HASH" "$WORK/b/x86hp/libffts.a" -lm || die "cannot link the pristine x86-64 haswell harness"
    if built ra32v4; then hl ra32v4 "${CC32[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/ra32v4/libffts.a" -lm -static || true; fi
    if built x86hb; then hl x86hb "${CCX[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/x86hb/libffts.a" -lm || true; fi
fi
# the NEON builds: the end-to-end harness static and shared (S6), the special-value reference e3z (S5); full tier: the
# plan-table dump and the layout-A spec check against a32 and each NEON build, g1_gen with ld --wrap on the ten kernels
# and g1_e2e against each NEON build (S6); bionic harnesses, the BTI harness, bti_ind and the BTI probe (S7); the
# layout-B build's harness and table programs (S8). Programs that include src/ffts_internal.h get the compile flags of
# the build they link against.
LUTD=$HERE/lut
ELFD=$HERE/elf
WRAP=(); for k in $KERN10; do WRAP+=("-Wl,--wrap=neon_static_$k"); done
if on S6; then
    for v in $NVARS; do
        b=$(nvbuild "$v"); built "$b" || continue
        hl "${v}_s" "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/$b/libffts.a" -lm -static || true
        hl "${v}_d" "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" -L"$WORK/b/$b" -lffts -lm -Wl,-rpath,"$WORK/b/$b" || true
    done
fi
if on S5 && built e3z; then hlr e3z e3z 0 "${CC64[@]}" -static || die "cannot link the e3z harness"; fi
if on S6 && [ "$FULL" = 1 ]; then
    F=$(static_flags "$WORK/b/a32")
    # shellcheck disable=SC2086
    hl lutdump_a32 arm-linux-gnueabihf-gcc $F "$LUTD/lutdump.c" "$WORK/b/a32/libffts.a" -lm -static || die "cannot link lut/lutdump.c against a32"
    for v in $NVARS; do
        b=$(nvbuild "$v"); built "$b" || continue
        mkdir -p "$WORK/s6/$v"
        F=$(static_flags "$WORK/b/$b"); L=$WORK/b/$b/libffts.a
        # shellcheck disable=SC2086
        { hl "${v}_lutdump" aarch64-linux-gnu-gcc $F "$LUTD/lutdump.c" "$L" -lm -static || true
          hl "${v}_lutspec" aarch64-linux-gnu-gcc $F "$LUTD/lutspec.c" "$L" -lm -static || true
          hl "${v}_g1gen" aarch64-linux-gnu-gcc $F -I"$ORC" "$ORC/g1_gen.c" "$ORC/g1v.c" "$L" -lm -static "${WRAP[@]}" || true; }
        hl "${v}_g1e2e" "${CC64[@]}" -I"$WORK/src/b/include" -I"$ORC" "$ORC/g1_e2e.c" "$ORC/g1v.c" "$L" -lm -static || true
    done
fi
# the end-to-end harness against the C model of the library under test (model); the symmetry program (e2e/symmetry.c)
# against the library under test (kern) and the plain one. S8: the harness and the symmetry program against the library
# under test with the mutant round01 (round01)
SYM=$HERE/e2e/symmetry.c
if on S6; then
    if built nmodel; then hl model_s "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/b/nmodel/libffts.a" -lm -static || true; fi
    for v in plain kern; do
        b=$(nvbuild $v)
        if built "$b"; then hl sym_$v "${CC64[@]}" -I"$WORK/src/b/include" "$SYM" "$WORK/b/$b/libffts.a" -lm -static || true; fi
    done
fi
if on S8 && [ -f "$WORK/s8/round01/libffts.a" ]; then
    hl round01 "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/s8/round01/libffts.a" -lm -static || true
    hl sym_round01 "${CC64[@]}" -I"$WORK/src/b/include" "$SYM" "$WORK/s8/round01/libffts.a" -lm -static || true
fi
if on S7 && [ "$FULL" = 1 ]; then
    for api in $NDK_APIS; do if built "ndk$api"; then hlb "kb$api" "$api" "$WORK/b/ndk$api/libffts.a" || true; fi; done
    if built btik; then
        F=$(static_flags "$WORK/b/btik")
        hl bti "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off "$BP" -static -I"$WORK/src/b/include" "$HASH" \
            "$WORK/b/btik/libffts.a" -lm || true
        # shellcheck disable=SC2086
        hl bti_ind "$NDKCC" --target=aarch64-linux-android37 $F "$BP" -static "$ELFD/bti_ind.c" "$WORK/b/btik/libffts.a" -lm || true
    fi
    hl bti_probe "$NDKCC" --target=aarch64-linux-android37 -O2 "$BP" -static "$ELFD/bti_probe.c" "$ELFD/bti_nolp.S" || true
fi
if on S8 && [ "$FULL" = 1 ] && built lutb; then
    F=$(static_flags "$WORK/b/lutb")
    hl lutb_s "${CC64[@]}" -I"$WORK/src/layoutb/include" "$HASH" "$WORK/b/lutb/libffts.a" -lm -static || true
    # shellcheck disable=SC2086
    { hl lutb_dump aarch64-linux-gnu-gcc $F "$LUTD/lutdump.c" "$WORK/b/lutb/libffts.a" -lm -static || true
      hl lutb_spec aarch64-linux-gnu-gcc $F "$LUTD/lutspec.c" "$WORK/b/lutb/libffts.a" -lm -static || true; }
fi
# plant_ar <dir> <build> <source> <C flags> [<line> <replacement>]...: <dir>/libffts.a, a copy of the build's libffts.a
# with the object of the source compiled again from a copy with these exact lines replaced, each of which must occur
# once; <dir>/prep records "ok" or what failed, <dir>/replaced the number of lines. The tools are those for AArch64, or of
# the prefix PLANT_CROSS
plant_ar() {
    local d=$1 b=$WORK/b/$2/libffts.a src=$3 fl=$4 s=${3##*/} n pst=ok x=${PLANT_CROSS-aarch64-linux-gnu-}
    shift 4
    mkdir -p "$d"
    n=$(layout_mutate "$src" "$d/$s" "$@") || true
    echo "$n" > "$d/replaced"
    [ "$n" = $(($# / 2)) ] || pst=anchor
    # shellcheck disable=SC2086
    if [ "$pst" = ok ] && ! "${x}gcc" $fl -c "$d/$s" -o "$d/$s.o" > "$d/cc.txt" 2>&1; then pst=nocompile; fi
    if [ "$pst" = ok ]; then
        cp "$b" "$d/libffts.a" 2> /dev/null && (cd "$d" && "${x}ar" r libffts.a "$s.o") &&
            [ "$("${x}ar" t "$d/libffts.a")" = "$("${x}ar" t "$b")" ] || pst=noarchive
    fi
    echo "$pst" > "$d/prep"
}
# real 1-D transforms for every relation of their buffers (e2e/real_bufs.c): the library under test, in the full tier
# also its NDK build, and, with the argument even, the builds of the other targets; the controls of S8, defects of
# ABL_PLANTS in the library under test (RB_PLANTS) and those of the other builds (EV_PLANTS), these with the harness too
BUFS=$HERE/e2e/real_bufs.c
if on S6 && built gen; then hl bufs_gen "${CC64[@]}" -I"$WORK/src/b/include" "$BUFS" "$WORK/b/gen/libffts.a" -lm -static || true; fi
if on R; then
    for b in ra32 ra32g; do if built $b; then hl32 bufs_$b "$WORK/b/$b/libffts.a" "$BUFS" || true; fi; done
    if built x86b; then hl bufs_x86b "${CCX[@]}" -I"$WORK/src/b/include" "$BUFS" "$WORK/b/x86b/libffts.a" -lm || true; fi
fi
if on S7; then
    for b in $V7B; do if built "$b"; then hl32b "bufs_$b" "$(v7api "$b")" "$WORK/b/$b/libffts.a" "$BUFS" || true; fi; done
    if built x64a; then hl bufs_x64a "${X64CC[@]}" "$BUFS" "$WORK/b/x64a/libffts.a" -lm || true; fi
fi
if on S8; then
    while IFS='|' read -r p b _ _ _ f1 t1; do
        d=$WORK/s8/ev_$p
        case $b in
            x86b) CC=("${CCX[@]}"); a= ;;
            ra32) CC=("${CC32[@]}" -static); a=arm-linux-gnueabihf- ;;
            *) CC=("${CC64[@]}" -static); a=aarch64-linux-gnu- ;;
        esac
        PLANT_CROSS=$a plant_ar "$d" "$b" "$KSRC/ffts_real.c" "$(static_flags "$WORK/b/$b")" "$f1" "$t1"
        if [ "$(cat "$d/prep")" = ok ]; then
            hl "ev_$p" "${CC[@]}" -I"$WORK/src/b/include" "$HASH" "$d/libffts.a" -lm || true
            hl "bufs_ev_$p" "${CC[@]}" -I"$WORK/src/b/include" "$BUFS" "$d/libffts.a" -lm || true
        fi
    done <<< "$EV_PLANTS"
fi
# the condition for odd sizes removed from the constructor of the library under test, for S8.plans
if on S8 && built lut; then
    plant_ar "$WORK/s8/odd" lut "$KSRC/ffts_real.c" "$(static_flags "$WORK/b/lut")" '    if (N < 4 || (N & 1)) {' '    if (N < 4) {'
    [ "$(cat "$WORK/s8/odd/prep")" != ok ] ||
        hl plans_odd "${CC64[@]}" -I"$WORK/src/b/include" "$PLANS" "$WORK/s8/odd/libffts.a" -lm -static || true
fi
if on S6 && built lut; then hl bufs_lut "${CC64[@]}" -I"$WORK/src/b/include" "$BUFS" "$WORK/b/lut/libffts.a" -lm -static || true; fi
if on S7 && [ "$FULL" = 1 ] && built ndk37; then
    hl bufs_ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static -I"$WORK/src/b/include" "$BUFS" \
        "$WORK/b/ndk37/libffts.a" -lm || true
fi
if on S8 && built lut; then
    while IFS='|' read -r p _ _ s f1 t1; do
        f2=
        [ -n "$s" ] || IFS='|' read -r _ s _ _ f1 t1 f2 t2 <<< "$(grep "^$p|" <<< "$ABL_PLANTS")"
        E=("$f1" "$t1")
        [ -z "$f2" ] || E+=("$f2" "$t2")
        plant_ar "$WORK/s8/bufs_$p" lut "$KSRC/$s" "$(static_flags "$WORK/b/lut")" "${E[@]}"
        [ "$(cat "$WORK/s8/bufs_$p/prep")" != ok ] ||
            hl "bufs_$p" "${CC64[@]}" -I"$WORK/src/b/include" "$BUFS" "$WORK/s8/bufs_$p/libffts.a" -lm -static || true
    done <<< "$RB_PLANTS"
fi
# 2-D transforms and those of the sizes 2^a * 3^b * 5^c for every relation of their buffers (e2e/nd_bufs.c): the same
# builds, and with its argument 1d, for these sizes only, the builds of the other targets; the controls (NB_PLANTS,
# NF_PLANTS and MX_PLANTS)
NDB=$HERE/e2e/nd_bufs.c
NDB_WRAP="-Wl,--wrap=aligned_alloc,--wrap=memalign,--wrap=posix_memalign,--wrap=free,--wrap=ffts_small_columns"
if on S6 && built gen; then hl nd_gen "${CC64[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/b/gen/libffts.a" -lm -static "$NDB_WRAP" || true; fi
if on R; then
    for b in ra32 ra32g; do if built $b; then hl32 nd_$b "$WORK/b/$b/libffts.a" "$NDB" "$NDB_WRAP" || true; fi; done
    if built x86b; then hl nd_x86b "${CCX[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/b/x86b/libffts.a" -lm "$NDB_WRAP" || true; fi
fi
if on S7; then
    for b in $V7B; do if built "$b"; then hl32b "nd_$b" "$(v7api "$b")" "$WORK/b/$b/libffts.a" "$NDB" "$NDB_WRAP" || true; fi; done
    if built x64a; then hl nd_x64a "${X64CC[@]}" "$NDB" "$WORK/b/x64a/libffts.a" -lm "$NDB_WRAP" || true; fi
fi
if on S6 && built lut; then hl nd_lut "${CC64[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/b/lut/libffts.a" -lm -static "$NDB_WRAP" || true; fi
if on S7 && [ "$FULL" = 1 ] && built ndk37; then
    hl nd_ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static -I"$WORK/src/b/include" "$NDB" \
        "$WORK/b/ndk37/libffts.a" -lm "$NDB_WRAP" || true
fi
if on S8 && built lut; then
    ndprep() {   # ndprep <name> <source> <line> <replacement>: a defect of NB_PLANTS or, with the name f_<name>, of NF_PLANTS
        plant_ar "$WORK/s8/nd_$1" lut "$KSRC/$2" "$(static_flags "$WORK/b/lut")" "$3" "$4"
        [ "$(cat "$WORK/s8/nd_$1/prep")" != ok ] ||
            hl "nd_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/s8/nd_$1/libffts.a" -lm -static "$NDB_WRAP" || true
    }
    mxprep() {   # mxprep <name> <line> <replacement>: a defect of src/ffts_mixed.c, with the harness and the buffer program
        plant_ar "$WORK/s8/mx_$1" lut "$KSRC/ffts_mixed.c" "$(static_flags "$WORK/b/lut")" "$2" "$3"
        if [ "$(cat "$WORK/s8/mx_$1/prep")" = ok ]; then
            hl "mx_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$WORK/s8/mx_$1/libffts.a" -lm -static || true
            hl "nd_mx_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/s8/mx_$1/libffts.a" -lm -static "$NDB_WRAP" || true
        fi
    }
    while IFS='|' read -r p s _ _ _ f1 t1; do ndprep "$p" "$s" "$f1" "$t1" & done <<< "$NB_PLANTS"
    wait
    while IFS='|' read -r p s _ _ _ _ _ f1 t1; do ndprep "f_$p" "$s" "$f1" "$t1" & done <<< "$NF_PLANTS"
    wait
    while IFS='|' read -r p _ _ _ _ f1 t1; do mxprep "$p" "${f1//!!/||}" "${t1//!!/||}" & done <<< "$MX_PLANTS"
    wait
fi
if on S8 && built x86mx; then hl nd_x86mx "${CCX[@]}" -I"$WORK/src/b/include" "$NDB" "$WORK/b/x86mx/libffts.a" -lm "$NDB_WRAP" || true; fi
# the transforms of 32 and 64 points (e2e/small.c, with the flags of the build, because it looks into the plan, and with the
# canary of the oracle): the library under test and its C model (S6) and the NDK build at API 37 (S7, every tier); the
# controls (SM_PLANTS), those of SM_SYM with the symmetry program too
SMALL=("$HERE/e2e/small.c" "$ORC/canary64.S")
if on S6; then
    # shellcheck disable=SC2046
    for c in lut:lut model:nmodel; do
        if built "${c#*:}"; then hl "small_${c%:*}" "${CC64[@]}" $(static_flags "$WORK/b/${c#*:}") "${SMALL[@]}" "$WORK/b/${c#*:}/libffts.a" -lm -static || true; fi
    done
fi
if on S7 && built ndk37; then
    # shellcheck disable=SC2046
    hl small_ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static $(static_flags "$WORK/b/ndk37") "${SMALL[@]}" "$WORK/b/ndk37/libffts.a" -lm || true
fi
if on S8 && built lut; then
    smprep() {   # smprep <name> <line> <replacement>: a defect of src/ffts_small.c, with the harness and the program for it
        local d=$WORK/s8/sm_$1 F
        F=$(static_flags "$WORK/b/lut")
        plant_ar "$d" lut "$KSRC/ffts_small.c" "$F" "$2" "$3"
        if [ "$(cat "$d/prep")" = ok ]; then
            hl "sm_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$d/libffts.a" -lm -static || true
            # shellcheck disable=SC2086
            hl "small_sm_$1" "${CC64[@]}" $F "${SMALL[@]}" "$d/libffts.a" -lm -static || true
            if grep -q "^$1|" <<< "$SM_SYM"; then hl "sym_sm_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$SYM" "$d/libffts.a" -lm -static || true; fi
        fi
    }
    while IFS='|' read -r p _ _ _ _ f1 t1; do smprep "$p" "$f1" "$t1" & done <<< "$SM_PLANTS"
    wait
fi
# the lengths of the transforms inside Bluestein's algorithm and the buffers at both sides of their limits (e2e/chirp.c,
# with the flags of the build, because it looks into the plan): the library under test, its C model, the generic C build,
# the plain library and the portable C with the sanitizers and these lengths (S6), the NDK build at API 37 (S7, every tier);
# the controls (CH_PLANTS), with the harness too
CHIRP=$HERE/e2e/chirp.c
CHIRP_WRAP="-Wl,--wrap=aligned_alloc,--wrap=memalign,--wrap=posix_memalign,--wrap=free"
if on S6; then
    # shellcheck disable=SC2046
    for c in lut:lut model:nmodel gen:gen plain:nplain; do
        if built "${c#*:}"; then hl "chirp_${c%:*}" "${CC64[@]}" $(static_flags "$WORK/b/${c#*:}") "$CHIRP" "$WORK/b/${c#*:}/libffts.a" -lm -static "$CHIRP_WRAP" || true; fi
    done
    # shellcheck disable=SC2046
    if built mem_chirp; then hl chirp_mem "${CCX[@]}" $(static_flags "$WORK/b/mem_chirp") "$CHIRP" "$WORK/b/mem_chirp/libffts.a" -lm "$CHIRP_WRAP" || true; fi
fi
if on S7 && built ndk37; then
    # shellcheck disable=SC2046
    hl chirp_ndk37 "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static $(static_flags "$WORK/b/ndk37") "$CHIRP" "$WORK/b/ndk37/libffts.a" -lm "$CHIRP_WRAP" || true
fi
if on S8 && built lut && built gen; then
    chprep() {   # chprep <name> <build> <source> <number of lines> <line> <replacement>: a defect of CH_PLANTS, with the harness and the program for it
        local d=$WORK/s8/ch_$1 F E=() i
        F=$(static_flags "$WORK/b/$2")
        for ((i = 0; i < $4; i++)); do E+=("$5" "$6"); done
        plant_ar "$d" "$2" "$KSRC/$3" "$F" "${E[@]}"
        if [ "$(cat "$d/prep")" = ok ]; then
            hl "ch_$1" "${CC64[@]}" -I"$WORK/src/b/include" "$HASH" "$d/libffts.a" -lm -static || true
            # shellcheck disable=SC2086
            hl "chirp_ch_$1" "${CC64[@]}" $F "$CHIRP" "$d/libffts.a" -lm -static "$CHIRP_WRAP" || true
        fi
    }
    while IFS='|' read -r p b s i _ _ _ _ _ _ f1 t1; do chprep "$p" "$b" "$s" "$i" "$f1" "$t1" & done <<< "$CH_PLANTS"
    wait
fi
# the A/B harness (AB) against base and cand, the plain library; its self-test libraries: copies of cand's libffts.a whose
# x kernel object is replaced by the plain x source assembled again (null), with the one-ulp plant (ulp), and with
# mutant lib02 (swap); ab/<plant>/prep records "ok" or what failed
if on AB; then
    hl ab_base "${CC64[@]}" -I"$WORK/src/ab0/include" "$HERE/ab/ab_hash.c" "$WORK/b/ab0/libffts.a" -lm -static ||
        die "cannot link ab/ab_hash.c against the base $AB_TAG (log/link.ab_base)"
    if built nplain; then hl ab_cand "${CC64[@]}" -I"$WORK/src/b/include" "$HERE/ab/ab_hash.c" "$WORK/b/nplain/libffts.a" -lm -static || true; fi
    # the NDK builds: the harness linked statically against bionic with the NDK's clang, as the bionic harnesses of S7
    hl ab_nbase "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static -I"$WORK/src/ab0/include" \
        "$HERE/ab/ab_hash.c" "$WORK/b/ab0n/libffts.a" -lm || die "cannot link ab/ab_hash.c against the NDK base $AB_TAG (log/link.ab_nbase)"
    if built nplain37; then
        hl ab_ncand "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static -I"$WORK/src/b/include" \
            "$HERE/ab/ab_hash.c" "$WORK/b/nplain37/libffts.a" -lm || true
    fi
    printf '%s\n' "ulp01 | x | full | mutant | x4_f: lane 0 of one sum one ulp larger" "$AB_ULP" > "$WORK/ab/plants.txt"
    for p in null ulp swap; do
        d=$WORK/ab/$p; mkdir -p "$d"; pst=ok
        case $p in
            null) cp "$PXS" "$d/neon64_static_x.S" ;;
            ulp) "${MUTPY[@]}" apply "$WORK/ab/plants.txt" ulp01 "$PXS" "$d/neon64_static_x.S" ;;
            *) "${MUTPY[@]}" apply "$MTAB" lib02 "$PXS" "$d/neon64_static_x.S" ;;
        esac > "$d/apply.txt" 2>&1 || pst=refused
        if [ "$pst" = ok ] && ! aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$d/neon64_static_x.S" -o "$d/neon64_static_x.S.o" > "$d/as.txt" 2>&1; then pst=noasm; fi
        if [ "$pst" = ok ]; then
            cp "$WORK/b/nplain/libffts.a" "$d/libffts.a" 2> /dev/null && (cd "$d" && aarch64-linux-gnu-ar r libffts.a neon64_static_x.S.o) &&
                [ "$(aarch64-linux-gnu-ar t "$d/libffts.a")" = "$(aarch64-linux-gnu-ar t "$WORK/b/nplain/libffts.a")" ] || pst=noarchive
        fi
        if [ "$pst" = ok ] && ! hl "ab_$p" "${CC64[@]}" -I"$WORK/src/b/include" "$HERE/ab/ab_hash.c" "$d/libffts.a" -lm -static; then pst=nolink; fi
        echo "$pst" > "$d/prep"
    done
    # the loop harness, built with the definitions, include directories and flags of each library (the plan structure
    # depends on them), linked statically (ffts_transpose is hidden): glibc base, plain, kern (the library under test)
    # and model, NDK nbase, nplain and nkern; its self-test libraries (ABL_PLANTS) in ab/c<name>, whose prep records "ok"
    # or what failed. ld puts the harness's copies in the place of the two forward transforms of ABL_WRAP
    ABL_WRAP="-Wl,--wrap=ffts_static_transform_f_32f,--wrap=ffts_static_transform_f_split_32f"
    FC=$(static_flags "$WORK/b/lut")
    for c in base:ab0 plain:nplain kern:lut model:nmodel; do
        # shellcheck disable=SC2046
        if built "${c#*:}"; then
            hl "abl_${c%%:*}" "${CC64[@]}" $(static_flags "$WORK/b/${c#*:}") "$HERE/ab/ab_loops.c" "$WORK/b/${c#*:}/libffts.a" -lm -static "$ABL_WRAP" || true
        fi
    done
    for c in nbase:ab0n nplain:nplain37 nkern:ndk37; do
        # shellcheck disable=SC2046
        if built "${c#*:}"; then
            hl "abl_${c%%:*}" "$NDKCC" --target=aarch64-linux-android37 -O2 -ffp-contract=off -static $(static_flags "$WORK/b/${c#*:}") \
                "$HERE/ab/ab_loops.c" "$WORK/b/${c#*:}/libffts.a" -lm "$ABL_WRAP" || true
        fi
    done
    [ -x "$WORK/h/abl_base" ] && [ -x "$WORK/h/abl_nbase" ] || die "cannot link ab/ab_loops.c against the base $AB_TAG (log/link.abl_base, log/link.abl_nbase)"
    # abl_lib <name> <build> <source> <C flags> [<line> <replacement>]...: the loop harness h/abl_c<name> on the library
    # that plant_ar makes in ab/c<name>
    abl_lib() {
        local p=$1 fl=$4 d=$WORK/ab/c$1
        shift
        plant_ar "$d" "$@"
        # shellcheck disable=SC2086
        if [ "$(cat "$d/prep")" = ok ] && ! hl "abl_c$p" "${CC64[@]}" $fl "$HERE/ab/ab_loops.c" "$d/libffts.a" -lm -static "$ABL_WRAP"; then echo nolink > "$d/prep"; fi
    }
    while IFS='|' read -r p s _ _ f1 t1 f2 t2; do
        E=()
        [ -z "$f1" ] || E+=("$f1" "$t1")
        [ -z "$f2" ] || E+=("$f2" "$t2")
        abl_lib "$p" lut "$KSRC/$s" "$FC" "${E[@]}"
    done <<< "$ABL_PLANTS"
    while IFS='|' read -r p f1 t1; do abl_lib "ts_$p" lut "$KSRC/ffts_transpose.c" "$FC" "$f1" "$t1"; done <<< "$TS_PLANTS"
    # the model with one line of its formulas wrong (ABX_PLANTS)
    while IFS='|' read -r p _ _ f1 t1; do
        abl_lib "$p" nmodel "$WORK/src/model/src/ffts_real.c" "$(static_flags "$WORK/b/nmodel")" "$f1" "$t1"
    done <<< "$ABX_PLANTS"
fi

# harness runs, the longest kinds first; the oracle processes (lines "O|...", lib.sh run_oracle) and the union harnesses
# (lines "S4|...", lib.sh run_s4: one writer, then its checkers in parallel) with them
{
    if on AB; then
        # the A/B harness (lines "X|...", lib.sh run_cmd): base and cand (plain) per group and mode, the longest group
        # first; then the self-test subset on the three self-test libraries
        for g in $AB_GROUPS; do
            for m in $AB_MODES; do for l in base cand; do echo "X|ab_${l}_${m}_${g%%,*}|q64|h/ab_$l|$LIM -f $m ${g//,/ }"; done; done
            for l in nbase ncand; do echo "X|ab_${l}_0_${g%%,*}|q64|h/ab_$l|$LIM -f 0 ${g//,/ }"; done
        done
        for p in null ulp swap; do echo "X|ab_plant_$p|q64|h/ab_$p|$AB_PLANT"; done
        # the loop harness: the real loops per library and mode, those with NaNs in the tables, those on data without a
        # rounding error with the controls of the model, the transposes per library, the self-test
        # (<name>_e: the even sizes that are no power of two, which base does not have)
        for m in $AB_MODES; do for l in base plain kern model; do echo "X|abl_${l}_$m|q64|h/abl_$l|-f $m real"; done; done
        for m in $AB_MODES; do for l in kern model; do echo "X|abl_${l}_${m}_e|q64|h/abl_$l|-e -f $m real"; done; done
        for l in nbase nplain nkern; do echo "X|abl_${l}_0|q64|h/abl_$l|-f 0 real"; done
        echo "X|abl_nkern_0_e|q64|h/abl_nkern|-e -f 0 real"
        for l in kern model nkern; do echo "X|abl_${l}_tab|q64|h/abl_$l|-f 0 tab"; echo "X|abl_${l}_tab_e|q64|h/abl_$l|-e -f 0 tab"; done
        for l in base kern nbase nkern; do echo "X|abl_${l}_tr|q64|h/abl_$l|-f 0 tr"; done
        for l in kern nkern; do echo "X|abl_${l}_trs|q64|h/abl_$l|-f 0 trs"; done
        while IFS='|' read -r p _ q _; do
            echo "X|abl_c$p|q64|h/abl_c$p|-f 0 $q"
            [ "$q" = tr ] || echo "X|abl_c${p}_e|q64|h/abl_c$p|-e -f 0 $q"
        done <<< "$ABL_PLANTS"
        while IFS='|' read -r p _; do echo "X|abl_cts_$p|q64|h/abl_cts_$p|-f 0 tr trs"; done <<< "$TS_PLANTS"
        for l in plain model kern nplain nkern $(sed 's/|.*//; s/^/c/' <<< "$ABX_PLANTS"); do
            echo "X|abl_${l}_dya|q64|h/abl_$l|-f 0 dya"; echo "X|abl_${l}_dya_e|q64|h/abl_$l|-e -f 0 dya"
        done
    fi
    if on S6 && [ "$FULL" = 1 ]; then
        # the helper programs of the NEON builds (lines "X|...", lib.sh run_cmd): g1_gen with the sizes and footprint
        # checks of oracle/gen_golden.sh, into s6/<variant>; g1_e2e on the golden files, for the library under test on its
        # own references (g/model); the plan-table dumps and the layout-A spec check
        gd() { case $1 in kern) echo g/model ;; *) echo g ;; esac; }   # gd <variant>: the directory of its golden files
        for v in $NVARS; do
            echo "X|${v}_g1huge|q64|h/${v}_g1gen|17 18 s6/$v/golden_huge.g1v s6/$v/final_huge.bin - 0"
            echo "X|${v}_e2ehuge|q64|h/${v}_g1e2e|$(gd "$v")/golden_huge.g1v"
        done
        echo "X|lut_a32|q32|h/lutdump_a32|s6/lut_a32.bin"
        for v in $NVARS; do
            echo "X|${v}_g1big|q64|h/${v}_g1gen|$(nv_lg "$v") 16 s6/$v/golden_big.g1v s6/$v/final_big.bin - 16"
            echo "X|${v}_g1small|q64|h/${v}_g1gen|$(nv_lg "$v") 10 s6/$v/golden_n32-1024.g1v s6/$v/final_small.bin s6/$v/manifest_n32-1024.txt 16"
            echo "X|${v}_e2ebig|q64|h/${v}_g1e2e|$(gd "$v")/golden_big.g1v $((1 << $(nv_lg "$v")))"
        done
        for v in $NVARS; do
            echo "X|${v}_lut|q64|h/${v}_lutdump|s6/$v/lut.bin $(nv_lg "$v")"
            echo "X|${v}_lutspec|q64|h/${v}_lutspec|$(nv_lg "$v")"
        done
    fi
    # the exact symmetries (e2e/symmetry.c) of the library under test and of the plain library; the S8 controls: the
    # library under test with a mutated kernel, and the unchanged one under RMode = RM
    if on S6; then echo "X|sym_kern|q64|h/sym_kern|-n $SYM_FROM"; echo "X|sym_plain|q64|h/sym_plain|"; fi
    if on S8; then echo "X|sym_round01|q64|h/sym_round01|-n $SYM_FROM"; echo "X|sym_rm|q64|h/sym_kern|-f rm -n $SYM_FROM"; fi
    # the transforms of 32 and 64 points, and their controls
    if on S6; then echo "X|small_lut|q64|h/small_lut|"; echo "X|small_model|q64|h/small_model|model"; fi
    if on S7; then echo "X|small_ndk37|q64|h/small_ndk37|"; fi
    # the lengths of the transforms inside Bluestein's algorithm
    if on S6; then
        for c in lut model; do echo "X|chirp_$c|q64|h/chirp_$c|"; done
        for c in gen plain; do echo "X|chirp_$c|q64|h/chirp_$c|pow2"; done
        echo "X|chirp_mem|native|h/chirp_mem|"; echo "X|mem_chirp|native|h/mem_chirp|"
    fi
    if on S7; then echo "X|chirp_ndk37|q64|h/chirp_ndk37|"; fi
    if on S8; then
        while IFS='|' read -r p _; do echo "sm_$p|q64|h/sm_$p|-e -m 64|c1d"; echo "X|small_sm_$p|q64|h/small_sm_$p|"; done <<< "$SM_PLANTS"
        while IFS='|' read -r p _; do echo "X|sym_sm_$p|q64|h/sym_sm_$p|-n $SYM_FROM"; done <<< "$SM_SYM"
        echo "sm_model|q64|h/model_s|-e -m 64|c1d"
    fi
    # the constructor checks; real 2-D transforms crash on x86-64, so only the 1-D plans run there (-1)
    if on S6; then echo "X|plans_lut|q64|h/plans_lut|"; echo "X|plans_gen|q64|h/plans_gen|"; fi
    if on S7 && [ "$FULL" = 1 ]; then echo "X|plans_ndk37|q64|h/plans_ndk37|"; echo "X|bufs_ndk37|q64|h/bufs_ndk37|"; echo "X|nd_ndk37|q64|h/nd_ndk37|"; fi
    if on S6; then echo "X|bufs_lut|q64|h/bufs_lut|"; echo "X|nd_lut|q64|h/nd_lut|"; echo "X|nd_gen|q64|h/nd_gen|1d"; fi
    if on R; then for b in ra32 ra32g; do echo "X|nd_$b|q32|h/nd_$b|1d"; done; echo "X|nd_x86b|native|h/nd_x86b|1d"; fi
    if on S7; then for b in $V7B; do echo "X|nd_$b|q32b|h/nd_$b|1d"; done; echo "X|nd_x64a|native|h/nd_x64a|1d"; fi
    # the controls of the sizes 2^a * 3^b * 5^c
    if on S8; then
        while IFS='|' read -r p _; do
            m=-e; [ "$p" != f_one ] || m="-s -z"
            echo "mx_$p|q64|h/mx_$p|$m|mixed"; echo "mx_$p|q64|h/mx_$p||bluestein"; echo "X|nd_mx_$p|q64|h/nd_mx_$p|1d"
        done <<< "$MX_PLANTS"
        while IFS='|' read -r p b _; do
            a=; [ "$b" = lut ] || a=pow2
            echo "ch_$p|q64|h/ch_$p|-e|bluestein"; echo "X|chirp_ch_$p|q64|h/chirp_ch_$p|$a"
        done <<< "$CH_PLANTS"
        echo "mx_model|q64|h/model_s|-s -z|mixed"
        echo "X|nd_x86mx|native|h/nd_x86mx|1d"
    fi
    if on S8; then while IFS='|' read -r p _; do echo "X|bufs_$p|q64|h/bufs_$p|"; done <<< "$RB_PLANTS"; fi
    # the even sizes that are no power of two on the other targets, and their controls
    if on S6; then echo "X|bufs_gen|q64|h/bufs_gen|even"; fi
    if on R; then for b in ra32 ra32g; do echo "X|bufs_$b|q32|h/bufs_$b|even"; done; echo "X|bufs_x86b|native|h/bufs_x86b|even"; fi
    if on S7; then for b in $V7B; do echo "X|bufs_$b|q32b|h/bufs_$b|even"; done; echo "X|bufs_x64a|native|h/bufs_x64a|even"; fi
    if on S8; then
        while IFS='|' read -r p b _; do
            case $b in x86b) a=native ;; ra32) a=q32 ;; *) a=q64 ;; esac
            echo "ev_$p|$a|h/ev_$p||r1d_even"; echo "X|bufs_ev_$p|$a|h/bufs_ev_$p|even"
        done <<< "$EV_PLANTS"
    fi
    if on S8; then
        while IFS='|' read -r p _; do echo "X|nd_$p|q64|h/nd_$p|other wide"; done <<< "$NB_PLANTS"
        while IFS='|' read -r p _ a _; do echo "X|nd_f_$p|q64|h/nd_f_$p|$a"; done <<< "$NF_PLANTS"
    fi
    if on R; then
        for b in ra32 ra32g; do echo "X|plans_$b|q32|h/plans_$b|"; echo "X|tr_$b|q32|h/tr_$b|-f 0 tr"; done
        for b in ra32 ra32g; do echo "X|c2d_$b|q32|h/c2d_$b|"; done
        echo "X|plans_x86b|native|h/plans_x86b|"; echo "X|c2d_x86b|native|h/c2d_x86b|"
    fi
    if on S7; then
        for b in $V7B; do
            echo "X|plans_$b|q32b|h/plans_$b|"; echo "X|pmem_$b|q32b|h/pmem_$b|"; echo "X|tr_$b|q32b|h/tr_$b|-f 0 tr"
        done
    fi
    # the controls of the transposes of ARM32: they stop at once or print flagged lines
    if on S8; then while IFS='|' read -r p _; do echo "X|tr_a32_$p|q32|h/tr_a32_$p|-f 0 tr"; done <<< "$A32_TRANS"; fi
    if on S8; then echo "X|plans_e3|q64|h/plans_e3|-c"; echo "X|plans_odd|q64|h/plans_odd|"; echo "X|plans_nan|q64|h/plans_lut|-p"; fi
    # the memory check of the plans
    if on S6; then echo "X|mem_b|native|h/mem_b|"; echo "X|mem_sse|native|h/mem_sse|"; echo "X|c2d_lut|q64|h/c2d_lut|"; echo "X|c2d_gen|q64|h/c2d_gen|"; fi
    if on S7; then echo "X|plans_x64a|native|h/plans_x64a|"; echo "X|c2d_x64a|native|h/c2d_x64a|"; fi
    if on S7; then for k in $KIND_OOP; do echo "x64a|native|h/x64a||$k"; done; fi
    if on S8; then echo "X|c2d_x86t|native|h/c2d_x86t|"; fi
    if on S6; then for b in lut gen; do echo "X|alloc_$b|q64|h/alloc_$b|"; done; fi
    if on R; then for b in ra32 ra32g; do echo "X|alloc_$b|q32|h/alloc_$b|"; done; echo "X|alloc_x86b|native|h/alloc_x86b|"; fi
    if on S7; then echo "X|alloc_x64a|native|h/alloc_x64a|"; echo "X|alloc_v7a21|q32b|h/alloc_v7a21|"; fi
    if on S7 && [ "$FULL" = 1 ]; then echo "X|alloc_ndk37|q64|h/alloc_ndk37|"; fi
    if on S8; then while IFS='|' read -r p _; do echo "X|alloc_af_$p|native|h/alloc_af_$p|"; done <<< "$ALLOC_PLANTS"; fi
    if on S8; then while IFS='|' read -r p _; do echo "X|mem_$p|native|h/mem_$p|"; done <<< "$MEM_PLANTS"; fi
    if on S7 && [ "$FULL" = 1 ]; then
        # the BTI programs: bti_ind under BTI enforcement and on the Armv8.0-A baseline, the negative control
        echo "X|bti_ind|qmax|h/bti_ind|"; echo "X|bti_ind_a53|q64|h/bti_ind|"; echo "X|bti_probe|qmax|h/bti_probe|"
    fi
    if on S8 && [ "$FULL" = 1 ]; then echo "X|lutb_lut|q64|h/lutb_dump|s8/lut_b.bin $KERN_LG"; echo "X|lutb_spec|q64|h/lutb_spec|$KERN_LG"; fi
    if on S4; then
        for h in x e o; do
            c=""; for off in $S4_OFFS; do c="$c off$off:h/xh_${h}64:$off"; done
            if on S5; then c="$c s5:h/xh_${h}64:$S5_OFF:s5"; fi
            if [ "$h" = x ]; then
                # the committed x kernels against the fused model on the same dump
                for off in $S4_OFFS; do c="$c kernoff$off:h/xh_kern64:$off"; done
                if on S5; then c="$c kerns5:h/xh_kern64:$S5_OFF:s5"; fi
            fi
            echo "S4|$h|h/xh_${h}32|${S4_ARGS[$h]}|${c# }"
        done
    fi
    if on S8; then
        # the S5 controls (full tier): on each small dump the unchanged checker in the mode s5, then the two control builds
        # (the checker of the committed x kernels with the same two builds: labels kerns5...)
        c5() { if [ "$FULL" = 1 ]; then echo " ${2:-}s5:h/xh_${1}64:$S5_OFF:s5 ${2:-}s5fpcr0:h/xh_s5_fpcr0_$1:$S5_OFF:s5 ${2:-}s5raw:h/xh_s5_raw_$1:$S5_OFF:s5"; fi; }
        echo "S4|c_x|h/xh_x32|${S4_CARGS[x]}|align64:h/xh_s4_align:64 align16:h/xh_s4_align:16 align4:h/xh_s4_align:4 d9:h/xh_s4_d9_x:64 oob64:h/xh_s4_oob:64 oob16:h/xh_s4_oob:16 model:h/xh_unfused_model:64$(c5 x)$(c5 kern kern)"
        gc=""; for p in ee oo ee2; do gc="$gc g_${p}_exit:h/xh_s4_g_e_${p}_exit:64"; done
        echo "S4|c_e|h/xh_e32|${S4_CARGS[e]}|i0i1:h/xh_s4_i0i1:64 d9:h/xh_s4_d9_e:64$gc$(c5 e)"
        gc=""; for p in oo_tail ee2_tail ee_exit; do gc="$gc g_$p:h/xh_s4_g_o_$p:64"; done
        echo "S4|c_o|h/xh_o32|${S4_CARGS[o]}|eows:h/xh_s4_eows:64 d9:h/xh_s4_d9_o:64$gc$(c5 o)"
    fi
    if on S3; then
        for f in huge big small; do
            case " $S3_FILES " in *" $f "*) ;; *) continue ;; esac
            # the plain x kernels with the committed e and o on the golden file, the S1 kernels on its re-recorded
            # counterpart (g/model)
            echo "O|$f.e2e|h/g1e2e||g/${S3_GOLDEN[$f]}"
            for v in plain kern; do
                case $v in plain) g=g/${S3_GOLDEN[$f]} ;; *) g=g/model/${S3_GOLDEN[$f]} ;; esac
                echo "O|$v.$f.port|h/g1c_$v|-m both -k $S3_ALL|$g"
                echo "O|$v.$f.ref|h/g1c_$v|-m both|$g"
                for k in $S3_KINDS; do echo "O|$v.$f.iso_$k|h/g1c_$v|-m iso -k ${k/x8_t/x8t}=port|$g"; done
            done
        done
    fi
    if on S8; then
        g=g/${S3_GOLDEN[small]}
        echo "O|s8.d9|h/g1c_d9|-m both -k $S3_ALL|$g"
        echo "O|s8.fz|h/g1c_fz|-m both -k $S3_ALL|$g"
        echo "O|s8.overread|h/g1c_overread|-m iso -k x4=port|$g"
        echo "O|s8.oorwrite|h/g1c_oorwrite|-v -m chain -k x4=port|$g"
        echo "O|s8.data|h/g1c_text|-m both -k x4=port|$g"
        echo "O|s8.arg_kind|h/g1c_plain|-k x8_t=port|$g"
        echo "O|s8.arg_pair|h/g1c_plain|-k x8t|$g"
        echo "O|s8.arg_mode|h/g1c_plain|-m isoo|$g"
        echo "O|s8.arg_option|h/g1c_plain|-q|$g"
        # the committed x kernels on the ARM32 golden file, and the plain ones on the re-recorded references
        echo "O|s8.kern_gold|h/g1c_kern|-m both -k $S3_ALL|$g"
        echo "O|s8.plain_model|h/g1c_plain|-m both -k $S3_ALL|g/model/${S3_GOLDEN[small]}"
    fi
    for k in c1d r1d r1d_ip bluestein bluestein_ip mixed mixed_ip r1d_even r1d_even_ip c2d c2d_ip mixed_2d mixed_2d_ip c3d r2d r2d_even \
             c1d_ip c1d_small c1d_small_ip; do
        # the passes of 3 and 5 in C, and the models of the references, leave it to the compiler which NaN an operation on
        # two NaNs returns, so the special values of the kinds that have a model are compared with canonical NaNs in S5;
        # the other kinds of generic C as they are
        case $k in mixed* | *_even*) z=-z ;; *) z= ;; esac
        if on S0; then
            case " $KIND_A32 " in *" $k "*) echo "a32|q32|h/a32||$k" ;; esac
            case " $KIND_R1 " in *" $k "*) echo "a32n|q32|h/a32n||$k" ;; esac
            echo "e3|q64|h/e3||$k"
        fi
        if on S6; then
            echo "gen_s|q64|h/gen_s|-e|$k"; echo "gen_d|q64|h/gen_d|-e $LIM|$k"
            for v in $NVARS; do
                l=; [ $v != scaf ] || l=$LIM
                echo "${v}_s|q64|h/${v}_s|-e $l|$k"; echo "${v}_d|q64|h/${v}_d|-e $LIM|$k"
            done
            case " $KIND_GATED " in *" $k "*) echo "model_s|q64|h/model_s|-e|$k" ;; esac
        fi
        if on S5; then
            echo "e3_s0|q64|h/e3|-s -f 0 $z $LIM|$k"; echo "e3_sz|q64|h/e3|-s -f fzdn $LIM|$k"
            echo "gen_s0|q64|h/gen_s|-s -f 0 $z $LIM|$k"; echo "gen_sz|q64|h/gen_s|-s -f fzdn $LIM|$k"
            case " $KIND_GATED " in *" $k "*)
                echo "e3z_s0|q64|h/e3z|-s -f 0 -z $LIM|$k"; echo "e3z_sz|q64|h/e3z|-s -f fzdn $LIM|$k"
                for v in plain kern model; do echo "${v}_s0|q64|h/${v}_s|-s -f 0 -z $LIM|$k"; echo "${v}_sz|q64|h/${v}_s|-s -f fzdn $LIM|$k"; done
                # the ordinary patterns under RMode = RM
                for v in kern model; do echo "${v}_rm|q64|h/${v}_s|-f rm $LIM|$k"; done ;;
            esac
        fi
        if on S6 && [ "$FULL" = 1 ]; then
            case " $KIND_OOP " in *" $k "*)
                echo "gen_o4|q64|h/gen_s|-o 4 $LIM|$k"; echo "gen_o16|q64|h/gen_s|-o 16 $LIM|$k"
                for v in $NVARS; do echo "${v}_o4|q64|h/${v}_s|-o 4 $LIM|$k"; echo "${v}_o16|q64|h/${v}_s|-o 16 $LIM|$k"; done ;;
            esac
        fi
        if on S7 && [ "$FULL" = 1 ]; then
            case " $KIND_STD " in *" $k "*) for api in $NDK_APIS; do
                l=$LIM; [ "$api" != 37 ] || l=
                echo "bionic$api|q64|h/bionic$api|$LIM|$k"; echo "kb$api|q64|h/kb$api|$l|$k"; done ;; esac
            case $k in c1d | bluestein | mixed | c2d) echo "bti|qmax|h/bti|$LIM|$k" ;; esac
        fi
        if on S7; then
            # 32-bit ARM Android; S7 compares its real 2-D transforms with those of ra32
            for b in $V7B; do
                l=$LIM; [ "$b" != v7a21 ] || l=
                case " $V7K $KIND_R2 " in *" $k "*) echo "$b|q32b|h/$b|$l|$k" ;; esac
                case " v7a21 v7ag " in *" $b "*) case " $OFFK " in *" $k "*) for o in 4 8; do echo "${b}_o$o|q32b|h/$b|-o $o $LIM|$k"; done ;; esac ;; esac
            done
        fi
        if on R || on S7; then
            case " $KIND_NOR2D " in *" $k "*) ! on R || echo "ra32|q32|h/ra32||$k" ;; esac
            case " $KIND_R2 " in *" $k "*) echo "ra32|q32|h/ra32||$k" ;; esac
        fi
        if on R; then
            case " $OFFK " in *" $k "*) for o in 4 8; do echo "ra32_o$o|q32|h/ra32|-o $o $LIM|$k"; done ;; esac
            case " $KIND_R1 $KIND_R2 " in *" $k "*) echo "ra32n|q32|h/ra32n||$k" ;; esac
            case " $KIND_OOP $IPKINDC " in *" $k "*) echo "ra32g|q32|h/ra32g||$k" ;; esac
            # c1d_ip is not supported, and its wrong results are not those of the run-time code of b22d839
            case " $KIND_OOP " in *" $k "*) echo "x86b|native|h/x86b||$k"; echo "x86c|native|h/x86c||$k" ;; esac
            case " $KIND_OOPC $KIND_R1 " in *" $k "*) echo "x86p|native|h/x86p||$k" ;; esac
        fi
        if ! on R && on S7; then case " $KIND_R1 $KIND_R2 " in *" $k "*) echo "x86b|native|h/x86b||$k" ;; esac; fi
        if on R && [ "$FULL" = 1 ]; then
            case " $KIND_OLDC r1d c1d_ip " in *" $k "*)
                echo "a32v4p|q32|h/a32v4p|$LIM|$k"; echo "ra32v4|q32|h/ra32v4|$LIM|$k"
                echo "x86hp|native|h/x86hp||$k"; echo "x86hb|native|h/x86hb||$k" ;;
            esac
            case " $KIND_NEW " in *" $k "*) echo "ra32v4|q32|h/ra32v4|-e|$k"; echo "x86hb|native|h/x86hb|-e|$k" ;; esac
        fi
        if on S8; then
            [ "$k" != c1d_small ] || echo "plant_stop|q64|h/plant_stop||$k"
            case $k in c1d_small | bluestein) echo "plant_err|q64|h/plant_err|-e|$k" ;; esac
            case $k in bluestein | c2d) echo "round01|q64|h/round01|-e|$k" ;; esac
            # the controls of the ARM32 checks
            case $k in
                c2d) for o in 0 4 8; do echo "a32_hints_o$o|q32|h/a32_hints|-o $o|$k"; done
                     echo "v7a_type|q32b|h/v7a_type||$k" ;;
                r2d) echo "a32_r2d|q32|h/a32_r2d||$k" ;;
            esac
            if [ "$FULL" = 1 ]; then
                case $k in bluestein | r1d) echo "contract|q64|h/contract||$k" ;; esac
                case $k in bluestein | r1d | r2d) echo "noalloc21|q64|h/noalloc21||$k"; echo "noalloc37|q64|h/noalloc37||$k" ;; esac
                [ "$k" != c1d ] || echo "lutb_s|q64|h/lutb_s||$k"
            fi
        fi
        if on RT; then echo "gcc14|q64|h/gcc14|-e|$k"; echo "gcc14g|q64|h/gcc14g|-e|$k"; fi
    done
    if on S8; then
        # the mutants (lines "M|...", lib.sh run_mut), short, last: the oracle on golden_n32-1024 and golden_big, the
        # union harness at base offset 64 B and its special-value mode
        while read -r nm f _; do
            [ -n "$nm" ] && [ "$(cat "$WORK/res/m/$nm.prep" 2> /dev/null)" = ok ] || continue
            echo "M|$nm.s3s|h/m/g1c_$nm|-m both -k ${M_KINDS[$f]} g/${S3_GOLDEN[small]}"
            echo "M|$nm.s3b|h/m/g1c_$nm|-m both -k ${M_KINDS[$f]} g/${S3_GOLDEN[big]}"
            echo "M|$nm.s4|h/m/xh_$nm|s4/m_$f.bin 64"
            echo "M|$nm.s5|h/m/xh_$nm|s4/m_$f.bin 64 s5"
        done <<< "$MLIST"
        # the mutants of the committed x kernels: the same runs, on the re-recorded references
        while read -r nm f _; do
            [ -n "$nm" ] && [ "$(cat "$WORK/res/m/$nm.prep" 2> /dev/null)" = ok ] || continue
            echo "M|$nm.s3s|h/m/g1c_$nm|-m both -k ${M_KINDS[$f]} g/model/${S3_GOLDEN[small]}"
            echo "M|$nm.s3b|h/m/g1c_$nm|-m both -k ${M_KINDS[$f]} g/model/${S3_GOLDEN[big]}"
            echo "M|$nm.s4|h/m/xh_$nm|s4/m_$f.bin 64"
            echo "M|$nm.s5|h/m/xh_$nm|s4/m_$f.bin 64 s5"
        done <<< "$FLIST"
    fi
} > "$WORK/jobs.txt"
t=$(date +%s)
xargs -P "$JOBS" -I{} bash -c 'case $1 in O\|*) run_oracle "${1#O|}" ;; S4\|*) run_s4 "${1#S4|}" ;; M\|*) run_mut "${1#M|}" ;; X\|*) run_cmd "${1#X|}" ;; *) run_job "$1" ;; esac' _ {} < "$WORK/jobs.txt" || true
info "harness runs: $(wc -l < "$WORK/jobs.txt") processes, $(since "$t")"
fi

# ==============================================================================================================
if on S0; then
    echo "== S0 references"
    probs=$( { runs_done a32 $KIND_A32; runs_done a32n $KIND_R1; runs_done e3 $KIND_ALL; } ) || true
    if [ -n "$probs" ]; then printf '%s\n' "$probs"; die "a reference run did not complete"; fi
    for f in $(for k in $KIND_A32; do echo a32.$k; done) $(for k in $KIND_R1; do echo a32n.$k; done) $(for k in $KIND_ALL; do echo e3.$k; done); do
        [ "$(tail -n 1 "$WORK/res/$f.txt")" = 'END ffts_hash defects=0' ] || die "the reference run $f reported defects"
    done
    hash_file a32 $KIND_A32; hash_file a32n $KIND_R1; hash_file e3 $KIND_ALL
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
if on S1; then
    echo "== S1 the committed kernels: regenerated by tools/neon64/regen.sh of the work tree (default include directory src/), compared, checked"
    rc=$(cat "$WORK/log/s1_regen.rc" 2> /dev/null || echo missing)
    cut -c1-160 "$WORK/log/s1_regen.txt" 2> /dev/null | indent || true
    r=$(cd "$WORK/s1/gen" 2> /dev/null && printf '%s\n' "$REGEN_SHA" | sha256sum --check --strict 2>&1) || true
    printf '%s\n' "$r" | indent
    n=0
    for f in e o x; do
        to=""; [ $f != x ] || to="to the fused form of the A32 source "
        if grep -q "^check-asm neon64_static_$f\.S .*: EQUIVALENT in the final state ${to}under " "$WORK/log/s1_regen.txt" 2> /dev/null &&
           grep -qx "neon64_static_$f\.S: OK" <<< "$r"; then n=$((n + 1)); fi
    done
    check S1.regen "$n" "regen.sh (exit $rc) wrote the e, o and x kernel sources with the include directory src/ of the work tree; $n of 3 are EQUIVALENT by their checker (check_eo.py for e and o; check_x48.py for x, its final-state mode with --form fused) and equal their pinned sha256" \
        bash -c "[ '$rc' = 0 ] && [ $n = 3 ]"
    # committed = regenerated: the committed sources equal the regenerated ones byte for byte, and the checkers report
    # EQUIVALENT on the committed sources themselves
    r=$(kern_cmp "$KSRC"); n=${r%%;*}
    check S1.committed "$n" "the committed kernel sources src/neon64_static_{e,o,x}.S equal the sources regen.sh wrote, byte for byte (cmp): $n of 3${r#"$n"}" \
        [ "$n" = 3 ]
    n=0; d=""
    for k in e o x; do
        if kcheck "$KSRC/neon64_static_$k.S" "$k" "$WORK/log/s1_check_$k.txt"; then n=$((n + 1)); else d="$d; $k: $(head -n 1 "$WORK/log/s1_check_$k.txt" 2> /dev/null | cut -c1-120)"; fi
    done
    check S1.committed_check "$n" "the symbolic checkers of tools/neon64 on the committed sources themselves (check_eo.py for e and o, under the preconditions EOFS_PRE; check_x48.py for x, its final-state mode with --form fused under XFS_PRE; tools/upstream/neon_static.s, include directory src/): $n of 3 EQUIVALENT${d}" \
        [ "$n" = 3 ]
    # the final-state mode of check_x48.py on the committed x source: every output word ends with the A32 expression in
    # which each twiddle sum is fused by the rule, and the ABI state is intact, under the preconditions it prints, which
    # must be XFS_PRE; and the number of fused values it met
    t=$(date +%s%N); s=0; fcheck fused "$KSRC/neon64_static_x.S" "$WORK/log/s1_final_x.txt" || s=$?
    t=$(( ($(date +%s%N) - t) / 1000000 ))
    r=$(head -n 1 "$WORK/log/s1_final_x.txt" 2> /dev/null | sed -nE 's/^check-asm [^ ]+ [^ ]+: (EQUIVALENT in the final state to the fused form of the A32 source|[0-9]+ finding\(s\)).*/\1/p')
    check S1.final_state 1 "check_x48.py --mode final-state --form fused on the committed x source (tools/upstream/neon_static.s, include directory src/; $t ms): exit $s, ${r:-no verdict line}; every output word of the six functions is the A32 expression with each twiddle sum fused by the rule (the product with the real part of the data rounded, the other one fused), and their ABI state is intact, under the preconditions $XFS_PRE" \
        [ "$s" = 0 ]
    nf=$(sed -nE 's/^   neon_static_x.*; ([0-9]+) fused values(;.*)?$/\1/p' "$WORK/log/s1_final_x.txt" 2> /dev/null | awk '{ n += $1 } END { print n + 0 }' || true)
    check S1.fused_values "${nf:--}" "the fused values that check_x48.py found in the committed x source, all in their places: ${nf:-?}, four per instruction ($FUSED_OPS instructions, one iteration of the x8 and x8_t loops)" \
        [ "$s" = 0 -a "${nf:-0}" = $((4 * FUSED_OPS)) ]
    # check_eo.py on the committed e and o sources: for every plan of its enumeration, every output word ends with the
    # A32 expression and the ABI state is intact, under the preconditions it prints, which must be EOFS_PRE
    n=0; d=""; t=$(date +%s%N)
    for k in e o; do
        if eocheck "$KSRC/neon64_static_$k.S" "$k" "$WORK/log/s1_final_$k.txt"; then n=$((n + 1))
        else d="$d; $k: $(sed -n '1s/.*: \([0-9]* finding(s)\).*/\1/p; 2p' "$WORK/log/s1_final_$k.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-160)"; fi
    done
    t=$(( ($(date +%s%N) - t) / 1000000 ))
    check S1.final_state_eo "$n" "check_eo.py on the committed e and o sources (tools/upstream/neon_static.s, include directory src/; $t ms): $n of 2 EQUIVALENT in the final state, every output word of the four functions and their ABI state, (i0, i1) in {1..5} x {0..4} with N = 16*(i0 + 1 + 2*i1), under the preconditions $EOFS_PRE${d}" \
        [ "$n" = 2 ]
    n=0; d=""
    for k in e o x; do
        r=$(text_ok "$WORK/k/$k.plain.o" "$k") && n=$((n + 1))
        d="$d; $k: $r"
    done
    check S1.text "$n" "the .text of the committed kernels' objects (aarch64-linux-gnu-gcc -c without branch protection, objcopy -O binary -j .text) has its pinned size and sha256 ($n of 3)${d}" \
        [ "$n" = 3 ]
    st=0; r=$(upstream_ok "$UPSTREAM") || st=1
    verdict S1.upstream "${r% *}" "$st" "the sources of the generators, tools/upstream/neon_static.s (sha256 ${r#* }...) and neon.s, equal those of src/ in b22d839 byte for byte: ${r% *} of 2"
    # the ARM32 assembly src/neon32_static.S: what the work tree's tools/neon32/derive.py writes from these sources
    st=0; r=$(a32_derive "$UPSTREAM" "$WORK/s1/neon32_static.S") || st=1
    cmp -s "$WORK/s1/neon32_static.S" "$KSRC/neon32_static.S" || st=1
    verdict S1.a32_source 1 "$st" "the committed ARM32 assembly src/neon32_static.S ($(wc -l < "$KSRC/neon32_static.S" 2> /dev/null || echo no) lines) equals, byte for byte, what tools/neon32/derive.py writes from neon_static.s and neon.s in tools/upstream: $r"
    # the plain x kernels, which no committed source contains: their source against the pin, and the one that
    # regen.sh --plain writes against it; both modes of the checker (the trace mode on x4); the .text pin
    st=0; h=$(plain_sha "$PXS") || st=1
    r=$(sed -nE 's/^(gen_x48: .*, form plain)$/\1/p' "$WORK/log/s1_plain.txt" 2> /dev/null || true)
    s=0; cmp -s "$PXS" "$WORK/s1/gen/plain/neon64_static_x.S" || s=1
    { [ "$rc" = 0 ] && [ -n "$r" ] && [ $s = 0 ]; } || st=1
    verdict S1.plain.source 2 "$st" "the plain form of the x kernels, gen_x48.py --form plain (${r:-no result line}): sha256 $h..., pinned ${PLAIN_SHA:0:16}...; the source that regen.sh --plain writes (exit $rc) $([ $s = 0 ] && echo 'is the same byte for byte' || echo differs)"
    n=0; s=0; fcheck plain "$PXS" "$WORK/log/s1_plain_x.txt" || s=$?; [ $s != 0 ] || n=$((n + 1))
    a=0; xtrace "$PXS" "$WORK/log/s1_plain_x4.txt" x4 || a=$?; [ $a != 0 ] || n=$((n + 1))
    check S1.plain.check "$n" "check_x48.py on that source: --mode final-state --form plain exit $s ($(head -n 1 "$WORK/log/s1_plain_x.txt" 2> /dev/null | sed -nE 's/^check-asm [^ ]+ [^ ]+: (EQUIVALENT|[0-9]+ finding\(s\)).*/\1/p'): every output word of the six functions is the A32 expression, and their ABI state is intact, under the preconditions XFS_PRE), the trace mode on x4 exit $a" \
        [ "$n" = 2 ]
    s=0; r=$(text_ok "$WORK/k/px.plain.o" px) || s=1
    verdict S1.plain.text 1 "$s" "the .text of the plain x object (as S1.text) has its pinned size and sha256: $r"
fi

# ==============================================================================================================
if on S2; then
    echo "== S2 static checks of the AArch64 objects: the generic C builds (-DENABLE_NEON=OFF, glibc and NDK), the plan-layout asserts, the kernels, and the NEON builds (the default configure)"
    t=$(date +%s)
    # the generic C builds: glibc gen and the NDK builds ng<API>, configured with -DENABLE_NEON=OFF
    gl=("$WORK/b/gen/libffts.a" "$WORK/b/gen/libffts.so")
    nk=(); for api in $NDK_APIS; do nk+=("$WORK/b/ng$api/libffts.a" "$WORK/b/ng$api/libffts.so"); done
    miss=0; for f in "${gl[@]}" "${nk[@]}"; do [ -f "$f" ] || miss=$((miss + 1)); done
    s1=0; r=$(s2_scan aarch64-linux-gnu-objdump "${gl[@]}") || s1=1; read -r og fg cg xg <<< "$r"
    s2=0; r=$(s2_scan aarch64-linux-gnu-objdump "${nk[@]}") || s2=1; read -r on fn cn xn <<< "$r"
    no=$((og + on))
    st=0; { [ $miss = 0 ] && [ $s1 = 0 ] && [ $s2 = 0 ] && [ "$no" -gt 0 ] && [ $((fg + fn)) = 0 ]; } || st=1
    verdict S2.fused "$no" "$st" "fused multiply-add instructions (fmla fmls fmadd fmsub fnmadd fnmsub fmlal fmlsl fcmla fcadd) in the $no objects of libffts.a and libffts.so of the generic C builds (-DENABLE_NEON=OFF; glibc $og, NDK API ${NDK_APIS// /+} $on; $miss file(s) missing): glibc $fg, NDK $fn"
    st=0; { [ $miss = 0 ] && [ $s1 = 0 ] && [ $s2 = 0 ] && [ "$no" -gt 0 ] && [ $((cg + cn)) = 0 ]; } || st=1
    verdict S2.fpcr "$no" "$st" "mrs/msr of FPCR or FPSR in the same $no objects: glibc $cg, NDK $cn"
    st=0; { [ $miss = 0 ] && [ $s2 = 0 ] && [ "$on" -gt 0 ] && [ "$xn" = 0 ]; } || st=1
    verdict S2.x18 "$on" "$st" "instructions that use x18 (reserved on Android) in the $on NDK objects of the generic C builds: $xn"
    info "S2: x18 in the glibc objects of the generic C build (a general register on Linux, allowed): $xg instructions"
    st=0; r=$(warn_check "$WORK/log/gen.build" "$WORK/src/b" gcc) || st=1
    read -r n m <<< "$(head -n 1 <<< "$r")"
    [ -z "$(tail -n +2 <<< "$r")" ] || tail -n +2 <<< "$r"
    verdict S2.warn_gcc "$n" "$st" "compiler warnings of the generic C build (GCC, -DENABLE_NEON=OFF): $n distinct, $m outside the pinned set of five (four unused double-precision tables of ffts_static.c, MULI_SIGN of ffts.c), no other warning line"
    st=0; nt=0; d=""
    for api in $NDK_APIS; do
        r=$(warn_check "$WORK/log/ng$api.build" "$WORK/src/b" clang) || st=1
        read -r n m <<< "$(head -n 1 <<< "$r")"
        [ -z "$(tail -n +2 <<< "$r")" ] || tail -n +2 <<< "$r"
        nt=$((nt + n)); d="$d, API $api: $n distinct, $m outside"
    done
    verdict S2.warn_ndk "$nt" "$st" "compiler warnings of the NDK generic C builds (clang, -DENABLE_NEON=OFF) within the pinned set (the four unused double-precision tables of ffts_static.c, -Wunused-const-variable), no linker or other warning line${d}"
    api=$(api_funcs "$WORK/src/b/include/ffts.h")
    na=$(grep -c . <<< "$api" || true)
    st=0; nso=0; d=""
    for so in "$WORK/b/gen/libffts.so" $(for a in $NDK_APIS; do echo "$WORK/b/ng$a/libffts.so"; done); do
        nso=$((nso + 1))
        ds=$(dynsym_funcs "$so")
        x=$(comm -3 <(printf '%s\n' "$api") <(printf '%s\n' "$ds") | sed 's/^\t/+/; s/^\([^+]\)/-\1/' | tr '\n' ' ')
        [ -f "$so" ] && [ "$na" = 8 ] && [ -z "$x" ] || st=1
        d="$d; ${so#$WORK/b/}: $(grep -c . <<< "$ds" || true) defined functions${x:+, differences: $x}"
    done
    verdict S2.dynsym "$nso" "$st" "the functions each shared library of the generic C builds exports are exactly the $na FFTS_API functions of include/ffts.h${d}"
    # the plan-layout asserts of ffts_static.c (they sit under HAVE_NEON): the library under test (the default configure,
    # NEON) compiles them, the generic C build (no HAVE_NEON) has none
    f64=$(static_flags "$WORK/b/lut"); fgen=$(static_flags "$WORK/b/gen")
    nhn=$(grep -oE -- '-DHAVE_NEON( |$)' <<< "$f64" | wc -l || true); ghn=$(grep -oE -- '-DHAVE_NEON( |$)' <<< "$fgen" | wc -l || true)
    # shellcheck disable=SC2086
    { s1=0; aarch64-linux-gnu-gcc $f64 -c "$WORK/src/b/src/ffts_static.c" -o "$WORK/s2/ffts_static.neon.o" > "$WORK/log/s2_asserts.log" 2>&1 || s1=$?
      read -r na nm <<< "$(plan_asserts aarch64-linux-gnu-gcc $f64 "$WORK/src/b/src/ffts_static.c")"
      read -r n0 _ <<< "$(plan_asserts aarch64-linux-gnu-gcc $fgen "$WORK/src/b/src/ffts_static.c")"; }
    st=0; r=$(warn_check "$WORK/log/s2_asserts.log" "$WORK/src/b" gcc) || st=1
    read -r nw mw <<< "$(head -n 1 <<< "$r")"
    [ -z "$(tail -n +2 <<< "$r")" ] || tail -n +2 <<< "$r"
    check S2.asserts "$na" "aarch64-linux-gnu-gcc -c src/ffts_static.c with the library under test's flags ($nhn -DHAVE_NEON): exit $s1, $na _Static_assert with $nm distinct plan-layout messages (the 7 plan offsets of src/ffts_asm_offsets.h, pointer-sized ptrdiff_t, 8-byte offsets[] entries), $nw warnings, $mw outside the pinned set; with the generic C build's flags ($ghn -DHAVE_NEON): $n0 _Static_assert" \
        bash -c "[ -n '$fgen' ] && [ '$nhn' = 1 ] && [ '$ghn' = 0 ] && [ $s1 = 0 ] && [ $st = 0 ] && [ '$na' = 9 ] && [ '$nm' = 9 ] && [ '$n0' = 0 ]"
    # src/neon64_asm.h: a stub kernel source assembled with and without branch protection, by GCC and by the NDK's clang
    printf '#include "neon64_asm.h"\n\t.arch armv8-a\n\tffts_a64_func ffts_gate_stub\n\tret\n\tffts_a64_endfunc ffts_gate_stub\n' > "$WORK/s2/stub.S"
    st=0; n=0; d=""
    for a in gcc:off gcc:standard clang:off clang:standard; do
        cc=${a%%:*}; bp=${a#*:}
        case $cc in gcc) C=(aarch64-linux-gnu-gcc) ;; *) C=("$NDKCC" --target=aarch64-linux-android21) ;; esac
        F=(); [ "$bp" = off ] || F=(-mbranch-protection=standard)
        o=$WORK/s2/stub.$cc.$bp.o
        s=0; "${C[@]}" "${F[@]}" -I"$WORK/src/b/src" -c "$WORK/s2/stub.S" -o "$o" > "$WORK/log/s2_stub.$cc.$bp" 2>&1 || s=$?
        nn=$(readelf -n -W "$o" 2> /dev/null | grep -c 'NT_GNU_PROPERTY_TYPE_0' || true)
        np=$(readelf -n -W "$o" 2> /dev/null | grep -c 'Properties: AArch64 feature: BTI, PAC$' || true)
        ns=$(readelf -S -W "$o" 2> /dev/null | grep -c ' \.note\.gnu\.property ' || true)
        i0=$(aarch64-linux-gnu-objdump -d --no-show-raw-insn "$o" 2> /dev/null | awk -F'\t' '/^[[:space:]]*0:\t/ { print $2 ($3 == "" ? "" : " " $3); exit }')
        if [ "$bp" = off ]; then w="0 0 0"; wi=ret; else w="1 1 1"; wi="bti c"; fi
        if [ "$s" = 0 ] && [ "$nn $np $ns" = "$w" ] && [ "$i0" = "$wi" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $cc, branch protection $bp: exit $s, $nn property note(s), $np BTI+PAC, $ns .note.gnu.property section(s), first instruction '$i0'"
    done
    verdict S2.bti_note "$n" "$st" "a stub kernel source with #include \"neon64_asm.h\" and one ffts_a64_func/ffts_a64_endfunc pair, assembled: the GNU property note (AArch64 feature: BTI, PAC) and a 'bti c' landing pad with -mbranch-protection=standard, neither without it${d}"
    # the S1 kernels (the committed sources), assembled without and with -mbranch-protection=standard
    plan_offsets aarch64-linux-gnu-gcc "$WORK/src/b/src" > "$WORK/s2/plan_offsets.txt"
    poffs() { awk -v want=" $1 " 'index(want, " " $1 " ") { print $2 }' "$WORK/s2/plan_offsets.txt" | sort -n | tr '\n' ' ' | sed 's/ $//'; }
    pe=$(poffs "$PLAN_E"); po=$(poffs "$PLAN_O"); nf=$(grep -c . "$WORK/s2/plan_offsets.txt" || true)
    check S2.kern_plan 2 "the plan fields the leaf kernels load, at the FFTS_PLAN_* offsets of src/ffts_asm_offsets.h for AArch64 ($nf fields): e ($PLAN_E) at $pe, pinned $PLAN_E_OFFS; o ($PLAN_O) at $po, pinned $PLAN_O_OFFS" \
        bash -c "[ '$nf' = 7 ] && [ '$pe' = '$PLAN_E_OFFS' ] && [ '$po' = '$PLAN_O_OFFS' ]"
    st=0; n=0; d=""
    for k in e o; do
        for b in plain bti; do
            if scan_eo "$WORK/k/$k.$b.o" "$k" "$WORK/log/s2_kern_$k.$b.txt"; then n=$((n + 1)); else st=1; grep 'violations: \[' "$WORK/log/s2_kern_$k.$b.txt" | cut -c1-300 | indent || true; fi
            d="$d; $k $b: $(grep -c 'violations: none' "$WORK/log/s2_kern_$k.$b.txt" 2> /dev/null || true) of 3 sections clean"
        done
    done
    verdict S2.kern_eo "$n" "$st" "tools/neon64/static_check_eo.py on the e and o objects, without and with branch protection: no fused op, no system register, no x18; x0 only read through ldr/ldp; d8-d15 saved before the first write and reloaded last; SP only -64/+64; exactly the plan fields of their kernel; the four-leaf vocabulary (FP on .2s and .4s vectors only, no scalar, by-element or .2d form; permutes only trn1/trn2/zip1/zip2 and dup .2d; no other arrangement); every global symbol FUNC GLOBAL HIDDEN with a size, .note.GNU-stack, bti c first exactly when the BTI note is present${d}"
    st=0; n=0; d=""
    for b in plain bti; do
        if scan_x "$WORK/k/x.$b.o" "$WORK/log/s2_kern_x.$b.txt" fused; then n=$((n + 1)); else st=1; sed -n '/violation(s)/,$p' "$WORK/log/s2_kern_x.$b.txt" | cut -c1-300 | indent || true; fi
        d="$d; $b: $(grep '^static scan' "$WORK/log/s2_kern_x.$b.txt" 2> /dev/null || echo 'no result'), $(grep '^ELF:' "$WORK/log/s2_kern_x.$b.txt" 2> /dev/null || true)"
    done
    verdict S2.kern_x "$n" "$st" "tools/neon64/static_check_x48.py --form fused on the x object, without and with branch protection: the closed mnemonic set of the fused form (fmla and fmls on .4s, no other fused op), no system register, no x18-x30 or SP operand (no frame), GPRs written only x0-x8 and x12, V registers only v0-v7 and v16-v23 (x4) or v16-v31 (x8, x8_t), .4s only, one ret at the end; each symbol FUNC GLOBAL HIDDEN with a size and no other global symbol, bti c first exactly when the BTI note is present${d}"
    ko=(); for k in e o x; do for b in plain bti; do ko+=("$WORK/k/$k.$b.o"); done; done
    s=0; r=$(s2_scan aarch64-linux-gnu-objdump "${ko[@]}") || s=1; read -r nk fk ck xk <<< "$r"
    d=""; for f in "${ko[@]}"; do d="$d $(fused_in "$f")"; done; d=$(tr -s ' ' <<< "$d" | sed 's/^ //; s/ $//')
    st=0; { [ $s = 0 ] && [ "$nk" = 6 ] && [ "$fk" = $((2 * FUSED_OPS)) ] && [ "$d" = "x.plain.o:$FUSED_OPS x.bti.o:$FUSED_OPS" ] && [ "$ck" = 0 ] && [ "$xk" = 0 ]; } || st=1
    verdict S2.kern_scan "$nk" "$st" "the instruction scan of S2 on the six kernel objects: fused multiply-adds ${d:-none} ($FUSED_OPS in the x object, none in the e and o objects), $ck FPCR/FPSR accesses, $xk uses of x18"
    st=0; n=0; d=""
    for k in e o x; do
        if arch_ok "$KSRC/neon64_static_$k.S" "$WORK/src/b/src" "$WORK/log/s2_arch.$k.log"; then n=$((n + 1)); else st=1; fi
        d="$d; $k: $(grep '^architecture directives:' "$WORK/log/s2_arch.$k.log" 2> /dev/null | sed 's/^architecture directives: //' || true)"
    done
    verdict S2.kern_armv80 "$n" "$st" "Armv8.0-A vocabulary: each kernel source, preprocessed, selects '.arch armv8-a' and no other .arch, .arch_extension or .cpu, and assembles with -march=armv8-a, so GNU as accepted only Armv8.0-A instructions with its default extensions FP and AdvSIMD (S3 also runs them under qemu-aarch64 -cpu cortex-a53)${d}"
    # the NEON builds of the S1 kernels as CMake built them, each the default configure: glibc lut, the library under
    # test (GCC), the NDK builds ndk<API> (clang), and in the full tier the BTI builds btik and btic (S7) and the
    # scaffold build nscaf (S6)
    NB=(lut); for a in $NDK_APIS; do NB+=("ndk$a"); done
    NBX=("${NB[@]}"); [ "$FULL" = 0 ] || NBX+=(btik)
    NSO=("${NB[@]}"); [ "$FULL" = 0 ] || NSO=(nscaf "${NB[@]}" btik btic)
    # what ships: the default AArch64 configure builds the NEON library, and every NEON build of the S1 kernels
    # configured the default kernel list, without the override
    ND=("${NB[@]}"); [ "$FULL" = 0 ] || ND+=(btik btic)
    st=0; n=0; d=""
    for b in "${ND[@]}"; do
        if r=$(neon_default "$b"); then n=$((n + 1)); else st=1; fi
        d="$d; $b: $r"
    done
    verdict S2.neon_default "$n" "$st" "the default AArch64 configure builds the NEON library of the S1 kernels: configured without -DENABLE_NEON, ENABLE_NEON ON in CMakeCache.txt, HAVE_NEON in flags.make, FFTS_A64_NEON_SOURCES at its default, $NV_DEFAULT (no override), and the kernel objects compiled from src/ of the work tree: $n of ${#ND[@]}${d}"
    st=0; n=0; d=""
    for b in "${NB[@]}"; do
        r=$(aarch64-linux-gnu-nm -A "$WORK/b/$b/libffts.a" 2> /dev/null || true)
        nd=$(grep -cE 'libffts\.a:neon64_static_[eox]\.S\.o: *[0-9a-f]+ T neon_static_(e|o|x4|x8|x8_t)_[fi]$' <<< "$r" || true)
        nr=$(grep -cE 'ref_static_|ref_kernels|libffts\.a:ref\.c\.o:' <<< "$r" || true)
        [ "$nd" = 10 ] && [ "$nr" = 0 ] || st=1
        n=$((n + nd)); d="$d; $b: $nd, $nr scaffold or ref.c symbol(s)"
    done
    verdict S2.neon_nm "$n" "$st" "nm of libffts.a of each NEON build of the S1 kernels: the ten neon_static_* defined (T) in neon64_static_{e,o,x}.S.o, no symbol of oracle/ref.c or of the scaffold${d}"
    # the kernel scans of S2 and the .text pins of S1 on the kernel objects CMake built (GCC, the NDK's clang)
    st=0; n=0; d=""; s=0; nt=0; dt=""
    for b in "${NBX[@]}"; do
        o=$WORK/s2/kobj/$b
        if kobjs "$WORK/b/$b/libffts.a" "$o"; then
            m=0
            for k in e o x; do
                if [ $k = x ]; then r=0; scan_x "$o/neon64_static_x.S.o" "$o/x.txt" fused || r=1
                else r=0; scan_eo "$o/neon64_static_$k.S.o" $k "$o/$k.txt" || r=1; fi
                if [ $r = 0 ]; then m=$((m + 1)); else st=1; fi
                if [ "$b" != btik ]; then
                    if text_ok "$o/neon64_static_$k.S.o" $k > /dev/null; then nt=$((nt + 1)); else s=1; dt="$dt $b/$k"; fi
                fi
            done
            n=$((n + m)); d="$d; $b: $m of 3 clean"
        else st=1; s=1; d="$d; $b: the kernel objects are missing"; fi
    done
    verdict S2.neon_kern "$n" "$st" "tools/neon64/static_check_eo.py and static_check_x48.py on the kernel objects that CMake built into libffts.a of each NEON build (GCC; the NDK's clang; with branch protection in the full tier), with the rules of S2.kern_eo and S2.kern_x${d}"
    verdict S2.neon_text "$nt" "$s" "the .text of the same kernel objects without branch protection has the pinned size and sha256 of S1 (TEXT_SHA): $nt of $((3 * ${#NB[@]}))${dt:+; differing:$dt}"
    gl=(); nk=()
    for b in "${NB[@]}"; do
        case $b in lut) gl+=("$WORK/b/$b/libffts.a" "$WORK/b/$b/libffts.so") ;; *) nk+=("$WORK/b/$b/libffts.a" "$WORK/b/$b/libffts.so") ;; esac
    done
    s1=0; r=$(s2_scan aarch64-linux-gnu-objdump "${gl[@]}") || s1=1; read -r og fg cg _ <<< "$r"
    s2=0; r=$(s2_scan aarch64-linux-gnu-objdump "${nk[@]}") || s2=1; read -r on fn cn xn <<< "$r"
    st=0; { [ $s1 = 0 ] && [ $s2 = 0 ] && [ "$og" -gt 0 ] && [ "$on" -gt 0 ] && [ "$fg" = $((${#gl[@]} * FUSED_LIB[g])) ] &&
            [ "$fn" = $((${#nk[@]} * FUSED_LIB[c])) ] && [ $((cg + cn + xn)) = 0 ]; } || st=1
    verdict S2.neon_scan "$((og + on))" "$st" "the instruction scan of S2 on the $((og + on)) objects of libffts.a and libffts.so of the NEON builds (glibc $og, NDK $on): fused multiply-adds glibc $fg, ${FUSED_LIB[g]} in each of the ${#gl[@]} files, NDK $fn, ${FUSED_LIB[c]} in each of the ${#nk[@]}; FPCR/FPSR accesses glibc $cg, NDK $cn; x18 in the NDK objects $xn"
    # where they are: the x object, with its exact numbers per function, and the objects of src/ffts_real.c,
    # src/ffts_mixed.c and src/ffts_small.c; no other object
    w=$(for f in $FUSED_FN; do echo "${f%:*}:${f#*:}+${f#*:}"; done | tr '\n' ' ' | sed 's/ $//')
    st=0; r=$(fused_ops "$WORK/k/x.plain.o"); [ "$r" = "$w" ] || st=1
    n=0; d=""
    for b in "${ND[@]}"; do
        a=$(fused_in "$WORK/b/$b/libffts.a"); s=$(fused_in "$WORK/b/$b/libffts.so")
        c=c; [ "$b" != lut ] || c=g
        { [ "$a" = "${FUSED_OBJ[$c]}" ] && [[ "$s" =~ ^libffts\.so(\.[0-9.]+)?:${FUSED_LIB[$c]}$ ]]; } || st=1
        for f in $a $s; do n=$((n + ${f##*:})); done
        d="$d; $b: ${a:-none}, ${s:-none}"
    done
    verdict S2.neon_fused "$n" "$st" "the fused operations of the library under test, fmla+fmls per function of the x object: $r; per object of libffts.a and in libffts.so of each NEON build: the pinned number in the x object and in those of src/ffts_real.c, src/ffts_mixed.c and src/ffts_small.c, none in any other${d}"
    st=0; nt=0; d=""
    for b in "${NB[@]}"; do
        case $b in lut) cc=gcc ;; *) cc=clang_neon ;; esac
        r=$(warn_check "$WORK/log/$b.build" "$WORK/src/b" "$cc") || st=1
        read -r n m <<< "$(head -n 1 <<< "$r")"
        [ -z "$(tail -n +2 <<< "$r")" ] || tail -n +2 <<< "$r"
        nt=$((nt + n)); d="$d, $b: $n distinct, $m outside"
    done
    verdict S2.neon_warn "$nt" "$st" "compiler warnings of the NEON builds (the default configure) within the pinned sets (GCC: the five of S2.warn_gcc, MULI_SIGN of ffts.c included; the NDK's clang: the four unused tables of S2.warn_ndk, MULI_SIGN, and the four generic C passes of ffts_static.c that the kernels replace, lib.sh WARN_CLANG_NEON), no linker or other warning line${d}"
    st=0; n=0; d=""
    for b in "${NSO[@]}"; do
        so=$WORK/b/$b/libffts.so; n=$((n + 1))
        ds=$(dynsym_funcs "$so")
        x=$(comm -3 <(api_funcs "$WORK/src/b/include/ffts.h") <(printf '%s\n' "$ds") | sed 's/^\t/+/; s/^\([^+]\)/-\1/' | tr '\n' ' ')
        nn=$(grep -c '^neon_static_' <<< "$ds" || true)
        [ -f "$so" ] && [ -z "$x" ] && [ "$nn" = 0 ] || st=1
        d="$d; $b: $(grep -c . <<< "$ds" || true) defined functions, $nn neon_static_*${x:+, differences: $x}"
    done
    verdict S2.neon_dynsym "$n" "$st" "the functions each shared library of the NEON builds exports are exactly the 8 FFTS_API functions of include/ffts.h, no neon_static_* kernel${d}"
    st=0; n=0; d=""
    for b in "${NSO[@]}"; do
        for f in libffts.so ffts_test; do
            g=$(gnu_stack "$WORK/b/$b/$f"); n=$((n + 1))
            [ "$g" = RW ] || { st=1; d="$d $b/$f:$g"; }
        done
    done
    verdict S2.neon_stack "$n" "$st" "the GNU_STACK program header of libffts.so and ffts_test of each NEON build is RW (no executable stack): $n files${d:+; not RW:$d}"
    # the plain x kernels: their objects (assembled as the S1 kernels, and the one CMake built into the plain library) by
    # the static scan with the rules of the plain form; no fused operation anywhere in the plain libraries, and in the
    # model only where its four parts have them
    st=0; n=0; d=""; o=$WORK/s2/kobj/nplain
    kobjs "$WORK/b/nplain/libffts.a" "$o" || st=1
    for f in "plain:$WORK/k/px.plain.o" "bti:$WORK/k/px.bti.o" "cmake:$o/neon64_static_x.S.o"; do
        b=${f%%:*}
        if scan_x "${f#*:}" "$WORK/log/s2_plain_x.$b.txt" plain; then n=$((n + 1)); else st=1; sed -n '/violation(s)/,$p' "$WORK/log/s2_plain_x.$b.txt" | cut -c1-300 | indent || true; fi
        d="$d; $b: $(grep '^static scan' "$WORK/log/s2_plain_x.$b.txt" 2> /dev/null || echo 'no result')"
    done
    r=$(text_ok "$o/neon64_static_x.S.o" px) || st=1
    verdict S2.plain.kern "$n" "$st" "tools/neon64/static_check_x48.py --form plain on the plain x object, without and with branch protection and as CMake built it into the plain library: the rules of S2.kern_x without any fused op${d}; .text of the CMake object $r"
    pl=(); for v in $NVARS; do case $v in kern) ;; *) b=$(nvbuild "$v"); pl+=("$WORK/b/$b/libffts.a" "$WORK/b/$b/libffts.so") ;; esac; done
    s=0; r=$(s2_scan aarch64-linux-gnu-objdump "$WORK/k/px.plain.o" "$WORK/k/px.bti.o" "${pl[@]}") || s=1; read -r n fk ck _ <<< "$r"
    st=0; { [ $s = 0 ] && [ "$n" -gt 0 ] && [ "$fk" = 0 ] && [ "$ck" = 0 ]; } || st=1
    verdict S2.plain.fused "$n" "$st" "fused multiply-adds in the $n objects of the plain x kernels and of libffts.a and libffts.so of the library builds without fused operations ($(for v in $NVARS; do [ "$v" = kern ] || printf '%s ' "$v"; done | sed 's/ $//')): $fk; FPCR/FPSR accesses: $ck"
    s=0; arch_ok "$PXS" "$WORK/src/b/src" "$WORK/log/s2_arch.plain.log" || s=1
    verdict S2.plain.armv80 1 "$s" "Armv8.0-A vocabulary of the plain source, as S2.kern_armv80: $(grep '^architecture directives:' "$WORK/log/s2_arch.plain.log" 2> /dev/null | sed 's/^architecture directives: //' || true)"
    m=$(fused_in "$WORK/b/nmodel/libffts.a"); n=$(wc -w <<< "$m")
    check S2.model.fused "$n" "the objects of the C model's libffts.a with fused multiply-adds: ${m:-none}, that is oracle/ref.c (the x kernels), src/ffts_real.c (the real loops), src/ffts_mixed.c (scaffold/mixed_model.c) and src/ffts_small.c (scaffold/small_model.c; $FUSED_MODEL pinned in each of the three), as in the library under test" \
        [ "$(tr ' ' '\n' <<< "$m" | sed -E 's/^(ref\.c\.o):[0-9]+$/\1/' | sort | tr '\n' ' ')" = "ffts_mixed.c.o:$FUSED_MODEL ffts_real.c.o:$FUSED_MODEL ffts_small.c.o:$FUSED_MODEL ref.c.o " ]
    # the real loops of the model and of the plain library are C: with the asm loop of the library under test in the
    # model, S6 and AB would compare that loop with itself
    st=0; n=0; d=""
    while IFS='|' read -r b s w; do
        # shellcheck disable=SC2046
        r=$(real_loop_c "$WORK/b/$b/libffts.a" "$WORK/src/$s/src/ffts_real.c" $(static_flags "$WORK/b/$b"))
        if built "$b" && [ "$r" = "$w" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $s: $r (pinned $w)"
    done <<< "$REAL_LOOP_C"
    verdict S2.model.real_c "$n" "$st" "the real loops of the model and of the plain library are plain C, not the AdvSIMD loop of the library under test: fused multiply-adds in ffts_real.c.o, the vector ones among them, and the lines of src/ffts_real.c, preprocessed with the flags of the build, that name ffts_real_pairs_a64${d}"
    # the inline assembly of the library under test: every C source that CMake compiled into its libffts.a, preprocessed
    # with its flags
    st=0; n=0; r=""; d=""
    for s in $({ aarch64-linux-gnu-ar t "$WORK/b/lut/libffts.a" 2> /dev/null || true; } | sed -n 's/\.c\.o$/.c/p' | sort); do
        f=$WORK/log/s2_asm.$s.txt
        # shellcheck disable=SC2046
        asm_check "$KSRC/$s" "$f" $(static_flags "$WORK/b/lut") || { st=1; indent < "$f"; }
        a=$(asm_sum "$f")
        [ "$a" != 0:0 ] || continue
        r="$r $s:$a"; n=$((n + ${a%:*})); d="$d; $s: $(sed -n '1s/^inline_asm: //p' "$f")"
    done
    [ "${r# }" = "$ASM_STMTS" ] || st=1
    verdict S2.inline_asm "$n" "$st" "elf/inline_asm.py on the C sources of the library under test, as preprocessed for its build: every register that an asm statement writes is in its clobber list, none is v8-v15, x18 or sp, \"memory\" is there, every operand it writes is read-write, no register is read before it is written; asm statements and their fmla and fmls:${r:- none} (pinned $ASM_STMTS)${d}"
    if [ "$FULL" = 1 ]; then
        # guards: each refused floating-point flag stops the AArch64 configure; ffts.c stops with #error
        st=0; i=0; d=""
        for g in $GUARDS; do
            i=$((i + 1)); c=$(cat "$WORK/log/guard$i.cfgrc" 2> /dev/null || echo missing)
            grep -qF "FFTS: '$g' is not supported on AArch64" "$WORK/log/guard$i.cfg" 2> /dev/null && [ "$c" != 0 ] || st=1
            d="$d, $g: exit $c"
        done
        verdict S2.guard_cmake "$i" "$st" "the AArch64 configure with each refused flag in CMAKE_C_FLAGS stops with its FATAL_ERROR${d}"
        c=$(cat "$WORK/log/guardcfg.cfgrc" 2> /dev/null || echo missing)
        check S2.guard_cmake_config 1 "the AArch64 configure with -ffast-math in CMAKE_C_FLAGS_RELEASE stops with its FATAL_ERROR: exit $c" \
            bash -c "[ '$c' != 0 ] && grep -qF \"FFTS: '-ffast-math' is not supported on AArch64\" '$WORK/log/guardcfg.cfg'"
        gcc_ffts() {   # gcc_ffts <name> <flags...>: compile the work tree's src/ffts.c for AArch64; log in log/guard_cc.<name>
            local name=$1; shift
            aarch64-linux-gnu-gcc -O2 "$@" -I"$WORK/src/b/include" -I"$WORK/src/b/src" -c "$WORK/src/b/src/ffts.c" \
                -o "$WORK/s2/ffts.$name.o" > "$WORK/log/guard_cc.$name" 2>&1
        }
        # the preprocessor definitions of the library under test's build
        defs=$(sed -n 's/^C_DEFINES = //p' "$WORK/b/lut/CMakeFiles/ffts_static.dir/flags.make" 2> /dev/null || true)
        # shellcheck disable=SC2086
        { s0=0; gcc_ffts plain $defs || s0=$?
          s1=0; gcc_ffts fastmath $defs -ffast-math || s1=$?
          s2=0; gcc_ffts nosz $defs -fno-signed-zeros || s2=$?; }
        e1=$(grep -c 'error: #error "FFTS: do not build ffts.c with -ffast-math' "$WORK/log/guard_cc.fastmath" || true)
        e2=$(grep -c 'error: #error "FFTS: do not build ffts.c with -ffast-math' "$WORK/log/guard_cc.nosz" || true)
        w0=$(grep -c 'warning:' "$WORK/log/guard_cc.plain" || true)
        check S2.guard_cc 2 "aarch64-linux-gnu-gcc -c src/ffts.c with the library's definitions: with -ffast-math exit $s1 ($e1 #error), with -fno-signed-zeros exit $s2 ($e2 #error); control without either flag: exit $s0, $w0 warnings" \
            bash -c "[ $s0 = 0 ] && [ '$w0' = 0 ] && [ $s1 != 0 ] && [ $s2 != 0 ] && [ '$e1' -ge 1 ] && [ '$e2' -ge 1 ]"
    fi
    info "S2 evaluation: $(since "$t")"
fi

# canline <e o x4 x8 x8_t>: the port provider's canary totals line for these calls per kind and no violation
canline() {
    echo "CANARY port: $(($1 + $2 + $3 + $4 + $5)) calls (e $1, o $2, x4 $3, x8 $4, x8_t $5), 0 violations (e 0, o 0, x4 0, x8 0, x8_t 0)"
}
KL_PORT="kernels: e=port o=port x4=port x8=port x8_t=port  sizeof(ptrdiff_t)=8"
KL_REF="kernels: e=ref o=ref x4=ref x8=ref x8_t=ref  sizeof(ptrdiff_t)=8"

# ==============================================================================================================
if on S3; then
    echo "== S3 per-pass oracle (provider port, every call through the ABI and FPCR canary): the committed e and o with the plain x kernels against the golden vectors of ARM32, the S1 kernels against those recorded again with the fused model"
    t=$(date +%s)
    ne2e=0; s2e=0; d2e=""
    # s3_replays <plain|kern> <small|big|huge>: the criteria S3.<plain|kern>.<file>.*
    s3_replays() {
        local v=$1 f=$2 ne no nx4 nx8 nx8t nch iso tot st r nc k nk c g m
        read -r ne no nx4 nx8 nx8t nch <<< "${S3_PIN[$f]}"
        iso="$ne $no $nx4 $nx8 $nx8t"; tot=$((ne + no + nx4 + nx8 + nx8t))
        case $v in
            plain) g="the committed e and o and the plain x kernels, ${S3_GOLDEN[$f]}"; m="oracle/ref.c" ;;
            *) g="the S1 kernels, ${S3_GOLDEN[$f]} recorded again"; m="oracle/ref.c with the fused x kernels" ;;
        esac
        # every kind port, both modes: iso replays each record twice (below and above), chain once
        st=0; r=$(s3_check "$v.$f.port" "$KL_PORT" "$iso" "$nch" "$(canline $((3 * ne)) $((3 * no)) $((3 * nx4)) $((3 * nx8)) $((3 * nx8t)))") || st=1
        verdict "S3.$v.$f.port" "$tot" "$st" "$g, every kind port, -m both: $r"
        nc=$(grep -cE '^N=.* chain=ok \(' "$WORK/res/s3/$v.$f.port.txt" 2> /dev/null || true)
        check "S3.$v.$f.chain" "$nc" "$g, every kind port, chain mode (the composed schedule, compared after every call, nothing changed outside each call's region): $nc of $nch transforms ok" \
            bash -c "[ '$nc' = '$nch' ] && [ \"\$(cat '$WORK/res/s3/$v.$f.port.rc' 2> /dev/null)\" = 0 ] && grep -q '| chain $nch/$nch transforms |' '$WORK/res/s3/$v.$f.port.txt'"
        for k in $S3_KINDS; do
            case $k in e) nk=$ne; c="$((2 * nk)) 0 0 0 0" ;; o) nk=$no; c="0 $((2 * nk)) 0 0 0" ;; x4) nk=$nx4; c="0 0 $((2 * nk)) 0 0" ;;
                       x8) nk=$nx8; c="0 0 0 $((2 * nk)) 0" ;; *) nk=$nx8t; c="0 0 0 0 $((2 * nk))" ;; esac
            # shellcheck disable=SC2086
            st=0; r=$(s3_check "$v.$f.iso_$k" "${KL_REF/ $k=ref / $k=port }" "$iso" 0 "$(canline $c)") || st=1
            verdict "S3.$v.$f.iso_$k" "$nk" "$st" "$g, $k alone port (-k ${k/x8_t/x8t}=port), -m iso: $r"
        done
        st=0; r=$(s3_check "$v.$f.ref" "$KL_REF" "$iso" "$nch" -) || st=1
        verdict "S3.$v.$f.ref" "$tot" "$st" "$g, every kind ref (the C model $m), -m both: $r"
    }
    for f in $S3_FILES; do
        nch=${S3_PIN[$f]##* }
        s3_replays plain "$f"
        rc=$(cat "$WORK/res/s3/$f.e2e.rc" 2> /dev/null || echo missing); l=$(tail -n 1 "$WORK/res/s3/$f.e2e.txt" 2> /dev/null || true)
        [ "$rc" = 0 ] && [ "$l" = "SUMMARY e2e: $nch/$nch transforms bit-identical" ] || s2e=1
        ne2e=$((ne2e + $(grep -c ' end-to-end vs last golden pass: bit-identical ' "$WORK/res/s3/$f.e2e.txt" 2> /dev/null || true)))
        d2e="$d2e; ${S3_GOLDEN[$f]}: exit $rc, $l"
    done
    verdict S3.e2e "$ne2e" "$s2e" "the reference e3 (AArch64 generic C of b22d839) end to end, through g1_e2e, equals the last golden pass of every transform${d2e}"
    # the references of the S1 kernels (oracle/g1_rerec.c), then the same replays on them with the S1 kernels
    st=0; n=0; d=""
    r=$(model_refs "$WORK/g/model") || st=1
    for f in $S3_FILES; do
        read -r ne no nx4 nx8 nx8t nch <<< "${S3_PIN[$f]}"
        s=$(cat "$WORK/s3/rerec.$f.same" 2> /dev/null || echo missing); a=$(cat "$WORK/s3/rerec.$f.model.rc" 2> /dev/null || echo missing)
        l=$(grep '^SUMMARY rerec: ' "$WORK/s3/rerec.$f.model.txt" 2> /dev/null || true); lc=$(grep '^SUMMARY rerec: ' "$WORK/s3/rerec.$f.c.txt" 2> /dev/null || true)
        # every transform and call; the e and o calls as recorded; fewer than all x4, x8 and x8_t calls as recorded
        re="^SUMMARY rerec: $nch transforms, $((ne + no + nx4 + nx8 + nx8t)) calls; as recorded: e $ne/$ne  o $no/$no  x4 ([0-9]+)/$nx4  x8 ([0-9]+)/$nx8  x8_t ([0-9]+)/$nx8t; ([0-9]+) of [0-9]+ words differ\$"
        ok=0; { [ "$a" = 0 ] && [ "$s" = 0 ] && [[ $l =~ $re ]]; } || ok=1
        if [ $ok = 0 ]; then { [ "${BASH_REMATCH[1]}" -lt "$nx4" ] && [ "${BASH_REMATCH[2]}" -lt "$nx8" ] && [ "${BASH_REMATCH[3]}" -lt "$nx8t" ]; } || ok=1; fi
        [ "$(sed -E 's/.*; ([0-9]+) of [0-9]+ words differ$/\1/' <<< "$lc")" = 0 ] || ok=1
        if [ $ok = 0 ]; then n=$((n + 1)); else st=1; fi
        d="$d; ${S3_GOLDEN[$f]}: exit $a, ${l#SUMMARY rerec: }; with the plain model $([ "$s" = 0 ] && echo 'the golden file byte for byte' || echo 'NOT the golden file')"
    done
    verdict S3.kern.refs "$n" "$st" "the references of the S1 kernels: the golden files recorded again by oracle/g1_rerec.c (the same transforms, inputs, tables and calls) with the fused model of the x kernels (oracle/ref.c, -DREF_FUSED): $r (MODEL_REFS)${d}"
    for f in $S3_FILES; do s3_replays kern "$f"; done
    info "S3 oracle output: $(cat "$WORK"/res/s3/*.txt 2> /dev/null | wc -l) lines in res/s3 (one 'calling' line before every kernel call)"
    info "S3 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S4; then
    echo "== S4 union harnesses: the committed e and o and the plain x kernels against the pristine ARM32 kernels and oracle/ref.c, the committed x kernels against the fused model, base offsets ${S4_OFFS// /, } B"
    t=$(date +%s)
    for h in $S4_HARN; do
        src=${S4_SRC[$h]}
        case $h in x) id=S4.plain; kd="the plain x kernels" ;; *) id=S4.$h; kd="the committed $h kernels" ;; esac
        # the ARM32 writer: the reference run itself is consistent (every output word written, nothing outside the
        # buffers changed, inputs, twiddles and plan copy unchanged, both memory layouts give the same output)
        rc=$(cat "$WORK/res/s4/$h.a32.rc" 2> /dev/null || echo missing)
        l=$(cat "$WORK/res/s4/$h.a32.txt" "$WORK/res/s4/$h.a32.err" 2> /dev/null | grep -m 1 ' ARM32: reference written for ' || true)
        na=$(sed -nE 's/.* reference written for ([0-9]+) configs .*: ([0-9]+)$/\1/p' <<< "$l")
        nb=$(sed -nE 's/.* reference written for ([0-9]+) configs .*: ([0-9]+)$/\2/p' <<< "$l")
        check "S4.$h.a32" "${na:--}" "kernels/$src.c, the ARM32 writer (the kernels of a32 under qemu-arm, buffers 64-byte aligned; arguments ${S4_ARGS[$h]}): exit $rc; ${l:-no result line}" \
            bash -c "[ '$rc' = 0 ] && [ -n '$na' ] && [ '$nb' = 0 ]"
        for off in $S4_OFFS; do
            f=$WORK/res/s4/$h.off$off
            rc=$(cat "$f.rc" 2> /dev/null || echo missing)
            sum=$(s4_sum "$h.off$off" "${src#xh_}"); n=$(s4_configs "$sum"); nf=$(s4_fails "$sum")
            sg=$(grep -m 1 '^SIGSEGV' "$f.txt" 2> /dev/null || true)
            check "$id.off$off" "${n:--}" "kernels/$src.c, $kd at base offset $off B under qemu-aarch64 -cpu cortex-a53 (two layouts, canary), against ARM32 and oracle/ref.c: exit $rc; ${sum:-no SUMMARY line}${sg:+; $sg}" \
                bash -c "[ '$rc' = 0 ] && [ -n '$n' ] && [ '$n' = '$na' ] && [ '$nf' = 0 ] && [[ \"\$1\" == *', differing words 0, differing bits 0, '* ]] && [ -z \"\$2\" ]" _ "$sum" "$sg"
        done
    done
    # the committed x kernels on the dump of x ($na configurations): the words of the fused model in the place of
    # ARM32's, everything else as above. In every kernel the model must differ from ARM32 in some configurations, or the
    # comparison would not be with a fused model
    for off in $S4_OFFS; do
        f=$WORK/res/s4/x.kernoff$off
        rc=$(cat "$f.rc" 2> /dev/null || echo missing)
        sum=$(s4_sum "x.kernoff$off" x48); n=$(s4_configs "$sum"); nf=$(s4_fails "$sum"); read -r d4 d8 d8t <<< "$(model_diffs "x.kernoff$off")"
        sg=$(grep -m 1 '^SIGSEGV' "$f.txt" 2> /dev/null || true)
        check "S4.kern.off$off" "${n:--}" "kernels/xh_x48.c built with -DREF_FUSED, the committed x kernels at base offset $off B (two layouts, canary), against the fused model of oracle/ref.c under FZ|DN and under the FPCR of the kernels: exit $rc; ${sum:-no SUMMARY line}; the model differs from ARM32 in ${d4:-?} x4, ${d8:-?} x8 and ${d8t:-?} x8_t configurations${sg:+; $sg}" \
            bash -c "[ '$rc' = 0 ] && [ -n '$n' ] && [ '$n' = '$na' ] && [ '$nf' = 0 ] && [ '${d4:-0}' -gt 0 ] && [ '${d8:-0}' -gt 0 ] && [ '${d8t:-0}' -gt 0 ] && [[ \"\$1\" == *', differing words 0, differing bits 0, '* ]] && [ -z \"\$2\" ]" _ "$sum" "$sg"
    done
    info "S4 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S5; then
    echo "== S5 special values: the kernels in the union harnesses' special-value mode (base offset $S5_OFF B); end to end, the generic C build against e3, the plain library against e3z and the library under test against its C model, each pair under the same FPCR"
    t=$(date +%s)
    # the kernels: one criterion per harness and check, counted in configurations; plain: the x harness with the plain x
    # kernels; kern: with the committed ones, where the fused model's words under FZ|DN stand in the place of ARM32's
    # (kernels/xh_x48.c, REF_FUSED)
    for h in o e plain kern; do
        case $h in kern) src=xh_x48; lb=x.kerns5; fd=" (built with -DREF_FUSED, the committed x kernels; \"ARM32\" is the fused model of ref.c under FZ|DN)" ;;
                   plain) src=xh_x48; lb=x.s5; fd=" (the plain x kernels)" ;;
                   *) src=${S4_SRC[$h]}; lb=$h.s5; fd=" (the committed $h kernels)" ;; esac
        f=$WORK/res/s4/$lb
        rc=$(cat "$f.rc" 2> /dev/null || echo missing)
        sg=$(grep -m 1 '^SIGSEGV' "$f.txt" 2> /dev/null || true)
        for cf in $S5_CHECKS; do
            ck=${cf%%:*}; fp=${cf#*:}
            sum=$(s5_sum "$lb" "${src#xh_}" "$ck")
            read -r xfp n _ _ dref canw canc lay dw _ anan aoth acfg nan nf <<< "$(s5_nums "$sum")"
            st=0
            { [ "$rc" = 0 ] && [ -n "$sum" ] && [ -z "$sg" ] && [ "$xfp" = "$fp" ] && [ "$n" -gt 0 ] && [ "$nf" = 0 ] &&
              [ "$dref" = 0 ] && [ "$lay" = 0 ]; } 2> /dev/null || st=1
            case $ck in
                fzdn) { [ "$dw" = 0 ] && [ "$canw" = 0 ] && [ "$nan" -gt 0 ]; } 2> /dev/null || st=1
                      d="the special-value patterns under FPCR = FZ|DN: bit-identical to the ARM32 dump and to oracle/ref.c under FZ|DN" ;;
                dn0)  { [ "$dw" -gt 0 ] && [ "$nan" -gt 0 ]; } 2> /dev/null || st=1
                      d="the special-value patterns under FPCR = 0: identical to oracle/ref.c under FPCR = 0 after NaN canonicalisation (${canw:-?} words in ${canc:-?} configurations equal only after it, every other word equal), the two layouts bit-identical; differing from ARM32 in ${acfg:-?} configurations (layout 0: ${anan:-?} words NaN on both sides, ${aoth:-?} other), so FZ and DN were off" ;;
                rm)   { [ "$dw" -gt 0 ] && [ "$canw" = 0 ]; } 2> /dev/null || st=1
                      d="P4, P5 and P7 under RMode = RM: bit-identical to oracle/ref.c under RM; differing from ARM32 in ${acfg:-?} configurations, so the rounding mode took effect" ;;
            esac
            verdict "S5.$h.$ck" "${n:--}" "$st" "kernels/$src.c s5$fd, $d; two layouts, canary, FPCR $fp at every call: exit $rc; ${sum:-no SUMMARY line}${sg:+; $sg}"
        done
    done
    for m in 0:s0:fpcr0 fzdn:sz:fzdn; do
        f=${m%%:*}; x=${m#*:}; x=${x%%:*}; id=${m##*:}
        hash_file "e3_$x" $KIND_ALL; hash_file "gen_$x" $KIND_ALL
        st=0; probs=$( { runs_done "e3_$x" $KIND_ALL; runs_done "gen_$x" $KIND_ALL; } ) || st=1
        [ -z "$probs" ] || printf '%s\n' "$probs"
        r=$(cmph "$WORK/res/e3_$x.txt" "$WORK/res/gen_$x.txt" $KIND_ALL 2>&1) || st=1
        cmp -s "$WORK/res/e3_$x.txt" "$WORK/res/gen_$x.txt" || st=1
        n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
        verdict "S5.$id" "${n:--}" "$st" "-s -f $f (special-value patterns s0-s6, the harness sets the FPCR, F check on), every kind: the generic C build's (-DENABLE_NEON=OFF) hash file == e3's byte for byte: $r"
    done
    # the plain library against e3z (e3 with the zero signs of the assembly kernels), and the library under test against
    # its C model, under the same FPCR; under FPCR = 0 both sides canonicalise NaNs (-z): NaN payloads have no
    # independent reference. Every kind but the in-place pow2 N >= 32 (unsupported; the NEON builds give other results
    # there by design). Under RMode = RM, with the ordinary patterns, only the library under test: e3z's zero signs are
    # those of rounding to nearest, and AB compares the plain library with the release under RM
    for m in plain:e3z:0:s0:fpcr0 plain:e3z:fzdn:sz:fzdn kern:model:0:s0:fpcr0 kern:model:fzdn:sz:fzdn kern:model:rm:rm:rm; do
        IFS=: read -r v ref f x id <<< "$m"
        case $f in 0) z="-s -f 0 -z (special-value patterns s0-s6, NaNs canonicalised" ;; fzdn) z="-s -f fzdn (special-value patterns s0-s6" ;; *) z="-f rm (the ordinary patterns, RMode = RM" ;; esac
        case $v in plain) d="the plain library gives e3z's hash file" ;; *) d="the library under test gives the hash file of its C model" ;; esac
        hash_file "${ref}_$x" $KIND_GATED; hash_file "${v}_$x" $KIND_GATED
        st=0; probs=$( { runs_done "${ref}_$x" $KIND_GATED; runs_done "${v}_$x" $KIND_GATED; } ) || st=1
        [ -z "$probs" ] || printf '%s\n' "$probs"
        r=$(cmph "$WORK/res/${ref}_$x.txt" "$WORK/res/${v}_$x.txt" $KIND_GATED 2>&1) || st=1
        cmp -s "$WORK/res/${ref}_$x.txt" "$WORK/res/${v}_$x.txt" || st=1
        n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
        verdict "S5.$v.e2e_$id" "${n:--}" "$st" "$z; the harness sets the FPCR, F check on), every kind but the unsupported in-place pow2 N >= 32: $d byte for byte: $r"
    done
    info "S5: the generic C build under FPCR = 0 against FZ|DN (the special values depend on the mode): $(cmph "$WORK/res/gen_s0.txt" "$WORK/res/gen_sz.txt" $KIND_ALL 2>&1 | cut -c1-160 || true)"
    info "S5 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S6; then
    echo "== S6 end to end: the generic C build (-DENABLE_NEON=OFF) against the references"
    t=$(date +%s)
    nb=0; [ -f "$WORK/b/gen/libffts.a" ] && nb=$((nb + 1)); [ -f "$WORK/b/gen/libffts.so" ] && nb=$((nb + 1))
    st=0; { built gen && [ $nb = 2 ]; } || st=1
    verdict S6.build 2 "$st" "the work tree with the AArch64 configure and -DENABLE_NEON=OFF (and -DENABLE_SHARED=ON only): $nb of libffts.a and libffts.so built"
    wo=$(cmake_warnings "$WORK/log/gen.cfg")
    nfc=$(grep -l -- '-ffp-contract=off' "$WORK/b/gen/CMakeFiles/ffts_static.dir/flags.make" "$WORK/b/gen/CMakeFiles/ffts_shared.dir/flags.make" 2> /dev/null | wc -l || true)
    read -r cv nhn <<< "$(neon_cfg gen)"
    nko=$(aarch64-linux-gnu-ar t "$WORK/b/gen/libffts.a" 2> /dev/null | grep -c '^neon' || true)
    check S6.configure 4 "AArch64 configure with -DENABLE_NEON=OFF: generic C (ENABLE_NEON $cv in CMakeCache.txt, -DHAVE_NEON in $nhn of the 2 flags.make, $nko NEON object(s) in libffts.a); $wo CMake warning(s); -ffp-contract=off in $nfc of the 2 flags.make" \
        bash -c "[ '$cv' = OFF ] && [ '$nhn' = 0 ] && [ '$nko' = 0 ] && [ '$wo' = 0 ] && [ '$nfc' = 2 ]"
    hash_file gen_s $KIND_ALL; hash_file gen_d $KIND_ALL
    st=0; probs=$(runs_done gen_s $KIND_ALL) || st=$?
    r=$(cmph --runs "$WORK/res/gen_s.txt" $KIND_STD 2>&1) || st=$?
    n=$(sed -nE 's/^([0-9]+) runs.*/\1/p' <<< "$r")
    [ -z "$probs" ] || printf '%s\n' "$probs"
    verdict S6.runs "${n:--}" "$st" "generic C build, static, -e, every kind out of place and c1d_ip: every process completed; $r (plan, guards, input unchanged, re-execute)"
    gate_cmp S6.a32 "generic C build: complex kinds (1-D pow2 N = 2^5...2^20 and 2...16, Bluestein, the sizes 2^a 3^b 5^c, 2-D, 3-D) == a32" "$WORK/ref/a32.txt" "$WORK/res/gen_s.txt" $KIND_OOPC
    gate_cmp S6.a32n "generic C build: real 1-D N = 2^3...2^20 and the other even sizes == a32n" "$WORK/ref/a32n.txt" "$WORK/res/gen_s.txt" $KIND_R1
    gate_cmp S6.e3 "generic C build: real 1-D and real 2-D == e3" "$WORK/ref/e3.txt" "$WORK/res/gen_s.txt" $KIND_R1 $KIND_R2
    nl=$(grep -c ' chk=' "$WORK/res/gen_d.txt" || true)
    need=$(readelf -d "$WORK/h/gen_d" 2> /dev/null | sed -n 's/.*(NEEDED).*\[\(libffts[^]]*\)\].*/\1/p')
    st=0; runs_done gen_d $KIND_ALL > /dev/null || st=1
    [ -n "$need" ] && [ "$nl" -gt 0 ] && same_runs "$WORK/res/gen_s.txt" "$WORK/res/gen_d.txt" || st=1
    verdict S6.shared "$nl" "$st" "generic C build: the harness linked against libffts.so (NEEDED ${need:-none}) prints the lines of the static one byte for byte ($nl runs, every kind, -e)"
    st=0; r=$(cmph --bound "$WORK/res/gen_s.txt" $KIND_OOP 2>&1) || st=$?
    n=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r")
    verdict S6.bound "${n:--}" "$st" "generic C build: numeric error bound on the pattern-0 out-of-place runs with a reference (complex pow2 1-D/2-D/3-D: relRMS/2^-24 <= 1 + 0.15 log2 N; others: relRMS and max|err|/peak <= 1e-6): $r"
    info "S6 worst error per kind, generic C build (relRMS / max|err|/peak / formula ratio / relative ratio): $(grep -h '^ERRSUMMARY' "$WORK"/res/gen_s.{c1d,c1d_small,bluestein,c2d,c3d,r1d,r2d}.txt | sed 's/^ERRSUMMARY //' | tr '\n' ' ')"
    info "S6 pow2 3-D against the formula, generic C build (shape/sign: ratio): $(grep -h '^c3d .* f=' "$WORK/res/gen_s.c3d.txt" | awk '{ for (i = 9; i <= NF; i++) if ($i ~ /^f=/) printf "%s/%s: %s, ", $2, $3, substr($i, 3) }' | sed 's/, $//')"
    for p in $IPPAIR; do
        gate_cmp "S6.ip_${p%%=*}" "generic C build: in place ${p#*=} == out of place ${p%%=*} (same build)" "$WORK/res/gen_s.txt" "$WORK/res/gen_s.txt" "$p"
    done
    gate_cmp S6.ip_a32 "on the reference a32: in place == out of place, the seven kinds" "$WORK/ref/a32.txt" "$WORK/ref/a32.txt" $IPPAIR
    gate_cmp S6.ip_e3 "on the reference e3: in place == out of place, the seven kinds" "$WORK/ref/e3.txt" "$WORK/ref/e3.txt" $IPPAIR
    info "in place complex 1-D pow2 N = 2^5...2^12 (unsupported upstream, not gated): generic C build vs a32: $(cmph "$WORK/ref/a32.txt" "$WORK/res/gen_s.txt" c1d_ip 2>&1 || true)"
    if [ "$FULL" = 1 ]; then
        for o in 4 16; do
            hash_file "gen_o$o" $KIND_OOP
            st=0; probs=$(runs_done "gen_o$o" $KIND_OOP) || st=1
            [ -z "$probs" ] || printf '%s\n' "$probs"
            gate_cmp "S6.offset$o" "generic C build: every out-of-place run with in and out $o bytes after a 64-byte boundary (-o $o) == the aligned run" \
                "$WORK/res/gen_s.txt" "$WORK/res/gen_o$o.txt" $KIND_OOP
        done
    fi
    # --- the NEON builds (NVARS and the comment there): kern, the library under test (the default configure), against its
    # C model; plain, and scaf in the full tier, against the ARM32 references
    echo "== S6 end to end: the NEON builds (${NVARS// /, }): kern, the library under test (the default configure), against its C model, the others against the references"
    for p in "plain|$PATCH_PLAIN|the real loops of src/ffts_real.c in generic C and the passes of src/ffts_mixed.c without fused operations, as every other target builds them" \
             "model|$PATCH_MODEL|on top of plain.patch, the formulas of the AdvSIMD loop in plain C, its fused operations as fmaf; scaffold/mixed_model.c is its src/ffts_mixed.c"; do
        IFS='|' read -r v s d <<< "$p"
        check "S6.$v.patch" 1 "patches/$v.patch applies to the work tree with --fuzz=0 ($d): $s" [ "$s" = ok ]
    done
    # the model's library: its kernels and its passes of 3 and 5 are fused in one build only, so -DREF_FUSED must have reached both compilations
    nb=0; for f in libffts.a libffts.so; do if [ -f "$WORK/b/nmodel/$f" ]; then nb=$((nb + 1)); fi; done
    st=0; { built nmodel && [ $nb = 2 ]; } || st=1
    verdict S6.model.build 2 "$st" "the C model of the library under test: the patched work tree with the default AArch64 configure (NEON), -DREF_FUSED and FFTS_A64_NEON_SOURCES = scaffold/ref_kernels.c and oracle/ref.c: $nb of libffts.a and libffts.so built"
    mem=$(aarch64-linux-gnu-ar t "$WORK/b/nmodel/libffts.a" 2> /dev/null || true)
    no=0; for o in ref_kernels.c.o ref.c.o; do if grep -qx "$o" <<< "$mem"; then no=$((no + 1)); fi; done
    nko=$(grep -c '^neon' <<< "$mem" || true)
    wo=$(cmake_warnings "$WORK/log/nmodel.cfg")
    fm=("$WORK/b/nmodel/CMakeFiles/ffts_static.dir/flags.make" "$WORK/b/nmodel/CMakeFiles/ffts_shared.dir/flags.make")
    nfc=$({ grep -l -- '-ffp-contract=off' "${fm[@]}" 2> /dev/null || true; } | wc -l)
    nhn=$({ grep -l -- '-DHAVE_NEON' "${fm[@]}" 2> /dev/null || true; } | wc -l)
    nrf=$({ grep -l -- '-DREF_FUSED' "${fm[@]}" 2> /dev/null || true; } | wc -l)
    st=0; { [ $no = 2 ] && [ "$nko" = 0 ] && [ "$nfc" = 2 ] && [ "$nhn" = 2 ] && [ "$nrf" = 2 ] && [ "$wo" = 0 ]; } || st=1
    verdict S6.model.configure "$no" "$st" "configure and archive of the model: $no of the 2 objects of its kernel sources in libffts.a (ref_kernels.c.o ref.c.o), $nko assembly object(s); -DHAVE_NEON in $nhn, -ffp-contract=off in $nfc and -DREF_FUSED in $nrf of the 2 flags.make; $wo CMake warning(s)"
    hash_file model_s $KIND_GATED
    if [ "$FULL" = 1 ]; then
        # the plan-table dump of a32 against its pin: reference drift stops the gate here, before anything is compared
        read -r lb ls <<< "$LUT_PIN"
        rc=$(cat "$WORK/res/x/lut_a32.rc" 2> /dev/null || echo missing)
        [ "$rc" = 0 ] || die "the plan-table dump of a32 failed (exit $rc, res/x/lut_a32.err)"
        sz=$(stat -c %s "$WORK/s6/lut_a32.bin" 2> /dev/null || echo 0)
        h=$(sha256sum < "$WORK/s6/lut_a32.bin" | cut -c1-64)
        if [ "$sz" = "$lb" ] && [ "$h" = "$ls" ]; then
            tail -c +$((LUT_SMALL + 1)) "$WORK/s6/lut_a32.bin" > "$WORK/s6/lut_a32_large.bin"     # from N = 2^KERN_LG on
            pass S6.lut_ref 1 "the plan-table dump of a32 (lut/lutdump.c under qemu-arm, N = 2^5...2^20, both signs): $sz bytes, sha256 ${h:0:16}..., equal to its pin"
        else
            fail S6.lut_ref 1 "reference drift: the plan-table dump of a32 has $sz bytes, sha256 $h; pinned $lb bytes, sha256 $ls; nothing is compared"
            summary_line
            exit 3
        fi
    fi
    for v in $NVARS; do
        b=$(nvbuild "$v")
        ko="neon64_static_e.S.o neon64_static_o.S.o neon64_static_x.S.o"; wt="the work tree with patches/plain.patch"
        case $v in kern) wt="the work tree"; vd="its default, the S1 kernels src/neon64_static_{e,o,x}.S (-DENABLE_SHARED=ON and the staging prefix only)" ;;
                   plain) vd="the committed e and o kernels and the generated plain x source (test-only override; -DENABLE_SHARED=ON)" ;;
                   *) ko="ref_kernels.c.o ref.c.o"; vd="the C stand-ins scaffold/ref_kernels.c and oracle/ref.c (test-only override; -DENABLE_SHARED=ON)" ;; esac
        nb=0; [ -f "$WORK/b/$b/libffts.a" ] && nb=$((nb + 1)); [ -f "$WORK/b/$b/libffts.so" ] && nb=$((nb + 1))
        st=0; { built "$b" && [ $nb = 2 ]; } || st=1
        verdict "S6.$v.build" 2 "$st" "$wt with the default AArch64 configure (NEON) and FFTS_A64_NEON_SOURCES = $vd: $nb of libffts.a and libffts.so built"
        mem=$(aarch64-linux-gnu-ar t "$WORK/b/$b/libffts.a" 2> /dev/null || true)
        no=0; for o in $ko; do if grep -qx "$o" <<< "$mem"; then no=$((no + 1)); fi; done
        na32=$(grep -c '^neon32_static\.S\.o$' <<< "$mem" || true)
        wo=$(cmake_warnings "$WORK/log/$b.cfg")
        fm=("$WORK/b/$b/CMakeFiles/ffts_static.dir/flags.make" "$WORK/b/$b/CMakeFiles/ffts_shared.dir/flags.make")
        nfc=$(grep -l -- '-ffp-contract=off' "${fm[@]}" 2> /dev/null | wc -l || true)
        nhn=$(grep -l -- '-DHAVE_NEON' "${fm[@]}" 2> /dev/null | wc -l || true)
        check "S6.$v.configure" "$no" "configure and archive of the $v build: $no of the $(wc -w <<< "$ko") objects of its kernel sources in libffts.a ($ko), $na32 ARM32 assembly object(s); -DHAVE_NEON in $nhn and -ffp-contract=off in $nfc of the 2 flags.make; $wo CMake warning(s)" \
            bash -c "[ '$no' = $(wc -w <<< "$ko") ] && [ '$na32' = 0 ] && [ '$nhn' = 2 ] && [ '$nfc' = 2 ] && [ '$wo' = 0 ]"
        hash_file "${v}_s" $KIND_ALL; hash_file "${v}_d" $KIND_ALL
        st=0; probs=$(runs_done "${v}_s" $KIND_ALL) || st=$?
        r=$(cmph --runs "$WORK/res/${v}_s.txt" $KIND_STD 2>&1) || st=$?
        n=$(sed -nE 's/^([0-9]+) runs.*/\1/p' <<< "$r")
        [ -z "$probs" ] || printf '%s\n' "$probs"
        verdict "S6.$v.runs" "${n:--}" "$st" "$v build, static, -e, every kind out of place and c1d_ip: every process completed; $r (plan, guards, input unchanged, re-execute)"
        if [ "$v" = kern ]; then
            # both sides must be complete: a run missing on both would not count as different
            st=0; probs=$(runs_done model_s $KIND_GATED) || st=1; [ -z "$probs" ] || printf '%s\n' "$probs"
            r=$(cmph "$WORK/res/model_s.txt" "$WORK/res/kern_s.txt" $KIND_GATED 2>&1) || st=1
            n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
            verdict S6.kern.model "${n:--}" "$st" "kern build == its C model: every kind but the unsupported in-place pow2 N >= 32 (complex 1-D, Bluestein, the sizes 2^a 3^b 5^c, 2-D, 3-D, real 1-D and 2-D, and the seven in-place kinds): $r"
        else
            gate_cmp "S6.$v.a32" "$v build: complex kinds (1-D pow2 N = 2^5...2^20 and 2...16, Bluestein, the sizes 2^a 3^b 5^c, 2-D, 3-D) == a32" "$WORK/ref/a32.txt" "$WORK/res/${v}_s.txt" $KIND_OOPC
            gate_cmp "S6.$v.a32n" "$v build: real 1-D N = 2^3...2^20 and the other even sizes == a32n" "$WORK/ref/a32n.txt" "$WORK/res/${v}_s.txt" $KIND_R1
            gate_cmp "S6.$v.e3" "$v build: real 1-D and real 2-D == e3" "$WORK/ref/e3.txt" "$WORK/res/${v}_s.txt" $KIND_R1 $KIND_R2
        fi
        nl=$(grep -c ' chk=' "$WORK/res/${v}_d.txt" || true)
        need=$(readelf -d "$WORK/h/${v}_d" 2> /dev/null | sed -n 's/.*(NEEDED).*\[\(libffts[^]]*\)\].*/\1/p')
        st=0; runs_done "${v}_d" $KIND_ALL > /dev/null || st=1
        [ -n "$need" ] && [ "$nl" -gt 0 ] && same_runs "$WORK/res/${v}_s.txt" "$WORK/res/${v}_d.txt" || st=1
        verdict "S6.$v.shared" "$nl" "$st" "$v build: the harness linked against its libffts.so (NEEDED ${need:-none}) prints the lines of the static one byte for byte ($nl runs, every kind, -e)"
        st=0; r=$(cmph --bound "$WORK/res/${v}_s.txt" $KIND_OOP 2>&1) || st=$?
        n=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r")
        verdict "S6.$v.bound" "${n:--}" "$st" "$v build: numeric error bound as in S6.bound: $r"
        gate_cmp "S6.$v.ip" "$v build: in place == out of place, the seven kinds (N <= 16, Bluestein, 2^a 3^b 5^c, real 1-D, complex 2-D)" "$WORK/res/${v}_s.txt" "$WORK/res/${v}_s.txt" $IPPAIR
        [ "$FULL" = 1 ] || continue
        for o in 4 16; do
            hash_file "${v}_o$o" $KIND_OOP
            st=0; probs=$(runs_done "${v}_o$o" $KIND_OOP) || st=1
            [ -z "$probs" ] || printf '%s\n' "$probs"
            gate_cmp "S6.$v.offset$o" "$v build: every out-of-place run with in and out $o bytes after a 64-byte boundary (-o $o) == the aligned run" \
                "$WORK/res/${v}_s.txt" "$WORK/res/${v}_o$o.txt" $KIND_OOP
        done
        # the plan tables: the dump equals a32's byte for byte; the layout-A scalar spec on p->ws. kern: from N = 2^KERN_LG
        # on, because its plans for N = 32 and 64 have no tables (S6.kern.small)
        la=$WORK/s6/lut_a32.bin; ln="2^$(nv_lg "$v")...2^20"; read -r lb _ <<< "$LUT_PIN"
        if [ "$v" = kern ]; then la=$WORK/s6/lut_a32_large.bin; lb=$((lb - LUT_SMALL)); fi
        f=$WORK/s6/$v/lut.bin
        rc=$(cat "$WORK/res/x/${v}_lut.rc" 2> /dev/null || echo missing)
        sz=$(stat -c %s "$f" 2> /dev/null || echo 0)
        st=0; { [ "$rc" = 0 ] && [ "$sz" = "$lb" ] && cmp -s "$la" "$f"; } || st=1
        verdict "S6.$v.lut" "$sz" "$st" "$v build: the plan-table dump (lut/lutdump.c: ws..lastlut, ws_is, offsets, is, i0/i1, ee/eo/oe_ws widened to 64-bit integers; N = $ln, both signs; exit $rc): $sz bytes, $( [ "$st" = 0 ] && echo 'equal to a32 byte for byte' || echo "differs from a32: $(cmp "$la" "$f" 2>&1 | head -n 1 | sed "s|$WORK/||g")")"
        if [ "$st" != 0 ] && [ "$rc" = 0 ]; then
            python3 -I -B "$LUTD/lutdiff.py" "$la" "$f" 2>&1 | tail -n 4 | indent || true
        fi
        rc=$(cat "$WORK/res/x/${v}_lutspec.rc" 2> /dev/null || echo missing)
        l=$(tail -n 1 "$WORK/res/x/${v}_lutspec.txt" 2> /dev/null || true)
        nw=$(sed -nE 's/^layout-A scalar spec vs p->ws: ([0-9]+) words compared, 0 mismatches$/\1/p' <<< "$l")
        check "S6.$v.lutspec" "${nw:--}" "$v build: lut/lutspec.c, the layout-A scalar spec against p->ws of every plan, N = $ln (exit $rc): $l" \
            bash -c "[ '$rc' = 0 ] && [ -n '$nw' ]"
        # g1_gen with ld --wrap on the ten kernels against this build: the four golden files of oracle/SHA256SUMS, every
        # transform without a footprint violation or an unwritten leaf word. kern: the references of S3.kern.refs, which
        # g1_rerec made from the ARM32 golden files with the C model (the same calls, tables and inputs, and the fused
        # outputs), and the manifest, the readable list of the calls, but for the hashes of their outputs; each without the
        # four transforms of N = 32 and 64, for which it calls no kernel
        st=0; d=""; nt=0; nl4=0; [ "$v" != kern ] || nl4=4
        for g in small:$((12 - nl4)) big:$((24 - nl4)) huge:4; do
            gn=${g%%:*}; gw=${g#*:}
            rc=$(cat "$WORK/res/x/${v}_g1$gn.rc" 2> /dev/null || echo missing)
            na=$(grep -c '^N=' "$WORK/res/x/${v}_g1$gn.txt" 2> /dev/null || true)
            nz=$(grep -c '^N=.* footprint_violations=0 leaf_unwritten_words=0$' "$WORK/res/x/${v}_g1$gn.txt" 2> /dev/null || true)
            sl=$(tail -n 1 "$WORK/res/x/${v}_g1$gn.txt" 2> /dev/null || true)
            [ "$rc" = 0 ] && [ "$na" = "$gw" ] && [ "$nz" = "$gw" ] && [ "$sl" = 'sentinel words left after transforms: 0' ] || st=1
            nt=$((nt + nz)); d="$d; $gn: exit $rc, $nz of $na transforms clean, $sl"
        done
        if [ "$v" = kern ]; then
            r=$(model_refs "$WORK/g/model") || st=1
            nk=0; for f in $S3_FILES; do
                case $f in huge) cmp -s "$WORK/g/model/${S3_GOLDEN[$f]}" "$WORK/s6/$v/${S3_GOLDEN[$f]}" ;;
                           *) cmp -s <(g1_large "$WORK/g/model/${S3_GOLDEN[$f]}") "$WORK/s6/$v/${S3_GOLDEN[$f]}" ;; esac && nk=$((nk + 1)) || st=1
            done
            f=manifest_n32-1024.txt
            nc=$(grep -c ' fnv64(post)=[0-9a-f]*$' "$WORK/s6/$v/$f" 2> /dev/null || true)
            s=0; cmp -s <(awk '/^N=/ { split($1, a, "="); k = a[2] >= 128 } k' "$WORK/g/$f" 2> /dev/null | sed -E 's/ fnv64\(post\)=[0-9a-f]+$//') <(sed -E 's/ fnv64\(post\)=[0-9a-f]+$//' "$WORK/s6/$v/$f" 2> /dev/null) || s=1
            if [ $s = 0 ] && [ "${nc:-0}" -gt 0 ]; then nk=$((nk + 1)); else st=1; fi
            r="$nk of the 4 files are right, from N = 128 on: the references of S3.kern.refs byte for byte ($r) and the manifest ($nc calls $([ $s = 0 ] && echo 'as in the golden one' || echo 'NOT as in the golden one'), the hashes of their outputs left out)"
        else
            r=$(cd "$WORK/s6/$v" 2> /dev/null && sha256sum --check --strict "$HERE/oracle/SHA256SUMS" 2>&1) || st=1
            nk=$(grep -c ': OK$' <<< "$r" || true); r="$nk of the 4 files equal oracle/SHA256SUMS"
        fi
        verdict "S6.$v.g1gen" "$nk" "$st" "$v build: oracle/g1_gen.c linked with ld --wrap on the ten neon_static_* kernels (every kernel call, its arguments relative to out and p->ws, the plan tables and the data recorded), under qemu-aarch64 -cpu cortex-a53: $r; $nt transforms without a footprint violation or an unwritten leaf word${d}"
        st=0; d=""; nt=0
        case $v in kern) rg=0; for g in big huge; do [ "$(cat "$WORK/s3/rerec.$g.model.rc" 2> /dev/null || echo missing)" = 0 ] || rg=1; done; gt="the references of S3.kern.refs, oracle/g1_rerec.c" ;;
                   *) rg=$(cat "$WORK/log/s3_golden.rc" 2> /dev/null || echo missing); gt="the golden files of oracle/gen_golden.sh" ;; esac
        for g in big:$((24 - nl4)) huge:4; do
            gn=${g%%:*}; gw=${g#*:}
            rc=$(cat "$WORK/res/x/${v}_e2e$gn.rc" 2> /dev/null || echo missing)
            l=$(tail -n 1 "$WORK/res/x/${v}_e2e$gn.txt" 2> /dev/null || true)
            [ "$rc" = 0 ] && [ "$l" = "SUMMARY e2e: $gw/$gw transforms bit-identical" ] || st=1
            nt=$((nt + $(grep -c ' end-to-end vs last golden pass: bit-identical ' "$WORK/res/x/${v}_e2e$gn.txt" 2> /dev/null || true)))
            d="$d; golden_$gn: exit $rc, $l"
        done
        [ "$rg" = 0 ] || st=1
        verdict "S6.$v.g1e2e" "$nt" "$st" "$v build: oracle/g1_e2e.c end to end against the last golden pass of every transform ($gt, exit $rg)${d}"
    done
    # the fused operations took effect: a pinned number of runs differs from the plain library (a transform with an x pass,
    # a pass of 3 or 5, 32 or 64 points or a real loop can still give the same words for some inputs), and none of complex 1-D N <= 16 that
    # is a power of two, which has none of them. A run
    # missing on one side would count as different, so both sides must be complete
    rd=0; runs_done plain_s $KIND_OOP > /dev/null || rd=1; runs_done kern_s $KIND_OOP > /dev/null || rd=1
    r=$(cmph "$WORK/res/plain_s.txt" "$WORK/res/kern_s.txt" ${KIND_OOP/c1d_small /} 2>&1 || true)
    a=$(sed -nE 's|^([0-9]+)/([0-9]+) identical.*|\1 \2|p' <<< "$r"); read -r a b <<< "${a:-0 0}"
    s=0; rs=$(cmph "$WORK/res/plain_s.txt" "$WORK/res/kern_s.txt" c1d_small 2>&1) || s=$?
    st=0; { [ $((b - a)) -gt 0 ] && [ $s = 0 ] && [ $rd = 0 ]; } || st=1
    verdict S6.kern.differs "$((b - a))" "$st" "the library under test against the plain library: $((b - a)) of $b out-of-place runs differ; complex 1-D N <= 16, which has no fused operation: ${rs%%;*}"
    # the exact symmetries (e2e/symmetry.c): all of them hold in the plain library; the library under test must keep those
    # that its rounding keeps, from SYM_FROM points on and below it (SYM_EXACT, SYM_SMALL, SYM_FROM), and every identity
    # up to the numeric bound
    f=$WORK/res/x/sym_plain.txt; r=$(sym_bad "$f" SYM); n=$(sym_count "$f" SYM $SYM_ALL)
    check S6.plain.symmetry "$n" "e2e/symmetry.c on the plain library (complex 1-D N = 2^5...2^16, 2-D up to 256 x 256, both directions; words compared as numbers): the identities $SYM_ALL, $n comparisons, violated:${r:- none}" \
        [ -z "$r" ]
    f=$WORK/res/x/sym_kern.txt; r=$(sym_bad "$f" SYM $SYM_EXACT); a=
    [ -z "$SYM_SMALL" ] || a=$(sym_bad "$f" SMALL $SYM_SMALL)
    n=$(($(sym_count "$f" SYM $SYM_EXACT) + $(sym_count "$f" SMALL $SYM_SMALL)))
    check S6.kern.symmetry "$n" "e2e/symmetry.c on the library under test, the same transforms, $n comparisons: $SYM_EXACT where every dimension has $SYM_FROM points or more, violated:${r:- none}; $SYM_SMALL where one has fewer, violated:${a:- none}. The identities that are not exact in this build, with their violations: from $SYM_FROM on$(sym_bad "$f" SYM), below$(sym_bad "$f" SMALL)" \
        [ -z "$r$a" ]
    read -r n a b <<< "$(sym_rms "$f")"
    check S6.kern.symmetry_rms "$n" "the same run: the RMS of the difference of the two sides of each identity, exact or not, relative to that of the output, at most the numeric bound 2^-24 * (1 + 0.15 log2 N) at every size (two results within the bound could differ by twice as much): $n of 18 lines, the largest $b of the bound; above it: $a" \
        [ "$n $a" = "18 -" ]
    # the transforms of 32 and 64 points (e2e/small.c): the library under test, and its words against those of its C model
    f=$WORK/res/x/small
    st=0; r=$(small_eval lut) || st=1
    verdict S6.kern.small "${r%% *}" "$st" "e2e/small.c on the library under test, complex 1-D N = 32 and 64, both signs: plans without tables, every value of the constant tables the float next to the exact one, the error of 256 inputs within the numeric bound, registers and FPCR kept, buffers apart at four offsets next to inaccessible pages, in place and overlapping in every way: the same words, the input kept, nothing written outside: cases without a flag: ${r#* }"
    st=0; small_eval model > /dev/null || st=1
    n=$(grep -c ' words ' "${f}_lut.txt" 2> /dev/null || true)
    { [ "${n:-0}" -gt 0 ] && cmp -s <(grep -v -e ' table ' -e '^END ' "${f}_lut.txt") <(grep -v '^END ' "${f}_model.txt"); } || st=1
    verdict S6.kern.small_model "${n:--}" "$st" "e2e/small.c on the library under test and on its C model (scaffold/small_model.c): the same lines but for those of the tables, which the model does not have, among them the words of the results for eight patterns of inputs, zeros of both signs, single impulses, subnormal and huge numbers, NaNs and infinities among them, each under FPCR = 0, FZ|DN and RMode = RM; patterns that differ: $(small_words "${f}_model.txt" "${f}_lut.txt")"
    # a plan for 32 or 64 points is one block of memory (e2e/alloc_fail.c counts the allocations that can fail); in the
    # generic C build it has more. A 2-D plan whose columns are done four at a time needs no memory of its own for that: five
    # blocks and those of its two 1-D plans, one each if they have 32 and 64 points, and four of real 1-D N = 64
    n=$(grep -cE '^(1d (32|64)x0x0 -?1 (once|on) failures=1|2d (32x64|64x32)x0 -?1 (once|on) failures=7|2d_real 64x64x0 -?1 (once|on) failures=10) chk=-$' "$WORK/res/x/alloc_lut.txt" 2> /dev/null || true)
    a=$(grep -cE '^1d (32|64)x0x0 -?1 (once|on) failures=([2-9]|[1-9][0-9]+) chk=-$' "$WORK/res/x/alloc_gen.txt" 2> /dev/null || true)
    check S6.kern.small_alloc "$n" "e2e/alloc_fail.c: the constructor makes one allocation for complex 1-D N = 32 and 64, seven for complex 2-D 32 x 64 and 64 x 32 and ten for real 2-D 64 x 64 in $n of 20 lines of the library under test, more than one for these 1-D sizes in $a of 8 of the generic C build" \
        [ "$n $a" = "20 8" ]
    if [ "$FULL" = 1 ]; then
        # the install smoke test of the library under test (the default configure, NEON)
        st=0; r=$(bash "$HERE/e2e/install_smoke.sh" "$WORK/b/lut" "$WORK/stage" aarch64-linux-gnu-gcc \
                  qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu 2>&1) || st=$?
        printf '%s\n' "$r" | sed "s|$WORK|<work>|g" | indent
        verdict S6.install 1 "$st" "install smoke test of the library under test (the default configure, NEON: cmake --install into a staging prefix, a plain pkg-config query of the staged ffts.pc and its version, a program linked against the staged libffts.so under qemu-aarch64 -cpu cortex-a53): $(tail -n 1 <<< "$r")"
    fi
    st=0; r=$(plans_eval lut gen) || st=1
    verdict S6.plans "${r%% *}" "$st" "constructors of the real transforms, e2e/plan_args.c on the library under test (lut) and the generic C build (gen): calls with the right answer (a plan exactly for an even 1-D N >= 4 and rank 2 with N1 >= 2 and an even N2 >= 4; else NULL; the small plans compared with a DFT): ${r#* }"
    st=0; r=$(bufs_eval lut) || st=1
    verdict S6.kern.bufs "${r%% *}" "$st" "real 1-D transforms of the library under test for every relation of their buffers, e2e/real_bufs.c: the powers of two N = 4...2048 and 44 other even sizes up to 2046, both signs, against a DFT, apart at four offsets next to inaccessible pages, in place, the output 1...N + 2 floats after or before the input: the same words, the input kept, the zero imaginary parts: cases without a flag: ${r#* }"
    st=0; r=$(nd_eval lut) || st=1
    verdict S6.kern.nd_bufs "${r%% *}" "$st" "complex and real 2-D transforms of the library under test for every relation of their buffers, e2e/nd_bufs.c: 30 complex and 40 real shapes on both sides of the limits of the batches of columns and of the columns of 32 and 64 values four at a time, both signs: the words of the 1-D transforms of every row and column, for buffers apart at offsets of 0, 4 and 8 bytes next to inaccessible pages, in place, touching and overlapping in part, with 32 and 64 rows also for zeros of both signs, infinities and NaNs, the input kept, nothing written behind a block of the library; the same for 33 complex 1-D sizes 2^a 3^b 5^c: cases without a flag: ${r#* }"
    r=$(nd_ways "$WORK/res/x/nd_lut.txt"); n=$(grep -c ' way=[ob]' "$WORK/res/x/nd_lut.txt" 2> /dev/null || true)
    check S6.kern.nd_ways "${n:--}" "the same run: the shapes, with their signs, whose columns src/ffts_small.c does four at a time, as its calls show, with the buffers apart, in place, the output after the input and before it, o: in the output, b: from another place: $r; pinned (NF_WAYS): $([ "$r" = "$NF_WAYS" ] && echo 'the same' || echo "$NF_WAYS")" \
        [ "$r" = "$NF_WAYS" ]
    st=0; r=$(nd_eval gen) || st=1
    verdict S6.mixed_bufs "${r%% *}" "$st" "the 1-D part of e2e/nd_bufs.c, the sizes 2^a 3^b 5^c, on the generic C build: cases without a flag: ${r#* }"
    st=0; r=$(bufs_eval gen) || st=1
    verdict S6.even_bufs "${r%% *}" "$st" "e2e/real_bufs.c even, the real 1-D transforms of the 44 even sizes that are no power of two, on the generic C build: cases without a flag: ${r#* }"
    f=$WORK/res/x/mem_b
    st=0; ab_done "$f.txt" plan_mem || st=1
    n=$(grep -c ' chk=-$' "$f.txt" 2> /dev/null || true)
    { [ "${n:-0}" -gt 0 ] && [ "$n" = "$(grep -c ' chk=' "$f.txt")" ] && [ ! -s "$f.err" ]; } || st=1
    verdict S6.mem "${n:--}" "$st" "e2e/plan_mem.c on the portable C of the work tree built for x86-64 with the address and leak sanitizers: calls with the right answer, their plans run and freed; $(grep -c ' got=null ' "$f.txt" 2> /dev/null || true) complex sizes of 1 refused; sanitizer: $(grep -m 1 '^SUMMARY' "$f.err" 2> /dev/null | sed "s|$WORK|<work>|g" || echo 'nothing to report')"
    f=$WORK/res/x/mem_sse
    st=0; ab_done "$f.txt" plan_mem || st=1
    n=$(grep -c ' chk=-$' "$f.txt" 2> /dev/null || true)
    { [ "${n:-0}" -gt 0 ] && [ "$n" = "$(grep -c ' chk=' "$f.txt")" ] && [ ! -s "$f.err" ]; } || st=1
    verdict S6.mem_sse "${n:--}" "$st" "the same with the static SSE code of x86-64; sanitizer: $(grep -m 1 '^SUMMARY' "$f.err" 2> /dev/null | sed "s|$WORK|<work>|g" || echo 'nothing to report')"
    f=$WORK/res/x/mem_chirp
    st=0; ab_done "$f.txt" plan_mem || st=1
    n=$(grep -c ' chk=-$' "$f.txt" 2> /dev/null || true)
    { [ "${n:-0}" -gt 0 ] && [ "$n" = "$(grep -c ' chk=' "$f.txt")" ] && [ ! -s "$f.err" ]; } || st=1
    verdict S6.mem_chirp "${n:--}" "$st" "the same as S6.mem with the lengths inside Bluestein's algorithm that only the AArch64 NEON build has (FFTS_MIXED_CHIRP=1; that they are there: S6.chirp); sanitizer: $(grep -m 1 '^SUMMARY' "$f.err" 2> /dev/null | sed "s|$WORK|<work>|g" || echo 'nothing to report')"
    # the lengths of the transforms inside Bluestein's algorithm (e2e/chirp.c)
    st=0; r=$(chirp_eval lut model) || st=1
    verdict S6.kern.chirp "${r%% *}" "$st" "e2e/chirp.c on the library under test (lut) and on its C model: the length of the transforms inside Bluestein's algorithm on both sides of every place where it changes, a table worked out by hand; up to N = 1300 the result against a DFT, again after another input, with buffers apart next to inaccessible pages, in place and overlapping: the same words, the input kept, nothing written behind a block of the plan: cases without a flag: ${r#* }"
    st=0; r=$(chirp_eval gen plain mem) || st=1; [ ! -s "$WORK/res/x/chirp_mem.err" ] || st=1
    verdict S6.chirp "${r%% *}" "$st" "the same on the generic C build (gen) and the plain library, which take powers of two only, and on the build of S6.mem_chirp, the portable C for x86-64 with the lengths of the library under test: cases without a flag: ${r#* }"
    st=0; r=$(c2d_eval lut gen) || st=1
    verdict S6.c2d "${r%% *}" "$st" "e2e/c2d_dft.c on the library under test (lut) and the generic C build (gen): complex 2-D transforms of the shapes 2...24 x 2...24 equal to a DFT: ${r#* }"
    st=0; r=$(alloc_eval lut gen) || st=1
    verdict S6.alloc "${r%% *}" "$st" "e2e/alloc_fail.c on the library under test (lut) and the generic C build (gen): constructor calls with every allocation failing in turn: ${r#* }"
    st=0; r=$(imports_ok "$WORK"/b/{lut,gen}/libffts.{a,so}) || st=1
    verdict S6.imports "${r%% *}" "$st" "no run-time code: libffts.a and libffts.so of the library under test and of the generic C build import no function that maps, protects or flushes code memory (EXEC_RE): ${r%% *} of 4; others: ${r#* }"
    info "S6 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S7; then
    echo "== S7 Android: NDK r30 generic C builds of the work tree (-DENABLE_NEON=OFF)"
    t=$(date +%s)
    na=$(wc -w <<< "$NDK_APIS")
    st=0; d=""
    for api in $NDK_APIS; do
        wo=$(cmake_warnings "$WORK/log/ng$api.cfg")
        grep -q '^-- Generating done' "$WORK/log/ng$api.cfg" 2> /dev/null && [ "$wo" = 0 ] || st=1
        d="$d, API $api: $wo CMake warning(s)"
    done
    verdict S7.configure "$na" "$st" "configure with the NDK toolchain file, arm64-v8a, -DENABLE_SHARED=ON and -DENABLE_NEON=OFF, nothing else: generated, no CMake warning${d}"
    st=0; d=""; n=0
    for api in $NDK_APIS; do
        bd=$WORK/b/ng$api
        a=0; for f in libffts.a libffts.so ffts_test; do if [ -f "$bd/$f" ]; then a=$((a + 1)); fi; done
        fw=$(cat "$bd/CMakeFiles/ffts_shared.dir/link.txt" "$bd/CMakeFiles/ffts_test.dir/link.txt" 2> /dev/null | grep -c -- '-Wl,--fatal-warnings' || true)
        lw=$(ndk_linker_warnings "$WORK/log/ng$api.build")
        fc=$(grep -l -- '-ffp-contract=off' "$bd/CMakeFiles/ffts_static.dir/flags.make" "$bd/CMakeFiles/ffts_shared.dir/flags.make" 2> /dev/null | wc -l || true)
        read -r cv nhn <<< "$(neon_cfg "ng$api")"
        nko=$(aarch64-linux-gnu-ar t "$bd/libffts.a" 2> /dev/null | grep -c '^neon' || true)
        built "ng$api" && [ $a = 3 ] && [ "$fw" = 2 ] && [ "$lw" = 0 ] && [ "$fc" = 2 ] && [ "$cv" = OFF ] && [ "$nhn" = 0 ] && [ "$nko" = 0 ] || st=1
        n=$((n + a))
        d="$d; API $api: exit $(cat "$WORK/log/ng$api.rc" 2> /dev/null), $a of libffts.a, libffts.so and ffts_test, generic C (ENABLE_NEON $cv, -DHAVE_NEON in $nhn flags.make, $nko NEON object(s)), -Wl,--fatal-warnings in $fw of the 2 links, $lw linker warning(s), -ffp-contract=off in $fc of the 2 flags.make"
    done
    verdict S7.build "$n" "$st" "the NDK generic C builds (static and shared library, ffts_test)${d}"
    if [ "$st" != 0 ]; then
        for api in $NDK_APIS; do grep -E 'error:|warning:' "$WORK/log/ng$api.build" 2> /dev/null | sed "s|$WORK/src/b/||" | indent || true; done
    fi
    if [ "$FULL" = 1 ]; then
        for api in $NDK_APIS; do
            hash_file "bionic$api" $KIND_STD
            st=0; probs=$(runs_done "bionic$api" $KIND_STD) || st=1
            [ -z "$probs" ] || printf '%s\n' "$probs"
            nl=$(cat "$WORK/res/bionic$api".*.err 2> /dev/null | grep -c 'aligned_alloc(' || true)
            [ -x "$WORK/h/bionic$api" ] && [ "$nl" = 0 ] || st=1
            r=$(cmph "$WORK/res/gen_s.txt" "$WORK/res/bionic$api.txt" $KIND_STD 2>&1) || st=1
            n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
            verdict "S7.bionic$api" "${n:--}" "$st" "the harness linked statically against bionic (NDK API $api, libffts.a of the generic C build ng$api) under qemu-aarch64 -cpu cortex-a53, every kind out of place and c1d_ip == the glibc generic C build: $r; $nl 'aligned_alloc(' line(s) on stderr"
        done
    fi
    # --- the default NDK builds ndk<API>: NEON, the S1 kernels; and in the full tier the BTI builds
    echo "== S7 Android: NDK r30 builds of the work tree, default options (NEON: the committed kernels)"
    st=0; d=""
    for api in $NDK_APIS; do
        wo=$(cmake_warnings "$WORK/log/ndk$api.cfg")
        grep -q '^-- Generating done' "$WORK/log/ndk$api.cfg" 2> /dev/null && [ "$wo" = 0 ] || st=1
        d="$d, API $api: $wo CMake warning(s)"
    done
    verdict S7.neon_configure "$(wc -w <<< "$NDK_APIS")" "$st" "configure with the NDK toolchain file, arm64-v8a and -DENABLE_SHARED=ON, nothing else (NEON by default: the S1 kernels, the default FFTS_A64_NEON_SOURCES): generated, no CMake warning${d}"
    st=0; d=""; n=0
    for api in $NDK_APIS; do
        bd=$WORK/b/ndk$api
        a=0; for f in libffts.a libffts.so ffts_test; do if [ -f "$bd/$f" ]; then a=$((a + 1)); fi; done
        fw=$(cat "$bd/CMakeFiles/ffts_shared.dir/link.txt" "$bd/CMakeFiles/ffts_test.dir/link.txt" 2> /dev/null | grep -c -- '-Wl,--fatal-warnings' || true)
        lw=$(ndk_linker_warnings "$WORK/log/ndk$api.build")
        nko=$(aarch64-linux-gnu-ar t "$bd/libffts.a" 2> /dev/null | grep -cE '^neon64_static_[eox]\.S\.o$' || true)
        fc=$(grep -l -- '-ffp-contract=off' "$bd/CMakeFiles/ffts_static.dir/flags.make" "$bd/CMakeFiles/ffts_shared.dir/flags.make" 2> /dev/null | wc -l || true)
        built "ndk$api" && [ $a = 3 ] && [ "$fw" = 2 ] && [ "$lw" = 0 ] && [ "$nko" = 3 ] && [ "$fc" = 2 ] || st=1
        n=$((n + a))
        d="$d; API $api: exit $(cat "$WORK/log/ndk$api.rc" 2> /dev/null), $a of libffts.a, libffts.so and ffts_test, $nko kernel objects, -Wl,--fatal-warnings in $fw of the 2 links, $lw linker warning(s), -ffp-contract=off in $fc of the 2 flags.make"
    done
    verdict S7.neon_build "$n" "$st" "the default NDK builds, NEON (static and shared library, ffts_test)${d}"
    if [ "$st" != 0 ]; then
        for api in $NDK_APIS; do grep -E 'error:|warning:' "$WORK/log/ndk$api.build" 2> /dev/null | sed "s|$WORK/src/b/||" | indent || true; done
    fi
    # the transforms of 32 and 64 points, C that another compiler has compiled: the output of the library under test of S6
    f=$WORK/res/x/small
    st=0; r=$(small_eval ndk37) || st=1
    if on S6; then d="the output of S6.kern.small byte for byte"; cmp -s "${f}_lut.txt" "${f}_ndk37.txt" || { st=1; d="other words than in S6.kern.small: $(small_words "${f}_lut.txt" "${f}_ndk37.txt")"; }
    else d="not compared with S6, which did not run"; fi
    verdict S7.small "${r%% *}" "$st" "e2e/small.c, static against bionic, on the default build at API 37, as S6.kern.small: cases without a flag: ${r#* }; $d"
    st=0; r=$(chirp_eval ndk37) || st=1
    verdict S7.chirp "${r%% *}" "$st" "e2e/chirp.c, static against bionic, on the default build at API 37, as S6.kern.chirp: cases without a flag: ${r#* }"
    if [ "$FULL" = 1 ]; then
        for api in $NDK_APIS; do
            hash_file "kb$api" $KIND_STD
            st=0; probs=$(runs_done "kb$api" $KIND_STD) || st=1
            [ -z "$probs" ] || printf '%s\n' "$probs"
            nl=$(cat "$WORK/res/kb$api".*.err 2> /dev/null | grep -c 'aligned_alloc(' || true)
            [ -x "$WORK/h/kb$api" ] && [ "$nl" = 0 ] || st=1
            r=$(cmph "$WORK/res/kern_s.txt" "$WORK/res/kb$api.txt" $KIND_STD 2>&1) || st=1
            n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
            verdict "S7.neon_bionic$api" "${n:--}" "$st" "the harness linked statically against bionic (NDK API $api, libffts.a of the default NDK build ndk$api, NEON) under qemu-aarch64 -cpu cortex-a53, every kind out of place and c1d_ip == the glibc library under test (NEON) of S6: $r; $nl 'aligned_alloc(' line(s) on stderr"
            st=0; runs_done "kb$api" $KIND_OOP > /dev/null || st=1; runs_done model_s $KIND_OOP > /dev/null || st=1
            r=$(cmph "$WORK/res/model_s.txt" "$WORK/res/kb$api.txt" $KIND_OOP 2>&1) || st=1
            n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
            verdict "S7.neon_model$api" "${n:--}" "$st" "the same runs of the default NDK build ndk$api == the C model of the library under test (glibc, S6), the out-of-place kinds that the gate compares: $r"
        done
        # BTI (API 37): btik with -mbranch-protection=standard on the C and the ASM flags; btic on the C flags only, which
        # CMakeLists.txt copies to the ASM flags, linked with -z force-bti (the shared library and ffts_test)
        st=0; d=""; n=0
        for b in btik btic; do
            bd=$WORK/b/$b
            a=0; for f in libffts.a libffts.so ffts_test; do if [ -f "$bd/$f" ]; then a=$((a + 1)); fi; done
            lt=$(cat "$bd/CMakeFiles/ffts_shared.dir/link.txt" "$bd/CMakeFiles/ffts_test.dir/link.txt" 2> /dev/null || true)
            fw=$(grep -c -- '-Wl,--fatal-warnings' <<< "$lt" || true); ff=$(grep -c -- '-Wl,-z,force-bti' <<< "$lt" || true)
            lw=$(ndk_linker_warnings "$WORK/log/$b.build")
            na=$(sed -n 's/^ASM_FLAGS = //p' "$bd/CMakeFiles/ffts_static.dir/flags.make" 2> /dev/null | grep -o -- "$BP" | wc -l || true)
            nc=$(grep -c "FFTS: $BP copied from the C flags to the ASM flags" "$WORK/log/$b.cfg" 2> /dev/null || true)
            case $b in btik) wf=0; wcp=0 ;; *) wf=2; wcp=1 ;; esac
            built "$b" && [ $a = 3 ] && [ "$fw" = 2 ] && [ "$ff" = "$wf" ] && [ "$lw" = 0 ] && [ "$na" = 1 ] && [ "$nc" = "$wcp" ] || st=1
            n=$((n + a))
            d="$d; $b: exit $(cat "$WORK/log/$b.rc" 2> /dev/null), $a of libffts.a, libffts.so and ffts_test, $BP $na time(s) in the ASM flags, $nc copy message(s) of CMakeLists.txt, -z force-bti in $ff and --fatal-warnings in $fw of the 2 links, $lw linker warning(s)"
        done
        verdict S7.bti_build "$n" "$st" "the BTI builds (NDK API 37, the default configure, NEON: the S1 kernels): btik with $BP on the C and ASM flags; btic with it on the C flags only, copied to the ASM flags by CMakeLists.txt and linked with -Wl,-z,force-bti${d}"
        st=0; n=0; d=""; np=0; dp=""
        for b in btik btic; do
            o=$WORK/s7/kobj/$b
            kobjs "$WORK/b/$b/libffts.a" "$o" || st=1
            for f in "$o"/neon64_static_{e,o,x}.S.o "$WORK/b/$b/libffts.so" "$WORK/b/$b/ffts_test"; do
                p=$(bti_prop "$f"); n=$((n + 1))
                [ "$p" = 'AArch64 feature: BTI, PAC' ] || { st=1; d="$d ${f#"$WORK"/}: $p;"; }
            done
            aarch64-linux-gnu-objdump -d --no-show-raw-insn "$o"/neon64_static_{e,o,x}.S.o > "$o/dis.txt" 2> /dev/null || true
            pb=$(kern_pads "$o/dis.txt"); np=$((np + pb)); dp="$dp; $b: $pb of 10"
        done
        for f in "$WORK/h/bti" "$WORK/h/bti_ind"; do
            p=$(bti_prop "$f"); n=$((n + 1))
            [ "$p" = 'AArch64 feature: BTI, PAC' ] || { st=1; d="$d ${f#"$WORK"/}: $p;"; }
        done
        verdict S7.bti_note "$n" "$st" "the GNU property 'AArch64 feature: BTI, PAC' (readelf -n) in each kernel object, libffts.so and ffts_test of btik and btic, the BTI end-to-end harness and bti_ind: $n files${d:+; otherwise:$d}"
        check S7.bti_pad "$np" "the ten neon_static_* entries start with 'bti c' in the kernel objects of btik and btic${dp}" [ "$np" = 20 ]
        ns=0; for k in e o x; do
            if [ "$(ktext "$WORK/s7/kobj/btik/neon64_static_$k.S.o" "$WORK/s7/kobj/btik/$k.text")" = "$(ktext "$WORK/s7/kobj/btic/neon64_static_$k.S.o" "$WORK/s7/kobj/btic/$k.text")" ]; then ns=$((ns + 1)); fi
        done
        info "S7: the .text of $ns of the 3 kernel objects of btic (branch protection copied to the ASM flags) equals that of btik (given on the ASM flags)"
        hash_file bti c1d bluestein mixed c2d
        st=0; probs=$( { runs_done model_s c1d bluestein mixed c2d; runs_done bti c1d bluestein mixed c2d; } ) || st=1
        [ -z "$probs" ] || printf '%s\n' "$probs"
        r=$(cmph "$WORK/res/model_s.txt" "$WORK/res/bti.txt" c1d bluestein mixed c2d 2>&1) || st=1
        n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
        verdict S7.bti_run "${n:--}" "$st" "the end-to-end harness, built with $BP and linked statically against btik (marked BTI), under qemu-aarch64 -cpu max (BTI enforced): complex 1-D, Bluestein, the sizes 2^a 3^b 5^c and 2-D == the C model of the library under test (S6): $r"
        rc=$(cat "$WORK/res/x/bti_ind.rc" 2> /dev/null || echo missing); ra=$(cat "$WORK/res/x/bti_ind_a53.rc" 2> /dev/null || echo missing)
        ni=$(grep -c ': direct (BL) and indirect (BLR) calls identical$' "$WORK/res/x/bti_ind.txt" 2> /dev/null || true)
        l=$(tail -n 1 "$WORK/res/x/bti_ind.txt" 2> /dev/null || true)
        check S7.bti_ind "$ni" "elf/bti_ind.c (built with $BP, static against btik) under qemu-aarch64 -cpu max: exit $rc, $ni of 10 kernels identical through BL and BLR, '$l'; the same program under -cpu cortex-a53 (bti c is a hint, a NOP on Armv8.0): exit $ra, $( cmp -s "$WORK/res/x/bti_ind.txt" "$WORK/res/x/bti_ind_a53.txt" && echo 'the same output' || echo 'another output')" \
            bash -c "[ '$rc' = 0 ] && [ '$ni' = 10 ] && [ '$ra' = 0 ] && cmp -s '$WORK/res/x/bti_ind.txt' '$WORK/res/x/bti_ind_a53.txt'"
        rc=$(cat "$WORK/res/x/bti_probe.rc" 2> /dev/null || echo missing)
        l=$(grep -m 1 '^SIGNAL ' "$WORK/res/x/bti_probe.txt" 2> /dev/null || true)
        p=$(bti_prop "$WORK/h/bti_probe")
        check S7.bti_neg 1 "negative control, elf/bti_probe.c with elf/bti_nolp.S (built with $BP, marked '$p'): a BLR to a function without a landing pad under qemu-aarch64 -cpu max: exit $rc, '${l:-no SIGNAL line}'" \
            bash -c "[ '$rc' = 77 ] && [[ \"\$1\" == 'SIGNAL 4 '*'BTI enforced (exit 77)' ]] && [ '$p' = 'AArch64 feature: BTI, PAC' ] && grep -qx 'withlp via BLR (landing pad) -> 7' '$WORK/res/x/bti_probe.txt'" _ "$l"
    fi
    if [ "$FULL" = 1 ]; then
        st=0; r=$(plans_eval ndk37) || st=1
        verdict S7.plans "${r%% *}" "$st" "e2e/plan_args.c, static against bionic, on the default build at API 37: calls with the right answer: ${r#* }"
        st=0; r=$(bufs_eval ndk37) || st=1
        verdict S7.bufs "${r%% *}" "$st" "e2e/real_bufs.c, static against bionic, on the default build at API 37: cases without a flag, as S6.kern.bufs: ${r#* }"
        st=0; r=$(nd_eval ndk37) || st=1
        d=$(nd_ways "$WORK/res/x/nd_ndk37.txt"); [ "$d" = "$NF_WAYS" ] || st=1
        verdict S7.nd_bufs "${r%% *}" "$st" "e2e/nd_bufs.c, static against bionic, on the default build at API 37: cases without a flag, as S6.kern.nd_bufs: ${r#* }; the shapes of S6.kern.nd_ways: $([ "$d" = "$NF_WAYS" ] && echo 'the same' || echo "$d")"
    fi
    # --- 32-bit ARM Android, armeabi-v7a (V7B): the static NEON code of src/neon32_static.S by default
    echo "== S7 Android: NDK r30 builds of the work tree for 32-bit ARM (armeabi-v7a): $V7B"
    nb=$(wc -w <<< "$V7B"); nn=$(wc -w <<< "$V7N")
    st=0; d=""
    for b in $V7B; do
        wo=$(cmake_warnings "$WORK/log/$b.cfg")
        grep -q '^-- Generating done' "$WORK/log/$b.cfg" 2> /dev/null && [ "$wo" = 0 ] || st=1
        d="$d; $b: $(grep -E '^-D(ANDROID|ENABLE_NEON)' "$WORK/log/$b.args" 2> /dev/null | tr '\n' ' ' || true): $wo CMake warning(s)"
    done
    verdict S7.v7a.configure "$nb" "$st" "configure with the NDK toolchain file, armeabi-v7a and -DENABLE_SHARED=ON: generated without a CMake warning${d}"
    st=0; d=""; n=0; i=0
    for b in $V7B; do
        bd=$WORK/b/$b; w="ON 2 2 0"; m=Thumb
        case $b in v7am) m=ARM ;; v7ag) w="OFF 0 0 0" ;; esac
        a=0; for f in libffts.a libffts.so ffts_test; do if [ -f "$bd/$f" ]; then a=$((a + 1)); fi; done
        fw=$(cat "$bd/CMakeFiles/ffts_shared.dir/link.txt" "$bd/CMakeFiles/ffts_test.dir/link.txt" 2> /dev/null | grep -c -- '-Wl,--fatal-warnings' || true)
        lw=$(ndk_linker_warnings "$WORK/log/$b.build")
        fc=$(grep -l -- '-ffp-contract=off' "$bd/CMakeFiles/ffts_static.dir/flags.make" "$bd/CMakeFiles/ffts_shared.dir/flags.make" 2> /dev/null | wc -l || true)
        r=$(v7a_cfg "$b"); s=$(api_state "$bd/libffts.so")
        built "$b" && [ $a = 3 ] && [ "$fw" = 2 ] && [ "$lw" = 0 ] && [ "$fc" = 2 ] && [ "$r" = "$w" ] && [ "$s" = $m ] || st=1
        n=$((n + a))
        d="$d; $b: exit $(cat "$WORK/log/$b.rc" 2> /dev/null), $a of libffts.a, libffts.so and ffts_test, C code in $s state (want $m), ENABLE_NEON, HAVE_NEON, neon32_static.S and other assembly objects: $r (want $w), -Wl,--fatal-warnings in $fw of the 2 links, $lw linker warning(s), -ffp-contract=off in $fc of the 2 flags.make"
    done
    verdict S7.v7a.build "$n" "$st" "the armeabi-v7a builds (static and shared library, ffts_test)${d}"
    if [ "$st" != 0 ]; then
        for b in $V7B; do grep -E 'error:|warning:' "$WORK/log/$b.build" 2> /dev/null | sed "s|$WORK/src/b/||" | indent || true; done
    fi
    st=0; d=""
    for b in $V7N; do r=$(v7a_default "$b") || st=1; d="$d; $b: $r"; done
    verdict S7.v7a.default "$nn" "$st" "the armeabi-v7a configure without -DENABLE_NEON builds the NEON code${d}"
    st=0; n=0; d=""
    for b in $V7B; do
        k=clang_neon; [ "$b" != v7ag ] || k=clang
        r=$(warn_check "$WORK/log/$b.build" "$WORK/src/b" $k) || { st=1; sed 1d <<< "$r"; }
        read -r a m <<< "$(head -n 1 <<< "$r")"; n=$((n + a)); d="$d; $b: $a distinct, $m outside the set"
    done
    verdict S7.v7a.warn "$n" "$st" "the compiler warnings of the armeabi-v7a builds are within the pinned sets of the NDK's clang (lib.sh)${d}"
    api_funcs "$WORK/src/b/include/ffts.h" > "$WORK/s7/api.txt"; na=$(wc -l < "$WORK/s7/api.txt")
    st=0; d=""; n=0
    for b in $V7B; do
        dynsym_funcs "$WORK/b/$b/libffts.so" > "$WORK/s7/dyn.$b.txt"
        if [ "$na" = 8 ] && cmp -s "$WORK/s7/api.txt" "$WORK/s7/dyn.$b.txt"; then n=$((n + 1)); else st=1; fi
        d="$d; $b: $(wc -l < "$WORK/s7/dyn.$b.txt")"
    done
    verdict S7.v7a.dynsym "$n" "$st" "libffts.so of the armeabi-v7a builds exports exactly the $na API functions of include/ffts.h${d}"
    st=0; d=""; n=0
    for b in $V7N; do
        r=$(a32_kern_ok "$WORK/b/$b/$A32_OBJ/neon32_static.S.o" "$WORK/b/a32/$A32_OBJ/neon_static.s.o" "$WORK/b/a32/$A32_OBJ/neon.s.o") || st=1
        n=$((n + ${r%% *})); d="$d; $b: ${r#* }"
    done
    verdict S7.v7a.asm "$n" "$st" "src/neon32_static.S as the NDK's clang assembles it: the ten kernels and neon_transpose8 are hidden functions in ARM state with the instructions of a32's objects (GNU as, b22d839) and without their alignment hints${d}"
    F=(); for b in $V7B; do F+=("$WORK/b/$b/libffts.so" "$WORK/b/$b/ffts_test"); done
    st=0; r=$(elf_ok "${F[@]}") || st=1
    verdict S7.v7a.elf "${r%%;*}" "$st" "libffts.so and ffts_test of the armeabi-v7a builds: no text relocation, a non-executable stack: ${r%%;*} of ${#F[@]} files${r#"${r%%;*}"}"
    st=0; d=""; n=0
    for b in $V7B; do
        arm-linux-gnueabihf-objdump -d --no-show-raw-insn "$WORK/b/$b/libffts.a" "$WORK/b/$b/libffts.so" > "$WORK/s7/dis.$b.txt" 2> /dev/null || st=1
        a=$(grep -c ' file format ' "$WORK/s7/dis.$b.txt" || true); m=$(a32_fused "$WORK/s7/dis.$b.txt"); s=$(a32_fpscr "$WORK/s7/dis.$b.txt")
        w=11; [ "$b" != v7ag ] || w=10
        [ "$a" = $w ] && [ "$m" = 0 ] && [ "$s" = 0 ] || st=1
        n=$((n + a)); d="$d; $b: $a objects, $m fused, $s FPSCR writes"
    done
    verdict S7.v7a.fused "$n" "$st" "no fused multiply-add and no write of the FPSCR in libffts.a and libffts.so of the armeabi-v7a builds${d}"
    if [ "$FULL" = 1 ]; then
        st=0; r=$(v7a_guards v7guard) || st=1
        verdict S7.v7a.guard "${r%% *}" "$st" "the armeabi-v7a configure stops with its FATAL_ERROR for each refused floating-point flag in CMAKE_C_FLAGS and for -ffast-math in CMAKE_C_FLAGS_RELEASE: ${r#* }"
    fi
    # the runs, each program linked statically against bionic. The references of a build, by kind, in res/ref_<build>.txt:
    # for the NEON code a32, and for the real 2-D transforms, which b22d839 cannot do, those of the ARM32 Linux build of
    # the work tree (ra32), whose 2-D code R compares with e3; for the portable C code (v7ag) a32 in the complex kinds,
    # a32n in real 1-D and e3 in real 2-D and in real 1-D in place
    for b in $V7B; do
        for k in $V7K $KIND_R2; do
            case $b:$k in v7ag:r1d | v7ag:r1d_even) a=a32n ;; v7ag:r1d_*ip | v7ag:r2d*) a=e3 ;; *:r2d*) a=ra32 ;; *) a=a32 ;; esac
            cat "$WORK/res/$a.$k.txt" 2> /dev/null || true
        done > "$WORK/res/ref_$b.txt"
        hash_file "$b" $V7K $KIND_R2
        st=0; probs=$(runs_done "$b" $V7K $KIND_R2) || st=1
        [ -z "$probs" ] || printf '%s\n' "$probs"
        nl=$(cat "$WORK/res/$b".*.err 2> /dev/null | grep -c . || true); [ "$nl" = 0 ] || st=1
        r=$(cmph "$WORK/res/ref_$b.txt" "$WORK/res/$b.txt" $V7K 2>&1) || st=1
        n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")
        a=${b#v7a}; w="a32 (b22d839), complex and real 1-D"
        case $b in v7am) a=arm ;; v7ag) a=generic; w="the references of the C code of b22d839: a32, complex kinds; a32n, real 1-D, and e3, real 1-D in place" ;; esac
        verdict "S7.v7a.run_$a" "${n:--}" "$st" "the harness against $b under qemu-arm == $w: $r; $nl line(s) on stderr"
    done
    st=0; n=0; d=""; runs_done ra32 $KIND_R2 || st=1
    for b in $V7B; do
        r=$(cmph "$WORK/res/ref_$b.txt" "$WORK/res/$b.txt" $KIND_R2 2>&1) || st=1
        a=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r"); n=$((n + ${a:-0})); d="$d; $b: $r"
    done
    verdict S7.v7a.r2d "$n" "$st" "the real 2-D transforms of the armeabi-v7a builds == those of ARM32 config A of the work tree (gnueabihf), of the generic C build == e3 (b22d839)${d}"
    for o in 4 8; do
        st=0; n=0; d=""
        for b in v7a21 v7ag; do
            case " $V7B " in *" $b "*) ;; *) continue ;; esac
            hash_file "${b}_o$o" $OFFK
            probs=$(runs_done "${b}_o$o" $OFFK) || { st=1; printf '%s\n' "$probs"; }
            r=$(cmph "$WORK/res/ref_$b.txt" "$WORK/res/${b}_o$o.txt" $OFFK 2>&1) || st=1
            a=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r"); n=$((n + ${a:-0})); d="$d; $b: $r"
        done
        verdict "S7.v7a.off$o" "$n" "$st" "the same with the buffers $o bytes after a 64-byte boundary ($OFFK)${d}"
    done
    # shellcheck disable=SC2086
    { st=0; r=$(tr_ok $V7B) || st=1; }
    verdict S7.v7a.transpose "${r%% *}" "$st" "ab/ab_loops.c tr on the armeabi-v7a builds: transposes w, h = 1...40 and 15 larger shapes, buffers next to a PROT_NONE page, 0, 4, 8 and 12 bytes after it or flush before it, equal to their definition: ${r#* }"
    # shellcheck disable=SC2086
    { st=0; r=$(plans_eval $V7B) || st=1; }
    verdict S7.v7a.plans "${r%% *}" "$st" "e2e/plan_args.c on the armeabi-v7a builds, real 2-D transforms included: calls with the right answer: ${r#* }"
    st=0; n=0; d=""
    for b in $V7B; do
        f=$WORK/res/x/pmem_$b
        ab_done "$f.txt" plan_mem || st=1
        a=$(grep -c ' chk=-$' "$f.txt" 2> /dev/null || true); a=${a:-0}
        { [ "$a" -gt 0 ] && [ "$a" = "$(grep -c ' chk=' "$f.txt")" ] && [ ! -s "$f.err" ]; } || st=1
        n=$((n + a)); d="$d; $b: $(tail -n 1 "$f.txt" 2> /dev/null)"
    done
    verdict S7.v7a.mem "$n" "$st" "e2e/plan_mem.c on the armeabi-v7a builds, odd 2-D sizes included: every plan runs and is freed${d}"
    # x86-64 Android
    st=0; built x64a || st=1
    dynsym_funcs "$WORK/b/x64a/libffts.so" > "$WORK/s7/dyn.x64a.txt"
    n=$(wc -l < "$WORK/s7/dyn.x64a.txt")
    { [ "$na" = 8 ] && cmp -s "$WORK/s7/api.txt" "$WORK/s7/dyn.x64a.txt"; } || st=1
    r=$(cat "$WORK"/b/x64a/CMakeFiles/ffts_s*.dir/flags.make 2> /dev/null | grep -c '^C_DEFINES.* -DHAVE_SSE3' || true); [ "$r" = 2 ] || st=1
    verdict S7.x64.build "$n" "$st" "x86_64 Android, API 21, the default configure: libffts.so exports exactly the $na API functions of include/ffts.h ($n functions); SSE code in $r of 2 libraries"
    # the SSE code: a32 in the complex kinds, the x86-64 build of the work tree in the real ones
    # shellcheck disable=SC2086
    hash_file x64a $KIND_OOP; st=0
    # shellcheck disable=SC2086
    probs=$(runs_done x64a $KIND_OOP) || { st=1; printf '%s\n' "$probs"; }
    # shellcheck disable=SC2086
    r=$(cmph "$WORK/ref/a32.txt" "$WORK/res/x64a.txt" $KIND_OOPC 2>&1) || st=1
    verdict S7.x64.run "$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r")" "$st" "the harness against it, run on this host == a32, the complex kinds: $r"
    st=0; n=0; d=""; runs_done x64a $KIND_R1 $KIND_R2 > /dev/null || st=1
    for k in $KIND_R1 $KIND_R2; do
        runs_done x86b $k > /dev/null || st=1
        r=$(cmph "$WORK/res/x86b.$k.txt" "$WORK/res/x64a.txt" $k 2>&1) || st=1
        a=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r"); n=$((n + ${a:-0})); d="$d; $k: $r"
    done
    verdict S7.x64.real "$n" "$st" "the real kinds == those of the x86-64 Linux build of the work tree${d}"
    st=0; r=$(plans_eval x64a) || st=1
    verdict S7.x64.plans "${r%% *}" "$st" "e2e/plan_args.c on it, real 2-D transforms included: calls with the right answer: ${r#* }"
    st=0; r=$(c2d_eval x64a) || st=1
    verdict S7.x64.c2d "${r%% *}" "$st" "e2e/c2d_dft.c on it: complex 2-D transforms equal to a DFT: ${r#* }"
    # shellcheck disable=SC2086
    { st=0; r=$(nd_eval $V7B x64a) || st=1; }
    verdict S7.mixed_bufs "${r%% *}" "$st" "the 1-D part of e2e/nd_bufs.c, the sizes 2^a 3^b 5^c, on the armeabi-v7a and the x86_64 builds: cases without a flag: ${r#* }"
    # shellcheck disable=SC2086
    { st=0; r=$(bufs_eval $V7B x64a) || st=1; }
    verdict S7.even_bufs "${r%% *}" "$st" "e2e/real_bufs.c even, as S6.even_bufs, on the armeabi-v7a and the x86_64 builds: cases without a flag: ${r#* }"
    B7="v7a21 x64a"; [ "$FULL" = 1 ] && B7="$B7 ndk37"
    # shellcheck disable=SC2086
    { st=0; r=$(alloc_eval $B7) || st=1; }
    verdict S7.alloc "${r%% *}" "$st" "e2e/alloc_fail.c, static against bionic, on the default builds of the Android ABIs: constructor calls with every allocation failing in turn: ${r#* }"
    F=(); for b in $(for a in $NDK_APIS; do echo "ng$a ndk$a"; done) $V7B x64a; do F+=("$WORK/b/$b/libffts.so"); done
    st=0; r=$(imports_ok "${F[@]}") || st=1
    verdict S7.imports "${r%% *}" "$st" "no run-time code: libffts.so of the Android builds imports no function that maps, protects or flushes code memory (EXEC_RE): ${r%% *} of ${#F[@]}; others: ${r#* }"
    info "S7 evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on AB; then
    echo "== AB A/B identity: base (the tag $AB_TAG) against cand (the plain library), output bytes of one corpus; the loops of the library under test against the C model and against base"
    t=$(date +%s)
    st=0; d=""
    for b in ab0 ab0n; do
        s=0; r=$(neon_default "$b") || { s=1; st=1; }
        d="$d; $b (exit $(cat "$WORK/log/$b.rc" 2> /dev/null)): $r"
    done
    verdict AB.base 2 "$st" "base: the tag $AB_TAG (commit $(git -C "$REPO" rev-parse --short=12 "$AB_TAG^{commit}")) from git archive, configured with the toolchain file and options of the library under test (ab0) and of the default NDK build at API 37 of S7 (ab0n)${d}"
    # each comparison (base, cand, FPCR mode, criterion): every process of base and cand completed, and their outputs,
    # the groups concatenated in the order of AB_GROUPS, are identical
    for c in base:cand:0:fpcr0 base:cand:fzdn:fzdn base:cand:rm:rm nbase:ncand:0:ndk_fpcr0; do
        IFS=: read -r la lb m id <<< "$c"
        st=0
        probs=$(for l in "$la" "$lb"; do for g in $AB_GROUPS; do ab_done "$WORK/res/x/ab_${l}_${m}_${g%%,*}.txt" || true; done; done)
        if [ -n "$probs" ]; then st=1; printf '%s\n' "$probs"; fi
        for l in "$la" "$lb"; do
            for g in $AB_GROUPS; do cat "$WORK/res/x/ab_${l}_${m}_${g%%,*}.txt" 2> /dev/null || true; done > "$WORK/res/ab_${l}_$m.txt"
        done
        A=$WORK/res/ab_${la}_$m.txt; B=$WORK/res/ab_${lb}_$m.txt
        n=$(grep -c ' chk=' "$B" || true)
        [ "$n" -gt 0 ] && cmp -s "$A" "$B" || st=1
        r=$(ab_cmp "$A" "$B")
        fl="$(grep -c ' chk=[^-]' "$A" || true) and $(grep -c ' chk=[^-]' "$B" || true)"
        case $la in nbase) bd="the NDK builds (API 37, the harness static against bionic), " ;; *) bd="" ;; esac
        verdict "AB.$id" "$n" "$st" "${bd}FPCR mode $m (the harness sets it around ffts_init_* and ffts_execute): cand's output equals base's byte for byte ($(grep -c ' chk=' "$A" || true) and $n lines; cand against base: $r; lines with a check flag: $fl)"
        [ "$st" = 0 ] || diff "$A" "$B" 2> /dev/null | grep '^[<>]' | head -n 6 | cut -c1-150 | indent || true
    done
    # the self-test: each library of the self-test on the subset AB_PLANT, against base's lines of FPCR = 0
    for p in null ulp swap; do
        f=$WORK/res/x/ab_plant_$p.txt
        pst=$(cat "$WORK/ab/$p/prep" 2> /dev/null || echo missing)
        st=0; ab_done "$f" > /dev/null || st=1
        [ "$pst" = ok ] || st=1
        r=$(ab_cmp "$WORK/res/ab_base_0.txt" "$f")
        read -r nl ni nd nm <<< "$(sed -nE 's/^([0-9]+) lines: ([0-9]+) identical, ([0-9]+) differing, ([0-9]+) without.*/\1 \2 \3 \4/p' <<< "$r")"
        { [ -n "$nl" ] && [ "$nl" -gt 0 ] && [ "$nm" = 0 ]; } || st=1
        case $p in
            null) [ "${nd:-1}" = 0 ] || st=1
                  verdict AB.plant_null "${nl:--}" "$st" "self-test control: cand's libffts.a with its x kernel object replaced by the plain x source assembled again (preparation: $pst), on '$AB_PLANT': equal to base, line by line: $r" ;;
            ulp) { [ -n "$nd" ] && [ "$nd" -gt 0 ]; } || st=1
                  verdict AB.plant_ulp "${nd:--}" "$st" "planted: x4_f with lane 0 of one sum one ulp larger (${AB_ULP%% |*}: mutants.py edit of A32 line 858; preparation: $pst), the same path: differs from base: $r" ;;
            *)    { [ -n "$nd" ] && [ "$nd" -gt 0 ]; } || st=1
                  verdict AB.plant_swap "${nd:--}" "$st" "planted: mutant lib02 of mutants/mutants.txt (x4_f: the operands of one fadd swapped; only a NaN payload under FPCR.DN = 0 can differ), the same path (preparation: $pst): differs from base: $r" ;;
        esac
    done
    # what base = plain says about the library under test: everything but its four fused parts. The other objects of the
    # plain build have the code of the library under test, with GCC (lut and nplain) and the NDK's clang (ndk37, nplain37)
    st=0; n=0; d=""
    for c in lut:nplain ndk37:nplain37; do
        read -r a dl <<< "$(text_diff aarch64-linux-gnu-objdump "$WORK/b/${c%:*}" "$WORK/b/${c#*:}")"
        dl=$(tr ',' '\n' <<< "$dl" | sort -u | tr '\n' ' ' | sed 's/ $//')
        { built "${c%:*}" && built "${c#*:}" && [ "${a:-0}" -gt 0 ] && [ "$dl" = 'ffts_mixed.c ffts_real.c ffts_small.c neon64_static_x.S' ]; } || st=1
        n=$((n + ${a:-0})); d="$d; ${c#*:}: $a objects, differing: $dl"
    done
    verdict AB.objects "$n" "$st" "the .text (with relocations) of the objects that CMake compiled for the plain library against those of the library under test: only ffts_mixed.c, ffts_real.c, ffts_small.c and neon64_static_x.S may and must differ${d}"
    # the loop harness: each comparison (reference, library, the library of the transposes or -, FPCR mode, criterion):
    # every process completed, no line flagged, and the outputs identical. base: the real loops of the plain library,
    # under FPCR = 0 followed by the transposes of the library under test; model: the real loops of the library under
    # test, also with NaNs in their tables (mode tab); plain: the real loops of the model and of the library under test
    # against the generic C ones on data without a rounding error (mode dya). All but those with base also at the even
    # sizes that are no power of two (..._e)
    for c in base:plain:kern:0:loops_fpcr0 base:plain:-:fzdn:loops_fzdn base:plain:-:rm:loops_rm nbase:nplain:nkern:0:loops_ndk_fpcr0 \
             model:kern:-:0:real_fpcr0 model:kern:-:fzdn:real_fzdn model:kern:-:rm:real_rm model:nkern:-:0:real_ndk_fpcr0 \
             model:kern:-:tab:real_tables model:nkern:-:tab:real_ndk_tables \
             plain:model:-:dya:model_exact plain:kern:-:dya:real_exact nplain:nkern:-:dya:real_ndk_exact; do
        IFS=: read -r la lb lt m id <<< "$c"
        st=0
        fsa=("$WORK/res/x/abl_${la}_$m.txt"); fsb=("$WORK/res/x/abl_${lb}_$m.txt")
        [ "$lt" = - ] || { fsa+=("$WORK/res/x/abl_${la}_tr.txt"); fsb+=("$WORK/res/x/abl_${lt}_tr.txt"); }
        case $id in loops_*) ;; *) fsa+=("$WORK/res/x/abl_${la}_${m}_e.txt"); fsb+=("$WORK/res/x/abl_${lb}_${m}_e.txt") ;; esac
        probs=$(for f in "${fsa[@]}" "${fsb[@]}"; do ab_done "$f" ab_loops || true; done)
        if [ -n "$probs" ]; then st=1; printf '%s\n' "$probs"; fi
        A=$WORK/res/$id.ref.txt; B=$WORK/res/$id.lib.txt
        { cat "${fsa[@]}" 2> /dev/null || true; } | { grep -v '^END ' || true; } > "$A"
        { cat "${fsb[@]}" 2> /dev/null || true; } | { grep -v '^END ' || true; } > "$B"
        n=$(grep -c ' chk=' "$B" || true); n=${n:-0}
        fa=$(grep -c ' chk=[^-]' "$A" || true); fb=$(grep -c ' chk=[^-]' "$B" || true)
        [ "$n" -gt 0 ] && cmp -s "$A" "$B" && [ "$fa" = 0 ] && [ "$fb" = 0 ] || st=1
        r=$(ab_cmp "$A" "$B")
        case $id in
            *_exact) rn="the plain library, whose loops are the generic C ones,"
                     case $lb in model) ln="the C model" ;; *) ln="the library under test" ;; esac ;;
            real_*) rn="the C model"; ln="the library under test" ;;
            *) rn=base; ln="the plain library" ;;
        esac
        pd="the real loops of $ln"; [ "$lt" = - ] || pd="$pd and the transposes of the library under test"
        case $lb in n*) bd="the NDK builds (API 37, the harness static against bionic), " ;; *) bd="" ;; esac
        case $m in tab) md="0, NaNs in the plan's tables" ;; dya) md="0, tables and inputs without a rounding error, -0 as +0" ;; *) md=$m ;; esac
        verdict "AB.$id" "$n" "$st" "${bd}loop harness ab/ab_loops.c, $pd, FPCR mode $md: the output equals that of $rn byte for byte ($(grep -c ' chk=' "$A" || true) and $n lines; $r; lines with a check flag: $fa and $fb)"
        [ "$st" = 0 ] || diff "$A" "$B" 2> /dev/null | grep '^[<>]' | head -n 6 | cut -c1-150 | indent || true
    done
    # the path of the forward transform: straight to the output for N <= 256 out of place, in every line of these; the
    # plain library and the model never. Results do not show it, so a limit changed by mistake shows here only
    # abl_path <library> <word>: "<lines> <N>..." of the lines PATH or SPLIT of both corpora
    abl_path() { cat "$WORK/res/x/abl_$1_0.err" "$WORK/res/x/abl_$1_0_e.err" 2> /dev/null | awk -v w="$2" '$1 == w { n += $2; $1 = $2 = ""; sub(/^ +/, " "); if ($0 != " ") o = o $0 } END { print n + 0 o }'; }
    r=$(abl_path kern PATH || true); r1=$(abl_path nkern PATH || true)
    r2=$(cat "$WORK"/res/x/abl_{model_0,model_0_e,plain_0}.err 2> /dev/null | sed -n 's/^PATH //p' | tr '\n' ' ' || true)
    w=$(real_sizes -2 "$WORK/res/x/abl_model_0.txt" "$WORK/res/x/abl_model_0_e.txt" | sizes_where 'N <= 256')
    st=0; { [ -n "$w" ] && [ "${r#* }" = "$w" ] && [ "$r" = "$r1" ] && [ "$r2" = '0 0 0 ' ]; } || st=1
    verdict AB.real_path "${r%% *}" "$st" "loop harness ab/ab_loops.c, FPCR = 0: lines whose inner transform wrote straight to the output, with their sizes N: the library under test ${r:-none}, its NDK build ${r1:-none} (expected every N <= 256 of the harness, forward and out of place); the model and the plain library: ${r2:-none}"
    # the split transform: the library under test calls it for every N with the inner transform that has that form, among
    # them the powers of two N >= 256, whose plan is as the library made it; the other libraries never. The results are the
    # same without it, so its loss shows here only
    r=$(abl_path kern SPLIT || true); r1=$(abl_path nkern SPLIT || true)
    r2=$(cat "$WORK"/res/x/abl_{model_0,model_0_e,plain_0}.err 2> /dev/null | sed -n 's/^SPLIT //p' | tr '\n' ' ' || true)
    w=$(real_sizes -2 "$WORK/res/x/abl_model_0.txt" "$WORK/res/x/abl_model_0_e.txt" | sizes_where 'N % 32 == 0')
    n=$(cat "$WORK/res/x/abl_kern_0.txt" "$WORK/res/x/abl_kern_0_e.txt" 2> /dev/null | grep -cE '^sp(_ip)? ' || true)
    st=0; { [ -n "$w" ] && [ "$r" = "$n $w" ] && [ "$r" = "$r1" ] && [ "$r2" = '0 0 0 ' ]; } || st=1
    verdict AB.real_split "${r%% *}" "$st" "loop harness ab/ab_loops.c, FPCR = 0: lines whose inner transform was ffts_static_transform_f_split_32f, with their sizes N: the library under test ${r:-none}, its NDK build ${r1:-none} (expected the $n lines sp and sp_ip, at every N of the harness that is a multiple of 32); the model and the plain library: ${r2:-none}"
    # abl_both <name>: the outputs abl_<name> and abl_<name>_e, the powers of two and the other even sizes
    abl_both() { cat "$WORK/res/x/abl_$1.txt" "$WORK/res/x/abl_$1_e.txt" 2> /dev/null || true; }
    # the controls of AB.model_exact and AB.real_exact (ABX_PLANTS): the transforms of one sign must differ, at every size
    # N but those named, and none of the other sign
    while IFS='|' read -r p s dt _; do
        f0=$WORK/res/abl_plain_dya.txt; f=$WORK/res/abl_c${p}_dya.txt
        pst=$(cat "$WORK/ab/c$p/prep" 2> /dev/null || echo missing); nr=$(cat "$WORK/ab/c$p/replaced" 2> /dev/null || echo -)
        st=0
        for l in "abl_c${p}_dya" "abl_c${p}_dya_e"; do ab_done "$WORK/res/x/$l.txt" ab_loops > /dev/null || st=1; done
        abl_both plain_dya > "$f0"; abl_both "c${p}_dya" > "$f"
        r=$(ab_cmp "$f0" "$f"); nd=$(sed -nE 's/^[0-9]+ lines: [0-9]+ identical, ([0-9]+) differing, 0 without.*/\1/p' <<< "$r")
        ns=$(awk '{ k = $1 " " $2 " " $3 " " $4 " " $5 " " $6 } $1 == "END" { next } NR == FNR { ref[k] = $0; all[$2] = 1; next }
            ref[k] != $0 { d[$3 " " $2] = 1; sg[$3] = 1 }
            END { for (x in sg) { printf "%s", x; for (n in all) if (!((x " " n) in d)) printf " %s", n; print "" } }' "$f0" "$f" 2> /dev/null | tr '\n' ';' || true)
        { [ "$pst" = ok ] && [ "${nd:-0}" -gt 0 ] && [ "$ns" = "$s;" ]; } || st=1
        verdict "AB.cplant_$p" "${nd:--}" "$st" "control of AB.model_exact and AB.real_exact: the model with one line wrong ($dt; $nr line of the patched src/ffts_real.c; preparation: $pst), on data without a rounding error: differs from the plain library in the transforms of one sign and at no size but those named (each sign that differs, with the sizes that do not: ${ns:-none}; expected $s;): $r"
    done <<< "$ABX_PLANTS"
    # the transposes against their definition, in base and in the library under test, both compilers: every output word,
    # the input and the bytes around both buffers
    st=0; n=0; d=""
    for l in base kern nbase nkern; do
        f=$WORK/res/x/abl_${l}_tr.txt
        ab_done "$f" ab_loops || st=1
        nl=$(grep -c ' chk=' "$f" 2> /dev/null || true); ng=$(grep -c ' bad=0 chk=-$' "$f" 2> /dev/null || true)
        nl=${nl:-0}; ng=${ng:-0}
        [ "$nl" -gt 0 ] && [ "$ng" = "$nl" ] || st=1
        n=$((n + ng)); d="$d, $l $ng of $nl"
    done
    verdict AB.loops_tr_self "$n" "$st" "loop harness ab/ab_loops.c, the transposes (w, h = 1...40 and 15 larger shapes, four placements of in and out): lines with every output word equal to its definition, the input and the bytes around both buffers unchanged and the FPCR kept${d}"
    # the transpose with row strides of its own, which only the library under test has, and its controls (TS_PLANTS)
    st=0; n=0; d=""
    for l in kern nkern; do
        f=$WORK/res/x/abl_${l}_trs.txt
        ab_done "$f" ab_loops || st=1
        nl=$(grep -c ' chk=' "$f" 2> /dev/null || true); ng=$(grep -c '^trs .* bad=0 chk=-$' "$f" 2> /dev/null || true)
        nl=${nl:-0}; ng=${ng:-0}
        [ "$nl" -gt 0 ] && [ "$ng" = "$nl" ] || st=1
        n=$((n + ng)); d="$d, $l $ng of $nl"
    done
    verdict AB.strides_self "$n" "$st" "loop harness ab/ab_loops.c, the transposes of the library under test with 0 to 9 words between the rows of the input and of the output (the same shapes and placements): lines with every output word equal to its definition, the input, the words between the output rows and the bytes around both buffers unchanged and the FPCR kept${d}"
    st=0; n=0; d=""
    while IFS='|' read -r p _; do
        f=$WORK/res/x/abl_cts_$p.txt
        pst=$(cat "$WORK/ab/cts_$p/prep" 2> /dev/null || echo missing)
        nl=$(grep -c '^tr .* bad=0 chk=-$' "$f" 2> /dev/null || true); nb=$(grep -c '^trs .* chk=[^-]' "$f" 2> /dev/null || true)
        nr=$(grep -c '^tr ' "$f" 2> /dev/null || true)
        if [ "$pst" = ok ] && ab_done "$f" ab_loops > /dev/null && [ "${nl:-0}" -gt 0 ] && [ "$nl" = "$nr" ] && [ "${nb:-0}" -gt 0 ]; then
            n=$((n + 1))
        else
            st=1
        fi
        d="$d; $p: preparation $pst, ${nb:-0} lines flagged, without strides $((${nr:-0} - ${nl:-0})) of ${nr:-0}"
    done <<< "$TS_PLANTS"
    verdict AB.cplant_strides "$n" "$st" "planted in the transpose: the length of the row in the place of one row stride (TS_PLANTS): the lines with strides are flagged, those without see nothing: $n of $(grep -c . <<< "$TS_PLANTS")${d}"
    # the self-test of the loop harness: each planted library on its part of the harness under FPCR = 0; the real loops
    # against the model's lines, which must differ for exactly the sizes N of ABL_PLANTS (ns; nq: differing lines without
    # a NaN, or with another number of -0 or NaN words), the transposes against base's lines and against their definition
    # (nb: lines with a check flag)
    while IFS='|' read -r p s q ws _; do
        f=$WORK/res/x/abl_c$p.txt
        pst=$(cat "$WORK/ab/c$p/prep" 2> /dev/null || echo missing); nr=$(cat "$WORK/ab/c$p/replaced" 2> /dev/null || echo -)
        case $ws in
            fault*) # the program must stop at the pinned line
                  case $p in
                      often) dt="the middle piece of a loop of two groups run once too often" ;;
                      *) dt="the middle piece of a loop of two groups not left out for one iteration" ;;
                  esac
                  st=0; e=$(cat "${f%.txt}.rc" 2> /dev/null || echo missing); r=$(sed -n 's/^ab_loops: //p' "${f%.txt}.err" 2> /dev/null | head -n 1)
                  { [ "$pst" = ok ] && [ "$e" = 139 ] && [ "$r" = "fault in ${ws#fault }" ]; } || st=1
                  verdict "AB.cplant_$p" 1 "$st" "planted in the real transforms: $dt ($nr edit(s) of src/ffts_real.c; preparation: $pst): the harness stops with exit $e, ${r:-no fault}, expected 139 and '$ws'"
                  continue ;;
        esac
        st=0; ab_done "$f" ab_loops > /dev/null || st=1
        [ "$pst" = ok ] || st=1
        case $q in
            tr) f0=$WORK/res/x/abl_base_tr.txt ;;
            *) ab_done "${f%.txt}_e.txt" ab_loops > /dev/null || st=1
               f=$WORK/res/abl_c$p.txt; abl_both "c$p" > "$f"
               a=0; [ "$q" != tab ] || a=tab
               f0=$WORK/res/abl_model_$a.txt; abl_both "model_$a" > "$f0"
               [ "$ws" = - ] || ws=$(real_sizes -2 "$f0" | sizes_where "$ws") ;;
        esac
        r=$(ab_cmp "$f0" "$f")
        read -r nl ni nd nm <<< "$(sed -nE 's/^([0-9]+) lines: ([0-9]+) identical, ([0-9]+) differing, ([0-9]+) without.*/\1 \2 \3 \4/p' <<< "$r")"
        nb=$(grep ' chk=' "$f" 2> /dev/null | grep -vc ' bad=0 chk=-$' || true)
        { [ -n "$nl" ] && [ "$nl" -gt 0 ] && [ "$nm" = 0 ]; } || st=1
        read -r nq ns <<< "$(awk '{ k = $1 " " $2 " " $3 " " $4 " " $5 " " $6 } $1 == "END" { next }
            NR == FNR { ref[k] = $0; z[k] = $8 " " $9; if (!($2 in all)) { all[$2] = 1; w[++c] = $2 } next }
            ref[k] != $0 { s[$2] = 1; if ($9 == "nan=0" || z[k] != $8 " " $9) q++ }
            END { printf "%d", q; for (i = 1; i <= c; i++) if (w[i] in s) printf " %s", w[i]; print "" }' "$f0" "$f" 2> /dev/null || true)"
        tx=differs
        case $p in
            null | tr_null) # the unchanged source, compiled by the gate, must give cand's object
                  if cmp -s <(aarch64-linux-gnu-objdump -dr -j .text "$WORK/b/lut/CMakeFiles/ffts_static.dir/src/$s.o" 2>&1 | grep -v 'file format') \
                            <(aarch64-linux-gnu-objdump -dr -j .text "$WORK/ab/c$p/$s.o" 2>&1 | grep -v 'file format'); then tx=equal; fi ;;
        esac
        case $p in
            null) { [ "${nd:-1}" = 0 ] && [ "$tx" = equal ]; } || st=1
                  verdict AB.cplant_null "${nl:--}" "$st" "self-test control of the loop harness: the libffts.a of the library under test with ffts_real.c.o compiled again from an unchanged copy of src/ffts_real.c with the flags of its ffts_static target (preparation: $pst; its .text $tx to the library's), the real loops under FPCR = 0: equal to the C model, line by line: $r" ;;
            round | unfused | sign | group | reverse | ext | carry | carry0 | prestep | seldom | post | ahead | early | path | cstep | \
            group4 | group2 | group1 | single | pairs | last | next | tindex | block4 | nan | factors | split | conj | angle | middle | nomiddle | oddmiddle | copy | first | overlap | edge)
                  { [ -n "$nd" ] && [ "$nd" -gt 0 ] && [ -n "$ws" ] && [ "$ns" = "$ws" ]; } || st=1
                  dx=""
                  case $p in
                      round) dt="the wrong product of one sum rounded and the other one fused (the first one of two groups, forward)" ;;
                      unfused | single)
                           dt="one fused product rounded before it is subtracted (the first one of two groups, split input)"
                           [ "$p" = unfused ] || dt="the single pair in C without a fused operation"
                           # S2.neon_fused must see it as well
                           a=$(fused_in "$WORK/ab/c$p/libffts.a")
                           case " $a " in *" ffts_real.c.o:$FUSED_REAL "*) st=1 ;; *" ffts_real.c.o:"*) ;; *) st=1 ;; esac
                           dx="; the count of S2.neon_fused on it: $a (pinned ffts_real.c.o:$FUSED_REAL)" ;;
                      sign) dt="one fmls in the place of an fmla (the second one of two groups, inverse)" ;;
                      group) dt="an operand of the second one of two groups taken from the first one (forward)" ;;
                      reverse) dt="two lanes exchanged in the vector for tbl that turns four lanes around" ;;
                      ext) dt="the real parts of the mirrored elements taken from the two blocks of split input one element too late" ;;
                      prestep) dt="no step of the input pointers after the first piece of a loop of two groups" ;;
                      seldom) dt="the middle piece of a loop of two groups run once too seldom" ;;
                      post) dt="a register changed between the first part of the last iteration and its second part" ;;
                      ahead) dt="a store to the place of the next output before the element there is loaded, where output and input are one buffer" ;;
                      carry) dt="the next block of split input not updated after an iteration" ;;
                      carry0) dt="the wrong next block of split input in the first iteration" ;;
                      early) dt="the output M/2 of the loop for split input written before the loop, over an input where output and input are one buffer" ;;
                      path) dt="the split transform called whatever the inner transform is, which the harness flags" ;;
                      cstep) dt="one of the two pointers of c not stepped in a loop of two groups (one iteration stays right)" ;;
                      group4) dt="the group of four lanes without the exchange of the halves of the mirrored elements" ;;
                      group2) dt="the group of two lanes with that exchange" ;;
                      group1) dt="the single pair with re and im exchanged in its loads" ;;
                      pairs) dt="M/2 pairs in the place of (M + 1)/2, M = N/2" ;;
                      last) dt="the single pair left out" ;;
                      next) dt="the pairs after the group of four taken from two places too early" ;;
                      tindex) dt="the table of every group but the first read at half of its place" ;;
                      block4) dt="the scalar code, which only N = 4 runs, with a product added instead of subtracted" ;;
                      split) dt="the table split for the group of four too, which reads it interleaved" ;;
                      conj) dt="the sign of the sine in the table of a size that is no power of two" ;;
                      angle) dt="the angles of N + 2 in the same table" ;;
                      middle) dt="the output M/2 of the forward transform not conjugated" ;;
                      nomiddle) dt="the output M/2 not written" ;;
                      oddmiddle) dt="the output M/2 written for an odd M, over an input of the last pair where the loop runs in place" ;;
                      copy) dt="the copy of the upper half of the forward output two floats short" ;;
                      first) dt="that copy begun one float too late for an odd M" ;;
                      overlap) dt="the forward transform straight to the output although the buffers overlap" ;;
                      edge) dt="the forward transform straight to an output that begins at the last word of the input" ;;
                      nan) dt="the factors of one fmls swapped, so that it negates the table value: only the sign of a NaN can differ"
                           [ "${nq:-1}" = 0 ] || st=1
                           dx="; differing lines without a NaN or with another number of -0 or NaN words: ${nq:-?}" ;;
                      factors) dt="the factors of one fmla swapped: only which of two NaNs comes out can differ"
                           [ "${nq:-1}" = 0 ] || st=1
                           dx="; differing lines with another number of -0 or NaN words: ${nq:-?}" ;;
                  esac
                  case $q in tab) md="0, NaNs in the plan's tables" ;; *) md=0 ;; esac
                  verdict "AB.cplant_$p" "${nd:--}" "$st" "planted in the real transforms: $dt ($nr edit(s) of src/ffts_real.c; preparation: $pst), under FPCR = $md: differs from the C model for N = ${ns:-none}, expected N = ${ws:-?} and no other: $r$dx" ;;
            tr_null) { [ "${nd:-1}" = 0 ] && [ "$nb" = 0 ] && [ "$tx" = equal ]; } || st=1
                  verdict AB.cplant_tr_null "${nl:--}" "$st" "self-test control of the loop harness: the libffts.a of the library under test with ffts_transpose.c.o compiled again from an unchanged copy of src/ffts_transpose.c with the flags of its ffts_static target (preparation: $pst; its .text $tx to the library's), the transposes: equal to base, line by line, and $nb lines with a check flag: $r" ;;
            tr_col) { [ -n "$nd" ] && [ "$nd" -gt 0 ] && [ "$nb" -gt 0 ]; } || st=1
                  verdict AB.cplant_tr_col "${nd:--}" "$st" "planted: the transposes' last h mod 8 rows without the last column of an odd w ($nr line of src/ffts_transpose.c replaced; no transform shape of the corpus reaches it; preparation: $pst): $nb lines fail the definition check; differs from base: $r" ;;
            tr_zip) { [ -n "$nd" ] && [ "$nd" -gt 0 ] && [ "$nb" -gt 0 ]; } || st=1
                  verdict AB.cplant_tr_zip "${nd:--}" "$st" "planted: one stp of the transposes' 8 x 2 block stores a zip2 result in the place of a zip1 result ($nr line of src/ffts_transpose.c replaced; preparation: $pst): $nb lines fail the definition check; differs from base: $r" ;;
            *)    st=1; verdict "AB.cplant_$p" - "$st" "a plant of ABL_PLANTS without an evaluation" ;;
        esac
    done <<< "$ABL_PLANTS"
    info "AB evaluation: $(since "$t")"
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
    # what is gone stays gone: the options, the names of the removed code, and files under src/ that nothing uses
    st=0; r=$(options_ok "$WORK/src/b") || st=1
    verdict R.options "${r%% *}" "$st" "the options of the library are the ${r%% *} of OPTIONS, in CMakeLists.txt and in README.md, and no name of the removed code is left in CMakeLists.txt, src/, include/ and java/: ${r#* }"
    (cd "$WORK/src/b" && find src ! -type d | sort) > "$WORK/log/r_src.txt"
    src_used "$WORK/src/b" "$R64:aarch64-linux-gnu-gcc" ra32:arm-linux-gnueabihf-gcc ra32g:arm-linux-gnueabihf-gcc x86b:gcc > "$WORK/log/r_src_used.txt"
    n=$(wc -l < "$WORK/log/r_src.txt"); r=$(src_unused "$WORK/log/r_src.txt" "$WORK/log/r_src_used.txt")
    st=0; { [ "$n" -gt 0 ] && [ -z "$r" ]; } || st=1
    verdict R.src "$n" "$st" "each of the $n files under src/ is compiled or included by the default builds for AArch64, ARM32 and x86-64 or by ARM32 config A: not used: ${r:-none}"
    st=0; r=$(imports_ok "$WORK"/b/{ra32,ra32g,x86b}/libffts.a) || st=1
    verdict R.imports "${r%% *}" "$st" "no run-time code: libffts.a of ARM32 config A, ARM32 generic C and x86-64 import no function that maps, protects or flushes code memory (EXEC_RE): ${r%% *} of 3; others: ${r#* }"
    # the twiddle-table layout of the 6 preprocessor configurations (lib.sh LAYOUT_CFG): the FFTS_LUT_LAYOUT_* macro of
    # the work tree's src/ffts_internal.h and the layout its three sites in src/ffts.c select equal the pinned layout,
    # and the sites of b22d839 select the pinned upstream one: unchanged except AArch64 with HAVE_NEON, which gets A,
    # and generic C on ARM32, which gets B
    st=0; r=$(layout_table "$WORK/src/b" "$WORK/src/p") || st=$?
    printf '%s\n' "$r" > "$WORK/log/r_layout.txt"
    printf '%s\n' "$r" | indent
    n=$(grep -c . <<< "$r" || true)
    lsq() { sed -nE "s/$1/\\1/p" <<< "$r" | tr '\n' ' ' | sed 's/ $//'; }
    verdict R.layout "$n" "$st" "twiddle-table layout of the $n preprocessor configurations (ARM32 NEON, none; AArch64 NEON, none; x86-64 SSE, none): macro $(lsq '.*: macro ([^,]*),.*'), ffts.c sites $(lsq '.*, ffts\.c sites ([^ ]*) .*'); b22d839 sites $(lsq '.*; b22d839 sites ([^;]*);.*'); $st configuration(s) off their pins"
    hash_file ra32 $KIND_NOR2D; hash_file x86p $KIND_OOPC $KIND_R1; hash_file x86b $KIND_OOPC $KIND_R1
    st=0; probs=$( { runs_done ra32 $KIND_NOR2D; runs_done x86p $KIND_OOPC $KIND_R1; runs_done x86b $KIND_OOP; } ) || st=1
    [ -z "$probs" ] || printf '%s\n' "$probs"
    gate_cmp R.a32 "ARM32 config A of the work tree == a32 (b22d839), every kind but real 2-D" "$WORK/ref/a32.txt" "$WORK/res/ra32.txt" $KIND_NOR2D
    # a32_run <id> <description> <reference file> <test> <kind or ref=test...>: gate_cmp of the runs res/<test>.<kind>
    # of an ARM32 build; if one of them did not complete, nothing is left to compare and the criterion fails
    a32_run() {
        local id=$1 d=$2 a=$3 b=$4
        shift 4
        hash_file "$b" "${@##*=}"
        runs_done "$b" "${@##*=}" || : > "$WORK/res/$b.txt"
        gate_cmp "$id" "$d" "$a" "$WORK/res/$b.txt" "$@"
    }
    # the real transforms of ARM32: config A with the C real loops has the references a32n and e3. With its inline
    # assembly, which sums a real 1-D transform in another order, R.plans compares real 2-D with a DFT, and the
    # unshifted runs are the reference of those with shifted buffers
    a32_run R.a32n "ARM32 config A of the work tree with the C real loops ($EDIT_A32R of 5 conditions of src/ffts_real.c changed, four of them as in a32n), real 1-D == a32n (b22d839)" "$WORK/ref/a32n.txt" ra32n $KIND_R1
    a32_run R.r2d "the same build, real 2-D == e3 (AArch64 generic C of b22d839; ARM32 stops there with an alignment fault)" "$WORK/ref/e3.txt" ra32n $KIND_R2
    # generic C on ARM32, which reads the twiddle table in layout B
    a32_run R.a32g "ARM32 generic C of the work tree (the default configure, the toolchain file alone), complex kinds, in place too == a32" \
        "$WORK/ref/a32.txt" ra32g $KIND_OOPC $IPKINDC
    a32_run R.a32g_r1d "the same build, real 1-D == a32n" "$WORK/ref/a32n.txt" ra32g $KIND_R1
    a32_run R.a32g_r2d "the same build, real 2-D == e3" "$WORK/ref/e3.txt" ra32g $KIND_R2
    cat "$WORK/ref/a32.txt" "$WORK/res/ra32.r2d.txt" "$WORK/res/ra32.r2d_even.txt" > "$WORK/res/a32_oop.txt" 2> /dev/null || true
    for o in 4 8; do
        # shellcheck disable=SC2086
        a32_run R.a32_off$o "ARM32 config A of the work tree with the buffers $o bytes after a 64-byte boundary == a32, real 2-D == its unshifted runs ($OFFK)" \
            "$WORK/res/a32_oop.txt" ra32_o$o $OFFK
    done
    st=0; r=$(tr_ok ra32 ra32g) || st=1
    verdict R.a32_transpose "${r%% *}" "$st" "ab/ab_loops.c tr on ARM32 config A and generic C of the work tree: transposes w, h = 1...40 and 15 larger shapes, buffers next to a PROT_NONE page, 0, 4, 8 and 12 bytes after it or flush before it, equal to their definition: ${r#* }"
    gate_cmp R.x86 "x86-64 default configure of the work tree, the SSE code == b22d839's (+ the double_t fix), its run-time code, every kind but real 2-D and the unsupported c1d_ip" "$WORK/res/x86p.txt" "$WORK/res/x86b.txt" $KIND_OOPC $KIND_R1
    hash_file x86b $KIND_OOP; hash_file x86c $KIND_OOP
    gate_cmp R.x86_clang "the same configure with clang == with GCC, every kind out of place" "$WORK/res/x86b.txt" "$WORK/res/x86c.txt" $KIND_OOP
    st=0; n=0; d=""
    for b in x86c x86cd x86d x86o; do
        l=$WORK/b/$b/libffts.a; [ $b = x86o ] && l=$WORK/b/$b/libffts.so
        e=0; built $b || e=1; a=-; c=-
        if [ $e = 0 ]; then
            a=0; "$WORK/b/$b/ffts_test" 1024 -1 > "$WORK/log/$b.test" 2>&1 || a=$?
            c=0; { g++ -std=c++11 -Wall -Wextra -Werror -I"$WORK/src/b/include" "$HERE/e2e/user.cpp" "$l" -lm -Wl,-rpath,"$WORK/b/$b" -o "$WORK/h/user_$b" &&
                   "$WORK/h/user_$b"; } > "$WORK/log/$b.user" 2>&1 || c=$?
        fi
        if [ "$e$a$c" = 000 ]; then n=$((n + 1)); else st=1; fi
        d="$d; $b: build $e, ffts_test $a, C++ $c"
    done
    verdict R.builds "$n" "$st" "x86-64 Linux with clang in Release (x86c) and Debug (x86cd), with GCC in Debug (x86d) and without the static library (x86o): each builds, runs ffts_test and links with a C++ program (e2e/user.cpp)${d}"
    st=0; r=$(c2d_eval ra32 ra32g x86b) || st=1
    verdict R.c2d "${r%% *}" "$st" "e2e/c2d_dft.c on ARM32 config A, ARM32 generic C and x86-64: complex 2-D transforms of the shapes 2...24 x 2...24 equal to a DFT: ${r#* }"
    st=0; r=$(alloc_eval ra32 ra32g x86b) || st=1
    verdict R.alloc "${r%% *}" "$st" "e2e/alloc_fail.c on ARM32 config A, ARM32 generic C and x86-64: constructor calls with every allocation failing in turn: ${r#* }"
    st=0; r=$(nd_eval ra32 ra32g x86b) || st=1
    verdict R.mixed_bufs "${r%% *}" "$st" "the 1-D part of e2e/nd_bufs.c, the sizes 2^a 3^b 5^c, on ARM32 config A, ARM32 generic C and x86-64: cases without a flag: ${r#* }"
    st=0; r=$(bufs_eval ra32 ra32g x86b) || st=1
    verdict R.even_bufs "${r%% *}" "$st" "e2e/real_bufs.c even, as S6.even_bufs, on ARM32 config A, ARM32 generic C and x86-64: cases without a flag: ${r#* }"
    st=0; r=$(plans_eval ra32 ra32g x86b) || st=1
    verdict R.plans "${r%% *}" "$st" "e2e/plan_args.c on the ARM32 config A, ARM32 generic C and x86-64 builds of the work tree: calls with the right answer: ${r#* }"
    # the default of ENABLE_NEON outside AArch64 Linux and Android stays OFF, as in b22d839: the default builds of the
    # work tree for ARM32 (the toolchain file alone) and x86-64, and its AArch64 configures as an Apple and as a Windows
    # target, where the AArch64 probe is true and only the exclusions keep the default OFF
    st=0; n=0; d=""
    for p in ra32g:0 x86b:0 ra64mac:1 ra64win:1; do
        b=${p%%:*}; w=${p#*:}
        c=$(cat "$WORK/log/$b.cfgrc" "$WORK/log/$b.rc" 2> /dev/null | head -n 1 || true)
        a=$(sed -n 's/^FFTS_TARGET_AARCH64:INTERNAL=//p' "$WORK/b/$b/CMakeCache.txt" 2> /dev/null || true)
        if r=$(neon_off "$b") && [ "$c" = 0 ] && [ "${a:-0}" = "$w" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $b: configure exit ${c:-missing}, AArch64 probe ${a:-0}, $r"
    done
    verdict R.default_off "$n" "$st" "the default configures of the work tree outside AArch64 Linux and Android leave ENABLE_NEON OFF (CMakeCache.txt) and HAVE_NEON undefined (flags.make), as b22d839 did: ARM32 (ra32g, the toolchain file alone), x86-64 (x86b), and AArch64 as an Apple (ra64mac) and as a Windows target (ra64win; configure only, the GNU cross compiler)${d}"
    st=0; n=0; d=""
    for p in n32d:ON:1 n32o:OFF:0; do
        IFS=: read -r b w k <<< "$p"
        c=$(cat "$WORK/log/$b.cfgrc" 2> /dev/null || echo missing); a=$(sed -n 's/^ENABLE_NEON:BOOL=//p' "$WORK/b/$b/CMakeCache.txt" 2> /dev/null || true)
        h=$(grep -c -- '-DHAVE_NEON' "$WORK/b/$b/CMakeFiles/ffts_static.dir/flags.make" 2> /dev/null || true); [ "${h:-0}" = 0 ] || h=1
        if [ "$c$a$h" = "0$w$k" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $b: configure exit $c, ENABLE_NEON ${a:-missing}, HAVE_NEON ${h:-0}"
    done
    verdict R.native32 "$n" "$st" "the configure on a 32-bit ARM machine with NEON, emulated: NEON by default, also when it is repeated (n32d), and off with -DENABLE_NEON=OFF (n32o)${d}"
    # .text of the ARM32 config A objects: only those of A32_TEXT differ or exist in one tree; the assembly objects by
    # instruction
    read -r n dl <<< "$(text_diff arm-linux-gnueabihf-objdump "$WORK/b/a32" "$WORK/b/ra32")"
    r=""; for b in a32 ra32; do for f in neon.s neon_static.s neon32_static.S; do if [ -f "$WORK/b/$b/$A32_OBJ/$f.o" ]; then r="$r $b:$f"; fi; done; done
    st=0; { [ "$n" -gt 0 ] && [ "$dl" = "$A32_TEXT" ] && [ "$r" = " a32:neon.s a32:neon_static.s ra32:neon32_static.S" ]; } || st=1
    verdict R.a32_text "$n" "$st" "ARM32 config A, .text (with relocations) of the $n objects of libffts.a and ffts_test, work tree against b22d839: differing or in one tree only ${dl//,/ }; allowed: exactly the six that inline ffts_aligned_malloc, ffts_transpose.c, the new ffts_mixed.c, and neon32_static.S (work tree) for neon.s and neon_static.s (b22d839) (${A32_TEXT//,/ })"
    st=0; r=$(a32_kern_ok "$WORK/b/ra32/$A32_OBJ/neon32_static.S.o" "$WORK/b/a32/$A32_OBJ/neon_static.s.o" "$WORK/b/a32/$A32_OBJ/neon.s.o") || st=1
    verdict R.a32_kernels "${r%% *}" "$st" "src/neon32_static.S in ARM32 config A: the ten kernels and neon_transpose8 are hidden functions in ARM state with the instructions of b22d839's objects and without their alignment hints: ${r#* }"
    # the plan-layout asserts of ffts_static.c in the ARM32 config A build of the work tree, which defines HAVE_NEON: its
    # compile of ffts_static.c, preprocessed, holds them
    f32=$(static_flags "$WORK/b/ra32")
    nd=$(grep -oE -- '-DHAVE_NEON( |$)' <<< "$f32" | wc -l)
    # shellcheck disable=SC2086
    read -r na nm <<< "$(plan_asserts arm-linux-gnueabihf-gcc $f32 "$WORK/src/b/src/ffts_static.c")"
    no=$(find "$WORK/b/ra32" -name 'ffts_static.c.o' 2> /dev/null | wc -l)
    rc=$(cat "$WORK/log/ra32.rc" 2> /dev/null || echo missing)
    check R.asserts "$na" "ARM32 config A of the work tree (exit $rc, $no ffts_static.c object, $nd -DHAVE_NEON): its ffts_static.c compile holds $na _Static_assert with $nm distinct plan-layout messages (the 7 plan offsets, pointer-sized ptrdiff_t)" \
        bash -c "[ '$rc' = 0 ] && [ '$no' = 1 ] && [ '$nd' = 1 ] && [ '$na' = 8 ] && [ '$nm' = 8 ]"
    # fused multiply-add counts, b22d839 against the work tree, for every pair of R builds; those of ffts_mixed.c.o, which
    # b22d839 does not have, are counted apart: none in the default builds, any number where the compiler may fuse
    fx() { fused_count objdump '^vfn?m(add|sub)' "$1"; }
    fa() { fused_count arm-linux-gnueabihf-objdump '^vfn?m[as]\.' "$1"; }
    pairs="a32:ra32:fa:ARM32-config-A x86p:x86b:fx:x86-64-default"
    if [ "$FULL" = 1 ]; then pairs="$pairs a32v4p:ra32v4:fa:ARM32-neon-vfpv4 x86hp:x86hb:fx:x86-64-haswell"; fi
    st=0; np=0; d=""
    for p in $pairs; do
        IFS=: read -r pa pb fn nm <<< "$p"
        ca=$($fn "$WORK/b/$pa/libffts.a") || ca=-; cb=$($fn "$WORK/b/$pb/libffts.a") || cb=-
        cm=$($fn "$WORK/b/$pb/CMakeFiles/ffts_static.dir/src/ffts_mixed.c.o") || cm=-
        np=$((np + 1)); d="$d, ${nm//-/ } $ca/$cb, $cm of them in ffts_mixed.c.o"
        { [ "$ca" != - ] && [ "$cb" != - ] && [ "$cm" != - ] && [ "$ca" = $((cb - cm)) ]; } || st=1
        case $pb in ra32 | x86b) [ "$cm" = 0 ] || st=1 ;; esac
    done
    verdict R.fused "$np" "$st" "fused multiply-add instructions (x86 vfmadd/vfmsub/vfnmadd/vfnmsub, ARM32 vfma/vfms/vfnma/vfnms) in libffts.a, b22d839/work tree, equal but for those of ffts_mixed.c.o, which has none in the default builds${d}"
    if [ "$FULL" = 1 ]; then
        k="$KIND_OLDC r1d c1d_ip"
        hash_file a32v4p $k; hash_file ra32v4 $k; hash_file x86hp $k; hash_file x86hb $k
        probs=$( { runs_done a32v4p $k; runs_done ra32v4 $k; runs_done x86hp $k; runs_done x86hb $k; } ) || true
        [ -z "$probs" ] || printf '%s\n' "$probs"
        gate_cmp R.a32_vfpv4 "ARM32 -mfpu=neon-vfpv4 (config A otherwise) of the work tree == b22d839 built the same way, every kind but real 2-D and the sizes 2^a 3^b 5^c" "$WORK/res/a32v4p.txt" "$WORK/res/ra32v4.txt" $k
        gate_cmp R.x86_haswell "x86-64 -march=haswell of the work tree == b22d839 built the same way with its static code, every kind but real 2-D and the sizes 2^a 3^b 5^c" "$WORK/res/x86hp.txt" "$WORK/res/x86hb.txt" $k
        # the passes of 3 and 5 and the real transforms of the other even sizes have no counterpart: the numeric error bound
        st=0; n=0; d=""
        for b in ra32v4 x86hb; do
            runs_done $b $KIND_NEW || st=1
            hash_file $b $KIND_NEW
            r=$(cmph --bound "$WORK/res/$b.txt" $KIND_NEW 2>&1) || st=1
            n=$((n + $(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r"))); d="$d; $b: $r"
        done
        verdict R.mixed_bound "$n" "$st" "the sizes 2^a 3^b 5^c and the real transforms of even sizes that are no power of two of the same two builds, where the compiler may fuse: numeric error bound as in S6.bound${d}"
    fi
    info "R evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on J; then
    echo "== J Java: the class nz.ac.waikato.ffts.FFTS and libffts_jni.so"
    t=$(date +%s)
    J=$WORK/j; mkdir -p "$J/classes"
    JSRC=$WORK/src/b/java
    # the defects of the controls: <name>|<file under java/>|<line>|<replacement>, exact lines that occur once
    # offset: the output offset is ignored; lost: a copy buffer of a plan is never freed; overlap: only equal addresses are
    # refused; limit: every size above 2^27 that is not a power of two is refused; limit4: every one that is not a multiple
    # of 4 (!! stands for two bars)
    J_PLANTS='offset|jni/ffts_jni.c|            (*env)->SetFloatArrayRegion(env, dst, doff, (jsize) p->out_floats, p->out);|            (*env)->SetFloatArrayRegion(env, dst, 0, (jsize) p->out_floats, p->out);
lost|jni/ffts_jni.c|    free(p->in);|
overlap|jni/ffts_jni.c|        if (a < b + out_bytes && b < a + in_bytes) {|        if (a == b) {
limit|jni/ffts_jni.c|    if (n > MAX_SIZE) {|    if (n > MAX_SIZE !! (n & (n - 1))) {
limit4|jni/ffts_jni.c|    if (n > MAX_SIZE) {|    if (n > MAX_SIZE !! n % 4) {'
    PLANT_J=
    while IFS='|' read -r p f a b; do
        cp -a "$WORK/src/b" "$WORK/src/j_$p"
        PLANT_J=$PLANT_J$(LC_ALL=C layout_mutate "$JSRC/$f" "$WORK/src/j_$p/java/$f" "${a//!!/||}" "${b//!!/||}")
    done <<< "$J_PLANTS"
    jni_build() { JAVA_HOME=$JDK build "$1" "$2" -DENABLE_JNI=ON -DENABLE_SHARED=OFF "${@:3}"; }
    J_ABIS="arm64-v8a armeabi-v7a x86_64"
    # a project that takes the library with add_subdirectory, as an application does: a shared library that calls it
    mkdir -p "$J/parent"
    printf '%s\n' 'cmake_minimum_required(VERSION 3.22)' 'project(parent C)' 'set(ENABLE_JNI ON)' "add_subdirectory(\"$WORK/src/b\" ffteast)" \
        'add_library(parent SHARED parent.c)' 'target_link_libraries(parent PRIVATE ffts_static)' > "$J/parent/CMakeLists.txt"
    printf '%s\n' '#include <ffts.h>' 'int parent(void) { ffts_plan_t *p = ffts_init_1d(1024, FFTS_FORWARD); ffts_free(p); return p != 0; }' > "$J/parent/parent.c"
    JAVA_HOME=$JDK build sub_host "$J/parent" &
    for a in $J_ABIS; do
        build "sub_$a" "$J/parent" -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$a" -DANDROID_PLATFORM=android-21 &
    done
    jni_build jni "$WORK/src/b" &
    for a in $J_ABIS; do
        jni_build "jni_$a" "$WORK/src/b" -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$a" -DANDROID_PLATFORM=android-21 &
    done
    while IFS='|' read -r p _; do jni_build "jni_$p" "$WORK/src/j_$p" & done <<< "$J_PLANTS"
    wait
    # the names that the native methods of the class must have: private static native <type> <name>(<parameters>)
    printf '%s\n' complex_11d complex_1nd execute__JJLjava_nio_FloatBuffer_2ILjava_nio_FloatBuffer_2I execute__JJ_3FI_3FI free \
        real_11d real_1nd | sed 's/^/Java_nz_ac_waikato_ffts_FFTS_/' > "$J/methods.txt"
    st=0; built jni || st=1
    dynsym_funcs "$WORK/b/jni/libffts_jni.so" > "$J/dyn.txt"; n=$(wc -l < "$J/dyn.txt")
    cmp -s "$J/methods.txt" "$J/dyn.txt" || st=1
    w=$(grep -c 'java/jni/.*warning:' "$WORK/log/jni.build" 2> /dev/null || true); [ "$w" = 0 ] || st=1
    verdict J.build "$n" "$st" "libffts_jni.so for x86-64 Linux exports exactly the native methods of the class ($n functions); $w warning(s) in java/jni"
    st=0
    # the sources are ASCII: a JDK before version 18 reads them in the encoding of the locale
    "$JDK/bin/javac" --release 8 -encoding US-ASCII -Xlint:all,-options -Werror -d "$J/classes" "$JSRC/src/nz/ac/waikato/ffts/FFTS.java" "$JSRC/test/FFTSTest.java" > "$J/javac.txt" 2>&1 || st=1
    n=$(find "$J/classes" -name FFTS.class | wc -l)
    verdict J.javac "$n" "$st" "the class and its test compile for Java 8 without a warning: $(grep -c . "$J/javac.txt" || true) line(s) from $("$JDK/bin/javac" -version 2>&1)"
    [ $st = 0 ] || head -n 20 "$J/javac.txt" | indent
    # jtest <name> <library directory> [faults]: the contract test; output in $J/<name>.txt, status in $J/<name>.rc
    jtest() {
        local e=0
        timeout "$JOB_TIMEOUT" "$JDK/bin/java" -Xcheck:jni -Djava.library.path="$2" -cp "$J/classes" FFTSTest "${@:3}" > "$J/$1.txt" 2>&1 || e=$?
        echo "$e" > "$J/$1.rc"
    }
    # the library with the allocation hooks: java/jni of a source copy, java/test/alloc_hooks.c and the static library
    jhooks() {
        mkdir -p "$J/$1"
        gcc -O2 -fPIC -shared -I"$2/include" -I"$JDK/include" -I"$JDK/include/linux" "$2/java/jni/ffts_jni.c" "$JSRC/test/alloc_hooks.c" \
            "$WORK/b/jni/libffts.a" -lm -lpthread "$ALLOC_WRAP" -o "$J/$1/libffts_jni.so" > "$WORK/log/link.j_$1" 2>&1 || true
    }
    jhooks fault "$WORK/src/b"; jhooks fault_lost "$WORK/src/j_lost"; jhooks fault_limit "$WORK/src/j_limit"
    jhooks fault_limit4 "$WORK/src/j_limit4"
    jtest contract "$WORK/b/jni" & jtest faults "$J/fault" faults & jtest offset "$WORK/b/jni_offset" &
    jtest overlap "$WORK/b/jni_overlap" & jtest lost "$J/fault_lost" faults & jtest limit "$J/fault_limit" faults &
    jtest limit4 "$J/fault_limit4" faults & wait
    for r in contract:J.contract:"-Xcheck:jni, results, exceptions, offsets, buffers, threads" faults:J.faults:"the same and every allocation failing in turn"; do
        IFS=: read -r p id d <<< "$r"
        e=$(tail -n 1 "$J/$p.txt" 2> /dev/null); n=$(sed -nE 's/^END FFTSTest checks=([0-9]+)$/\1/p' <<< "$e"); st=0
        { [ "$(cat "$J/$p.rc")" = 0 ] && [ -n "$n" ] && ! grep -qiE 'warning|exception|fatal' "$J/$p.txt"; } || st=1
        verdict "$id" "${n:--}" "$st" "java/test/FFTSTest.java on $("$JDK/bin/java" -version 2>&1 | head -n 1) ($d): exit $(cat "$J/$p.rc"), $e"
    done
    st=0; n=0; d=""
    for a in $J_ABIS; do
        l=$WORK/b/jni_$a/libffts_jni.so; ok=1; built "jni_$a" || ok=0
        dynsym_funcs "$l" > "$J/dyn.$a.txt"; cmp -s "$J/methods.txt" "$J/dyn.$a.txt" || ok=0
        need=$(readelf -dW "$l" 2> /dev/null | sed -nE 's/.*\(NEEDED\).*\[(.*)\]/\1/p' | sort | tr '\n' ' ')
        case $need in "libc.so libdl.so libm.so ") ;; *) ok=0 ;; esac
        al=$(readelf -lW "$l" 2> /dev/null | awk '$1 == "LOAD" { print $NF }' | sort -u | tr '\n' ' ')
        [ "$al" = "0x4000 " ] || ok=0
        if readelf -dW "$l" 2> /dev/null | grep -q TEXTREL; then ok=0; fi
        imports_ok "$l" > /dev/null || ok=0
        w=$(grep -c 'java/jni/.*warning:' "$WORK/log/jni_$a.build" 2> /dev/null || true); [ "$w" = 0 ] || ok=0
        if [ $ok = 1 ]; then n=$((n + 1)); else st=1; fi
        d="$d; $a: $(wc -l < "$J/dyn.$a.txt") methods, needs $need, segments aligned to $al"
    done
    verdict J.android "$n" "$st" "libffts_jni.so of the Android ABIs at API 21: the same methods and nothing else, no text relocation, no run-time code, no warning in java/jni${d}"
    st=0; n=0; d=""
    for a in host $J_ABIS; do
        ok=1; built "sub_$a" || ok=0
        dynsym_funcs "$WORK/b/sub_$a/ffteast/libffts_jni.so" | cmp -s "$J/methods.txt" - || ok=0
        dynsym_funcs "$WORK/b/sub_$a/libparent.so" | grep -qx parent || ok=0
        [ ! -e "$WORK/b/sub_$a/ffteast/ffts_test" ] || ok=0
        if [ $ok = 1 ]; then n=$((n + 1)); else st=1; fi
        d="$d; $a: exit $(cat "$WORK/log/sub_$a.rc" 2> /dev/null)"
    done
    verdict J.subproject "$n" "$st" "a project with add_subdirectory and no other setting than ENABLE_JNI builds libffts_jni.so and a library that links with ffts_static, and not the test program${d}"
    st=0; n=0; d=""
    [ "$PLANT_J" = 11111 ] || { st=1; d="; replaced lines $PLANT_J, not 11111"; }
    for r in "offset:offsets: element" "overlap:overlap: null, not IllegalArgumentException" "lost:a block left" "limit:3 * 2^26: java.lang.IllegalArgumentException" \
             "limit4:5^12: java.lang.IllegalArgumentException"; do
        p=${r%%:*}; r=${r#*:}
        if [ "$(cat "$J/$p.rc")" = 1 ] && grep -qF "AssertionError: $r" "$J/$p.txt"; then n=$((n + 1)); else st=1; fi
        d="$d; $p: exit $(cat "$J/$p.rc"), $(grep -m 1 AssertionError "$J/$p.txt" | cut -c1-120 || true)"
    done
    verdict J.control "$n" "$st" "the test on five libraries with one planted defect each (J_PLANTS) fails where it must${d}"
    info "J evaluation: $(since "$t")"
fi

# ==============================================================================================================
if on S8; then
    echo "== S8 negative controls (each planted defect must turn its check red)"
    s8_start=$(date +%s)
    # the plan offsets of the e/o kernel scan (S2 writes them; written here when S2 did not run)
    [ -f "$WORK/s2/plan_offsets.txt" ] || plan_offsets aarch64-linux-gnu-gcc "$WORK/src/b/src" > "$WORK/s2/plan_offsets.txt"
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
    done_st=""; for s in H S0 S1 S2 S3 S4 S5 S6 S7 AB R; do if on "$s"; then done_st="$done_st $s"; fi; done; done_st=${done_st# }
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
    # the constructor checks against libraries without them: b22d839 accepts ranks it computes wrongly, and the library
    # under test without its condition accepts odd sizes, and those only (the last size of the line is odd)
    st=0; n=0; d=""
    for c in e3: odd:'[13579] -?1 '; do
        f=$WORK/res/x/plans_${c%%:*}.txt
        ab_done "$f" plan_args || st=1
        a=$(grep -c ' chk=X$' "$f" 2> /dev/null || true); n1=$(grep ' chk=[^-]' "$f" 2> /dev/null | grep -vcE "${c#*:}want=null got=plan res=- chk=X\$" || true)
        { [ "${a:-0}" -gt 0 ] && [ "$n1" = 0 ]; } || st=1
        n=$((n + ${a:-0})); d="$d; ${c%%:*}: $(tail -n 1 "$f" 2> /dev/null)"
    done
    verdict S8.plans "$n" "$st" "e2e/plan_args.c on libraries without the constructor checks: with -c (even sizes, nothing executed) on e3, b22d839, and on the library under test that takes odd sizes (preparation: $(cat "$WORK/s8/odd/prep" 2> /dev/null || echo missing)): plans that must be refused, each seen${d}"
    # the comparison with the DFT: one NaN in the output of every executed plan of the library under test
    f=$WORK/res/x/plans_nan.txt
    st=0; ab_done "$f" plan_args || st=1
    n=$(grep -c ' res=bad chk=D$' "$f" 2> /dev/null || true)
    { [ "${n:-0}" -gt 0 ] && [ "$(grep -c ' chk=[^-]' "$f")" = "$n" ] && ! grep -q ' res=ok ' "$f"; } || st=1
    verdict S8.plans_nan "${n:--}" "$st" "e2e/plan_args.c -p (the first output word of every executed plan made a NaN) on the library under test: $(tail -n 1 "$f" 2> /dev/null); every executed plan fails the comparison with the DFT"
    # the memory check of the plans: five defects of the plan code, each seen as what it is
    st=0; n=0; d=""
    [ "$PLANT_MEM" = 11111 ] || { st=1; d="; replaced lines $PLANT_MEM, not 11111"; }
    while IFS='|' read -r p _; do
        f=$WORK/res/x/mem_$p; e=$(cat "$f.rc" 2> /dev/null || echo missing)
        r=$(grep -m 1 '^SUMMARY' "$f.err" 2> /dev/null | sed -E 's|^SUMMARY: AddressSanitizer: ||; s|/[^ ]*/src/|src/|' || true); ok=0
        case $p in
            leak) [ "$e" != 0 ] && [[ $r =~ ^[0-9]+\ byte\(s\)\ leaked ]] && ok=1 ;;
            overread) [ "$e" != 0 ] && [[ $r =~ ^global-buffer-overflow\ .*\ in\ ffts_generate_table_1d_real_32f$ ]] && ok=1 ;;
            places) [ "$e" != 0 ] && [[ $r =~ ^heap-buffer-overflow\ .*\ in\ ffts_mixed_init$ ]] && ok=1 ;;
            pad) [ "$e" != 0 ] && [[ $r =~ ^stack-buffer-overflow\  ]] && grep -q ' in ffts_mixed_transform_short' "$f.err" && ok=1 ;;
            nullplan) a=$(grep -c ' chk=X$' "$f.txt" 2> /dev/null || true); r="$a plans for a size of 1"
                      [ "$e" = 0 ] && [ "$a" -gt 0 ] && [ "$a" = "$(grep -c '^2d .* want=null got=plan chk=X$' "$f.txt")" ] && ok=1 ;;
        esac
        if [ $ok = 1 ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: exit $e, ${r:-nothing}"
    done <<< "$MEM_PLANTS"
    verdict S8.mem "$n" "$st" "e2e/plan_mem.c on five copies of the work tree with one defect of the plan code each (MEM_PLANTS), built as in S6.mem: each reported as what it is${d}"
    # the failed allocations: a missing block that is used stops the program, a block that is left is reported
    st=0; n=0; d=""
    [ "$PLANT_ALLOCF" = 11111 ] || { st=1; d="; replaced lines $PLANT_ALLOCF, not 11111"; }
    while IFS='|' read -r p _; do
        f=$WORK/res/x/alloc_af_$p; e=$(cat "$f.rc" 2> /dev/null || echo missing); ok=0
        r=$(grep -m 1 ' chk=[^-]' "$f.txt" 2> /dev/null || true)
        case $p in
            unchecked*) [ "$e" = 139 ] && r="$(grep -c ' chk=-$' "$f.txt") line(s) before it" && ok=1 ;;
            lost*) [ "$e" = 0 ] && [[ $r == *' chk=L' ]] && ok=1 ;;
        esac
        if [ $ok = 1 ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: exit $e, ${r:-nothing}"
    done <<< "$ALLOC_PLANTS"
    verdict S8.alloc "$n" "$st" "e2e/alloc_fail.c on five copies of the work tree with one defect of an allocation check each (ALLOC_PLANTS): the unchecked blocks stop it with signal 11, the lost ones are flagged${d}"
    # the paths of the real transforms (RB_PLANTS): each defect is flagged at exactly its sizes N, by the case dft, by the
    # cases of the buffers or by both
    st=0; n=0; d=""
    while IFS='|' read -r p ws k _; do
        f=$WORK/res/x/bufs_$p.txt
        pst=$(cat "$WORK/s8/bufs_$p/prep" 2> /dev/null || echo missing)
        r=$(real_flags "$f" || true); ws=$(real_sizes "$f" | sizes_where "$ws")
        if [ "$pst" = ok ] && ab_done "$f" real_bufs > /dev/null && [ -n "$ws" ] && [ "${r#* }" = "$k $ws" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, ${r%% *} cases flagged, ${r#* }"
    done <<< "$RB_PLANTS"
    verdict S8.real_bufs "$n" "$st" "e2e/real_bufs.c on the library under test with one defect of src/ffts_real.c or src/ffts_static.c each (RB_PLANTS, most with the lines of ABL_PLANTS): flagged at the pinned sizes N by the comparison with a DFT, by the other cases of the buffers or by both, as pinned: $n of $(grep -c . <<< "$RB_PLANTS")${d}"
    # the real transforms of the other builds (EV_PLANTS): the sizes whose runs differ from the reference of the build, and
    # those that e2e/real_bufs.c flags
    st=0; n=0; d=""
    while IFS='|' read -r p b ws wb k _; do
        f=$WORK/res/x/bufs_ev_$p.txt; ok=1
        case $b in x86b) a=x86p ;; ra32) a=a32 ;; *) a=e3 ;; esac
        pst=$(cat "$WORK/s8/ev_$p/prep" 2> /dev/null || echo missing)
        ws=$(awk '/ chk=/ && !($2 in s) { s[$2] = 1; print $2 }' "$WORK/res/$a.r1d_even.txt" 2> /dev/null | sizes_where "$ws")
        wb=$(real_sizes "$f" | sizes_where "$wb")
        r=$(diff_sizes "$WORK/res/$a.r1d_even.txt" "$WORK/res/ev_$p.r1d_even.txt" r1d_even); rb=$(real_flags "$f" || true)
        { runs_done "ev_$p" r1d_even && ab_done "$f" real_bufs; } > /dev/null || ok=0
        if [ $ok = 1 ] && [ "$pst" = ok ] && [ -n "$ws" ] && [ "$r" = "$ws" ] && [ -n "$wb" ] && [ "${rb#* }" = "$k $wb" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p on $b: preparation $pst, against $a N = $r, ${rb%% *} cases flagged, ${rb#* }"
    done <<< "$EV_PLANTS"
    verdict S8.even "$n" "$st" "the real transforms of the builds for x86-64, ARM32 and portable C with one line of src/ffts_real.c changed each (EV_PLANTS): the sizes at which the kind r1d_even of e2e/ffts_hash.c differs from the reference and those that e2e/real_bufs.c flags, as pinned: $n of $(grep -c . <<< "$EV_PLANTS")${d}"
    # the 2-D transforms in batches of columns (NB_PLANTS): each defect is flagged at exactly its shapes, cases and
    # with its flag
    st=0; n=0; d=""
    while IFS='|' read -r p s ws k fl _; do
        f=$WORK/res/x/nd_$p.txt
        pst=$(cat "$WORK/s8/nd_$p/prep" 2> /dev/null || echo missing)
        r=$(nd_flags "$f" || true)
        if [ "$pst" = ok ] && ab_done "$f" nd_bufs > /dev/null && [ "$r" = "$ws|$k|$fl" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, $r"
    done <<< "$NB_PLANTS"
    verdict S8.nd_bufs "$n" "$st" "e2e/nd_bufs.c on the library under test with one line of src/ffts_nd.c, src/ffts_real_nd.c or src/ffts_transpose.c changed each (NB_PLANTS): flagged at exactly the pinned shapes, cases and flags: $n of $(grep -c . <<< "$NB_PLANTS")${d}"
    # the columns of 32 and 64 values four at a time (NF_PLANTS): the same, and the shapes that go another way than in the
    # library under test
    st=0; n=0; d=""
    while IFS='|' read -r p s _ ws k fl wy _; do
        f=$WORK/res/x/nd_f_$p.txt; ok=1
        pst=$(cat "$WORK/s8/nd_f_$p/prep" 2> /dev/null || echo missing)
        r=$(nd_flags "$f" || true); e=$(cat "${f%.txt}.rc" 2> /dev/null || echo missing)
        if [ "$e" = 0 ]; then ab_done "$f" nd_bufs > /dev/null || ok=0
        else r="$r!exit $e after $(tail -n 1 "$f" 2> /dev/null | sed 's/ chk=.*//')"; fi
        a="*"; [ "$wy" = "*" ] || a=$(nd_ways "$f" "$WORK/res/x/nd_lut.txt")
        if [ $ok = 1 ] && [ "$pst" = ok ] && [ "$r" = "$ws|$k|$fl" ] && [ "$a" = "$wy" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, $r, other ways $a"
    done <<< "$NF_PLANTS"
    verdict S8.nd_four "$n" "$st" "e2e/nd_bufs.c, the parts with 32 and 64 rows that a defect concerns, on the library under test with one line of src/ffts_small.c, src/ffts_nd.c or src/ffts_real_nd.c changed each (NF_PLANTS): the shapes, cases and flags and the shapes that go another way, as pinned: $n of $(grep -c . <<< "$NF_PLANTS")${d}"
    # the sizes 2^a * 3^b * 5^c (MX_PLANTS): the runs that differ from the model, the error bound, the cases of the buffers
    st=0; n=0; d=""
    while IFS='|' read -r p ws bd wn nd _; do
        pst=$(cat "$WORK/s8/mx_$p/prep" 2> /dev/null || echo missing); ok=1
        r="*"; rb="*"; rn="*"
        # the sizes of Bluestein's algorithm whose transforms inside have the defect
        wb="*"; [ "$ws" = "*" ] || wb=$(real_sizes -2 "$WORK/res/model_s.bluestein.txt" | chirp_mixed "${ws//!!/||}")
        f=$WORK/res/model_s.mixed.txt; [ "$p" != f_one ] || f=$WORK/res/mx_model.mixed.txt      # with the special values
        if [ "$ws" != "*" ]; then
            ws=$(awk '/ chk=/ && !($2 in s) { s[$2] = 1; print $2 }' "$f" 2> /dev/null | mixed_where "${ws//!!/||}")
            r=$(diff_sizes "$f" "$WORK/res/mx_$p.mixed.txt" mixed)
            runs_done "mx_$p" mixed > /dev/null || ok=0
        fi
        if [ "$bd" != "*" ]; then rb=over; ! cmph --bound "$WORK/res/mx_$p.mixed.txt" mixed > /dev/null 2>&1 || rb=ok; fi
        e=$(cat "$WORK/res/mx_$p.bluestein.rc" 2> /dev/null || echo missing)
        a=$(diff_sizes "$WORK/res/model_s.bluestein.txt" "$WORK/res/mx_$p.bluestein.txt" bluestein)
        case $p in
            path) { [ "$e" != missing ] && [ "$e $a" != "0 -" ]; } || ok=0 ;;
            f_one) [ "$e $a" = "0 -" ] || ok=0 ;;
            *) [ "$wb" = "*" ] || [ "$e $a" = "0 ${wb:--}" ] || ok=0 ;;
        esac
        if [ "$wn" != "*" ]; then
            f=$WORK/res/x/nd_mx_$p.txt
            wn=$(real_sizes "$f" | mixed_where "${wn//!!/||}"); nd="$wn|${nd/:/|}"; [ -n "$wn" ] || nd="||"
            rn=$(nd_flags "$f" || true)
            ab_done "$f" nd_bufs > /dev/null || ok=0
        fi
        if [ $ok = 1 ] && [ "$pst" = ok ] && [ "$r!$rb!$rn" = "${ws:--}!$bd!$nd" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, differing N: $r; bound $rb; Bluestein exit $e, differing N: $a; buffers $rn"
    done <<< "$MX_PLANTS"
    verdict S8.mixed "$n" "$st" "the library under test with one line of src/ffts_mixed.c changed each (MX_PLANTS): the sizes at which the kind mixed of e2e/ffts_hash.c differs from the model, the numeric error bound, those of the kind bluestein, whose transforms inside have the defect too, and the cases that e2e/nd_bufs.c flags, as pinned: $n of $(grep -c . <<< "$MX_PLANTS")${d}"
    # the length of the transforms inside Bluestein's algorithm (CH_PLANTS): the runs that differ from the model, the error
    # bound, the lengths and the cases that e2e/chirp.c flags
    st=0; n=0; d=""
    while IFS='|' read -r p b _ _ ws bd wm wc cf sf _; do
        pst=$(cat "$WORK/s8/ch_$p/prep" 2> /dev/null || echo missing); ok=1
        r="*"; rb="*"; g=$WORK/res/model_s.bluestein.txt; [ "$b" = lut ] || g=$WORK/res/${b}_s.bluestein.txt
        if [ "$ws" != "*" ]; then
            ws=$(real_sizes -2 "$g" | chirp_where "$ws")
            r=$(diff_sizes "$g" "$WORK/res/ch_$p.bluestein.txt" bluestein)
            runs_done "ch_$p" bluestein > /dev/null || ok=0
        fi
        if [ "$bd" != "*" ]; then rb=over; ! cmph --bound "$WORK/res/ch_$p.bluestein.txt" bluestein > /dev/null 2>&1 || rb=ok; fi
        f=$WORK/res/x/chirp_ch_$p.txt
        wm=$(awk '$3 == "plan" && !($1 in s) { s[$1] = 1; print $1 }' "$f" 2> /dev/null | chirp_where "$wm")
        wc=$(awk '$3 == "dft" && !($1 in s) { s[$1] = 1; print $1 }' "$f" 2> /dev/null | chirp_where "$wc")
        a=$(chirp_flags "$f" || true)
        ab_done "$f" chirp > /dev/null || ok=0
        if [ $ok = 1 ] && [ "$pst" = ok ] && [ "$r!$rb" = "${ws:--}!$bd" ] && [ "$a" = "$wm|$wc|$cf|$sf" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, differing N: $r; bound $rb; e2e/chirp.c $a"
    done <<< "$CH_PLANTS"
    verdict S8.chirp "$n" "$st" "one line of src/ffts_mixed.c or src/ffts_chirp_z.c that the length of the transforms inside Bluestein's algorithm depends on changed each, in the library under test and once in the generic C build (CH_PLANTS): the sizes at which the kind bluestein of e2e/ffts_hash.c differs from the model, the numeric error bound, the lengths and the cases that e2e/chirp.c flags, as pinned: $n of $(grep -c . <<< "$CH_PLANTS")${d}"
    # the SSE code of the power-of-two transforms with an output without alignment
    e=$(cat "$WORK/res/x/nd_x86mx.rc" 2> /dev/null || echo missing); r=$(grep -c ' chk=-$' "$WORK/res/x/nd_x86mx.txt" 2> /dev/null || true)
    check S8.mixed_sse 1 "x86-64 with the transforms of P points straight to an output without alignment ($PLANT_X86MX line of src/ffts_mixed.c changed): e2e/nd_bufs.c stops with exit $e after ${r:-0} clean line(s): $(tail -n 1 "$WORK/res/x/nd_x86mx.txt" 2> /dev/null)" \
        [ "$PLANT_X86MX$e" = 1139 ]
    # the transforms of 32 and 64 points (SM_PLANTS): the runs that differ from the model, the error bound, the flags of
    # e2e/small.c and the patterns whose words differ from those of the library under test
    st=0; n=0; d=""
    while IFS='|' read -r p ws bd fl wd _; do
        pst=$(cat "$WORK/s8/sm_$p/prep" 2> /dev/null || echo missing); ok=1
        r="*"; rb="*"; rw="*"; f=$WORK/res/x/small_sm_$p
        if [ "$ws" != "*" ]; then
            r=$(diff_sizes "$WORK/res/sm_model.c1d.txt" "$WORK/res/sm_$p.c1d.txt" c1d)
            runs_done "sm_$p" c1d > /dev/null || ok=0
        fi
        if [ "$bd" != "*" ]; then rb=over; ! cmph --bound "$WORK/res/sm_$p.c1d.txt" c1d > /dev/null 2>&1 || rb=ok; fi
        case $fl in first\ *) rf="first $(grep -m 1 ' chk=[^-]' "$f.txt" 2> /dev/null || echo none)" ;; *) rf=$(small_flags "$f") ;; esac
        [ "$wd" = "*" ] || rw=$(small_words "$WORK/res/x/small_lut.txt" "$f.txt")
        if [ $ok = 1 ] && [ "$pst" = ok ] && [ "$r!$rb!$rf!$rw" = "$ws!$bd!$fl!$wd" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: preparation $pst, differing N: $r; bound $rb; e2e/small.c $rf; words $rw"
    done <<< "$SM_PLANTS"
    verdict S8.small "$n" "$st" "the library under test with one line of src/ffts_small.c changed each (SM_PLANTS): the sizes at which the kind c1d of e2e/ffts_hash.c differs from the model, the numeric error bound, what e2e/small.c flags and the patterns whose words change, as pinned: $n of $(grep -c . <<< "$SM_PLANTS")${d}"
    # the identities that hold at these sizes, and the bound for all of them: broken by these defects and, neg, by
    # RMode = RM
    n=0; d=""
    while IFS='|' read -r p w id; do
        f=$WORK/res/x/sym_sm_$p.txt; r=$(sym_bad "$f" SMALL $SYM_SMALL); read -r _ a _ <<< "$(sym_rms "$f")"
        if [ "$(sed -E 's/=[0-9]+//g; s/^ //' <<< "$r")" = "$w" ] && [[ $a == *"SMALL.$id:"* ]]; then n=$((n + 1)); fi
        d="$d; $p: violated${r:- nothing}, above the bound $a"
    done <<< "$SM_SYM"
    r=$(sym_bad "$WORK/res/x/sym_rm.txt" SMALL neg)
    if [[ $r == ' neg='* ]]; then n=$((n + 1)); fi
    check S8.small_symmetry "$n" "e2e/symmetry.c at the sizes below $SYM_FROM on the library under test with two defects of SM_PLANTS (SM_SYM)${d}; on the unchanged one under RMode = RM: violated:${r:- none}" \
        [ "$n" = $(($(grep -c . <<< "$SM_SYM") + 1)) ]
    # the SSE transpose for every shape: it leaves out the rows and columns behind the last whole block
    f=$WORK/res/x/c2d_x86t.txt
    st=0; ab_done "$f" c2d_dft || st=1
    n=$(grep -c ' chk=[CD]$' "$f" 2> /dev/null || true)
    { [ "$PLANT_X86T" = 1 ] && [ "${n:-0}" -gt 0 ] && [ "$(grep -cE '^2d (8|16|24)x(8|16|24) .* chk=-$' "$f")" = 18 ] && [ "$(grep -c ' chk=-$' "$f")" = 18 ]; } || st=1
    verdict S8.x86_transpose "${n:--}" "$st" "x86-64 with the SSE transpose for every shape (the condition of ffts_transpose removed): e2e/c2d_dft.c flags $n transforms, every one with a size that is not a multiple of 8, and no other"
    # a planted numeric error (every output word x (1 + 2^-19) in the error check): every checked run over the bound
    hash_file plant_err c1d_small bluestein
    s1=0; r1=$(cmph --bound "$WORK/res/plant_err.txt" c1d_small bluestein 2>&1) || s1=$?
    nc=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r1"); no=$(sed -nE 's/^checked=[0-9]+ over=([0-9]+) .*/\1/p' <<< "$r1")
    e1=$(cat "$WORK/res/plant_err.c1d_small.rc" "$WORK/res/plant_err.bluestein.rc" 2> /dev/null | tr '\n' ' ')
    check S8.bound "${nc:--}" "harness with a planted relative error of 2^-19 (exit $e1): $r1" \
        bash -c "[ $s1 = 1 ] && [ -n '$nc' ] && [ '$nc' = '$no' ] && [ '$nc' -gt 0 ] && [ '$e1' = '1 1 ' ] && grep -q 'inconsistent=0' <<< \"\$1\"" _ "$r1"
    # changes outside the allowed-diff list
    { cat "$WORK/log/r_diff.txt" 2> /dev/null || true
      printf 'M\tsrc/macros-sse.h\nM\tinclude/ffts.h\nD\tsrc/patterns.h\nA\tsrc/codegen.c\n'; } > "$WORK/s8/r_diff.txt"
    s1=0; r1=$(allowed_diff "$WORK/s8/r_diff.txt") || s1=$?
    n=$(grep -c 'outside the allowed-diff list' <<< "$r1" || true)
    check S8.allowed "$n" "allowed-diff list with a modified src/macros-sse.h and include/ffts.h, a deleted src/patterns.h and src/codegen.c back in place: exit $s1, $n changes reported" \
        bash -c "[ $s1 = 1 ] && [ $n = 4 ]"
    # the checks of what is gone (R.options, R.src, *.imports), on copies: an option back in CMakeLists.txt, an option that
    # README.md does not name, a macro of the removed code back in a source
    st=0; n=0; d=""; o=$WORK/s8/gone
    for p in option readme name; do
        mkdir -p "$o/$p"; cp -a "$WORK/src/b/CMakeLists.txt" "$WORK/src/b/README.md" "$WORK/src/b/src" "$WORK/src/b/include" "$WORK/src/b/java" "$o/$p/"
        case $p in
            option) printf 'option(ENABLE_VFP "VFP" OFF)\n' >> "$o/$p/CMakeLists.txt"; w=' ENABLE_VFP GEN[A-Z_]*; README.md: ENABLE_JNI .*; removed names: CMakeLists.txt:[0-9]+:ENABLE_VFP$' ;;
            readme) sed -i '/^    ENABLE_JNI  /d' "$o/$p/README.md"; w='README.md: ENABLE_NEON .*; removed names: none$' ;;
            name) printf '#ifdef DYNAMIC_DISABLED\n#endif\n' >> "$o/$p/src/ffts_static.c"; w='README.md: the same; removed names: src/ffts_static.c:[0-9]+:DYNAMIC_DISABLED$' ;;
        esac
        s=0; r=$(options_ok "$o/$p") || s=1
        if [ $s = 1 ] && grep -qE "$w" <<< "$r"; then n=$((n + 1)); else st=1; fi
        d="$d; $p: ${r#* }"
    done
    verdict S8.options "$n" "$st" "copies of the work tree with a removed option back, without an option in README.md, and with a macro of the removed code in a source: the check of R.options goes red on $n of 3${d}"
    # a file that nothing uses, and a header whose only user among the builds is left out
    { cat "$WORK/log/r_src.txt" 2> /dev/null || true; echo src/codegen_sse.h; } > "$o/src.txt"
    r=$(src_unused "$o/src.txt" "$WORK/log/r_src_used.txt")
    src_used "$WORK/src/b" "$R64:aarch64-linux-gnu-gcc" ra32:arm-linux-gnueabihf-gcc ra32g:arm-linux-gnueabihf-gcc > "$o/used.txt"
    r1=$(src_unused "$WORK/log/r_src.txt" "$o/used.txt"); n=0
    [ "$r" != src/codegen_sse.h ] || n=$((n + 1)); [ "$r1" != src/macros-sse.h ] || n=$((n + 1))
    check S8.src "$n" "the check of R.src with src/codegen_sse.h back in place: not used: ${r:-none}; and without the x86-64 build: not used: ${r1:-none}" [ "$n" = 2 ]
    # an archive with an object that calls mmap and mprotect, and a file that is not there
    st=0; n=0; d=""
    printf '#include <sys/mman.h>\nvoid *pf(void) { void *p = mmap(0, 4096, PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); return mprotect(p, 4096, PROT_EXEC) ? 0 : p; }\n' > "$o/exec.c"
    { gcc -c "$o/exec.c" -o "$o/exec.o" && cp "$WORK/b/x86b/libffts.a" "$o/planted.a" && ar r "$o/planted.a" "$o/exec.o"; } > "$WORK/log/s8_exec.txt" 2>&1 || st=1
    for p in "planted.a|0 ; s8/gone/planted.a: mmap mprotect" "missing.so|0 ; s8/gone/missing.so: no symbols"; do
        s=0; r=$(imports_ok "$o/${p%%|*}") || s=1
        if [ $s = 1 ] && [ "$r" = "${p#*|}" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $r"
    done
    verdict S8.imports "$n" "$st" "the check of S6.imports, S7.imports and R.imports on libffts.a of x86-64 with an object that calls mmap and mprotect, and on a missing file: red on $n of 2${d}"
    # the twiddle-table layout: planted defects of the selector in copies of the work tree's src/ and include/, each a
    # set of exact-line edits with its pinned number of lines; the R.layout table must go red in exactly the pinned
    # configurations, and the unchanged copy in none. aarch64, arm32: AArch64 or ARM32 with HAVE_NEON no longer gets A;
    # portable: ARM32 without NEON gets A; sites: both table loops of src/ffts.c back on upstream's gate __arm__ (the
    # macro still says A or B there, so only the sites check sees it)
    st=0; n=0; d=""
    for lmu in null aarch64 arm32 portable sites; do
        LDIR=$WORK/s8/layout/$lmu
        mkdir -p "$LDIR"; cp -a "$WORK/src/b/src" "$WORK/src/b/include" "$LDIR/"
        case $lmu in
            null) nch=0; lwn=0; lpin="" ;;
            aarch64) lwn=1; lpin="AArch64 NEON"
                nch=$(layout_mutate "$WORK/src/b/src/ffts_internal.h" "$LDIR/src/ffts_internal.h" \
                    '#if defined(HAVE_NEON) && (defined(__arm__) || defined(__aarch64__))' '#if defined(HAVE_NEON) && defined(__arm__)') ;;
            arm32) lwn=1; lpin="ARM32 NEON"
                nch=$(layout_mutate "$WORK/src/b/src/ffts_internal.h" "$LDIR/src/ffts_internal.h" \
                    '#if defined(HAVE_NEON) && (defined(__arm__) || defined(__aarch64__))' '#if defined(HAVE_NEON) && defined(__aarch64__)') ;;
            portable) lwn=1; lpin="ARM32 none"
                nch=$(layout_mutate "$WORK/src/b/src/ffts_internal.h" "$LDIR/src/ffts_internal.h" \
                    '#if defined(HAVE_NEON) && (defined(__arm__) || defined(__aarch64__))' '#if defined(HAVE_NEON) || defined(__arm__)') ;;
            *) lwn=2; lpin="ARM32 none,AArch64 NEON"
                nch=$(layout_mutate "$WORK/src/b/src/ffts.c" "$LDIR/src/ffts.c" '#ifdef FFTS_LUT_LAYOUT_A' '#if defined(__arm__)') ;;
        esac
        r=$(layout_table "$LDIR" "$WORK/src/p") || true
        printf '%s\n' "$r" > "$WORK/log/s8_layout.$lmu.txt"
        lred=$(grep ': WRONG$' <<< "$r" | sed 's/ (.*//' | paste -sd, - || true)
        d="$d; $lmu ($nch lines changed): ${lred:-none} red"
        if [ "$nch" = "$lwn" ] && [ "$lred" = "$lpin" ]; then [ "$lmu" = null ] || n=$((n + 1)); else st=1; fi
    done
    verdict S8.layout "$n" "$st" "planted defects of the twiddle-table layout selector, each red in exactly its pinned configurations of the R.layout table (the unchanged copy in none): $n of 4 as pinned${d}"
    # the defaults of ENABLE_NEON swapped in a copy of CMakeLists.txt (OFF on AArch64 Linux and Android, ON elsewhere):
    # the default AArch64 build of the copy must fail the default-is-NEON check of S2.neon_default, and its four
    # configures of R.default_off (ARM32, x86-64, AArch64 as Apple and as Windows) the default-is-OFF check; the
    # condition of the default without its Apple and Windows exclusions in another copy: its AArch64 configures as Apple
    # and as Windows must fail the default-is-OFF check
    rc=$(cat "$WORK/log/ndef64.rc" 2> /dev/null || echo missing)
    s=0; r=$(neon_default ndef64) || s=1
    check S8.default_neon 1 "CMakeLists.txt with the defaults of ENABLE_NEON swapped ($PLANT_NDEF lines changed), the default AArch64 build of the copy (exit $rc): the default-is-NEON check of S2 exits $s: $r" \
        bash -c "[ '$PLANT_NDEF' = 3 ] && [ '$rc' = 0 ] && [ $s = 1 ] && [[ \"\$1\" == 'ENABLE_NEON OFF (not given on the command line), HAVE_NEON in 0 flags.make, '*', 0 of 3 kernel objects compiled from src/' ]]" _ "$r"
    for set in off elf; do
        st=0; n=0; d=""
        case $set in off) bl="ndefa32 ndefx86 ndefmac ndefwin" ;; *) bl="nelfmac nelfwin" ;; esac
        for b in $bl; do
            c=$(cat "$WORK/log/$b.cfgrc" 2> /dev/null || echo missing)
            s=0; r=$(neon_off "$b") || s=1
            if [ "$c" = 0 ] && [ $s = 1 ] && [ "$r" = 'ENABLE_NEON ON, -DHAVE_NEON in 1 flags.make' ]; then n=$((n + 1)); else st=1; fi
            d="$d; $b: configure exit $c, $r"
        done
        case $set in
            off) verdict S8.default_off "$n" "$st" "the same copy, its ARM32 (the toolchain file alone), x86-64, and AArch64 Apple and Windows default configures: the default-is-OFF check of R goes red on $n of 4${d}" ;;
            *) [ "$PLANT_NELF" = 2 ] || st=1
               verdict S8.default_elf "$n" "$st" "CMakeLists.txt with the condition of the default without its Apple and Windows exclusions ($PLANT_NELF lines changed), its AArch64 configures as an Apple and as a Windows target: the default-is-OFF check of R goes red on $n of 2${d}" ;;
        esac
    done
    # --- the ARM32 checks (S1, R, S7)
    # the assembly source: a changed byte in the committed file, and sources that derive.py must refuse: kernels with
    # one load and its alignment hint more, neon_transpose8 with one hint less, a macro call in another form
    mkdir -p "$WORK/s8/a32"; o=$WORK/s8/a32; st=0; n=0; d=""
    c=$(dd if="$KSRC/neon32_static.S" bs=1 skip=4000 count=1 2> /dev/null)
    cp "$KSRC/neon32_static.S" "$o/byte.S"
    if [ "$c" = x ]; then printf y; else printf x; fi | dd of="$o/byte.S" bs=1 seek=4000 conv=notrunc 2> /dev/null
    if ! cmp -s "$WORK/s1/neon32_static.S" "$o/byte.S" && cmp -s "$WORK/s1/neon32_static.S" "$KSRC/neon32_static.S"; then n=1; d="; one byte changed: differs"; fi
    for p in "more|neon_static.s|154 alignment hints in neon_static.s, not 153" "less|neon.s|95 alignment hints in neon_transpose8, not 96" \
             "call|neon_static.s|9 macro calls, not 10"; do
        IFS='|' read -r nm f w <<< "$p"
        mkdir -p "$o/$nm"; cp "$UPSTREAM"/*.s "$o/$nm/"
        awk -v p="$nm" 'p == "more" && !k && /, :128\]/ { print; k = 1 }
            p == "less" && !k && t && /, :128\]/ { sub(/, :128\]/, "]"); k = 1 } /neon_transpose8:/ { t = 1 }
            p == "call" && !k && /^neon_static_x4, forward=1$/ { sub(/x4/, "x4 "); k = 1 } { print }' "$UPSTREAM/$f" > "$o/$nm/$f"
        s=0; r=$(a32_derive "$o/$nm" "$o/$nm/out.S") || s=1
        if [ $s = 1 ] && [ "$r" = "derive.py exit 1, 'derive.py: $w'" ] && [ ! -e "$o/$nm/out.S" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $nm: $r"
    done
    [ "$n" = 4 ] || st=1
    verdict S8.a32_source "$n" "$st" "the comparison of S1.a32_source with one byte of src/neon32_static.S changed, and derive.py on sources with an alignment hint more in the kernels, one less in neon_transpose8 and a macro call changed, which it refuses without writing a file${d}"
    # the kernel check of R and S7 on copies of the assembly with one defect each: the unchanged copy passes
    st=0; n=0; d=""; mkdir -p "$o/kern"
    for p in "null|^1736 .*, 0 of them not upstream's; alignment hints: upstream 402, here 0; 11 hidden ARM functions, 0 other" \
             "insn|^1736 .*, [1-9][0-9]* of them not upstream's; alignment hints: upstream 402, here 0; 11 hidden" \
             "hint|^1736 .*, 0 of them not upstream's; alignment hints: upstream 402, here [1-9][0-9]*; 11 hidden" \
             "type|^1736 .*, 0 of them not upstream's; alignment hints: upstream 402, here 0; 0 hidden ARM functions, 11 other" \
             "hidden|^1736 .*, 0 of them not upstream's; alignment hints: upstream 402, here 0; 0 hidden ARM functions, 11 other"; do
        IFS='|' read -r nm w <<< "$p"
        awk -v p="$nm" 'p == "insn" && !k && /^[ \t]*vadd\.f32/ { sub(/vadd/, "vsub"); k = 1 }
            p == "hint" && !k && /^[ \t]*vld1\.32.*\[r[0-9]+\]/ { sub(/\]/, ", :128]"); k = 1 }
            (p == "type" && /^  \.type /) || (p == "hidden" && /^  \.hidden /) { next } { print }' "$KSRC/neon32_static.S" > "$o/kern/$nm.S"
        # shellcheck disable=SC2086
        arm-linux-gnueabihf-gcc $FL32 -c "$o/kern/$nm.S" -o "$o/kern/$nm.o" 2> "$WORK/log/s8_a32_kern_$nm.txt" || true
        s=0; r=$(a32_kern_ok "$o/kern/$nm.o" "$WORK/b/a32/$A32_OBJ/neon_static.s.o" "$WORK/b/a32/$A32_OBJ/neon.s.o") || s=1
        if grep -qE "$w" <<< "$r" && [ $s = "$([ "$nm" = null ] && echo 0 || echo 1)" ]; then [ "$nm" = null ] || n=$((n + 1)); else st=1; fi
        d="$d; $nm: ${r#* }"
    done
    verdict S8.a32_kernels "$n" "$st" "the check of R.a32_kernels and S7.v7a.asm on src/neon32_static.S with one instruction changed, one alignment hint added, without its .type lines and without its .hidden lines: $n of 4 red as pinned${d}"
    # the controls that run (the section of the harness binaries): PREP_A32 names those that could not be prepared
    st=0; n=0; d=""
    case " $PREP_A32 " in *" hints "*) st=1 ;; esac
    r=$(cmph "$WORK/ref/a32.txt" "$WORK/res/a32_hints_o0.c2d.txt" c2d 2>&1) || st=1
    for f in 4 8; do
        e=$(cat "$WORK/res/a32_hints_o$f.c2d.rc" 2> /dev/null || echo missing); s=$(head -n 1 "$WORK/res/a32_hints_o$f.c2d.err" 2> /dev/null | cut -c1-60)
        if [[ $e =~ ^[0-9]+$ ]] && [ "$e" -gt 128 ] && [[ $s == *'signal 7 '* ]]; then n=$((n + 1)); else st=1; fi
        d="$d; $f bytes: exit $e, $s"
    done
    verdict S8.a32_hints "$n" "$st" "ARM32 config A of the work tree with b22d839's assembly objects, whose loads and stores keep the alignment hints, complex 2-D: aligned buffers == a32 ($r); shifted buffers stop with an alignment fault${d}"
    st=0; n=0; d=""
    while IFS='|' read -r p to; do
        f=$WORK/res/x/tr_a32_$p; e=$(cat "$f.rc" 2> /dev/null || echo missing); s=0; tr_ok "a32_$p" > /dev/null || s=1
        r=$(head -n 1 "$f.err" 2> /dev/null | cut -c1-60); a=$(grep -c '^tr .* chk=[A-Z]' "$f.txt" 2> /dev/null || true)
        case " $PREP_A32 " in *" $p "*) s=0 ;; esac
        if [ $s = 1 ] && { { [ "$e" = 139 ] && [[ $r == 'ab_loops: fault in tr '* ]]; } || [ "${a:-0}" -gt 0 ]; }; then n=$((n + 1)); else st=1; fi
        d="$d; '${to#    }': exit $e, ${a:-0} flagged line(s), ${r:-nothing on stderr}"
    done <<< "$A32_TRANS"
    e=$(cat "$WORK/res/a32_r2d.r2d.rc" 2> /dev/null || echo missing); s=0; r=$(cmph "$WORK/ref/e3.txt" "$WORK/res/a32_r2d.r2d.txt" r2d 2>&1 | cut -c1-60) || s=1
    case " $PREP_A32 " in *" r2d "*) s=0 ;; esac
    if [ $s = 1 ] && [ "$e" != missing ]; then n=$((n + 1)); else st=1; fi
    verdict S8.a32_transpose "$n" "$st" "src/ffts_transpose.c in ARM32 config A with another condition for neon_transpose8: the transposes of ab/ab_loops.c go red with each${d}; without a condition, real 2-D against e3 (R.r2d): exit $e, $r"
    # the reference of the real 1-D transforms of ARM32 without NEON (R.a32g_r1d, S7.v7a.run_generic): the inline assembly
    # of src/ffts_real.c, in a build that should not have it, would give the results of ra32
    st=0; r=$(cmph "$WORK/ref/a32n.txt" "$WORK/res/ra32.txt" r1d 2>&1) && st=1
    n=$(sed -nE 's|^([0-9]+)/([0-9]+) identical.*|\1 \2|p' <<< "$r" | awk '{ print $2 - $1 }'); [ "${n:-0}" -gt 0 ] || st=1
    verdict S8.a32_real "${n:--}" "$st" "real 1-D of ARM32 config A of the work tree, which has the inline assembly, against a32n, the reference of the builds without NEON: $(cut -c1-90 <<< "$r")"
    st=0; e=$(cat "$WORK/res/v7a_type.c2d.rc" 2> /dev/null || echo missing); s=$(head -n 1 "$WORK/res/v7a_type.c2d.err" 2> /dev/null | cut -c1-60)
    n=$(grep -c 'warning: .*interworking not performed' "$WORK/log/link.v7a_type" 2> /dev/null || true)
    { [[ $e =~ ^[0-9]+$ ]] && [ "$e" -gt 128 ] && [ "${n:-0}" -gt 0 ]; } || st=1
    case " $PREP_A32 " in *" type "*) st=1 ;; esac
    verdict S8.v7a_type 1 "$st" "the default armeabi-v7a build (Thumb) with src/neon32_static.S assembled without its .type lines: the linker warns ${n:-0} times that a call does not change the instruction set, and the harness stops at once (complex 2-D: exit $e, $s)"
    # the static checks of S7.v7a: a shared library with a text relocation, one with an executable stack, one that
    # imports mprotect, an object with a fused multiply-add and one that writes the FPSCR; the plain library passes
    st=0; n=0; d=""; mkdir -p "$o/elf"
    printf '\t.text\n\t.globl pf\n\t.type pf, %%function\npf:\n\t.word pg\n\t.data\n\t.globl pg\npg:\n\t.word 0\n' > "$o/elf/textrel.s"
    printf '\t.text\n\t.globl pf\n\t.type pf, %%function\npf:\n\tbx lr\n\t.section .note.GNU-stack,"",%%progbits\n' > "$o/elf/null.s"; cp "$o/elf/null.s" "$o/elf/stack.s"
    printf '#include <sys/mman.h>\nint pf(void *p) { return mprotect(p, 4096, PROT_READ); }\n' > "$o/elf/mprotect.c"
    for p in null: textrel:-Wl,-z,notext stack:-Wl,-z,execstack mprotect:; do
        nm=${p%%:*}; f=$o/elf/$nm.s; [ $nm != mprotect ] || f=$o/elf/$nm.c
        # shellcheck disable=SC2086
        "$NDKCC" --target=armv7a-linux-androideabi21 -shared -fPIC ${p#*:} "$f" -o "$o/elf/$nm.so" > "$WORK/log/s8_elf_$nm.txt" 2>&1 || st=1
        s=0; r=$(elf_ok "$o/elf/$nm.so") || s=1; r="${r#*; }"; [ $nm != mprotect ] || { s=0; r=$(imports_ok "$o/elf/$nm.so") || s=1; r=${r##*: }; }
        if [ $s = "$([ $nm = null ] && echo 0 || echo 1)" ]; then [ $nm = null ] || n=$((n + 1)); else st=1; fi
        d="$d; $nm: $([ $s = 0 ] && echo passes || echo "red, ${r#"${o#"$WORK"/}"/elf/}")"
    done
    for p in "vfma:vfma.f32 q0, q1, q2:1 0" "fpscr:vmsr fpscr, r0:0 1"; do
        IFS=: read -r nm ins w <<< "$p"
        printf '\t.fpu neon-vfpv4\n\t.text\n\t.arm\n\t%s\n\tbx lr\n' "$ins" > "$o/elf/$nm.s"
        arm-linux-gnueabihf-gcc -march=armv7-a -mfloat-abi=hard -mfpu=neon-vfpv4 -c "$o/elf/$nm.s" -o "$o/elf/$nm.o" > "$WORK/log/s8_elf_$nm.txt" 2>&1 || st=1
        arm-linux-gnueabihf-objdump -d --no-show-raw-insn "$o/elf/$nm.o" > "$o/elf/$nm.dis" 2> /dev/null || st=1
        r="$(a32_fused "$o/elf/$nm.dis") $(a32_fpscr "$o/elf/$nm.dis")"
        if [ "$r" = "$w" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $ins: fused and FPSCR counts $r"
    done
    verdict S8.v7a_elf "$n" "$st" "planted objects for the static checks of S7.v7a (text relocation, executable stack, import of mprotect, fused multiply-add, FPSCR write): $n of 5 seen, the plain library passes${d}"
    # the default of ENABLE_NEON on 32-bit ARM Android, swapped
    e=$(cat "$WORK/log/ndefv7a.cfgrc" 2> /dev/null || echo missing); st=0; s=0; r=$(v7a_default ndefv7a) || s=1
    { [ "$PLANT_NDEF $e $s" = "3 0 1" ] && [[ $r == 'ENABLE_NEON OFF (not given), probe 1, HAVE_NEON in 0 flags.make, '* ]]; } || st=1
    verdict S8.v7a_default 1 "$st" "the default armeabi-v7a configure of a copy of CMakeLists.txt with the defaults of ENABLE_NEON swapped ($PLANT_NDEF lines changed): configure exit $e, the check of S7.v7a.default exits $s: $r"
    if [ "$FULL" = 1 ]; then
        e=$(cat "$WORK/log/nfpv7a.cfgrc" 2> /dev/null || echo missing); s=$(grep -cF "is not supported on 32-bit ARM Android" "$WORK/log/nfpv7a.cfg" 2> /dev/null || true)
        check S8.v7a_guard 1 "CMakeLists.txt with its floating-point policy for AArch64 only ($PLANT_NFP line changed), the armeabi-v7a configure with -ffast-math: exit $e, $s refusal(s), so S7.v7a.guard would be red" \
            [ "$PLANT_NFP $e $s" = "1 0 0" ]
    fi
    # the process ids of the 32-bit Android programs (lib.sh pid32_prefix): without a working bwrap and with a larger
    # kernel.pid_max the gate must stop, and at the limit they run directly
    st=0; n=0; d=""
    for p in "4194304|1" "65536|1" "65535|0"; do
        s=0; r=$(pid32_prefix /nonexistent/bwrap "${p%|*}") || s=1
        if [ $s = "${p#*|}" ] && [ -z "$r" ]; then n=$((n + 1)); else st=1; fi
        d="$d; kernel.pid_max ${p%|*}: $([ $s = 0 ] && echo accepted || echo refused)"
    done
    verdict S8.v7a_pid "$n" "$st" "the rule for the process ids of the 32-bit Android programs without a working bwrap${d}"
    # a toolchain emulator without -cpu cortex-a53
    sed 's/;-cpu;cortex-a53//' "$TC64" > "$WORK/s8/aarch64-gnu.cmake"
    s1=0; toolchain_ok "$WORK/s8/aarch64-gnu.cmake" "$EMU64" || s1=$?
    check S8.toolchain 1 "toolchain file with the emulator '$(toolchain_emulator "$WORK/s8/aarch64-gnu.cmake")': the S0 check exits $s1" [ "$s1" = 1 ]
    # planted objects for the S2 instruction scan (a fused multiply-add, an FPCR read, an x18 use), and a shared library
    # that exports one function more than the API, for the S2 export check
    st=0; d=""
    for p in "fused:fmla v0.4s, v1.4s, v2.4s:1 1 0 0" "fpcr:mrs x0, fpcr:1 0 1 0" "x18:mov x18, x0:1 0 0 1"; do
        IFS=: read -r nm ins want <<< "$p"
        printf '\t.text\n\t%s\n\tret\n' "$ins" > "$WORK/s8/plant_$nm.s"
        if aarch64-linux-gnu-gcc -c "$WORK/s8/plant_$nm.s" -o "$WORK/s8/plant_$nm.o" 2> /dev/null; then
            r=$(s2_scan aarch64-linux-gnu-objdump "$WORK/s8/plant_$nm.o" || true)
        else r="not assembled"; fi
        [ "$r" = "$want" ] || st=1
        d="$d; '$ins': objects, fused, fpcr, x18 = $r"
    done
    { for f in $(api_funcs "$WORK/src/b/include/ffts.h") planted_extra; do echo "void $f(void) {}"; done; } > "$WORK/s8/plant_so.c"
    aarch64-linux-gnu-gcc -shared -fPIC -o "$WORK/s8/plant.so" "$WORK/s8/plant_so.c" 2> /dev/null || st=1
    x=$(comm -13 <(api_funcs "$WORK/src/b/include/ffts.h") <(dynsym_funcs "$WORK/s8/plant.so") | tr '\n' ' ')
    [ "$x" = 'planted_extra ' ] || st=1
    verdict S8.s2 4 "$st" "planted defects seen by the S2 checks${d}; a shared library with the API and one more function: exported beyond the API: ${x:-none}"
    # planted warnings: a compiler warning outside the pinned set in the library under test's build log, and a
    # linker warning in the build log of the default NDK build at API 37 (both NEON, with their pinned sets); the real
    # logs pass
    { cat "$WORK/log/lut.build" 2> /dev/null || true; echo "$WORK/src/b/src/ffts_real.c:42:1: warning: planted [-Wplanted]"; } > "$WORK/s8/lut_warn.build"
    { cat "$WORK/log/ndk37.build" 2> /dev/null || true; echo "ld.lld: warning: planted"; } > "$WORK/s8/ndk_warn.build"
    s1=0; warn_check "$WORK/s8/lut_warn.build" "$WORK/src/b" gcc > /dev/null || s1=$?
    s2=0; warn_check "$WORK/s8/ndk_warn.build" "$WORK/src/b" clang_neon > /dev/null || s2=$?
    l2=$(ndk_linker_warnings "$WORK/s8/ndk_warn.build")
    s0=0; { warn_check "$WORK/log/lut.build" "$WORK/src/b" gcc && warn_check "$WORK/log/ndk37.build" "$WORK/src/b" clang_neon; } > /dev/null || s0=$?
    check S8.warn 2 "a planted compiler warning in the build log of the library under test (glibc, NEON): S2 check exits $s1; a planted linker warning in the log of the default NDK build at API 37 (NEON): S2 check exits $s2, S7 counts $l2 linker warning(s); the real logs: exit $s0" \
        bash -c "[ $s1 = 1 ] && [ $s2 = 1 ] && [ '$l2' = 1 ] && [ $s0 = 0 ]"
    # the C real loops of the model and of the plain library (S2.model.fused, S2.model.real_c) in libraries built
    # without patches/plain.patch, so with the AdvSIMD loop of the library under test: the model, whose own patch
    # applies all the same, with its ffts_real.c.o compiled again from such a source; and for plain the library under
    # test, since its src/ffts_real.c is the unpatched one. Every number of both must exceed its pin
    o=$WORK/s8/real_c; mkdir -p "$o/src"; cp "$KSRC/ffts_real.c" "$o/src/"; st=0; n=0
    F=$(static_flags "$WORK/b/nmodel")
    # shellcheck disable=SC2086
    { patch -s -d "$o" -p1 --fuzz=0 < "$HERE/patches/model.patch" &&
        aarch64-linux-gnu-gcc $F -c "$o/src/ffts_real.c" -o "$o/ffts_real.c.o" && cp "$WORK/b/nmodel/libffts.a" "$o/libffts.a" &&
        (cd "$o" && aarch64-linux-gnu-ar r libffts.a ffts_real.c.o); } > "$o/log.txt" 2>&1 || st=1
    # shellcheck disable=SC2086
    r1=$(real_loop_c "$o/libffts.a" "$o/src/ffts_real.c" $F)
    # shellcheck disable=SC2046
    r2=$(real_loop_c "$WORK/b/lut/libffts.a" "$KSRC/ffts_real.c" $(static_flags "$WORK/b/lut"))
    for c in "$r1 $FUSED_MODEL 0 0" "$r2 0 0 0"; do
        read -r a1 a2 a3 w1 w2 w3 <<< "$c"
        for p in "$a1 $w1" "$a2 $w2" "$a3 $w3"; do if [ "${p% *}" -gt "${p#* }" ] 2> /dev/null; then n=$((n + 1)); else st=1; fi; done
    done
    [ "$n" = 6 ] || st=1
    verdict S8.model.real_c "$n" "$st" "the model and the plain library without patches/plain.patch, by the numbers of S2.model.real_c (fused multiply-adds of ffts_real.c.o, vector ones, lines that name the AdvSIMD loop): the model $r1 (pinned $FUSED_MODEL 0 0; model.patch alone applies, and the objects with fused operations are still $(fused_in "$o/libffts.a" | sed -E 's/:[0-9]+//g')), plain $r2 (pinned 0 0 0): $n of 6 numbers over their pins"
    # the registers of the inline assembly (S2.inline_asm): ASM_PLANTS, each in a copy of src/ffts_real.c
    mkdir -p "$WORK/s8/asm"; F=$(static_flags "$WORK/b/lut"); st=0; n=0; d=""
    w=$(tr ' ' '\n' <<< "$ASM_STMTS" | sed -n 's/^ffts_real\.c://p')
    while IFS='|' read -r -a E; do
        p=${E[0]}; f=$WORK/s8/asm/$p.txt
        nch=$(layout_mutate "$KSRC/ffts_real.c" "$WORK/s8/asm/$p.c" "${E[@]:2}")
        # shellcheck disable=SC2086
        s=0; asm_check "$WORK/s8/asm/$p.c" "$f" $F || s=$?
        a=$(asm_sum "$f"); r=unseen
        if [ "$s" = 0 ] && [ "$a" = "$w" ]; then r=clean; elif [ "$s" = 0 ] || [ "$s" = 1 ]; then r=red; fi
        if [ "$nch" = $(((${#E[@]} - 2) / 2)) ] && grep -qF -- "${E[1]}" "$f" && [ $r = "$([ "$p" = null ] && echo clean || echo red)" ]; then n=$((n + 1)); else st=1; fi
        d="$d; $p: $nch line(s), exit $s, $a, $(sed -n '2s/^  //p' "$f")"
    done <<< "$ASM_PLANTS"
    verdict S8.inline_asm "$n" "$st" "elf/inline_asm.py on copies of src/ffts_real.c with planted defects of its inline assembly, each red with its pinned finding or its number of statements (pinned $w), and on the unchanged copy: $n of $(grep -c . <<< "$ASM_PLANTS") as pinned${d}"
    # the plan-layout asserts, in a copy of the work tree's src/: each FFTS_PLAN_* value of ffts_asm_offsets.h changed
    # by 8 (on both architecture lines) must stop the AArch64 compile of S2.asserts and the ARM32 config A compile of
    # R.asserts with exactly that field's message
    mkdir -p "$WORK/s8/plant"; cp -a "$WORK/src/b/src" "$WORK/s8/plant/"
    P=$WORK/s8/plant/src
    f64=$(static_flags "$WORK/b/lut"); f32=$(static_flags "$WORK/b/ra32")
    st=0; n=0; d=""
    for fld in OFFSETS:offsets OE_WS:oe_ws EO_WS:eo_ws EE_WS:ee_ws I0:i0 I1:i1 N:N; do
        m=${fld%%:*}; nm=${fld#*:}
        plan_plus8 "FFTS_PLAN_$m" < "$WORK/src/b/src/ffts_asm_offsets.h" > "$P/ffts_asm_offsets.h"
        nch=$(diff "$WORK/src/b/src/ffts_asm_offsets.h" "$P/ffts_asm_offsets.h" | grep -c '^>' || true)
        for a in a64 a32; do
            case $a in a64) cc=aarch64-linux-gnu-gcc; fl=$f64 ;; *) cc=arm-linux-gnueabihf-gcc; fl=$f32 ;; esac
            # shellcheck disable=SC2086
            { s=0; $cc $fl -c "$P/ffts_static.c" -o "$WORK/s8/plant.o" > "$WORK/log/s8_offsets.$m.$a" 2>&1 || s=$?; }
            msg=$(grep -oE 'static assertion failed: "[^"]*"' "$WORK/log/s8_offsets.$m.$a" | sort -u | tr '\n' ';' || true)
            if [ "$nch" = 2 ] && [ -n "$fl" ] && [ "$s" != 0 ] && [ "$msg" = "static assertion failed: \"plan offset: $nm\";" ]; then
                n=$((n + 1))
            else st=1; d="$d; FFTS_PLAN_$m $a: $nch lines changed, exit $s, ${msg:-no static assertion failed}"; fi
        done
    done
    cp "$WORK/src/b/src/ffts_asm_offsets.h" "$P/ffts_asm_offsets.h"
    verdict S8.offsets "$n" "$st" "each of the 7 FFTS_PLAN_* values of src/ffts_asm_offsets.h changed by 8: $n of 14 compiles (AArch64 with the flags of the library under test, which define HAVE_NEON; ARM32 config A) stop with exactly that field's 'plan offset' assertion${d}"
    # the stride assert: the plan's offsets[] as 4-byte entries (int) must stop the AArch64 compile with the stride
    # message alone; the same plant without the stride assert compiles, so no other assert sees the defect
    sed 's/^    ptrdiff_t \*offsets;$/    int *offsets;/' "$WORK/src/b/src/ffts_internal.h" > "$P/ffts_internal.h"
    nch=$(diff "$WORK/src/b/src/ffts_internal.h" "$P/ffts_internal.h" | grep -c '^>' || true)
    # shellcheck disable=SC2086
    { s1=0; aarch64-linux-gnu-gcc $f64 -c "$P/ffts_static.c" -o "$WORK/s8/plant.o" > "$WORK/log/s8_stride.log" 2>&1 || s1=$?; }
    msg=$(grep -oE 'static assertion failed: "[^"]*"' "$WORK/log/s8_stride.log" | sort -u | tr '\n' ';' || true)
    sed '/^_Static_assert(sizeof(((ffts_plan_t \*) 0)->offsets\[0\]) == 8, /d' "$WORK/src/b/src/ffts_static.c" > "$P/ffts_static.c"
    nrm=$(diff "$WORK/src/b/src/ffts_static.c" "$P/ffts_static.c" | grep -c '^<' || true)
    # shellcheck disable=SC2086
    { s2=0; aarch64-linux-gnu-gcc $f64 -c "$P/ffts_static.c" -o "$WORK/s8/plant.o" > "$WORK/log/s8_stride_noassert.log" 2>&1 || s2=$?; }
    cp "$WORK/src/b/src/ffts_internal.h" "$WORK/src/b/src/ffts_static.c" "$P/"
    md=${msg%;}
    check S8.stride 1 "offsets[] of the plan as int ($nch line changed in src/ffts_internal.h): the AArch64 compile exits $s1 with ${md:-no static assertion failed}; without the stride assert ($nrm line removed) it exits $s2" \
        bash -c "[ '$nch' = 1 ] && [ $s1 != 0 ] && [ \"\$1\" = 'static assertion failed: \"offsets[] entries are 8 bytes\";' ] && [ '$nrm' = 1 ] && [ $s2 = 0 ]" _ "$msg"
    # --- the kernel gate
    # bad arguments of g1_check: each is fatal before any check (a misspelt kind would otherwise test ref)
    st=0; n=0; d=""
    for a in "arg_kind|unknown kind 'x8_t' in -k" "arg_pair|bad -k entry 'x8t': expected kind=provider" \
             "arg_mode|unknown mode 'isoo'" "arg_option|unknown option or missing argument: '-q'"; do
        nm=${a%%|*}; msg=${a#*|}
        rc=$(cat "$WORK/res/s3/s8.$nm.rc" 2> /dev/null || echo missing)
        if [ "$rc" = 1 ] && grep -qF "g1_check: $msg" "$WORK/res/s3/s8.$nm.err" 2> /dev/null && ! grep -q '^kernels:' "$WORK/res/s3/s8.$nm.txt" 2> /dev/null
        then n=$((n + 1)); else st=1; fi
        d="$d; ${nm#arg_}: exit $rc, '$(head -n 1 "$WORK/res/s3/s8.$nm.err" 2> /dev/null | cut -c1-70 || true)'"
    done
    verdict S8.oracle_args "$n" "$st" "g1_check with a misspelt kind (-k x8_t=port), a pair without '=' (-k x8t), an unknown mode (-m isoo) and an unknown option (-q) stops with exit 1 and its message before any check${d}"
    # one changed byte in a golden file: gen_golden.sh --check exits 3; the generated files exit 0
    mkdir -p "$WORK/s8/golden"
    cp "$WORK/g/golden_n32-1024.g1v" "$WORK/g/manifest_n32-1024.txt" "$WORK/s8/golden/"
    ln -sf "$WORK/g/golden_big.g1v" "$WORK/g/golden_huge.g1v" "$WORK/s8/golden/"
    c=$(od -An -tu1 -j 1000 -N 1 "$WORK/s8/golden/golden_n32-1024.g1v" | tr -d ' ')
    # shellcheck disable=SC2059
    printf "$(printf '\\%03o' $((c ^ 1)))" | dd of="$WORK/s8/golden/golden_n32-1024.g1v" bs=1 seek=1000 conv=notrunc 2> /dev/null
    nb=$({ cmp -l "$WORK/g/golden_n32-1024.g1v" "$WORK/s8/golden/golden_n32-1024.g1v" 2> /dev/null || true; } | wc -l)
    s1=0; r1=$(bash "$HERE/oracle/gen_golden.sh" --check "$WORK/s8/golden" 2>&1) || s1=$?
    s2=0; bash "$HERE/oracle/gen_golden.sh" --check "$WORK/g" > /dev/null 2>&1 || s2=$?
    check S8.golden 1 "golden_n32-1024.g1v with $nb byte changed: gen_golden.sh --check exits $s1 ($(grep -c 'FAILED' <<< "$r1" || true) file reported); the generated files: exit $s2" \
        bash -c "[ '$nb' = 1 ] && [ $s1 = 3 ] && [ $s2 = 0 ] && grep -q '^golden_n32-1024.g1v: FAILED' <<< \"\$1\"" _ "$r1"
    # one planted defect per rule of the two kernel scans, in copies of the committed e source (eo) and of the plain and
    # the committed x sources (plain, kern; the plant "fused" is one for the plain form only, whose rules allow no fused
    # operation; the numbers of the fused form are the mutants more01 and pair01...pair03 of mutants/fused.txt)
    for set in eo plain kern; do
        case $set in eo) plants=$KPLANT_EO; src=$KSRC/neon64_static_e.S ;; plain) plants=$KPLANT_X; src=$PXS ;;
                     *) plants=$(grep -v '^fused|' <<< "$KPLANT_X"); src=$KSRC/neon64_static_x.S ;; esac
        st=0; n=0; d=""
        while IFS='|' read -r nm bld fn op arg msg; do
            [ -n "$nm" ] || continue
            p=$WORK/s8/k_${set}_$nm
            F=(); [ "$bld" = plain ] || F=(-mbranch-protection=standard)
            s=0
            if kplant "$src" "$p.S" "$fn" "$op" "$arg" &&
               aarch64-linux-gnu-gcc "${F[@]}" -c -I"$WORK/src/b/src" "$p.S" -o "$p.o" > "$p.as.log" 2>&1; then
                case $set in eo) scan_eo "$p.o" e "$p.log" || s=$? ;; plain) scan_x "$p.o" "$p.log" plain || s=$? ;;
                             *) scan_x "$p.o" "$p.log" fused || s=$? ;; esac
                if [ "$s" = 1 ] && grep -qF -- "$msg" "$p.log"; then n=$((n + 1)); else st=1; d="$d; $nm: exit $s, '$msg' not reported"; fi
            else st=1; d="$d; $nm: the plant did not apply or did not assemble"; fi
        done <<< "$plants"
        r="with one planted defect each ($(cut -d'|' -f1 <<< "$plants" | tr '\n' ' ' | sed 's/ $//')): $n of $(grep -c . <<< "$plants") reported with their own violation${d}"
        case $set in
            eo) verdict S8.kern_eo "$n" "$st" "static_check_eo.py on copies of the e kernel $r" ;;
            plain) verdict S8.plain.kern_x "$n" "$st" "static_check_x48.py --form plain on copies of the plain x kernels $r" ;;
            *) verdict S8.kern_x "$n" "$st" "static_check_x48.py --form fused on copies of the committed x kernels $r" ;;
        esac
    done
    # Armv8.0-A vocabulary: an Armv8.1 instruction (sqrdmlah, FEAT_RDM) and an Armv8.1 directive
    s1=0; kplant "$KSRC/neon64_static_x.S" "$WORK/s8/x_rdm.S" neon_static_x4_f insert 'sqrdmlah v0.4s, v1.4s, v2.4s' || s1=9
    [ "$s1" = 9 ] || { arch_ok "$WORK/s8/x_rdm.S" "$WORK/src/b/src" "$WORK/log/s8_arch_rdm.log" || s1=$?; }
    s2=0; kplant "$KSRC/neon64_static_x.S" "$WORK/s8/x_arch.S" neon_static_x4_f insert '.arch armv8.1-a' || s2=9
    [ "$s2" = 9 ] || { arch_ok "$WORK/s8/x_arch.S" "$WORK/src/b/src" "$WORK/log/s8_arch_dir.log" || s2=$?; }
    m1=$(grep -c 'selected processor does not support' "$WORK/log/s8_arch_rdm.log" 2> /dev/null || true)
    m2=$(grep '^architecture directives:' "$WORK/log/s8_arch_dir.log" 2> /dev/null | sed 's/^architecture directives: //' || true)
    check S8.kern_armv80 2 "the x kernel with an Armv8.1 instruction (sqrdmlah): the vocabulary check exits $s1, GNU as: $m1 'selected processor does not support'; with a '.arch armv8.1-a' directive: exits $s2, directives $m2" \
        bash -c "[ $s1 = 1 ] && [ '$m1' -ge 1 ] && [ $s2 = 1 ] && [ '$m2' = '.arch armv8-a;.arch armv8.1-a;' ]"
    # a changed instruction (one fadd of x4_f made an fsub) in the plain and in the committed x source: the .text pins of
    # S1; the plain one also meets the data checks of S3
    s=9; r=-; s1=9; r1=-
    if [ -f "$WORK/s8/x_text.o" ]; then s=0; r=$(text_ok "$WORK/s8/x_text.o" px) || s=1; fi
    if kplant "$KSRC/neon64_static_x.S" "$WORK/s8/x_text_kern.S" neon_static_x4_f subst 'fadd v2.4s, v21.4s, v20.4s=>fsub v2.4s, v21.4s, v20.4s' &&
       aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$WORK/s8/x_text_kern.S" -o "$WORK/s8/x_text_kern.o" > "$WORK/log/s8_x_text_kern.log" 2>&1; then
        s1=0; r1=$(text_ok "$WORK/s8/x_text_kern.o" x) || s1=1
    fi
    st=0; { [ $s = 1 ] && [[ $r == '1940 B, sha256 '* ]] && [ $s1 = 1 ] && [[ $r1 == '1716 B, sha256 '* ]]; } || st=1
    verdict S8.text 2 "$st" "one fadd of x4_f changed to fsub: the .text check of S1 exits $s on the plain x kernels ($r; pinned 1940 B, sha256 42633fb02c9e92f8) and $s1 on the committed ones ($r1; pinned 1716 B, sha256 1afeee2b865f5053)"
    f=$WORK/res/s3/s8.data.txt
    rc=$(cat "$WORK/res/s3/s8.data.rc" 2> /dev/null || echo missing)
    sum=$(grep '^SUMMARY ' "$f" 2> /dev/null || true)
    xp=$(sed -nE 's/.* x4 ([0-9]+)\/([0-9]+) .*/\1 \2/p' <<< "$sum"); read -r xa xb <<< "${xp:-- -}"
    nfx=$({ [ "$xb" = - ] || echo $((xb - xa)); } 2> /dev/null || true)
    nfl=$(grep -c ' chain=FAIL first@#' "$f" 2> /dev/null || true); nx4=$(grep -c ' chain=FAIL first@#[0-9]*(x4 ' "$f" 2> /dev/null || true)
    check S8.oracle_data "${nfx:--}" "the same changed x4_f, -k x4=port -m both: exit $rc; $sum; $nfl transforms fail in chain mode, $nx4 first at an x4 call" \
        bash -c "[ '$rc' = 5 ] && [[ \"\$1\" == 'SUMMARY iso: e 6/6  o 6/6  x4 '*'/114  x8 96/96  x8_t 12/12 | chain '*'/12 transforms | '*' | 0 provider violations | MISMATCHES' ]] && [ -n '$nfx' ] && [ '$nfx' -gt 0 ] && [ '$nfl' -gt 0 ] && [ '$nx4' = '$nfl' ]" _ "$sum"
    # the pins of S0 and S1 and the plan-field cross-check of S2: a changed byte in copies of oracle/ref.c and of each
    # file of tools/upstream, and FFTS_PLAN_EO_WS changed by 8 in a copy of src/ffts_asm_offsets.h
    mkdir -p "$WORK/s8/pins/src"
    cp "$HERE/oracle/ref.c" "$HERE/oracle/ref.h" "$WORK/s8/pins/"
    sed -i '1s/$/ /' "$WORK/s8/pins/ref.c"
    s1=0; (cd "$WORK/s8/pins" && printf '%s\n' "$REF_SHA" | sha256sum --check --strict > "$WORK/log/s8_ref_sha.log" 2>&1) || s1=$?
    check S8.oracle_ref 1 "oracle/ref.c with one byte added: the sha256 check of S0 exits $s1 ($(grep -c 'FAILED' "$WORK/log/s8_ref_sha.log" || true) file reported)" \
        bash -c "[ $s1 = 1 ] && grep -q '^ref.c: FAILED' '$WORK/log/s8_ref_sha.log' && grep -q '^ref.h: OK' '$WORK/log/s8_ref_sha.log'"
    n=0; d=""
    for f in neon_static.s neon.s; do
        mkdir -p "$WORK/s8/pins/$f"; cp "$UPSTREAM"/*.s "$WORK/s8/pins/$f/"; sed -i '1s/^/ /' "$WORK/s8/pins/$f/$f"
        s=0; r=$(upstream_ok "$WORK/s8/pins/$f") || s=1
        if [ $s = 1 ] && [ "${r% *}" = 1 ]; then n=$((n + 1)); fi
        d="$d; $f: ${r% *} of 2 equal"
    done
    check S8.upstream "$n" "tools/upstream with one byte added to one of its files: the S1 comparison with b22d839 goes red on $n of 2${d}" [ "$n" = 2 ]
    # committed = regenerated (S1): a copy of the committed kernel sources with one byte of the o source changed, in its
    # first line (a comment, which neither the checkers nor the .text pins see)
    mkdir -p "$WORK/s8/pins/kern"
    cp "$KSRC"/neon64_static_{e,o,x}.S "$WORK/s8/pins/kern/"
    sed -i '1s/Clause$/ClausE/' "$WORK/s8/pins/kern/neon64_static_o.S"
    nb=$({ cmp -l "$KSRC/neon64_static_o.S" "$WORK/s8/pins/kern/neon64_static_o.S" 2> /dev/null || true; } | wc -l)
    r=$(kern_cmp "$WORK/s8/pins/kern"); n=${r%%;*}
    check S8.committed 1 "a copy of the committed kernel sources with $nb byte of neon64_static_o.S changed: the S1 comparison with the regenerated sources finds $n of 3 identical${r#"$n"}" \
        bash -c "[ '$nb' = 1 ] && [ '$n' = 2 ] && [[ \"\$1\" == '; o differs at '*', line 1' ]]" _ "${r#"$n"}"
    # the order table of the x8 and x8_t loop bodies (gen_x48.py --order), in both forms: the order read off the x8_f of
    # the committed source, or of the plain one, gives that source byte for byte (the null control); a table without one
    # line, one that lists a line twice, one that puts an fmul above the load of its operands and one that puts one of the
    # post-indexed twiddle loads above the load before it are refused, each with its reason, and no source is written
    st=0; n=0; d=""; nl=""
    for v in fused plain; do
        o=$WORK/s8/order/$v; mkdir -p "$o"
        case $v in fused) src=$KSRC/neon64_static_x.S ;; *) src=$PXS ;; esac
        awk '$1 == "ffts_a64_func" { f = ($2 == "neon_static_x8_f") } f && /^1:/ { b = 1; next } $1 == "b.ne" { b = 0 }
             f && b && /^\t[a-z]/ { sub(/.*\/\/ /, ""); sub(/:.*/, ""); print }' "$src" > "$o/null" || true
        nl="$nl, $(grep -c . "$o/null" || true) ($v)"
        grep -vx 1052 "$o/null" > "$o/missing" || true
        sed 's/^1052$/1045/' "$o/null" > "$o/twice"
        { echo 932; grep -vx 932 "$o/null" || true; } > "$o/value"
        awk '$1 == 937 { next } $1 == 924 { print 937 } { print }' "$o/null" > "$o/base"
        while IFS='|' read -r nm msg; do
            s=0; "${GENX[@]}" --form $v --order "$o/$nm" --out "$o/$nm.out" > "$o/$nm.log" 2>&1 || s=$?
            if [ "$nm" = null ]; then
                if [ "$s" = 0 ] && cmp -s "$o/null.out/x48.S" "$src"; then n=$((n + 1)); else st=1; d="$d; $v, null: exit $s, not the source"; fi
            elif [ "$s" = 1 ] && grep -qxF -- "neon_static_x8_f: the order $msg" "$o/$nm.log" && [ ! -e "$o/$nm.out/x48.S" ]; then n=$((n + 1))
            else st=1; d="$d; $v, $nm: exit $s, $(head -n 1 "$o/$nm.log" | cut -c1-120)"; fi
        done <<< "null|
missing|is not a permutation of the loop body: missing 1052
twice|is not a permutation of the loop body: missing 1052; twice 1045
value|breaks a dependency: line 932 before line 924, which it depends on (a vector value)
base|breaks a dependency: line 937 before line 924, which it depends on (x2)"
    done
    verdict S8.kern_order "$n" "$st" "gen_x48.py --order: the A32 lines${nl#,} read off the x8_f of the committed x source and of the plain one reproduce that source, and a table without a line, with a line twice, with an fmul above the load of its operands or with a post-indexed load above the one before it is refused with its reason: $n of 10${d}"
    # the final-state mode of check_x48.py (S1.plain.check, S1.final_state): the fixtures and plants of tests/gate/xfs/variants.py, each
    # derived from the plain x source or from the 1:1 form that gen_x48.py --one-to-one writes (ONE_SHA), and
    # assembled; a fixture must be EQUIVALENT in the final state under XFS_PRE and have its pinned verdict in the trace
    # mode, a plant must be refused by the final-state mode with its pinned findings (XFS_CASES)
    mkdir -p "$WORK/s8/xfs"
    s=0; "${GENX[@]}" --one-to-one --out "$WORK/s8/one" > "$WORK/log/s8_one.log" 2>&1 || s=$?
    h=$(sha256sum < "$WORK/s8/one/x48.S" 2> /dev/null | cut -c1-64 || true)
    if [ "$s" != 0 ] || [ "$h" != "$ONE_SHA" ]; then rm -f "$WORK/s8/one/x48.S"; fi
    XFSPY=(python3 -I -B "$HERE/xfs/variants.py")
    vl=$("${XFSPY[@]}" list 2> "$WORK/log/s8_xfs_list.log" || true)
    nf=0; np=0; sf=0; sp=0; df=""; dp=""
    if [ "$(cut -d' ' -f1 <<< "$vl" | sort)" != "$(cut -d'|' -f1 <<< "$XFS_CASES" | sort)" ]; then
        sf=1; sp=1; df="; variants.py lists $(cut -d' ' -f1 <<< "$vl" | tr '\n' ' ')- not the names of XFS_CASES"; dp=$df
    fi
    while IFS='|' read -r nm w1 w2; do
        [ -n "$nm" ] || continue
        p=$WORK/s8/xfs/$nm
        kind=$(awk -v n="$nm" '$1 == n { print $2 }' <<< "$vl")
        case $(awk -v n="$nm" '$1 == n { print $3 }' <<< "$vl") in
            plain) o=$PXS ;;
            one_to_one) o=$WORK/s8/one/x48.S ;;
            *) o=/dev/null ;;
        esac
        if [ "$w1" = EQUIVALENT ]; then want=fixture; else want=plant; fi
        e=""
        if [ "$kind" != "$want" ]; then e="variants.py calls it '${kind:-unknown}', XFS_CASES a $want"
        elif ! "${XFSPY[@]}" make "$nm" "$o" "$p.S" 2> "$p.make.log"; then
            e="refused: $(head -n 1 "$p.make.log" | cut -c1-120 || true)"
        else
            a=0; aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$p.S" -o "$p.o" > "$p.as.log" 2>&1 || a=$?
            s=0; fcheck plain "$p.S" "$p.fs.txt" || s=$?
            if [ "$want" = fixture ]; then
                t=0; xtrace "$p.S" "$p.tr.txt" x4,x8,x8_t || t=$?
                r=$(head -n 1 "$p.tr.txt")
                if [ "$t" = 0 ] && [[ $r == *': EQUIVALENT (memory trace '* ]]; then r=proven
                elif [ "$t" = 1 ] && [[ $r == *' finding(s)' ]]; then r=refused; else r=error; fi
                if ! { [ "$a" = 0 ] && [ "$s" = 0 ] && [ "$r" = "$w2" ]; }; then
                    e="assembler exit $a, final state exit $s, trace mode exit $t ($r, pinned $w2)"
                fi
            elif [ "$w2" = trace ]; then
                t=0; xtrace "$p.S" "$p.tr.txt" x4,x8,x8_t || t=$?
                if ! { [ "$a" = 0 ] && [ "$s" = 1 ] && [ "$t" = 1 ] && grep -qxF -- "   $w1" "$p.fs.txt" && grep -qxF -- "   $w1" "$p.tr.txt"; }; then
                    e="assembler exit $a, final state exit $s, trace mode exit $t, $(sed -n 2p "$p.fs.txt" | cut -c1-120 || true)"
                fi
            elif ! { [ "$a" = 0 ] && [ "$s" = 1 ] && grep -qF -- "$w1" "$p.fs.txt" && { [ "$w2" = - ] || grep -qF -- "$w2" "$p.fs.txt"; }; }; then
                e="assembler exit $a, final state exit $s, $(sed -n 2p "$p.fs.txt" | cut -c1-120 || true)"
            fi
        fi
        if [ "$want" = fixture ]; then
            if [ -z "$e" ]; then nf=$((nf + 1)); else sf=1; df="$df; $nm: $e"; fi
        elif [ -z "$e" ]; then np=$((np + 1)); else sp=1; dp="$dp; $nm: $e"; fi
    done <<< "$XFS_CASES"
    verdict S8.xfs_fixture "$nf" "$sf" "the final-state mode of check_x48.py on the fixtures of tests/gate/xfs/variants.py ($(grep '|EQUIVALENT|' <<< "$XFS_CASES" | cut -d'|' -f1 | tr '\n' ' ' | sed 's/ $//'): the 1:1 form of gen_x48.py, sha256 ${h:0:16}... as pinned, that form with the stores of x8 and x8_t reordered, and the plain x source with them reordered): $nf of $(grep -c '|EQUIVALENT|' <<< "$XFS_CASES") EQUIVALENT under the pinned preconditions, with their pinned verdict in the trace mode (which proves the 1:1 form and refuses the reordered ones) and assembled${df}"
    verdict S8.xfs_plant "$np" "$sp" "the same mode on its plants ($(grep -v '|EQUIVALENT|' <<< "$XFS_CASES" | cut -d'|' -f1 | tr '\n' ' ' | sed 's/ $//')): $np of $(grep -vc '|EQUIVALENT|' <<< "$XFS_CASES") assembled and refused with their pinned findings, of the whole-function walk at n = 32 and of the induction step, those with hidden instructions (hide_*) by their statements and by the trace mode too${dp}"
    # check_eo.py (S1.final_state_eo): the fixtures and plants of tests/gate/eofs/variants.py, each derived from the
    # committed e or o source and assembled; a fixture must be EQUIVALENT under EOFS_PRE and refused by gen_dsplit.py
    # --check-asm (the two-leaf D-split form only), a plant refused by check_eo.py at exactly its pinned plans and with
    # its pinned finding (EOFS_CASES)
    mkdir -p "$WORK/s8/eofs"
    EOFSPY=(python3 -I -B "$HERE/eofs/variants.py")
    vl=$("${EOFSPY[@]}" list 2> "$WORK/log/s8_eofs_list.log" || true)
    nf=0; np=0; sf=0; sp=0; df=""; dp=""
    if [ "$(cut -d' ' -f1 <<< "$vl" | sort)" != "$(cut -d'|' -f1 <<< "$EOFS_CASES" | sort)" ]; then
        sf=1; sp=1; df="; variants.py lists $(cut -d' ' -f1 <<< "$vl" | tr '\n' ' ')- not the names of EOFS_CASES"; dp=$df
    fi
    while IFS='|' read -r nm w1 w2; do
        [ -n "$nm" ] || continue
        p=$WORK/s8/eofs/$nm
        kind=$(awk -v n="$nm" '$1 == n { print $2 }' <<< "$vl")
        k=$(awk -v n="$nm" '$1 == n { print $3 }' <<< "$vl")
        if [ "$w1" = EQUIVALENT ]; then want=fixture; else want=plant; fi
        e=""
        if [ "$kind" != "$want" ] || [[ "$k" != [eo] ]]; then e="variants.py calls it '${kind:-unknown} ${k:-?}', EOFS_CASES a $want"
        elif ! "${EOFSPY[@]}" make "$nm" "$KSRC/neon64_static_$k.S" "$p.S" 2> "$p.make.log"; then
            e="refused: $(head -n 1 "$p.make.log" | cut -c1-120 || true)"
        else
            a=0; aarch64-linux-gnu-gcc -c -I"$WORK/src/b/src" "$p.S" -o "$p.o" > "$p.as.log" 2>&1 || a=$?
            s=0; eocheck "$p.S" "$k" "$p.fs.txt" || s=$?
            if [ "$want" = fixture ]; then
                t=0; python3 -I -B "$WORK/src/b/tools/neon64/gen_dsplit.py" --src "$A32SRC" --func "$k" \
                    --check-asm "$p.S" --include-dir "$WORK/src/b/src" --cpp gcc > "$p.tr.txt" 2>&1 || t=$?
                if ! { [ "$a" = 0 ] && [ "$s" = 0 ] && [ "$t" = 1 ] && head -n 1 "$p.tr.txt" | grep -q ' finding(s)$'; }; then
                    e="assembler exit $a, check_eo.py exit $s, gen_dsplit.py --check-asm exit $t"
                fi
            elif ! { [ "$a" = 0 ] && [ "$s" = 1 ] && grep -qxF -- "   $w1" "$p.fs.txt" && grep -qF -- "$w2" "$p.fs.txt"; }; then
                e="assembler exit $a, check_eo.py exit $s, $(sed -n 2p "$p.fs.txt" | cut -c1-120 || true)"
            fi
        fi
        if [ "$want" = fixture ]; then
            if [ -z "$e" ]; then nf=$((nf + 1)); else sf=1; df="$df; $nm: $e"; fi
        elif [ -z "$e" ]; then np=$((np + 1)); else sp=1; dp="$dp; $nm: $e"; fi
    done <<< "$EOFS_CASES"
    verdict S8.eofs_fixture "$nf" "$sf" "check_eo.py on the fixtures of tests/gate/eofs/variants.py, derived from the committed e and o sources ($(grep '|EQUIVALENT|' <<< "$EOFS_CASES" | cut -d'|' -f1 | tr '\n' ' ' | sed 's/ $//'): stores reordered, the scatter's stp q as two str q and the dup .2d as an element insert, every two-leaf tail run before its four-leaf loop): $nf of $(grep -c '|EQUIVALENT|' <<< "$EOFS_CASES") EQUIVALENT under the pinned preconditions, refused by gen_dsplit.py --check-asm and assembled${df}"
    verdict S8.eofs_plant "$np" "$sp" "check_eo.py on its plants ($(grep -v '|EQUIVALENT|' <<< "$EOFS_CASES" | cut -d'|' -f1 | tr '\n' ' ' | sed 's/ $//')): $np of $(grep -vc '|EQUIVALENT|' <<< "$EOFS_CASES") assembled and refused at exactly their pinned plans (four-leaf body plants only where their loop runs a four-leaf iteration, tail and no-tail plants only at their parity of i0 or i1) with their pinned findings, those with hidden instructions (hide_*) by their statements${dp}"
    plan_plus8 FFTS_PLAN_EO_WS < "$WORK/src/b/src/ffts_asm_offsets.h" > "$WORK/s8/pins/src/ffts_asm_offsets.h"
    pe=$(plan_offsets aarch64-linux-gnu-gcc "$WORK/s8/pins/src" | awk -v want=" $PLAN_E " 'index(want, " " $1 " ") { print $2 }' | sort -n | tr '\n' ' ' | sed 's/ $//')
    check S8.kern_plan 1 "FFTS_PLAN_EO_WS changed by 8 in a copy of src/ffts_asm_offsets.h: the e plan fields lie at $pe, the S2 cross-check against $PLAN_E_OFFS fails" \
        bash -c "[ -n '$pe' ] && [ '$pe' != '$PLAN_E_OFFS' ]"
    # kernels that the data oracle alone does not see: d9 written (callee-saved), FPCR.FZ set
    kdata="SUMMARY iso: e 6/6  o 6/6  x4 114/114  x8 96/96  x8_t 12/12 | chain 12/12 transforms | "
    for p in d9:x4:d9 fz:x8:FPCR; do
        IFS=: read -r nm kk reg <<< "$p"
        f=$WORK/res/s3/s8.$nm.txt
        rc=$(cat "$WORK/res/s3/s8.$nm.rc" 2> /dev/null || echo missing)
        cl=$(grep '^CANARY port:' "$f" 2> /dev/null || true)
        nv=$(sed -nE "s/.*\), ([0-9]+) violations \(.*/\1/p" <<< "$cl")
        kv=$(sed -nE "s/.* violations \(.*[(, ]$kk ([0-9]+)[,)].*/\1/p" <<< "$cl")
        sum=$(grep '^SUMMARY ' "$f" 2> /dev/null || true)
        fl=$(grep -m 1 '^CANARY: violation' "$f" 2> /dev/null || true)
        check "S8.${nm}_canary" "${nv:--}" "the plain x kernels with $([ "$nm" = d9 ] && echo 'd9 written in x4_f' || echo 'FPCR.FZ set in x8_f'), every kind port, -m both: exit $rc; data: $(grep -c '^N=.* chain=ok (' "$f" 2> /dev/null || true) transforms ok, $(sed -E 's/.*\| ([A-Z -]+)$/\1/' <<< "$sum"); canary: $nv violations, all in $kk ($kv), first: ${fl:0:120}" \
            bash -c "[ '$rc' = 5 ] && [[ \"\$1\" == '$kdata'*' provider violations | VIOLATIONS' ]] && [ -n '$nv' ] && [ '$nv' -gt 0 ] && [ '$kv' = '$nv' ] && [[ \"\$2\" == *'$reg'* ]]" _ "$sum" "$fl"
    done
    s=0; scan_x "$WORK/s8/x_fz.o" "$WORK/log/s8_fz_scan.txt" plain || s=$?
    r=$(s2_scan aarch64-linux-gnu-objdump "$WORK/s8/x_fz.o" || true); read -r _ _ cf _ <<< "$r"
    check S8.fz_scan 2 "the same FPCR.FZ kernel in the static checks: static_check_x48.py exits $s ($(grep -c 'S2 system register access' "$WORK/log/s8_fz_scan.txt" 2> /dev/null || true) system register accesses reported); the instruction scan of S2 counts $cf FPCR accesses" \
        bash -c "[ $s = 1 ] && [ \"\$(grep -c 'S2 system register access' '$WORK/log/s8_fz_scan.txt')\" -ge 2 ] && [ '$cf' = 2 ]"
    # a read past the region (iso: the inaccessible page above faults, the crash names the record) and a write past it
    # (chain: blamed on the call that makes it, as a change outside its region)
    f=$WORK/res/s3/s8.overread.txt
    rc=$(cat "$WORK/res/s3/s8.overread.rc" 2> /dev/null || echo missing)
    cr=$(grep -m 1 '^CRASH:' "$f" 2> /dev/null || true)
    check S8.overread 1 "x4_f reading 16 bytes past its region, -k x4=port -m iso: exit $rc; ${cr:-no CRASH line}" \
        bash -c "[ '$rc' = 139 ] && [[ \"\$1\" == 'CRASH: signal 11 in the kernel call iso x4 N='*' place=above '* ]] && [ \"\$(grep '^calling ' '$f' | tail -n 1)\" = \"calling \${1#CRASH: signal 11 in the kernel call }\" ]" _ "$cr"
    f=$WORK/res/s3/s8.oorwrite.txt
    rc=$(cat "$WORK/res/s3/s8.oorwrite.rc" 2> /dev/null || echo missing)
    nfl=$(grep -c ' chain=FAIL first@#' "$f" 2> /dev/null || true); nx4=$(grep -c ' chain=FAIL first@#[0-9]*(x4 ' "$f" 2> /dev/null || true)
    nov=$(grep -cE '^    chain: first divergence at call #[0-9]+ \(x4 .*: meta ok, 0/32 words differ, 4 words changed outside the region$' "$f" 2> /dev/null || true)
    check S8.oorwrite "$nfl" "x4_f writing 16 bytes past its region, -k x4=port -v -m chain: exit $rc; $nfl transforms fail, $nx4 first at an x4 call, $nov of them as 4 words changed outside the region with the region itself bit-exact; $(grep -c '^CRASH:' "$f" 2> /dev/null || true) crash" \
        bash -c "[ '$rc' = 5 ] && [ '$nfl' -gt 0 ] && [ '$nx4' = '$nfl' ] && [ '$nov' = '$nfl' ] && ! grep -q '^CRASH:' '$f'"
    # --- the union harnesses (S4), each control on a small dump of its own (writer arguments S4_CARGS)
    S4C=$WORK/res/s4
    wrc() { cat "$S4C/$1.a32.rc" 2> /dev/null || echo missing; }
    crc() { cat "$S4C/$1.rc" 2> /dev/null || echo missing; }
    # o loading eo_ws where it must load oe_ws: the distinct eo_ws contents change the forward outputs (data, no fault)
    f=$S4C/c_o.eows; rc=$(crc c_o.eows); sum=$(s4_sum c_o.eows o); nf=$(s4_fails "$sum")
    nff=$(grep -cE '^N=.* fwd .* FAIL$' "$f.txt" 2> /dev/null || true); nfi=$(grep -cE '^N=.* inv .* FAIL$' "$f.txt" 2> /dev/null || true)
    nfw=$(grep -cE '^N=.* fwd ' "$f.txt" 2> /dev/null || true)
    ndz=$(grep -E '^N=.* FAIL$' "$f.txt" 2> /dev/null | grep -cE ' L0 diff=0 | L1 diff=0 ' || true)
    check S8.s4_eows "${nf:--}" "the o kernel loading eo_ws instead of oe_ws (forward), the o harness (writer exit $(wrc c_o)): exit $rc; $nff of $nfw forward and $nfi inverse configurations fail, $ndz of the failures without a data difference in both layouts; ${sum:-no SUMMARY line}" \
        bash -c "[ '$(wrc c_o)' = 0 ] && [ '$rc' = 1 ] && [ -n '$nf' ] && [ '$nf' -gt 0 ] && [ '$nff' = '$nf' ] && [ '$nfi' = 0 ] && [ '$ndz' = 0 ] && ! grep -q '^SIGSEGV' '$f.txt'"
    # e with i0 and i1 swapped: real e plans have i0 == i1 (V0 passes), the synthetic plans (V1 i1 = 0, V2 i0 != i1) fail
    f=$S4C/c_e.i0i1; rc=$(crc c_e.i0i1)
    nch=$(diff "$KSRC/neon64_static_e.S" "$WORK/s8/s4_i0i1.S" 2> /dev/null | grep -c '^>' || true)
    nv0=$(grep -cE '^N=.* V0 .* ok$' "$f.txt" 2> /dev/null || true); nv0f=$(grep -cE '^N=.* V0 .* FAIL$' "$f.txt" 2> /dev/null || true)
    nsf=$(grep -cE '^N=.* V[12] .* FAIL$' "$f.txt" 2> /dev/null || true)
    sg=$(grep -m 1 '^SIGSEGV' "$f.txt" 2> /dev/null || true)
    check S8.s4_i0i1 "$nv0" "the e kernel with the loads of i0 and i1 swapped ($nch lines changed, forward), the e harness (writer exit $(wrc c_e)): exit $rc; $nv0 real-plan (V0) configurations pass, $nv0f fail; $nsf synthetic-plan configurations fail${sg:+; $sg}" \
        bash -c "[ '$(wrc c_e)' = 0 ] && [ '$nch' = 3 ] && [ '$rc' != 0 ] && [ '$nv0' -gt 0 ] && [ '$nv0f' = 0 ] && { [ '$nsf' -gt 0 ] || [[ \"\$1\" == *' during: N='*' V'[12]' '* ]]; }" _ "$sg"
    # the parity grid: one plant per loop on a path that no real plan takes (o's OO and EE2 tails, odd i1; the no-tail
    # exits of e's EE, OO and EE2 and of o's EE, even i0 or i1): every real-plan configuration passes, and the grid
    # refuses the plant only at its parity, with failing forward configurations or a fault during the first one
    st=0; n=0; d=""
    for c in o:oo_tail:i1:1 o:ee2_tail:i1:1 o:ee_exit:i0:0 e:ee_exit:i0:0 e:oo_exit:i1:0 e:ee2_exit:i1:0; do
        IFS=: read -r k p fld par <<< "$c"
        f=$S4C/c_$k.g_$p.txt; rc=$(crc "c_$k.g_$p")
        nr=$(grep -E '^N=' "$f" 2> /dev/null | grep -vcE '^N=[0-9]+ +(fwd|inv) G ' || true)
        nrf=$(grep -E '^N=' "$f" 2> /dev/null | grep -vE '^N=[0-9]+ +(fwd|inv) G ' | grep -c ' FAIL$' || true)
        ngf=$(grep -cE '^N=[0-9]+ +(fwd|inv) G .* FAIL$' "$f" 2> /dev/null || true)
        # failing grid lines that are not forward or not at the plant's parity of i0 or i1
        nbad=$(grep -E '^N=[0-9]+ +(fwd|inv) G .* FAIL$' "$f" 2> /dev/null | sed -nE "s/^N=[0-9]+ +(fwd|inv) G .* $fld=([0-9]+) .*/\1 \2/p" |
               awk -v p="$par" '$1 != "fwd" || $2 % 2 != p { b++ } END { print b + 0 }' || true)
        sg=$(grep -m 1 '^SIGSEGV' "$f" 2> /dev/null || true)
        sv=$(sed -nE "s/^SIGSEGV at .* during: N=[0-9]+ fwd G .* $fld=([0-9]+)( .*)?$/\1/p" <<< "$sg")
        ok=1
        if [ "$(wrc "c_$k")" = 0 ] && [ "$nr" -gt 0 ] && [ "$nrf" = 0 ] && [ "$nbad" = 0 ]; then
            if [ "$rc" = 1 ] && [ "${ngf:-0}" -gt 0 ] && [ -z "$sg" ]; then ok=0
            elif [ "$rc" = 139 ] && [ -n "$sv" ] && [ $((sv % 2)) = "$par" ]; then ok=0; fi
        fi
        if [ "$ok" = 0 ]; then n=$((n + 1)); else st=1; fi
        d="$d; ${k}_$p: exit $rc, real plans $nr configurations, $nrf failing; grid $ngf failing, $nbad of them inverse or not at $([ "$par" = 1 ] && echo odd || echo even) $fld${sg:+, fault in ${sg#* region=}}"
    done
    verdict S8.s4_grid "$n" "$st" "one plant per loop of e_f and o_f on a path that no real plan takes (o: the two-leaf tails of OO and EE2, an fadd made fsub; the no-tail exits of e's EE, OO and EE2 and of o's EE, the tbz made a nop), each harness on its small dump with the parity grid: every real-plan configuration passes, the grid refuses each plant only at its parity of i0 or i1, forward$d"
    # x4 rounding its data pointer down to 16 bytes: invisible at base offsets 64 and 16, every forward x4
    # configuration fails at 4
    st=0; d=""
    for o in 64 16 4; do
        rc=$(crc "c_x.align$o"); sum=$(s4_sum "c_x.align$o" x48); nf=$(s4_fails "$sum")
        x4f=$(sed -nE 's/^x4 +n=16 +fwd: +([0-9]+) configs, .*failing configs ([0-9]+)$/\1 \2/p' "$S4C/c_x.align$o.txt" 2> /dev/null)
        case $o in 4) { [ "$rc" = 1 ] && [ -n "$nf" ] && [ "$nf" -gt 0 ] && [ "$x4f" = "$nf $nf" ]; } || st=1 ;;
                   *) { [ "$rc" = 0 ] && [ "$nf" = 0 ]; } || st=1 ;; esac
        d="$d; base offset $o B: exit $rc, ${nf:-?} failing configurations (x4 forward: ${x4f:-?} configurations, failing)"
    done
    [ "$(wrc c_x)" = 0 ] || st=1
    verdict S8.s4_align 3 "$st" "the x4 kernel rounding its data pointer down to 16 bytes (forward), the x harness (writer exit $(wrc c_x))$d"
    # d9 written (callee-saved) by the e, o and x4 kernels: the harness canary of each union harness, data bit-exact
    st=0; d=""
    for c in o:o e:e x:x48; do
        k=${c%%:*}; hn=${c#*:}; f=$S4C/c_$k.d9
        rc=$(crc "c_$k.d9"); sum=$(s4_sum "c_$k.d9" "$hn"); nf=$(s4_fails "$sum")
        if [ "$k" = x ]; then
            nfw=$(sed -nE 's/^x4 +n=16 +fwd: +([0-9]+) configs, .*/\1/p' "$f.txt" 2> /dev/null)
            nc=$(sed -nE 's/^SUMMARY x4  : .*, ABI\/FPCR canary ([0-9]+), image .*/\1/p' "$f.txt" 2> /dev/null)
            fl=$(grep -m 1 '^  FAIL x4 ' "$f.txt" 2> /dev/null || true)
            ok=0; [ -n "$nf" ] && [ "$nf" -gt 0 ] && [ "$nf" = "$nfw" ] && [ "$nc" = "$nf" ] && [[ $fl == *'words differing 0 (0 bits)'*'canary 402000' ]] || ok=1
        else
            nfw=$(grep -cE '^N=.* fwd ' "$f.txt" 2> /dev/null || true)
            nc=$(grep -E '^N=.* FAIL$' "$f.txt" 2> /dev/null | grep -c ' L0 diff=0 (0 bits) L1 diff=0 (0 bits) ref diff=0 .* canary 2000/2000 ' || true)
            fl=$(grep -m 1 -E '^N=.* FAIL$' "$f.txt" 2> /dev/null | sed -E 's/.*(canary [0-9a-f/]+).*/\1/' || true)
            ok=0; [ -n "$nf" ] && [ "$nf" -gt 0 ] && [ "$nf" = "$nfw" ] && [ "$nc" = "$nf" ] || ok=1
        fi
        { [ "$(wrc "c_$k")" = 0 ] && [ "$rc" = 1 ] && [ "$ok" = 0 ]; } || st=1
        d="$d; ${S4_SRC[$k]}: exit $rc, ${nf:-?} failing of ${nfw:-?} forward configurations, ${nc:-?} with only the canary (d9) flagged${fl:+, first: ${fl#  }}"
    done
    verdict S8.s4_d9 3 "$st" "the e, o and x4 kernels writing d9 (forward), each in its union harness: the canary flags d9 in every forward configuration and the data stay bit-exact$d"
    # x4 writing 16 bytes past its data: at base offset 64 the guard page after the data faults (named), at 16 the
    # write lands in the gap before the guard page (L0) and in the red zone (L1) and the byte check sees it
    f=$S4C/c_x.oob64; r1=$(crc c_x.oob64); sg=$(grep -m 1 '^SIGSEGV' "$f.txt" 2> /dev/null || true)
    f=$S4C/c_x.oob16; r2=$(crc c_x.oob16); sum=$(s4_sum c_x.oob16 x48); nf=$(s4_fails "$sum")
    nfw=$(sed -nE 's/^x4 +n=16 +fwd: +([0-9]+) configs, .*/\1/p' "$f.txt" 2> /dev/null)
    nm=$(sed -nE 's/^SUMMARY x4  : .*, differing words 0, .*, red zone\/gap\/ws ([0-9]+), failing configs [0-9]+$/\1/p' "$f.txt" 2> /dev/null)
    fl=$(grep -m 1 '^  FAIL x4 ' "$f.txt" 2> /dev/null || true)
    check S8.s4_guard 2 "the x4 kernel writing 16 bytes past its data (forward), the x harness (writer exit $(wrc c_x)): base offset 64 B exit $r1, ${sg:-no SIGSEGV line}; base offset 16 B exit $r2, ${nf:-?} failing of ${nfw:-?} forward x4 configurations, ${nm:-?} with bytes changed outside the buffers and no data difference${fl:+, first: ${fl#  }}" \
        bash -c "[ '$(wrc c_x)' = 0 ] && [ '$r1' = 139 ] && [[ \"\$1\" == 'SIGSEGV at '*' region=data_L0_end during: x4 n=16 fwd P0 T0 rep 0' ]] && [ '$r2' = 1 ] && [ -n '$nf' ] && [ '$nf' -gt 0 ] && [ '$nf' = '$nfw' ] && [ '$nm' = '$nf' ] && ! grep -q '^SIGSEGV' '$f.txt'" _ "$sg"
    # --- the mutants (mutants/), each judged with S1's comparison with the pinned sources left out: the symbolic
    # checker of S1 (C) and the static checks of S2 here, the oracle of S3 (golden_n32-1024, golden_big) and the union
    # harness at base offset 64 B (S4) and in its special-value mode (S5) from the harness runs; mutants.py classifies the
    # results and compares them with the pinned verdicts of mutants/verdicts.txt
    MR=$WORK/res/m
    while read -r nm f _; do
        [ -n "$nm" ] && [ "$(cat "$MR/$nm.prep" 2> /dev/null)" = ok ] || continue
        s=0
        case $f in
            x) xcheck "$WORK/m/$nm.S" "$MR/$nm.c.txt" || s=$? ;;
            *) python3 -I -B "$WORK/src/b/tools/neon64/check_eo.py" --src "$A32SRC" --func "$f" \
                   --asm "$WORK/m/$nm.S" --include-dir "$WORK/src/b/src" --cpp gcc > "$MR/$nm.c.txt" 2>&1 || s=$? ;;
        esac
        echo "$s" > "$MR/$nm.c.rc"
        s=0
        case $f in x) scan_x "$WORK/m/$nm.o" "$MR/$nm.s2k.txt" plain || s=$? ;; *) scan_eo "$WORK/m/$nm.o" "$f" "$MR/$nm.s2k.txt" || s=$? ;; esac
        echo "$s" > "$MR/$nm.s2k.rc"
        s2_scan aarch64-linux-gnu-objdump "$WORK/m/$nm.o" > "$MR/$nm.s2i.txt" || true
        s=0; arch_ok "$WORK/m/$nm.S" "$WORK/src/b/src" "$MR/$nm.s2a.txt" || s=$?
        echo "$s" > "$MR/$nm.s2a.rc"
    done <<< "$MLIST"
    sj=0; "${MUTPY[@]}" judge "$MTAB" "$MVER" "$MR" "$MTIER" > "$WORK/log/s8_mutants.txt" 2>&1 || sj=$?
    grep -v '^FAMILY ' "$WORK/log/s8_mutants.txt" | sed 's/^MUT //' | indent
    for c in "o:the o kernel" "e:the e kernel" "x:the plain x4, x8 and x8_t kernels" \
             "lib:four more defects of the plain x kernels" \
             "equiv:the equivalent rewrite (every semantic check passes; the static scan refuses the form)" \
             "null:the unmutated kernels through the same driver (every stage passes)"; do
        fam=${c%%:*}
        read -r a n <<< "$(awk -v f="$fam" '$1 == "FAMILY" && $2 == f { print $3, $4 }' "$WORK/log/s8_mutants.txt")"
        check "S8.mut_$fam" "${n:--}" "mutants/ ($MTIER tier), $(cut -d: -f2- <<< "$c"): ${a:-?} of ${n:-?} give exactly their pinned verdicts in C, S2, S3 (golden_n32-1024, golden_big), S4 and S5 (judge exit $sj)" \
            bash -c "[ -n '$n' ] && [ '$a' = '$n' ] && ! grep -qE '^MUT [^ ]+ $fam [^ ]+ DIFF' '$WORK/log/s8_mutants.txt'"
    done
    # the driver's own controls: an anchor that no longer matches (the anchored instruction changed in a copy of the S1 o
    # source, as a generator change would) and an anchor that matches twice (the anchored line duplicated) are refused;
    # a refused mutant is judged "refused" in every stage, which differs from its pins
    mkdir -p "$WORK/s8/mut"
    st=0; d=""
    kplant "$KSRC/neon64_static_o.S" "$WORK/s8/mut/drift.S" neon_static_o_i subst 'fmul v10.2s, v2.2s, v17.2s=>fmul v10.2s, v2.2s, v18.2s' || st=1
    kplant "$KSRC/neon64_static_o.S" "$WORK/s8/mut/twice.S" neon_static_o_i insert 'fmul v10.2s, v2.2s, v17.2s // 474: a second copy of the anchored line' || st=1
    for p in drift:0 twice:2; do
        s=0; r=$("${MUTPY[@]}" apply "$MTAB" o01 "$WORK/s8/mut/${p%%:*}.S" "$WORK/s8/mut/${p%%:*}.out.S" 2>&1) || s=$?
        [ "$s" = 1 ] && grep -q "matches ${p#*:} lines, not exactly one" <<< "$r" && [ ! -e "$WORK/s8/mut/${p%%:*}.out.S" ] || st=1
        d="$d; anchor ${p%%:*}: exit $s, ${r:0:140}"
    done
    cp -rs "$MR" "$WORK/s8/mut/res"
    rm -f "$WORK/s8/mut/res/o01.prep"; echo refused > "$WORK/s8/mut/res/o01.prep"
    s=0; "${MUTPY[@]}" judge "$MTAB" "$MVER" "$WORK/s8/mut/res" "$MTIER" > "$WORK/s8/mut/judge.txt" 2>&1 || s=$?
    l=$(grep '^MUT o01 ' "$WORK/s8/mut/judge.txt" || true)
    nd=$(grep -c '^MUT .* DIFF ' "$WORK/s8/mut/judge.txt" || true)
    [ "$s" = 1 ] && [ "$nd" = 1 ] && [[ $l == 'MUT o01 o mutant DIFF C=refused S2=refused '* ]] || st=1
    d="$d; o01 refused: judge exit $s, $nd mutant(s) differ: ${l:0:100}"
    verdict S8.mut_anchor 3 "$st" "mutants.py refuses a mutant whose anchor matches no line or two lines, and judges a refused mutant 'refused' in every stage${d}"
    # --- the committed x kernels, the fused form (the criteria S8.fused.*). Their mutants (mutants/fused.txt) are judged
    # as those above: C is the final-state mode with --form fused, S2 the static scan with the rules of that form, the
    # instruction scan with exactly FUSED_OPS fused multiply-adds, and the Armv8.0-A vocabulary
    while read -r nm _; do
        [ -n "$nm" ] && [ "$(cat "$MR/$nm.prep" 2> /dev/null)" = ok ] || continue
        s=0; fcheck fused "$WORK/m/$nm.S" "$MR/$nm.c.txt" || s=$?
        echo "$s" > "$MR/$nm.c.rc"
        s=0; scan_x "$WORK/m/$nm.o" "$MR/$nm.s2k.txt" fused || s=$?
        echo "$s" > "$MR/$nm.s2k.rc"
        s2_scan aarch64-linux-gnu-objdump "$WORK/m/$nm.o" > "$MR/$nm.s2i.txt" || true
        s=0; arch_ok "$WORK/m/$nm.S" "$WORK/src/b/src" "$MR/$nm.s2a.txt" || s=$?
        echo "$s" > "$MR/$nm.s2a.rc"
    done <<< "$FLIST"
    sj=0; "${MUTPY[@]}" judge "$FTAB" "$FVER" "$MR" "$MTIER" --fused-ops "$FUSED_OPS" > "$WORK/log/s8_fused_mutants.txt" 2>&1 || sj=$?
    grep -v '^FAMILY ' "$WORK/log/s8_fused_mutants.txt" | sed 's/^MUT //' | indent
    for c in "round:the wrong product of a sum rounded" "swap:an fmla made an fmls, or the reverse" \
             "pair:one sum left with two rounded products" "read:one reader of a negated sum with the fadd or fsub of the A32 source" \
             "ulp:one lane one unit in the last place larger" "order:the operands of one instruction in another order (only C sees it)" \
             "more:a fused operation more, whose result nothing reads" \
             "equiv:the equivalent rewrite (every semantic check passes; the static scan refuses the form)" \
             "null:the unmutated committed x kernels through the same driver (every stage passes)"; do
        fam=${c%%:*}
        read -r a n <<< "$(awk -v f="$fam" '$1 == "FAMILY" && $2 == f { print $3, $4 }' "$WORK/log/s8_fused_mutants.txt")"
        check "S8.fused.mut_$fam" "${n:--}" "mutants/fused.txt ($MTIER tier), ${c#*:}: ${a:-?} of ${n:-?} give exactly their pinned verdicts in C, S2, S3 (the references of S3.kern.refs), S4 and S5 (judge exit $sj)" \
            bash -c "[ -n '$n' ] && [ '$a' = '$n' ] && ! grep -qE '^MUT [^ ]+ $fam [^ ]+ DIFF' '$WORK/log/s8_fused_mutants.txt'"
    done
    # each form is refused by the checks of the other one: the checkers of the fused form on the plain source, those of
    # the plain form on the committed source; and the count per function of S2.neon_fused sees one fmla less (mutant
    # pair01)
    mkdir -p "$WORK/s8/fused"
    o=$WORK/s8/fused; st=0; n=0; d=""
    s0=0; fcheck fused "$PXS" "$o/plain.fused.txt" || s0=$?
    s1=0; fcheck plain "$KSRC/neon64_static_x.S" "$o/fused.plain.txt" || s1=$?
    s2=0; xtrace "$KSRC/neon64_static_x.S" "$o/fused.trace.txt" x4 || s2=$?
    s3=0; scan_x "$WORK/k/px.plain.o" "$o/plain.scan.txt" fused || s3=$?
    s4=0; scan_x "$WORK/k/x.plain.o" "$o/fused.scan.txt" plain || s4=$?
    while IFS='|' read -r nm s f msg; do
        if [ "$s" = 1 ] && grep -qF -- "$msg" "$o/$f"; then n=$((n + 1)); else st=1; d="$d; $nm: exit $s, '$msg' not reported"; fi
    done <<< "final state --form fused on the plain source|$s0|plain.fused.txt|neon_static_x4_f: 32 output word(s) end with a different value
final state --form plain on the committed source|$s1|fused.plain.txt|neon_static_x4_f: instruction outside the checker vocabulary: fmla
trace mode on the committed source|$s2|fused.trace.txt|neon_static_x4_f: instruction outside the checker vocabulary: fmla
static scan --form fused on the plain object|$s3|plain.scan.txt|S9 neon_static_x4_f: 0 fmla, the fused form has 2
static scan --form plain on the committed object|$s4|fused.scan.txt|S1 fused op: neon_static_x4_f"
    r=$(fused_ops "$WORK/m/pair01.o" | cut -d' ' -f1,2)
    if [ "$r" = "x4_f:1+2 x4_i:2+2" ]; then n=$((n + 1)); else st=1; d="$d; the count on pair01: $r"; fi
    verdict S8.fused.forms "$n" "$st" "the checks of one form refuse the other: check_x48.py --form fused the plain x source, its final-state mode with --form plain and its trace mode the committed one, static_check_x48.py --form fused the plain x object and --form plain the committed one; the count per function of S2.neon_fused on the mutant pair01 is $r: $n of 6${d}"
    # the pins of the plain source and of the references of the committed kernels: one byte changed in a copy of each
    mkdir -p "$o/refs"
    sed '1s/Clause$/ClausE/' "$PXS" > "$o/pin.S" 2> /dev/null || true
    s1=0; r1=$(plain_sha "$o/pin.S") || s1=$?
    for f in $S3_FILES; do ln -sf "$WORK/g/model/${S3_GOLDEN[$f]}" "$o/refs/${S3_GOLDEN[$f]}"; done
    rm -f "$o/refs/${S3_GOLDEN[small]}"; cp "$WORK/g/model/${S3_GOLDEN[small]}" "$o/refs/" 2> /dev/null || true
    c=$(od -An -tu1 -j 1000 -N 1 "$o/refs/${S3_GOLDEN[small]}" 2> /dev/null | tr -d ' ' || true)
    # shellcheck disable=SC2059
    printf "$(printf '\\%03o' $((${c:-0} ^ 1)))" | dd of="$o/refs/${S3_GOLDEN[small]}" bs=1 seek=1000 conv=notrunc 2> /dev/null
    nb=$({ cmp -l "$PXS" "$o/pin.S" 2> /dev/null || true; } | wc -l); nr=$({ cmp -l "$WORK/g/model/${S3_GOLDEN[small]}" "$o/refs/${S3_GOLDEN[small]}" 2> /dev/null || true; } | wc -l)
    s2=0; r2=$(model_refs "$o/refs") || s2=$?
    check S8.fused.pins 2 "the plain x source with $nb byte changed: sha256 $r1..., the pin check of S1.plain.source exits $s1; ${S3_GOLDEN[small]} of the references of the committed kernels with $nr byte changed: the pin check of S3.kern.refs exits $s2 ($r2)" \
        bash -c "[ '$nb' = 1 ] && [ $s1 = 1 ] && [ '$nr' = 1 ] && [ $s2 = 1 ] && [[ '$r2' == '$(($(wc -w <<< "$S3_FILES") - 1)) of '* ]]"
    # the per-pass oracle tells the two forms apart: the committed x kernels on the ARM32 golden file, the plain ones on
    # the references of the committed ones: e and o pass, x4, x8, x8_t and the composed schedule fail
    st=0; n=0; d=""
    for c in "s8.kern_gold:the committed x kernels on ${S3_GOLDEN[small]}" "s8.plain_model:the plain x kernels on that file recorded again with the fused model"; do
        f=${c%%:*}; rc=$(cat "$WORK/res/s3/$f.rc" 2> /dev/null || echo missing)
        l=$(grep '^SUMMARY ' "$WORK/res/s3/$f.txt" 2> /dev/null || true)
        re='^SUMMARY iso: e 6/6  o 6/6  x4 ([0-9]+)/114  x8 ([0-9]+)/96  x8_t ([0-9]+)/12 \| chain ([0-9]+)/12 transforms \| .* \| 0 provider violations \| MISMATCHES$'
        if [ "$rc" = 5 ] && [[ $l =~ $re ]] && [ "${BASH_REMATCH[1]}" -lt 114 ] && [ "${BASH_REMATCH[2]}" -lt 96 ] && [ "${BASH_REMATCH[3]}" -lt 12 ] && [ "${BASH_REMATCH[4]}" -lt 12 ]; then
            n=$((n + 222 - BASH_REMATCH[1] - BASH_REMATCH[2] - BASH_REMATCH[3]))
        else st=1; fi
        d="$d; ${c#*:}: exit $rc, ${l:-no SUMMARY line}"
    done
    verdict S8.fused.golden "$n" "$st" "the two forms on each other's references, every kind port, -m both: $n x records fail${d}"
    # a model that is not fused: the harness of the committed x kernels with ref.c built without -DREF_FUSED and the plain
    # x kernels. Every configuration agrees, so only the count of the differences to ARM32 (S4.kern) shows it
    f=c_x.model; rc=$(crc $f); sum=$(s4_sum $f x48); nf=$(s4_fails "$sum"); n=$(s4_configs "$sum"); r=$(model_diffs $f)
    check S8.fused.model "${n:--}" "the x harness of the committed kernels with a C model that is not fused and the plain x kernels (writer exit $(wrc c_x)): exit $rc, ${nf:-?} of ${n:-?} configurations fail; the model differs from ARM32 in ${r:-?} configurations of x4, x8 and x8_t, which S4.kern refuses" \
        bash -c "[ '$(wrc c_x)' = 0 ] && [ '$rc' = 0 ] && [ '$nf' = 0 ] && [ '$r' = '0 0 0' ]"
    # the symmetries: the library under test with the mutant round01 (one sum of x4_f with the wrong product rounded)
    # breaks every identity that ties the parts of a value together, but not neg, which rounding to nearest keeps in any
    # form; the unchanged library under RMode = RM breaks neg, and under FPCR = 0 it breaks rot, which S6.plain.symmetry
    # requires of the plain library
    # All of this at the sizes from SYM_FROM on, where the x kernels run
    r=$(sym_bad "$WORK/res/x/sym_round01.txt" SYM); r1=$(sym_bad "$WORK/res/x/sym_rm.txt" SYM); a=$(sym_bad "$WORK/res/x/sym_kern.txt" SYM)
    n=0; for f in real imag herm conj real2; do if [[ $r == *" $f="* ]]; then n=$((n + 1)); fi; done
    if [[ $r1 == *' neg='* ]]; then n=$((n + 1)); fi
    if [[ $a == *' rot='* ]]; then n=$((n + 1)); fi
    check S8.fused.symmetry "$n" "e2e/symmetry.c on the library under test with the mutant round01 in the place of its x kernels: violated:${r:- none}; on the unchanged one under RMode = RM: violated:${r1:- none}; under FPCR = 0: violated:${a:- none}" \
        bash -c "[ $n = 7 ] && [[ '$r' != *' neg='* ]]"
    # the same library end to end: the comparison with the C model fails, while its error stays within the numeric bound,
    # so the bound alone would not see the defect
    hash_file round01 bluestein c2d
    st=0; runs_done round01 bluestein c2d > /dev/null || st=1
    s1=0; r1=$(cmph "$WORK/res/model_s.txt" "$WORK/res/round01.txt" bluestein c2d 2>&1) || s1=$?
    s2=0; r2=$(cmph --bound "$WORK/res/round01.txt" bluestein c2d 2>&1) || s2=$?
    a=$(sed -nE 's|^([0-9]+)/([0-9]+) identical.*|\1 \2|p' <<< "$r1"); read -r a b <<< "${a:-0 0}"
    check S8.fused.e2e "$((b - a))" "the library under test with the mutant round01, Bluestein and complex 2-D: the comparison with the C model (S6.kern.model) exits $s1, $((b - a)) of $b runs differ; the numeric error bound: exit $s2, ${r2%%;*}" \
        bash -c "[ $st = 0 ] && [ $s1 = 1 ] && [ $((b - a)) -gt 0 ] && [ $s2 = 0 ]"
    if [ "$FULL" = 1 ]; then
        # --- the special-value mode (S5), on the small dumps of the S4 controls: the unchanged checker passes every
        # check; the FZ|DN check run under FPCR = 0 must fail with words that differ from ARM32 both as NaN payloads (the
        # inputs exercise the default NaN) and otherwise (they exercise flushing); the FPCR = 0 check without NaN
        # canonicalisation must fail in exactly the configurations the unchanged checker canonicalised. The same for the
        # x checker of the committed kernels (S8.fused.s5_*), whose "ARM32" words are those of the fused model under FZ|DN
        s5f() { s5_nums "$(s5_sum "$1" "$2" "$3")"; }   # s5f <name>.<label> <harness o|e|x48> <check>
        for v in "" kern; do
        case $v in kern) cl="x:x48"; id=S8.fused; vd="the committed x kernels and the fused model, the x harness on its small dump" ;;
                   *) cl="o:o e:e x:x48"; id=S8; vd="the committed e and o and the plain x kernels, each union harness on its small dump" ;; esac
        sa=0; sb=0; na=0; nb=0; da=""; db=""
        for c in $cl; do
            k=${c%%:*}; hn=${c#*:}
            r0=$(crc "c_$k.${v}s5"); ra=$(crc "c_$k.${v}s5fpcr0"); rb=$(crc "c_$k.${v}s5raw")
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ f0z <<< "$(s5f "c_$k.${v}s5" "$hn" fzdn)"
            read -r _ _ _ _ _ cw0 cc0 _ _ _ _ _ _ _ f0d <<< "$(s5f "c_$k.${v}s5" "$hn" dn0)"
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ f0r <<< "$(s5f "c_$k.${v}s5" "$hn" rm)"
            read -r fpa nca _ _ _ _ _ _ _ _ ana aoa _ _ fa <<< "$(s5f "c_$k.${v}s5fpcr0" "$hn" fzdn)"
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ fad <<< "$(s5f "c_$k.${v}s5fpcr0" "$hn" dn0)"
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ far <<< "$(s5f "c_$k.${v}s5fpcr0" "$hn" rm)"
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ fbz <<< "$(s5f "c_$k.${v}s5raw" "$hn" fzdn)"
            read -r _ ncb _ _ drb _ _ _ _ _ _ _ _ _ fb <<< "$(s5f "c_$k.${v}s5raw" "$hn" dn0)"
            read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ fbr <<< "$(s5f "c_$k.${v}s5raw" "$hn" rm)"
            ok=0; { [ "$(wrc "c_$k")" = 0 ] && [ "$r0" = 0 ] && [ "$f0z" = 0 ] && [ "$f0d" = 0 ] && [ "$f0r" = 0 ]; } 2> /dev/null || ok=1
            { [ "$ok" = 0 ] && [ "$ra" = 1 ] && [ "$fpa" = 00000000 ] && [ "$fa" -gt 0 ] && [ "$ana" -gt 0 ] && [ "$aoa" -gt 0 ] &&
              [ "$fad" = 0 ] && [ "$far" = 0 ]; } 2> /dev/null || sa=1
            { [ "$ok" = 0 ] && [ "$rb" = 1 ] && [ "$fb" -gt 0 ] && [ "$fb" = "$cc0" ] && [ "$drb" = "$cw0" ] && [ "$fbz" = 0 ] &&
              [ "$fbr" = 0 ]; } 2> /dev/null || sb=1
            na=$((na + ${fa:-0})); nb=$((nb + ${fb:-0}))
            da="$da; ${S4_SRC[$k]}: unchanged exit $r0, control exit $ra, ${fa:-?} of ${nca:-?} configurations fail (layout 0 against ARM32: ${ana:-?} words NaN on both sides, ${aoa:-?} other), FPCR = 0 and RM checks failing ${fad:-?}/${far:-?}"
            db="$db; ${S4_SRC[$k]}: unchanged exit $r0 (${cw0:-?} words in ${cc0:-?} configurations canonicalised), control exit $rb, ${fb:-?} of ${ncb:-?} configurations fail with ${drb:-?} differing words, FZ|DN and RM checks failing ${fbz:-?}/${fbr:-?}"
        done
        verdict "$id.s5_fpcr0" "$na" "$sa" "the FZ|DN check of the special-value mode run under FPCR = 0 (checkers built with -DXH_PLANT_FPCR0), $vd$da"
        verdict "$id.s5_raw" "$nb" "$sb" "the FPCR = 0 check of the special-value mode without NaN canonicalisation (checkers built with -DXH_PLANT_RAW), $vd$db"
        done
        # the library under test (the default configure, NEON) built without CMake's -ffp-contract=off, that is with
        # GCC's default contraction of the C code: the exact counts of S2.neon_fused and the comparisons with the C model
        r=$(s2_scan aarch64-linux-gnu-objdump "$WORK/b/contract/libffts.a" || true); read -r _ nf _ _ <<< "$r"
        a=$(fused_in "$WORK/b/contract/libffts.a"); fl=${FUSED_LIB[g]}
        hash_file contract bluestein r1d
        s1=0; r1=$(cmph "$WORK/res/model_s.txt" "$WORK/res/contract.txt" bluestein 2>&1) || s1=$?
        s2=0; r2=$(cmph "$WORK/res/model_s.txt" "$WORK/res/contract.txt" r1d 2>&1) || s2=$?
        st=0; { [ "$PLANT_CONTRACT" = 1 ] && built contract && [ $s1 = 1 ] && [ $s2 = 1 ] && [ "$nf" -gt $fl ] &&
                [ "$a" != "${FUSED_OBJ[g]}" ] && runs_done contract bluestein r1d > /dev/null; } || st=1
        verdict S8.contract 2 "$st" "library under test without the -ffp-contract=off line of CMakeLists.txt ($PLANT_CONTRACT line removed; $nf fused instructions in libffts.a, $fl are pinned; per object: $a): Bluestein vs the C model exits $s1 (${r1%%;*}), real 1-D vs the C model exits $s2 (${r2%%;*})"
        # the work tree without the aligned_alloc size rounding, built with the NDK (the default configure, NEON):
        # bionic's aligned_alloc (API >= 28) refuses sizes that are not a multiple of the alignment, so plans come back
        # NULL at API 37; API 21 has no aligned_alloc and is unaffected
        for api in 21 37; do hash_file "noalloc$api" bluestein r1d r2d; done
        nullp() { awk -v k="$2" '$1 == k && $8 ~ /^chk=.*P/ { n++ } END { print n + 0 }' "$WORK/res/noalloc$1.txt"; }
        runs() { awk -v k="$2" '$1 == k && $8 ~ /^chk=/ { n++ } END { print n + 0 }' "$WORK/res/noalloc$1.txt"; }
        logl() { cat "$WORK/res/noalloc$1".{bluestein,r1d,r2d}.err 2> /dev/null | grep -c 'aligned_alloc(' || true; }
        ok37=0; { [ "$PLANT_ALLOC" = 2 ] && [ -x "$WORK/h/noalloc37" ] && runs_done noalloc37 bluestein r1d r2d > /dev/null; } || ok37=1
        s1=0; r1=$(cmph "$WORK/res/kern_s.txt" "$WORK/res/noalloc37.txt" bluestein r1d r2d 2>&1) || s1=$?
        for k in bluestein r1d r2d; do
            check "S8.alloc37_$k" "$(nullp 37 $k)" "without the size rounding, API 37: NULL plans in $(nullp 37 $k) of the $(runs 37 $k) $k runs (the plant changed $PLANT_ALLOC lines; S7's comparison with glibc exits $s1)" \
                bash -c "[ $ok37 = 0 ] && [ '$(nullp 37 $k)' -gt 0 ] && [ $s1 = 1 ]"
        done
        nl=$(logl 37)
        check S8.alloc37_log "$nl" "without the size rounding, API 37: $nl lines with 'aligned_alloc(' on stderr (bionic's allocation failure log), one per NULL plan ($(( $(nullp 37 bluestein) + $(nullp 37 r1d) + $(nullp 37 r2d) )))" \
            bash -c "[ $ok37 = 0 ] && [ '$nl' -gt 0 ] && [ '$nl' = $(( $(nullp 37 bluestein) + $(nullp 37 r1d) + $(nullp 37 r2d) )) ]"
        st=0; { [ "$PLANT_ALLOC" = 2 ] && [ -x "$WORK/h/noalloc21" ] && runs_done noalloc21 bluestein r1d r2d > /dev/null; } || st=1
        r=$(cmph "$WORK/res/kern_s.txt" "$WORK/res/noalloc21.txt" bluestein r1d r2d 2>&1) || st=1
        n=$(sed -nE 's|^[0-9]+/([0-9]+) identical.*|\1|p' <<< "$r"); nl=$(logl 21)
        [ "$nl" = 0 ] || st=1
        verdict S8.alloc21 "${n:--}" "$st" "without the size rounding, API 21 (posix_memalign): == the glibc library under test for Bluestein, real 1-D and real 2-D: $r; $nl 'aligned_alloc(' line(s)"
    fi
    # --- the raw form of the x kernels (lib.sh rawform: the S1 source without src/neon64_asm.h). The instructions are
    # the same (the .text pin of S1), but assembled with branch protection the object has no GNU property note and its
    # symbols are not hidden: the per-object note check and static_check_x48.py must go red. The header form, assembled
    # the same way, is their null control (S2.kern_x, and the note of k/x.bti.o here).
    R8=$WORK/s8/raw
    s=0
    aarch64-linux-gnu-gcc -c "$R8/neon64_static_x.S" -o "$R8/x.plain.o" > "$WORK/log/s8_raw.plain.log" 2>&1 || s=1
    aarch64-linux-gnu-gcc "$BP" -c "$R8/neon64_static_x.S" -o "$R8/x.bti.o" > "$WORK/log/s8_raw.bti.log" 2>&1 || s=1
    tx=$(text_ok "$R8/x.plain.o" x) || s=1
    p=$(bti_prop "$R8/x.bti.o"); ph=$(bti_prop "$WORK/k/x.bti.o")
    n=0; d=""
    if [ "$p" = none ] && [ "$ph" = 'AArch64 feature: BTI, PAC' ]; then n=$((n + 1)); else d="$d; the note check stayed green"; fi
    sx=0; scan_x "$R8/x.bti.o" "$WORK/log/s8_raw_scan.txt" fused || sx=$?
    nh=$(grep -c 'not a FUNC GLOBAL HIDDEN' "$WORK/log/s8_raw_scan.txt" 2> /dev/null || true)
    if [ "$sx" = 1 ] && [ "$nh" -gt 0 ]; then n=$((n + 1)); else d="$d; static_check_x48.py stayed green"; fi
    check S8.raw_obj "$n" "the x kernels in the raw form ($RAWN functions written out by lib.sh rawform; .text without branch protection $tx, as pinned), assembled with $BP: GNU property '$p' (the header form: '$ph'); static_check_x48.py exits $sx with $nh 'not a FUNC GLOBAL HIDDEN' finding(s)${d}" \
        bash -c "[ '$RAWN' = 6 ] && [ $s = 0 ] && [ $n = 2 ]"
    if [ "$FULL" = 1 ]; then
        # the raw-form x kernels linked into the NDK API 37 build with branch protection (rawb), and with -z force-bti
        # (rawf): each check of the NEON builds that sees the form must go red
        o=$WORK/s8/raw/kobj
        n=0; d=""; s=0
        { built rawb && kobjs "$WORK/b/rawb/libffts.a" "$o"; } || s=1
        px=$(bti_prop "$o/neon64_static_x.S.o"); pe=$(bti_prop "$o/neon64_static_e.S.o")
        if [ "$px" = none ] && [ "$pe" = 'AArch64 feature: BTI, PAC' ]; then n=$((n + 1)); fi
        d="$d; per-object note: x '$px' (e '$pe')"
        ps=$(bti_prop "$WORK/b/rawb/libffts.so")
        if [ -f "$WORK/b/rawb/libffts.so" ] && [ "$ps" != 'AArch64 feature: BTI, PAC' ]; then n=$((n + 1)); fi
        d="$d; libffts.so: '$ps'"
        x=$(comm -13 <(api_funcs "$WORK/src/b/include/ffts.h") <(dynsym_funcs "$WORK/b/rawb/libffts.so") | tr '\n' ' ')
        if [ "$x" = 'neon_static_x4_f neon_static_x4_i neon_static_x8_f neon_static_x8_i neon_static_x8_t_f neon_static_x8_t_i ' ]; then n=$((n + 1)); fi
        d="$d; exported beyond the API: ${x:-none}"
        sy=$(readelf -s -W "$o/neon64_static_x.S.o" 2> /dev/null | awk '$4 == "FUNC" && $5 == "GLOBAL" { print $6 }' | sort | uniq -c | awk '{ printf "%s %s ", $1, $2 }')
        if [ "$sy" = '6 DEFAULT ' ]; then n=$((n + 1)); fi
        d="$d; x object symbols: ${sy:-none}"
        rf=$(cat "$WORK/log/rawf.rc" 2> /dev/null || echo missing)
        fl=$(grep -E 'force-bti: file does not have GNU_PROPERTY_AARCH64_FEATURE_1_BTI property' "$WORK/log/rawf.build" 2> /dev/null || true)
        if [ "$rf" != 0 ] && [ "$rf" != missing ] && [ "$(grep -c . <<< "$fl")" = 1 ] && grep -q 'neon64_static_x\.S\.o' <<< "$fl"; then n=$((n + 1)); fi
        d="$d; -z force-bti link: exit $rf, $(grep -c . <<< "$fl") object(s) refused$(grep -q 'neon64_static_x\.S\.o' <<< "$fl" && echo ' (neon64_static_x.S.o)')"
        check S8.raw_lib "$n" "the NDK API 37 build with $BP and the x kernels in the raw form (rawb, exit $(cat "$WORK/log/rawb.rc" 2> /dev/null)), and the same linked with -Wl,-z,force-bti (rawf): $n of 5 checks red${d}" \
            bash -c "[ $s = 0 ] && [ $n = 5 ]"
        # the default-list check of S2.neon_default on the NEON builds that override FFTS_A64_NEON_SOURCES: the plain, the
        # model and the scaffold library (S6) and the raw-form build rawb; each must go red (a build without
        # CMakeCache.txt does not count)
        n=0; d=""
        for b in nplain nmodel nscaf rawb; do
            s=0; r=$(neon_default "$b") || s=1
            if [ "$s" = 1 ] && [ -f "$WORK/b/$b/CMakeCache.txt" ]; then n=$((n + 1)); fi
            d="$d; $b: $r"
        done
        check S8.neon_default "$n" "the default-list check of S2 on the builds that override FFTS_A64_NEON_SOURCES (nplain: the plain x kernels; nmodel and nscaf: the C stand-ins; rawb: the raw-form x kernels): $n of 4 red${d}" \
            [ "$n" = 4 ]
        # the twiddle-table selector forced to layout B (a copy of the work tree; the NEON build of its own copy of the
        # S1 kernels): the plan-table dump differs from a32's, the layout-A spec check fails, the complex 1-D results differ
        rl=$(cat "$WORK/res/x/lutb_lut.rc" 2> /dev/null || echo missing); rs=$(cat "$WORK/res/x/lutb_spec.rc" 2> /dev/null || echo missing)
        ls=$(tail -n 1 "$WORK/res/x/lutb_spec.txt" 2> /dev/null || true)
        nm=$(sed -nE 's/.*, ([0-9]+) mismatches$/\1/p' <<< "$ls")
        dl=$(cd "$WORK" && cmp s6/lut_a32_large.bin s8/lut_b.bin 2>&1 | head -n 1 || true)     # from N = 2^KERN_LG on
        hash_file lutb_s c1d
        sr=0; runs_done lutb_s c1d > /dev/null || sr=1
        s1=0; r=$(cmph "$WORK/res/model_s.txt" "$WORK/res/lutb_s.txt" c1d 2>&1) || s1=$?
        a=$(sed -nE 's|^([0-9]+)/([0-9]+) identical.*|\1 \2|p' <<< "$r"); nd=$({ read -r x y <<< "$a"; echo $((y - x)); } 2> /dev/null || echo -)
        check S8.layout_b "$nd" "the selector forced to layout B on AArch64 with HAVE_NEON ($PLANT_LAYOUTB line changed in a copy of src/ffts_internal.h), the NEON build of the copy with the default kernel list (exit $(cat "$WORK/log/lutb.rc" 2> /dev/null)): the plan-table dump (exit $rl) ${dl:-is equal to the dump of a32}; lut/lutspec.c exit $rs, '$ls'; complex 1-D against the C model exits $s1: ${r%%;*}" \
            bash -c "[ '$PLANT_LAYOUTB' = 1 ] && [ '$rl' = 0 ] && [ -n \"\$1\" ] && [ '$rs' = 1 ] && [ -n '$nm' ] && [ '$nm' -gt 0 ] && [ $sr = 0 ] && [ $s1 = 1 ] && [ '$nd' -gt 0 ]" _ "$dl"
    fi
    info "S8 evaluation: $(since "$s8_start")"
fi

# ==============================================================================================================
if on RT; then
    echo "== RT release toolchains: GCC 14 and CMake 4"
    t=$(date +%s)
    # GCC 14: the library under test (gcc14: the default configure, NEON) and the generic C build (gcc14g:
    # -DENABLE_NEON=OFF) built with it, and their end to end: the former against its C model of S6, the latter against the
    # references of S6
    gv=$("$GCC14" -dumpfullversion 2> /dev/null || true)
    check RT.gcc14 1 "$GCC14 is GCC 14.x: ${gv:-unknown} ($("$GCC14" --version 2> /dev/null | head -n 1))" \
        bash -c "[[ '$gv' == 14.* ]]"
    for g in gcc14:kern_s gcc14g:gen_s; do
        b=${g%%:*}; r13=${g#*:}
        case $b in gcc14) bd="the library under test (the default configure, NEON)"; want="ON 2 3" ;;
                   *) bd="the generic C build (-DENABLE_NEON=OFF)"; want="OFF 0 0" ;; esac
        nb=0; [ -f "$WORK/b/$b/libffts.a" ] && nb=$((nb + 1)); [ -f "$WORK/b/$b/libffts.so" ] && nb=$((nb + 1))
        read -r cv nhn <<< "$(neon_cfg "$b")"
        nko=$(aarch64-linux-gnu-ar t "$WORK/b/$b/libffts.a" 2> /dev/null | grep -cE '^neon64_static_[eox]\.S\.o$' || true)
        st=0; { built "$b" && [ $nb = 2 ] && grep -q -- '-ffp-contract=off' "$WORK/b/$b/CMakeFiles/ffts_static.dir/flags.make" && [ "$cv $nhn $nko" = "$want" ]; } || st=1
        verdict "RT.${b}_build" 2 "$st" "the work tree with GCC 14 as $bd (the S6 options, -ffp-contract=off in flags.make; ENABLE_NEON $cv, -DHAVE_NEON in $nhn of the 2 flags.make, $nko kernel objects): $nb of libffts.a and libffts.so built"
        no=$(aarch64-linux-gnu-objdump -d "$WORK/b/$b/libffts.a" 2> /dev/null | grep -c ':[[:space:]]*file format' || true)
        a=$(fused_in "$WORK/b/$b/libffts.a"); w=""
        if [ "$b" = gcc14 ]; then
            # the pinned numbers, but for the first step of src/ffts_mixed.c: how many of its loops GCC 14 keeps is open, so
            # there only the most that it can have and at least one butterfly of each of its five sizes in both forms
            m=$(sed -nE 's/^ffts_mixed\.c\.o:([0-9]+) .*/\1/p' <<< "$a"); m=${m:-0}
            [ "$m" -ge $((FUSED_PASS + 2 * (6 + 12 + 6 + 6 + 12))) ] && [ "$m" -le $((FUSED_PASS + 2 * FUSED_FIRST)) ] || m="$FUSED_PASS+"
            # and but for the two loops over the halves of 64 points in src/ffts_small.c, which GCC 14 may keep or unroll
            k=$(sed -nE 's/.*(^| )ffts_small\.c\.o:([0-9]+).*/\2/p' <<< "$a"); k=${k:-0}
            for f in $FUSED_SMALL_64; do [ "$k" != $((2 * (20 + f) + FUSED_FOUR)) ] || break; done
            [ "$k" = $((2 * (20 + f) + FUSED_FOUR)) ] || k=$FUSED_SMALL
            w="ffts_mixed.c.o:$m ffts_real.c.o:$FUSED_REAL ffts_small.c.o:$k neon64_static_x.S.o:$FUSED_OPS"
        fi
        st=0; { [ "$no" -gt 0 ] && [ "$a" = "$w" ]; } || st=1
        verdict "RT.${b}_fused" "$no" "$st" "the fused multiply-add instructions (fmadd fmsub fnmadd fnmsub fmla fmls) in the $no objects of the GCC 14 libffts.a of $bd: ${a:-none}, pinned: ${w:-none} (as S2.neon_fused, S2.fused)"
        hash_file "$b" $KIND_ALL
        st=0; probs=$(runs_done "$b" $KIND_ALL) || st=$?
        r=$(cmph --runs "$WORK/res/$b.txt" $KIND_STD 2>&1) || st=$?
        n=$(sed -nE 's/^([0-9]+) runs.*/\1/p' <<< "$r")
        [ -z "$probs" ] || printf '%s\n' "$probs"
        verdict "RT.${b}_runs" "${n:--}" "$st" "GCC 14 build of $bd, static, -e, every kind out of place and c1d_ip: every process completed; $r"
        if [ "$b" = gcc14 ]; then
            gate_cmp RT.gcc14_model "GCC 14 build of $bd == its C model of S6 (GCC 13): every kind but the unsupported in-place pow2 N >= 32" "$WORK/res/model_s.txt" "$WORK/res/$b.txt" $KIND_GATED
        else
            gate_cmp "RT.${b}_a32" "GCC 14 build of $bd: complex kinds == a32" "$WORK/ref/a32.txt" "$WORK/res/$b.txt" $KIND_OOPC
            gate_cmp "RT.${b}_a32n" "GCC 14 build of $bd: real 1-D == a32n" "$WORK/ref/a32n.txt" "$WORK/res/$b.txt" $KIND_R1
            gate_cmp "RT.${b}_e3" "GCC 14 build of $bd: real 1-D and real 2-D == e3" "$WORK/ref/e3.txt" "$WORK/res/$b.txt" $KIND_R1 $KIND_R2
        fi
        st=0; r=$(cmph --bound "$WORK/res/$b.txt" $KIND_OOP 2>&1) || st=$?
        n=$(sed -nE 's/^checked=([0-9]+) .*/\1/p' <<< "$r")
        verdict "RT.${b}_bound" "${n:--}" "$st" "GCC 14 build of $bd: numeric error bound as in S6: $r"
        gate_cmp "RT.${b}_ip" "GCC 14 build of $bd: in place == out of place, the seven kinds" "$WORK/res/$b.txt" "$WORK/res/$b.txt" $IPPAIR
        if [ -f "$WORK/res/$r13.txt" ]; then
            if cmp -s "$WORK/res/$r13.txt" "$WORK/res/$b.txt"; then info "the GCC 14 hash file of $bd equals the GCC 13 one of S6 byte for byte"
            else info "the GCC 14 hash file of $bd differs from the GCC 13 one of S6: $(cmph "$WORK/res/$r13.txt" "$WORK/res/$b.txt" $KIND_ALL 2>&1 || true)"; fi
        fi
    done
    # CMake 4: four configurations configure without a CMake warning; the library under test is the CMake 3 one
    cv=$("$CMAKE4" --version 2> /dev/null | sed -nE '1s/^cmake version ([^[:space:]]+).*/\1/p' || true)
    check RT.cmake4 1 "$CMAKE4 is CMake 4.x: ${cv:-unknown}" bash -c "[[ '$cv' == 4.* ]]"
    st=0; d=""
    for c in c4lut:rc c4a32:cfgrc c4x86:cfgrc c4ndk37:cfgrc; do
        n=${c%:*}
        s=$(cat "$WORK/log/$n.${c#*:}" 2> /dev/null || echo missing)
        wo=$(cmake_warnings "$WORK/log/$n.cfg")
        if [ "$s" != 0 ] || [ "$wo" != 0 ] || ! grep -q '^-- Generating done' "$WORK/log/$n.cfg" 2> /dev/null; then st=1; fi
        d="$d, ${n#c4}: exit $s, $wo CMake warning(s)"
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
