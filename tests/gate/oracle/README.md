<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

# The per-pass kernel oracle

The oracle checks the AArch64 static NEON kernels `neon_static_{e,o,x4,x8,x8_t}_{f,i}` one call at a time, bit for
bit, against golden vectors recorded from the ARM32 reference: the unmodified upstream library at `b22d839` with its
real `src/neon_static.s`. Stage S3 of the gate runs it (`tests/gate/run_gate.sh`); this file explains the parts.

## Files

| File | What it is |
|---|---|
| `g1v.h`, `g1v.c` | The G1V golden-vector file format (documented in `g1v.h`) and its reader and writer. |
| `g1_gen.c` | The ARM32 generator. Linked against the reference library with `ld --wrap` on the ten `neon_static_*` symbols, so every kernel call that `src/ffts_static.c` makes is recorded: the call's arguments, its region before and after, and a check that nothing outside the region changed. |
| `gen_golden.sh` | Builds the reference and runs the generator; see below. |
| `SHA256SUMS` | The pinned sha256 of the four golden files. No comments, so that `sha256sum --check --strict` reads it. |
| `g1_model.h`, `g1_model.c` | The composed per-pass model: the NEON schedule of `src/ffts_static.c` (`HAVE_NEON` and `DYNAMIC_DISABLED`), driving a table of kernels. Derived from `src/ffts_static.c`, so it carries that file's notice. |
| `ref.c`, `ref.h` | The bit-exact C model of `src/neon_static.s` (provider `ref`). Derived from `src/neon_static.s`, so it carries that file's notice; stage S0 pins its sha256. With `-DREF_FUSED` its x4, x8 and x8_t are the model of the fused form of the x kernels (below). |
| `g1_rerec.c` | Records the golden files again with provider `ref`: the references of the fused form (below). |
| `g1_check.c` | The checker (below). |
| `kut_ref.c` | Provider `ref`: `ref.c`. |
| `kut_port.c`, `canary64.S` | Provider `port`: the AArch64 kernels, every call through the ABI and FPCR canary. The union harnesses of stage S4 (`../kernels/`) call the kernels through the same canary. |
| `g1_e2e.c` | Ties the golden files to a whole library: `ffts_init_1d` and `ffts_execute` on every recorded input, compared with the last recorded pass. The gate runs it on the reference e3 (AArch64 generic C). |

Build every C file of the AArch64 side with `-O2 -ffp-contract=off`: a fused multiply-add that the compiler puts into
`ref.c` or into the checker changes results, and the oracle has no tolerance. (`-DREF_FUSED` calls `fmaf` explicitly,
in the places the fused form defines.)

## The golden files

    bash tests/gate/oracle/gen_golden.sh <out-dir>
    bash tests/gate/oracle/gen_golden.sh --check <dir>

`gen_golden.sh` builds the reference the way the gate builds its reference a32: `git archive b22d839`, the test-only
patch `tests/gate/patches/0001-ffts_trig-double_t-typo.patch`, CMake with ARM32 config A (`lib.sh`) and the toolchain
file `tests/gate/toolchains/arm32-gnueabihf.cmake`. It never builds from the work tree. It then links `g1_gen.c`
against that `libffts.a`, with the compile flags of that build, and runs it under `qemu-arm`:

| File | Transforms | Size |
|---|---|---:|
| `golden_n32-1024.g1v` and `manifest_n32-1024.txt` | N = 2^5 … 2^10, both directions | 290 808 B |
| `golden_big.g1v` | N = 2^5 … 2^16, both directions | 29 860 256 B |
| `golden_huge.g1v` | N = 2^17 and 2^18, both directions | 104 493 960 B |

Generation is deterministic. The pins in `SHA256SUMS` belong to exactly these size ranges; other ranges give other
files. The pin of `golden_n32-1024.g1v` is the hash of the reference copy with which the oracle was first validated.
`golden_n32-1024.g1v` is a byte prefix of `golden_big.g1v`. The script's exit status is the verdict: 0 the four files
equal their pins, 3 a file differs (reference drift: compare nothing), 1 a generator process failed (a write outside a
call's region, an unwritten leaf word), 2 infrastructure. `--check` runs only the hash check, for files that come from
elsewhere (a cache). Golden files are never committed.

### The references of the fused form

The fused form of the x kernels (`tools/neon64/README.md`) gives other results than the ARM32 kernels, so no ARM32 run
can be its reference. Its references are the golden files recorded again with the C model of that form:

    g1_rerec <golden.g1v> <out.g1v>

built from `g1_rerec.c`, `g1v.c`, `g1_model.c`, `kut_ref.c` and `ref.c` with `-DREF_FUSED`, replays every transform of
a golden file: the same input, the same twiddle tables, the same schedule, every call's kind, offsets and size checked
against the record, and only the data words after each call replaced by what the model computes. The e and o kernels
have no fused form, so their records must come out unchanged (else exit 4). The output is an ordinary G1V file, and
`g1_check` built with `-DREF_FUSED` checks the fused kernels against it in every mode.
A `g1_rerec` built without `-DREF_FUSED` must write its input back byte for byte. The gate checks that too, so the
re-recording itself is shown to change nothing else, and pins the sha256 of the re-recorded files.

## The checker

    g1_check [-k K=P[,K=P...]] [-m iso|chain|both] [-v] golden.g1v

* `-k`: the provider of each kind. Kinds `e`, `o`, `x4`, `x8`, `x8t`; providers `ref` and, in a build with
  `-DKUT_PORT`, `port`. A kind that is not named uses `ref`. An unknown kind, a pair without `=`, a kind named twice,
  an unknown provider, mode or option stops the checker with exit 1 before any check.
* `-m iso`: every recorded call is replayed alone, twice. Each of its buffers (the recorded region and only the twiddle
  slice the kernel may read; for e/o the input, the output, `offsets[]` and the leaf twiddle tables) lies flush against
  an inaccessible page, first below it, then above it, with a quiet-NaN guard zone on the other side. A read past
  either end therefore faults, and a write past it faults or hits a guard. A call passes if its region is
  bit-identical, every guard is intact and its inputs are unchanged, in both placements.
* `-m chain`: the model runs the whole transform with the kernels under test. After every call the call's kind,
  offsets and size must match the record, its region must be bit-identical, and nothing outside its region may have
  changed: during the call, the pages of the output buffer that lie wholly outside the region are read-only, and the
  rest is compared with a shadow copy afterwards. The input, the twiddle table, `offsets[]` and the leaf tables are
  read-only throughout.
* `-m both` (the default): iso, then chain.

The output is unbuffered. The first line names the provider of each kind (`kernels: e=port o=port …`); a line
`calling <mode> <kind> N=… sign=… call=#…` precedes every kernel call; a fatal signal prints
`CRASH: signal <n> in the kernel call <record>`. Each transform gives one line, and the last line is

    SUMMARY iso: e a/b  o …  x4 …  x8 …  x8_t … | chain c/d transforms | <bytes> bytes compared | <v> provider violations | ALL BIT-EXACT

The last field is `MISMATCHES` if a record failed and `VIOLATIONS` if every record was bit-exact but a provider found
a violation of its own. Exit status: 0 all bit-exact and no violation, 5 otherwise, 1 a usage error or unreadable file,
3 a twiddle slice beyond the table, 2 a truncated file or a failed memory mapping.

### The port provider and its canary

`kut_port.c` calls the kernels through `g1_canary_call` (`canary64.S`). Before the call, `x3`–`x16` and `v0`–`v31`
hold garbage and `x18`–`x29` and `d8`–`d15` hold canaries. After it, `x18`–`x29`, `d8`–`d15`, SP and FPCR must be
unchanged; for x4, x8 and x8_t also the upper halves of `v8`–`v15`, because those kernels write no register of
`v8`–`v15`, and for x4 all of `v24`–`v31`, because x4 writes only `v0`–`v7` and `v16`–`v23` (x8 and x8_t use
`v16`–`v31`). The trampoline restores FPCR after every call, so a kernel that changes it is blamed for its own calls
only. A violation prints a `CANARY:` line with the record and the registers; the totals line
`CANARY port: <n> calls (…), <v> violations (…)` follows. The e and o kernels get a copy of the plan in which the
fields they must not read point to an inaccessible page. `kut_port.c` also checks at compile time that the plan
layout of the checker is the one `src/ffts_asm_offsets.h` gives the kernels.

## By hand

The gate does all of this; to run it by hand on AArch64 objects of the kernels (`neon64_static_{e,o,x}.o`, assembled
from the sources that `tools/neon64/regen.sh` writes):

    O=tests/gate/oracle
    aarch64-linux-gnu-gcc -c $O/canary64.S -o canary64.o
    aarch64-linux-gnu-gcc -O2 -ffp-contract=off -DDYNAMIC_DISABLED -DHAVE_STDINT_H -DHAVE_STDLIB_H -DHAVE_MALLOC_H \
        -DHAVE_POSIX_MEMALIGN -DHAVE_SYS_MMAN_H -DHAVE_UNISTD_H -DHAVE_STRING_H -DFFTS_BUILD -include math.h \
        -I$O -Iinclude -Isrc -DKUT_PORT $O/g1_check.c $O/g1v.c $O/g1_model.c $O/kut_ref.c $O/kut_port.c $O/ref.c \
        canary64.o neon64_static_e.o neon64_static_o.o neon64_static_x.o -static -o g1_check
    qemu-aarch64 -cpu cortex-a53 ./g1_check -k e=port,o=port,x4=port,x8=port,x8t=port <out-dir>/golden_big.g1v

Always run AArch64 code with `-cpu cortex-a53`: the default CPU of qemu runs instructions newer than Armv8.0-A.
