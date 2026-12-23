<!--
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2025–2026 Wojciech Czaplejewicz
-->

# tools/neon64 — generators and checkers of the AArch64 static NEON kernels

The AArch64 kernels `neon_static_{e,o,x4,x8,x8_t}_{f,i}` are not written by hand. They are generated from the ARM32
source `tools/upstream/neon_static.s`, the file `src/neon_static.s` of the upstream commit `b22d839`, by two Python
generators, and every generated file is checked by an independent symbolic checker against that source. Generated files
are never edited: a change to a kernel is a change to a generator plus regeneration. The generated files are committed as
`src/neon64_static_{e,o,x}.S`, byte for byte as `regen.sh` writes them; the gate regenerates them and fails if a
committed file differs.

| File | What it does |
|---|---|
| `gen_dsplit.py` | Generator of the e and o kernels (`--func e\|o`, `tools/upstream/neon_static.s:36-420` and `:422-815`). "D-split" mapping: every A32 D register value lives in its own A64 V register, used as `.2s`; a Q operation becomes two `.2s` operations; `vswp`/`vorr` become renames; `vtrn.32` becomes `trn1`/`trn2`. The loops EE, OO and EE2 then run four leaves per iteration (below). Writes `<f>_dsplit.S` plus mapping rows, statistics and executed-instruction counts. An internal self-check compares the two-leaf code (the tails, seams, prologue and epilogue) with the A32 source symbolically. Its `--check-asm FILE` mode checks the two-leaf D-split form only (store streams, vector-load footprints, GPR effects, branch conditions and plan fields against the A32 source; `.2s` only, one loop per A32 loop): it refuses the committed four-leaf kernels, which `check_eo.py` proves. |
| `gen_x48.py` | Generator of the x4, x8 and x8_t kernels (`tools/upstream/neon_static.s:817-1224`), in one of two forms (below). The default, `--form fused`, is the committed form: every twiddle product uses a fused multiply-add. `--form plain` keeps the A32 arithmetic: every Q operation is one `.4s` operation with the same operand order, so the results are those of the A32 source bit for bit; the gate generates this form and tests it. Neither form uses a callee-saved register or a frame. In the plain form x4 keeps the A32 order and the register image `q0`–`q7` → `v0`–`v7`, `q8`–`q15` → `v16`–`v23`; the loop bodies of x8 and x8_t have an order, no spills and a register allocation of their own, and `--one-to-one` writes them in the A32 form too. Writes `x48.S` plus mapping rows, counts and the list of A32 forms, and runs the checks of `check_x48.py` on it; `--check-asm FILE` runs only the checks. |
| `check_x48.py` | Independent symbolic checker of the x kernels, with its own A32 and A64 front ends (it imports nothing from the generator). Default trace mode: memory trace word by word, branch conditions, final register image and GPRs, loops walked 1, 2 and 3 times plus an induction step; closed vocabulary, `.4s` only, no write to `v8`–`v15`, `x18`–`x30` or SP. `--mode final-state`: the final content of every output word and the final ABI state, under stated preconditions (below). `--mode final-state --form fused` proves the fused form (below); without `--form fused` every fused operation is refused. `--kernels x4,x8,x8_t` selects the kernels. The check of the committed x kernels (`regen.sh`, gate stage S1) is the final-state mode for the fused form on all six functions; those of the plain form are the final-state mode on the six functions and the trace mode on x4, which keeps the A32 access order there. |
| `check_eo.py` | Independent final-state checker of the e and o kernels (`--func e\|o`), with its own A32 and A64 front ends (it imports nothing from `gen_dsplit.py`). It proves, for an enumeration of plans, that every output word ends with the A32 source's expression and that the ABI state is intact, under stated preconditions (below). It accepts other loop shapes, store orders and lane layouts (`.4s`, `.2d` element moves) than the D-split mapping, and it is the checker of the committed e and o kernels (`regen.sh`, gate stage S1). |
| `static_check_eo.py` | Static scan of an assembled e/o object (`objdump -d --no-show-raw-insn` text): no fused FP op, no system-register access, no `x18`; the plan pointer `x0` neither written nor copied; callee-saved `d8`–`d15` saved before the first write, and the last write of each is its reload; SP adjusted in multiples of 16, or only by −N and +N (`sp=N`); the exact set of plan fields loaded by `ldr`/`ldp [x0, #imm]`, and no other access through `x0` (`expect=`); the four-leaf vocabulary (`fourleaf`): FP instructions on `.2s` or `.4s` vectors only (no scalar or by-element operand, no `.2d` or other arrangement), no permute other than `trn1`/`trn2`/`zip1`/`zip2` and `dup vN.2d, vM.d[i]`, and no other vector arrangement than `.2s` and `.4s`. With `obj=FILE` also the object: every global symbol `FUNC GLOBAL HIDDEN` with a size, `.note.GNU-stack` present, no relocations in `.text`, and a `bti c` landing pad as the first instruction of every function exactly when the object carries the BTI property note. |
| `static_check_x48.py` | Static scan of an assembled x object (objdump and readelf): allowed mnemonics, no fused op, no system register, GPRs written only `x0`–`x8`, `x12`, V registers only `v0`–`v7` and `v16`–`v23` (x4, its 1:1 image) or `v16`–`v31` (x8, x8_t), `.4s` only, one `ret` at the end, backward branches only; each symbol `FUNC GLOBAL HIDDEN` with a size and no other global symbol, `.note.GNU-stack` present. A `bti c` landing pad is accepted as the first instruction of a function only, and required there exactly when the object carries the BTI property note. `--form fused`, for the committed kernels: `fmla` and `fmls` are allowed too, and their number per function must be exact, two of each in x4 and six of each in x8 and x8_t. |
| `regen.sh` | `bash tools/neon64/regen.sh <out-dir> [--plain] [--include-dir DIR] [--src FILE] [--cpp CMD]`: runs both generators and writes `<out-dir>/neon64_static_{e,o,x}.S`, then runs the checkers on the written files (`check_eo.py` for e and o; `check_x48.py` for x, in its final-state mode for the fused form). `--plain` also writes the x kernels in the plain form, as `<out-dir>/plain/neon64_static_x.S`, and checks them (the final-state mode on the six functions and the trace mode on x4); the three files stay the same. The other generator outputs go to `<out-dir>/aux/`. The include directory (default `src/`) must hold `neon64_asm.h` and `ffts_asm_offsets.h`. |

All Python tools run with `python3` (standard library only); the checkers also need a C preprocessor driver
(`--cpp`, default `gcc`), and the static scans need the AArch64 binutils (`aarch64-linux-gnu-objdump`, `-readelf`).

## The generated file form

Both generators emit the form that `src/neon64_asm.h` defines:

* the licence header of a derived file: `SPDX-License-Identifier: BSD-3-Clause`, the port's copyright line and the
  BSD notice of `tools/upstream/neon_static.s`, copied verbatim from the source file;
* one line `generated by tools/neon64/<generator> from tools/upstream/neon_static.s; do not edit`;
* `#include "neon64_asm.h"` and `.arch armv8-a`;
* e/o only: `.equ PLAN_X, FFTS_PLAN_X` for every plan field the kernel reads. `gen_dsplit.py` compares its own LP64
  offsets with the `__aarch64__` values of `<include-dir>/ffts_asm_offsets.h` and fails on a difference;
* `ffts_a64_func <name>` / `ffts_a64_endfunc <name>` around each function. The macros emit `.global`, `.hidden`,
  `.type` and `.size`, a `bti c` landing pad when the compiler builds with branch protection, and `neon64_asm.h`
  emits the `.note.GNU-stack` and GNU property notes. The file has no symbol directive and no stack note of its own.

The checkers accept only this form. They reject a file without `#include "neon64_asm.h"`, with its own
`.global`/`.type`/`.size`/`.hidden` or `.note.GNU-stack`, with literal plan offsets, or without exactly one
`ffts_a64_func`/`ffts_a64_endfunc` pair per function. They then run the file through `<cpp> -E -P -I <include-dir>`,
with the predefined macros of the AArch64 target in the place of the driver's own, and walk each function from
`ffts_a64_func <name>` to `ffts_a64_endfunc <name>`.

The walk must see every instruction that the assembler sees. So `check_eo.py` and `check_x48.py` (both modes) also
refuse any statement that could hide, repeat, insert or rename instructions:

* a preprocessor line other than `#include "neon64_asm.h"`;
* inside a function, a directive other than an alignment (`.if`, `.rept`, `.inst`, …) or a second statement on a line;
* outside the functions, anything but `.arch armv8-a`, `.text` and the `.equ` lines of e and o, so any `.macro`;
* in the text of `neon64_asm.h`, anything but its two macros and their symbol directives.

## Four leaves per iteration in the e and o kernels

Each leaf loop of the A32 source (EE, OO, EE2) computes two leaves per iteration and advances each of its eight input
streams by 16 bytes, so iterations k and k+1 read 32 contiguous bytes of every stream. `gen_dsplit.py` runs two A32
iterations per A64 iteration:

* **Lanes.** The four-leaf body is the D-split body widened lane by lane: each `ld2 {.2s} #16` becomes
  `ld2 {.4s} #32`, which puts structure element e in lane e, so iteration k lands in lanes 0–1 and k+1 in lanes 2–3
  `[A64 ld2_advsimd_mult.txt:106]`; each `fadd`/`fsub`/`fmul`/`trn1`/`trn2` on `.2s` becomes the same operation on
  `.4s`. These work element by element or within 64-bit lane pairs `[A64 fadd_advsimd.txt:87, fsub_advsimd.txt:87,
  fmul_advsimd_vec.txt:87, trn1_advsimd.txt:72, trn2_advsimd.txt:72]`, so lanes 2–3 compute iteration k+1 with the same
  operations and operand order as lanes 0–1 compute k.
* **Stores.** After the A32 `vtrn`, each A32 `vst2` (two `st2 {.2s}` to consecutive 16-byte chunks of one 64-byte block)
  becomes `zip1`/`zip2` and one `stp q` per destination block: `zip1` gives the words `st2` writes for iteration k,
  `zip2` those of k+1 `[A64 zip1_advsimd.txt:72, zip2_advsimd.txt:72, st2_advsimd_mult.txt:104, stp_fpsimd.txt:137]`.
  The scatter's one temporary is the lowest register that holds no live value at that store and is not callee-saved.
* **Output pointers.** Iteration t writes the blocks of `offsets[2t]` and `offsets[2t+1]`; iterations k and k+1 load
  their four entries with two `ldp` into `x3`, `x13` and `x14`, `x15` `[A64 ldp_gen.txt:113]`.
* **Leaf constants.** `ee_ws` (`d16`, `d17`, loop invariants) is duplicated as a 64-bit pair with `dup vN.2d, vN.d[0]`
  `[A64 dup_advsimd_elt.txt:146]`, so iteration k+1 multiplies by exactly the words iteration k uses, whatever the
  table holds. The `dup` follows the loop-skip `cbz`, so a call that runs no four-leaf iteration does not execute it.
* **Counts.** For a loop count c ≥ 1 in `x11`: `lsr x16, x11, #1`, `cbz x16` past the four-leaf loop, the four-leaf
  loop counting `x16` down, then `tbz x11, #0` past the tail: an odd count runs one two-leaf iteration last, the D-split
  body without its `subs`/`b.ne` `[A64 lsr_ubfm.txt:74, cbz.txt:49, tbz.txt:54]`. Every count c ≥ 1 is handled; real
  plans have odd `i0` and odd (e) or even (o) `i1`, so some tails and no-tail exits run only on synthetic plans.
* **Unchanged.** The prologue, the seams EO and OE, the reloads, the guards and the epilogue are the D-split code byte
  for byte; so are the tails. The plan contract is unchanged.

The generator asserts the conditions the stage relies on: only `ee_ws` is live at a loop head, no value of a loop is
live after it, the stored values die at their `st2` (the back edge and the tail included), `x13` is not read between
the two offsets loads, and `x3`, `x13` and `x11`, which end a loop with other values than in the two-leaf form, are
written before they are read again. In place for power-of-two N ≥ 32, which the library does not support, the four-leaf
loads read iteration k+1's input before iteration k's stores, so that unsupported output differs from the two-leaf
kernels'.

## The loop bodies of x8 and x8_t

This section describes the plain form; the next one derives the committed, fused form from it.

`gen_x48.py` lowers all six functions 1:1 first: the A32 order, the register image above. That is the plain form of x4.
A second stage then rewrites the loop bodies of x8 and x8_t; their prologue, `b.ne` and epilogue stay.

* **No spills.** The A32 code has 16 Q registers. It stores two register pairs into rows 1 and 3 of its own output (lines
  959 and 963 of the A32 source, 1126 and 1130 in x8_t) and reloads them later. The stage puts the vector instructions
  into SSA form, gives the readers of each reload the spilled pair and drops the two stores and the two reloads. A
  comment line at the loop head stands for each of the four. The body has 92 instead of 96 instructions, and every
  output word is written once.
* **Order.** The body follows a fixed order. The table `X8_ORDER` lists the 92 instructions as A32 lines of the forward
  x8; the other three bodies (the inverse, x8_t) use the same positions. The stage refuses a table that is not a
  permutation of the body, or that moves an instruction above one it depends on: a vector value, the flags, or a
  general register that both name. The last rule keeps any two accesses through one base register, and the updates of
  that register, in the A32 order. Accesses through different base registers may pass each other: they address different
  rows or the twiddles, which are disjoint under the preconditions of the final-state mode. `--order FILE` replaces the
  table.
* **Registers.** `v0`–`v7` and `v16`–`v31`, all caller-saved, are allocated by one deterministic pass in the new order;
  the two registers of an `ld1`, `st1` or `st2` are consecutive. No vector value crosses an iteration.

The arithmetic is unchanged: the same operations with the same operand order, so the results are bit-identical.
Because the order of the word accesses changes, the trace mode of `check_x48.py` cannot prove these bodies; its
final-state mode does, and it shares no code with the generator. `--one-to-one` stops after the first stage. The trace
mode still proves that form, and the gate checks that it does.

## The fused form of the x kernels

`gen_x48.py --form fused`, the default, writes x4, x8 and x8_t with `fmla` or `fmls` in every twiddle product.
**It is the committed form**: `src/neon64_static_x.S`, which every NEON build of the library uses. The gate also
generates the plain form in its work directory, tests it bit for bit against the ARM32 build, and tests the committed
form against a C model of the rule below. The e and o kernels have no fused form.

* **The rule.** A component of a twiddle product is a sum of two products. `fmla` and `fmls` add a product to a register
  with one rounding `[A64 fmla_advsimd_vec.txt:87, fmls_advsimd_vec.txt:87]`, so one product of the sum is rounded by an
  `fmul` and the other one is fused. With z = data, w = twiddle and fl(·) = a rounded product, the product with the real
  part of the **data** is always the rounded one:

  | Value | A32 source | Fused form | Instructions |
  |---|---|---|---|
  | re(z·w) | zr·wr − zi·wi | fl(zr·wr) − zi·wi | `fmul`, `fmls` |
  | im(z·w) | zi·wr + zr·wi | fl(zr·wi) + zi·wr | `fmul`, `fmla` |
  | re(z·conj w) | zi·wi + zr·wr | fl(zr·wr) + zi·wi | `fmul`, `fmla` |
  | im(z·conj w) | zi·wr − zr·wi | computed negated: fl(zr·wi) − zi·wr | `fmul`, `fmls` |

  The two readers of the negated value exchange `fadd` and `fsub`: x + v becomes x − (−v).
* **Why this product.** The choice decides which exact symmetries of a transform survive. This one keeps, bit for bit
  up to the sign of a zero, the conjugate symmetry of the transform of a real input, its counterpart for an imaginary
  input, the real output of a Hermitian input, the point symmetry of a real 2-D input, F(−x) = −F(x), and that the
  inverse is the conjugate of the forward of the conjugate. F(i·x) = i·F(x) holds exactly in the plain form and does
  not in this one. The gate checks the symmetries on the library (S6).
* **Results.** They are not those of the A32 source: many output words differ in their last bits. They do not depend on
  the compiler, on the core or on the alignment of the buffers, because the operations are fixed in the assembly.
* **Code.** Each sum is one instruction less: x4 has 32 instead of 36 instructions, the loop bodies of x8 and x8_t 80
  instead of 92. The stage works on the SSA form of the last section and finds the part of the data from the register of
  the `ld1` pair that a product reads; it refuses a product or a reader that does not fit the rule. All three kernels
  follow their own order tables, `X4_FUSED_ORDER` and `X8_FUSED_ORDER`, and registers allocated by the same pass. No
  callee-saved register, no frame.
* **Proof.** `check_x48.py --mode final-state --form fused` has an own node for each fused operation (accumulator and two
  factors), so it sees which product is fused. It derives the expected expressions from its own A32 walk by the rule
  above. The part of the data and of the twiddle of each factor comes from the address that the A32 side loaded the
  word from: the kernels' data and twiddles are blocked split, 16 bytes of real parts and then the 16 bytes of their
  imaginary parts. Everything else is the final-state mode of the next section. A pair left unfused, the other product
  rounded, `fmla` for `fmls`, a reader whose `fadd` or `fsub` was not exchanged and a fused operation that the rule does
  not give, read or not, are findings. The plain form refuses every fused operation by its vocabulary.

## The final-state mode of check_x48.py

The trace mode proves that the A64 code makes the same word accesses in the same order as the A32 source, which holds
for any memory contents and any aliasing. A kernel that keeps a spilled value in a register, or orders independent
accesses differently, as x8 and x8_t do, changes that order. `check_x48.py --mode final-state` proves the weaker
property that such a change needs: every output word ends with the same symbolic expression as in the A32 source (the
same operations with the same operand order, which also fixes the NaN payload when FPCR.DN is 0), the same words are
written, and the final ABI state is intact.

* **Memory model.** Word-granular. An address is a normalised linear expression over `data`, `n` and `ws` (and the
  iteration index `j`) plus a constant. A load returns the last value stored to its word, otherwise the initial content
  `M[address]`. Every access must fall into a region of the preconditions; inside the regions two addresses name the
  same word exactly when they are equal, so every alias question is decided. An access outside them is a finding.
* **Preconditions**, printed in the EQUIVALENT line: x4, `ws[0,32)` disjoint from `data[0,128)`; x8 and x8_t, `n ≥ 32`
  and `n ≡ 0 mod 32`, the eight rows `data + k·n + [0,n)` (k = 0…7) pairwise disjoint, and `ws[0,3n)` disjoint from
  `data[0,8n)`. They are decided over the loop-head state, not taken from distinct register names: each side's
  loop-head GPRs are derived from the entry walk and one body walk (a constant step per GPR) and proven by induction to
  be `H(j) = H(0) + j·step`; every access of the body at symbolic `j` must then lie in iteration `j`'s 32-byte chunk
  `data + k·n + 32·j + [0,32)` of a row or its 96-byte chunk `ws + 96·j + [0,96)`, which lie inside their regions
  because `j < n/32` and are disjoint for different `j`; and both sides must exit when `n − 32·(j+1) = 0`, so both run
  `n/32` iterations. A fact that cannot be shown is a finding, and the verdict is then not EQUIVALENT.
* **What is compared.** Whole-function walks at `n` = 32, 64 and 96 (each branch decided by its flags) and one
  iteration at symbolic `j` from fresh vector registers, so no value may be carried across iterations in a register:
  the store maps (the final expression of every written word, and the set of written words). At `ret`: `x19`–`x30`
  unchanged, the low halves of `v8`–`v15` unchanged, `x18` never named; SP cannot change, because no instruction of the
  vocabulary names it. `v0`–`v7` and `v16`–`v31` are free. The rules of the A64 front end of the trace mode
  (vocabulary, `.4s` only, no write to `v8`–`v15`, `x18`–`x30` or SP) apply as well, and the entry and exit segments of
  a loop kernel must not access memory.
* **Limits.** The proof assumes that no region wraps around the address space. It compares expressions, not values:
  a rewrite that is equal in floating point but not as an expression (for example `a + b` for `b + a`) is refused. The
  regions are the kernels' contract as `src/ffts_static.c` calls them; a kernel with another loop shape (more than one
  loop, accesses outside the iteration's chunks, memory accesses before or after the loop) is refused, not proven.

The gate runs the mode on the committed x source (`--form fused`) and on the plain one (S1), and on fixtures and plants
that `tests/gate/xfs/variants.py` derives from the plain one (S8).

## The final-state checker of the e and o kernels (check_eo.py)

`gen_dsplit.py --check-asm` compares ordered store streams and rebuilds the A32 side with the generator's own
lowering; it accepts only the two-leaf D-split shape (`.2s`, `subs #1`, one loop per A32 loop), so it cannot check the
four-leaf kernels. `check_eo.py` proves the same final-state property as `check_x48.py --mode final-state`, for the e
and o kernels, without either restriction; it is the checker of the committed e and o kernels:
`python3 tools/neon64/check_eo.py --src tools/upstream/neon_static.s --func e|o --asm FILE.S [--cpp CMD]`.

* **Front ends.** Its own A32 front end expands the e or o macro of the A32 source for each direction and gives
  `vld1`/`vld2`/`vst1`/`vst2`/`vstmia`, `vtrn`, `vswp`, `vorr` and the FP operations their ISA semantics. Its A64 front
  end has a four-word value model per V register: a 64-bit write (`.2s`, `.8b`, a `d` register) zeroes words 2–3, an
  element insert keeps the others, `.2d` elements are word pairs. The A64 vocabulary is `fadd`/`fsub`/`fmul` (`.2s`,
  `.4s`), `trn`/`zip`/`uzp` 1 and 2, `ext`, `dup` and `ins`/`mov` by element, `mov`/`orr` of a whole register,
  `ld1`–`ld4` and `st1`–`st4` (multiple and single structures), `ld1r`, `ldr`/`str`/`ldp`/`stp` of `s`, `d`, `q` and
  `x`, post-index by immediate or register, `add`/`sub`/`adds`/`subs`/`cmp`/`cmn`, `mov`, `lsl`/`lsr`/`asr`,
  `and`/`ands`/`tst`, `b`, `b.<cond>`, `cbz`/`cbnz`, `tbz`/`tbnz` forward and backward, and `ret`. Anything else is a
  finding. Plan fields are resolved by name through `ffts_asm_offsets.h` on both sides: the ILP32 literals of the A32
  source, the `.equ PLAN_X, FFTS_PLAN_X` names of the A64 source (a literal plan offset is a finding).
* **Memory model.** Word-granular. An address is a normalised linear expression over `plan`, `in`, `out`, the value
  of `plan->offsets`, the entries `offsets[k]`, the leaf-constant pointers and the entry SP, plus a constant. Every
  access is classified into one region: `in[0,8N)`, output block `k` (`out + 4·offsets[k] + [0,64)`, `k < N/8`), the
  16-byte tables `ee_ws`, `eo_ws` and `oe_ws`, a plan field, `offsets[k]`, or the stack below the entry SP. Only the
  output blocks and the stack may be written. Inside a region two addresses name the same word exactly when they are
  equal, so every alias question is decided. An access that no region places is a finding.
* **Preconditions**, printed in the EQUIVALENT line: `N = 16·(i0 + 1 + 2·i1)` and `i0 ≥ 1`; the `N/8` output blocks
  pairwise disjoint; `in[0,8N)`, the plan, `offsets[0,N/8)` and the leaf constants disjoint from every output block;
  the stack below the entry SP disjoint from all of them. The read-only regions may overlap each other.
* **Which counts are proven.** Each A32 loop iteration consumes 16 bytes of each of the 8 input streams and two
  `offsets[]` entries; EE runs `i0` times, the seam block once, OO and EE2 `i1` times each, so a plan consumes its
  streams and `offsets[]` exactly when `N = 16·(i0 + 1 + 2·i1)`. The checker walks both sides with concrete counts
  `(i0, i1) ∈ {1…5} × {0…4}` (25 plans per function, `N` = 32…224, `offsets[k]` symbolic), so every parity of every
  loop count and the `i1 = 0` skip are taken. Real plans have odd `i0`, odd `i1` for e and even `i1` for o; the other
  parities exist only here. Branches are decided by the concrete flags. This is an enumeration, not an induction: the
  proof covers loops of up to 5 (EE) or 4 (OO, EE2) iterations and every parity, not every count.
* **What is compared**, per function and plan: the store maps (lost words, extra words, words with another
  expression) and, at `ret`, SP at its entry value, `x19`–`x30` and the low halves of `v8`–`v15` unchanged, `x18`
  never named and `x0` never written; no stack access below SP (AAPCS64 has no red zone), and no directive other than
  an alignment inside a function (`.inst` or `.rept` could hide instructions). A refused kernel prints the plans that
  refuse it, so a defect confined to a tail shows up only at its parity.
* **Limits.** Expressions are compared, not values (as in `check_x48.py`). The FPSR exception flags of discarded lanes
  are not compared. Counts beyond the enumeration are not proven; the gate's per-pass oracle (S3) and union harnesses
  (S4) run the kernels on real plans of larger sizes, and the union harnesses also on the plans of the enumeration
  (the parity grid).

The gate runs `check_eo.py` on the committed e and o sources (S1) and on fixtures and plants that
`tests/gate/eofs/variants.py` derives from them (S8).

## ISA citations

Generator tables and comments cite the instruction semantics as `[A64 <page>.txt:<line>]` and
`[ISA32 <page>.txt:<line>]`. These are line numbers in plain-text renderings of the instruction pages of the
**Arm A-profile ISA XML release 2023-12**, one text file per instruction page:

| Set | Release archive (developer.arm.com) | sha256 |
|---|---|---|
| A64 | `ISA_A64_xml_A_profile-2023-12.tar.gz` | `9515a8fed1ebdb85a52901e283911b025a98b8b7390eacbadc05588a21d23024` |
| AArch32 | `ISA_AArch32_xml_A_profile-2023-12.tar.gz` | `33962736d28180388e9f852c4bb12a5b15e8baeb5ce4e9362708e5689b46321a` |

Each archive contains the XML sources and an `xhtml/` rendering of every page in its directory
`ISA_<set>_xml_A_profile-2023-12/` (it also carries the 2023-09 tree as the base of its change report). The text pages
are produced from that `xhtml/` directory by a plain HTML-to-text pass (standard library only) that keeps tables as
`|`-separated rows; each file keeps the page's name with the extension `.txt`
(for example `xhtml/fadd_advsimd.html` → `fadd_advsimd.txt`, `xhtml/vld1_m.html` → `vld1_m.txt`). A line number therefore
locates a sentence of the official page; the cited text can also be found by searching the page itself. Nothing the
kernels use changed after 2023-12: ARMv7 NEON and ARMv8.0 AdvSIMD are frozen.
