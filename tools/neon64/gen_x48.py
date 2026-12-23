#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# This generator encodes tools/upstream/neon_static.s, which carries the following notice:
#
# This file is part of FFTS -- The Fastest Fourier Transform in the South
#
# Copyright (c) 2016, Jukka Ojanen <jukka.ojanen@kolumbus.fi>
# Copyright (c) 2012, Anthony M. Blake <amb@anthonix.com>
# Copyright (c) 2012, The University of Waikato 
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
# * Neither the name of the organization nor the
# names of its contributors may be used to endorse or promote products
# derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL ANTHONY M. BLAKE BE LIABLE FOR ANY
# DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""gen_x48.py -- A32 -> A64 mapping of the Q-only combine kernels neon_static_x4, neon_static_x8 and
neon_static_x8_t (src/neon_static.s:817-1224@b22d839), both `.if \\forward` expansions. It writes one of two forms:
  --form fused (the default)  the committed src/neon64_static_x.S. Every twiddle product uses one fused multiply-add;
                              the results differ from those of the A32 source in the last bits.
  --form plain                every Q operation becomes one .4s operation with the same operand order, so the results are
                              those of the A32 source, bit for bit. The gate generates this form and tests it against
                              the ARM32 build; the fused form is derived from it.
Neither form uses a callee-saved register or a frame.

Two stages give the plain form:
  1. The 1:1 lowering of all six functions, in the A32 order, under the register image q0-q7 -> v0-v7,
     q8-q15 -> v16-v23. It is the plain form of x4.
  2. The loop bodies of x8 and x8_t (loop_body):
     a. SSA form: every vector result gets its own number; a body that reads a vector register before it writes it is
        refused, so no vector value crosses an iteration.
     b. The A32 code has 16 Q registers and stores two register pairs into its output rows 1 and 3, to reload them
        later. The readers of each reload get the spilled pair, and the two stores and the two reloads are dropped. The
        row may not be named between a spill and its reload.
     c. The body is put into a fixed order, X8_ORDER (A32 line numbers). The stage refuses a table that is not a
        permutation of the body, or that moves an instruction above one it depends on: a vector value, the flags, or a
        GPR that both name (so any two accesses through one base register, and its updates, keep their A32 order). It
        assumes that different base registers address different rows, which are the preconditions that
        check_x48.py --mode final-state states and works with.
     d. v0-v7 and v16-v31 are allocated deterministically: the two registers of an LD1, ST1 or ST2 are consecutive.
     The prologue, b.ne and the epilogue stay as stage 1 wrote them.
--one-to-one stops after stage 1: x8 and x8_t in the A32 order with the spills, which the trace mode proves.

The fused form has one step more. After step b, and for x4 as well, every sum of two twiddle products becomes one
rounded product and one fused multiply-add (fuse). With z = data, w = twiddle and fl = a product rounded by fmul, the
product with the REAL part of the data is rounded and the one with the imaginary part is fused:
     re(z*w)      = fl(zr*wr) - zi*wi     fmul, fmls
     im(z*w)      = fl(zr*wi) + zi*wr     fmul, fmla
     re(z*conj w) = fl(zr*wr) + zi*wi     fmul, fmla
     -im(z*conj w) = fl(zr*wi) - zi*wr    fmul, fmls: the A32 value negated, so its readers x + v and x - v become x - t
                                          and x + t
Each fused pair is one instruction less: 4 in x4, 12 per iteration of x8 and x8_t. The orders are X4_FUSED_ORDER and
X8_FUSED_ORDER; there an fmul keeps the line of its A32 product and an fmla or fmls has the line of the A32 sum. Step d
allocates x4 too, and gives a fused operation the register of its accumulator, which A64 overwrites with the result.

Outputs (--out DIR):
  x48.S              commented A64 file with the six functions <prefix>_x4_f/_i, <prefix>_x8_f/_i, <prefix>_x8_t_f/_i
                     in the neon64_asm.h form: licence header (SPDX, copyright, the upstream BSD notice of
                     the A32 source copied verbatim), a generated-by line, #include "neon64_asm.h", .arch armv8-a,
                     ffts_a64_func / ffts_a64_endfunc around each function (the macros add .hidden, the BTI landing
                     pad and the property notes); every A64 line carries "// <A32 line>: <A32 text>", and an A32
                     instruction without A64 code is a comment line that says why
  mapping_rows.md    one table row per non-blank source line 817-1224 (both .if branches)
  counts.md          static counts per kernel and block, executed counts per iteration and per call, histograms
  forms.json         the distinct A32 forms (mnemonic shape) with one representative line each
The generator then runs the independent symbolic checker (check_x48.py, own A32 and A64 front ends) on the emitted
file and fails if it reports anything (regeneration is checked for equality and by --check-asm): for the fused form the
final-state mode with --form fused on the six functions; for the plain form the final-state mode on the six functions
and the trace mode on x4; with --one-to-one the trace mode on the six functions.

Options:
  --prefix P         symbol prefix (default neon_static, i.e. the upstream names of src/neon.h)
  --form fused|plain the form to write or to check (default fused, but plain with --one-to-one, which excludes fused)
  --one-to-one       stage 1 only: every function in the A32 order under the register image, the x8 and x8_t spills
                     included
  --order FILE       x8 and x8_t in the order of FILE (A32 lines of the x8 forward body, separated by blanks or
                     newlines) instead of X8_FUSED_ORDER (X8_ORDER for the plain form)
The next two need --one-to-one:
  --split-lists      lower every two-register list through the fallback used when a list spans q7/q8 (v7/v16 are
                     not consecutive mod 32): LDP/STP Q for vld1/vst1, two MOVs to v24/v25 + ST2 for vst2. No list of
                     the source needs it; the option exists so that the fallback path is assembled, checked and run.
  --image identity   q n -> v n (the 2025 x4/x8 image; NEGATIVE CONTROL only: writes callee-saved v8-v15)
  --check-asm FILE   only run the symbolic checker on FILE (functions <prefix>_<kernel>_{f,i}); exit 1 on findings.
                     FILE must be in the neon64_asm.h form; the checker runs it through <cpp> -E -P -I <include-dir>
  --include-dir DIR  directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of this tree)
  --cpp CMD          the C preprocessor driver (default gcc)
usage: gen_x48.py --src tools/upstream/neon_static.s --out DIR [--form fused|plain] [--prefix P] [--order FILE]
                  [--include-dir DIR] [--cpp CMD]
       gen_x48.py --src tools/upstream/neon_static.s --out DIR --one-to-one [--split-lists] [--image dp5|identity] [...]
       gen_x48.py --src tools/upstream/neon_static.s --check-asm FILE [--form fused|plain | --one-to-one] [--prefix P]
                  [--include-dir DIR] [--cpp CMD]
"""
import argparse, collections, hashlib, json, os, re, sys

KERNELS = [('x4', 817, 890), ('x8', 892, 1057), ('x8_t', 1059, 1224)]
FIRST, LAST = 817, 1224

# ISA citations: [A64 <page>.txt:<line>] and [ISA32 <page>.txt:<line>] are lines of the A64 and AArch32 text pages
# of the Arm A-profile 2023-12 release (README.md says how the text pages are produced)
C32 = {'vadd': 'ISA32 vadd_f.txt:179', 'vsub': 'ISA32 vsub_f.txt:179', 'vmul': 'ISA32 vmul_f.txt:179',
       'vld1': 'ISA32 vld1_m.txt:120,289,324', 'vst1': 'ISA32 vst1_m.txt:120,324', 'vst2': 'ISA32 vst2_m.txt:72,224',
       'add_i': 'ISA32 add_i.txt:174', 'add_r': 'ISA32 add_r.txt:198', 'mov': 'ISA32 mov_r.txt:249',
       'subs': 'ISA32 sub_i.txt:189', 'bne': 'ISA32 b.txt:131', 'bx': 'ISA32 bx.txt:68',
       'push': 'ISA32 push.txt:61', 'pop': 'ISA32 pop_ldm.txt:94 (LDM, ldm.txt:197)',
       'vpush': 'ISA32 vpush_vstm.txt:18 (VSTMDB, vstm.txt:209)', 'vpop': 'ISA32 vpop_vldm.txt:18 (VLDM, vldm.txt:209)'}
C64 = {'fadd': 'A64 fadd_advsimd.txt:87', 'fsub': 'A64 fsub_advsimd.txt:87', 'fmul': 'A64 fmul_advsimd_vec.txt:87',
       'fmla': 'A64 fmla_advsimd_vec.txt:87', 'fmls': 'A64 fmls_advsimd_vec.txt:87',
       'ld1': 'A64 ld1_advsimd_mult.txt:122,175', 'st1': 'A64 st1_advsimd_mult.txt:122,175',
       'st2': 'A64 st2_advsimd_mult.txt:81,104', 'ldp': 'A64 ldp_fpsimd.txt:139', 'stp': 'A64 stp_fpsimd.txt:137',
       'mov16b': 'A64 mov_orr_advsimd_reg.txt (ORR, orr_advsimd_reg.txt:62)', 'add_i': 'A64 add_addsub_imm.txt:72',
       'add_r': 'A64 add_addsub_shift.txt:77', 'mov': 'A64 mov_orr_log_shift.txt:68 (ORR, orr_log_shift.txt:85)',
       'subs': 'A64 subs_addsub_imm.txt:72', 'b.ne': 'A64 b_cond.txt:74', 'ret': 'A64 ret.txt:37'}

GPR = {**{'r%d' % i: 'x%d' % i for i in range(13)}, 'ip': 'x12'}

RE_FP = re.compile(r'^v(add|sub|mul)\.f32\s+([dq])(\d+),\s*([dq])(\d+),\s*([dq])(\d+)$')
RE_LS = re.compile(r'^v(ld1|st1|st2)\.32\s+\{q(\d+),\s*q(\d+)\},\s*\[(\w+),\s*:128\](!?)$')
RE_ADDI = re.compile(r'^add\s+(\w+),\s*(\w+),\s*#(\d+)$')
RE_ADDR = re.compile(r'^add\s+(\w+),\s*(\w+),\s*(\w+)(?:,\s*lsl\s*#(\d+))?$')
RE_MOV = re.compile(r'^mov\s+(\w+),\s*(\w+)$')
RE_SUBS = re.compile(r'^subs\s+(\w+),\s*(\w+),\s*#(\d+)$')
RE_BNE = re.compile(r'^bne\s+(\w+)$')


def image_fn(name):
    if name == 'dp5':
        return lambda q: q if q < 8 else q + 8
    if name == 'identity':
        return lambda q: q
    raise SystemExit('unknown image ' + name)


def strip(t):
    return t.split('@')[0].strip()


def expand(src, first, last, forward):
    """the lines of one macro expansion: (line, kind, text, branch) with kind insn|label|sym|dir|cpp and branch
    None (both expansions) / 'f' / 'i' (inside .if / .else)"""
    out, stack, active, cur = [], [], True, None
    for ln in range(first, last + 1):
        raw = src[ln - 1]
        t = strip(raw)
        if not t:
            continue
        if t.startswith('#'):
            continue
        if t.startswith('.if'):
            stack.append((active, cur)); cur = 'f'; active = active and forward; continue
        if t == '.else':
            pa, _ = stack[-1]; cur = 'i'; active = pa and not forward; continue
        if t == '.endif':
            active, cur = stack.pop(); continue
        if not active:
            continue
        br = cur if stack else None
        m = re.match(r'^([\w.]+):$', t)
        if m:
            out.append((ln, 'label' if m.group(1).isdigit() else 'sym', m.group(1), br)); continue
        if t.startswith('.'):
            out.append((ln, 'dir', ' '.join(t.split()), br)); continue
        out.append((ln, 'insn', ' '.join(t.split()), br))
    return out


class Lowerer:
    def __init__(self, image='dp5', split_lists=False):
        self.I = image_fn(image)
        self.split = split_lists
        self.fallbacks = []          # (line, A32 text) lowered through the non-consecutive fallback

    def V(self, q):
        return 'v%d' % self.I(q)

    def lower(self, ln, s):
        """-> (a64 instruction list, A32 cite, A64 cites, note, form)"""
        m = RE_FP.match(s)
        if m:
            op, k1, d, k2, n, k3, mm = m.groups()
            if not (k1 == k2 == k3 == 'q'):
                raise SystemExit('line %d: D-register operand in a Q-only kernel: %s' % (ln, s))
            d, n, mm = int(d), int(n), int(mm)
            return (['f%s %s.4s, %s.4s, %s.4s' % (op, self.V(d), self.V(n), self.V(mm))], C32['v' + op],
                    [C64['f' + op]], 'Q op 1:1 (same operand order)', 'v%s.f32 q,q,q' % op)
        m = RE_LS.match(s)
        if m:
            op, a, b, rn, wb = m.group(1), int(m.group(2)), int(m.group(3)), GPR[m.group(4)], m.group(5)
            if b != a + 1:
                raise SystemExit('line %d: A32 Q list not consecutive: %s' % (ln, s))
            va, vb = self.I(a), self.I(b)
            post = ', #32' if wb else ''
            cons = vb == (va + 1) % 32
            form = 'v%s.32 {q,q}, [r :128]%s' % (op, '!' if wb else '')
            if cons and not self.split:
                note = 'list v%d,v%d consecutive mod 32' % (va, vb)
                if op == 'st2':
                    note += '; split -> interleaved (only x8_t)'
                return (['%s {v%d.4s, v%d.4s}, [%s]%s' % (op, va, vb, rn, post)], C32['v' + op], [C64[op]], note, form)
            self.fallbacks.append((ln, s))
            why = ('q%d/q%d -> v%d/v%d not consecutive mod 32' % (a, b, va, vb)) if not cons else 'forced by --split-lists'
            if op in ('ld1', 'st1'):
                pr = 'ldp' if op == 'ld1' else 'stp'
                return (['%s q%d, q%d, [%s]%s' % (pr, va, vb, rn, post)], C32['v' + op], [C64[pr]],
                        'FALLBACK (%s): %s = same 32 bytes in the same order' % (why, pr.upper()), form)
            return (['mov v24.16b, v%d.16b' % va, 'mov v25.16b, v%d.16b' % vb,
                     'st2 {v24.4s, v25.4s}, [%s]%s' % (rn, post)], C32['vst2'], [C64['mov16b'], C64['st2']],
                    'FALLBACK (%s): copies to the consecutive pair v24/v25, then ST2' % why, form)
        m = RE_ADDI.match(s)
        if m:
            d, n, imm = m.groups()
            return (['add %s, %s, #%s' % (GPR[d], GPR[n], imm)], C32['add_i'], [C64['add_i']], 'pointer', 'add r,r,#imm')
        m = RE_ADDR.match(s)
        if m:
            d, n, r, sh = m.groups()
            txt = 'add %s, %s, %s' % (GPR[d], GPR[n], GPR[r]) + (', lsl #%s' % sh if sh else '')
            return ([txt], C32['add_r'], [C64['add_r']], 'region pointer; x1 = n (size_t) used as a byte stride',
                    'add r,r,r' + (',lsl' if sh else ''))
        m = RE_MOV.match(s)
        if m:
            d, n = m.groups()
            return (['mov %s, %s' % (GPR[d], GPR[n])], C32['mov'], [C64['mov']], 'store cursor', 'mov r,r')
        m = RE_SUBS.match(s)
        if m:
            d, n, imm = m.groups()
            return (['subs %s, %s, #%s' % (GPR[d], GPR[n], imm)], C32['subs'], [C64['subs']],
                    'loop counter = remaining bytes per region (64-bit size_t); flags live until b.ne', 'subs r,r,#imm')
        m = RE_BNE.match(s)
        if m:
            return (['b.ne %s' % m.group(1)], C32['bne'], [C64['b.ne']], 'Z from the subs (nothing in between sets flags)',
                    'bne')
        if s.startswith('vpush'):
            return ([], C32['vpush'], [], 'no A64 code: v4-v7 are caller-saved on AAPCS64 and v8-v15 are never written',
                    'vpush')
        if s.startswith('vpop'):
            return ([], C32['vpop'], [], 'no A64 code: nothing was saved', 'vpop')
        if s.startswith('push'):
            return ([], C32['push'], [], 'no A64 code: only caller-saved x0-x8, x12 are written; x30 is never written',
                    'push')
        if re.match(r'^pop\s+\{.*pc\}$', s):
            return (['ret'], C32['pop'], [C64['ret']], 'return through x30 (never written)', 'pop {..,pc}')
        if s == 'bx lr':
            return (['ret'], C32['bx'], [C64['ret']], 'return through x30', 'bx lr')
        raise SystemExit('line %d: unhandled A32 instruction: %s' % (ln, s))


def generate(src, image='dp5', split=False):
    """{(kernel, forward): [entry]} with entry = dict(line, kind, a32, a64, c32, c64, note, form, branch)"""
    low = Lowerer(image, split)
    res = {}
    for k, a, b in KERNELS:
        for fw in (1, 0):
            ents = []
            for ln, kind, t, br in expand(src, a, b, fw):
                e = dict(line=ln, kind=kind, a32=t, a64=[], c32='', c64=[], note='', form='', branch=br)
                if kind == 'insn':
                    e['a64'], e['c32'], e['c64'], e['note'], e['form'] = low.lower(ln, t)
                ents.append(e)
            res[k, fw] = ents
    return res, low


# ------------------------------------------------------------------ stage 2: the loop bodies of x8 and x8_t
# The order of the loop body, as A32 lines of the forward expansion of neon_static_x8 without its four spill
# instructions. The k-th instruction of the inverse expansion and of both x8_t expansions follows the k-th of this one.
X8_ORDER = (
    924, 926, 928, 937, 955, 930, 956, 927, 941, 929, 994, 934, 1002, 933, 925, 931, 932, 935, 1000, 936, 960, 938,
    940, 971, 939, 957, 958, 961, 968, 967, 965, 966, 964, 942, 969, 943, 962, 973, 946, 945, 948, 947, 970, 972,
    1012, 1011, 1010, 1008, 1017, 1013, 1016, 975, 974, 1015, 976, 977, 978, 980, 981, 979, 1019, 1018, 1022, 1021,
    986, 983, 987, 984, 982, 993, 1024, 996, 1001, 1004, 1023, 992, 1025, 1009, 1026, 1029, 1014, 1039, 1037, 1028,
    1032, 1041, 1031, 1047, 1051, 1038, 1045, 1052)
# The orders of the fused form, the committed one: of x4, as A32 lines of its forward expansion, and of the loop body as above.
# A fused operation has the line of its A32 sum; the line of the product that it fuses is not in the table.
X4_FUSED_ORDER = (
    837, 841, 840, 844, 842, 846, 850, 848, 849, 847, 845, 855, 857, 856, 854, 860, 861, 858, 859, 863, 862, 865, 871,
    876, 875, 869, 879, 884, 878, 885, 886)
X8_FUSED_ORDER = (
    924, 926, 928, 937, 929, 932, 955, 931, 956, 930, 941, 957, 994, 958, 1000, 925, 936, 940, 938, 1002, 939, 968, 971,
    966, 964, 969, 942, 972, 943, 962, 973, 970, 946, 947, 948, 945, 1008, 1012, 1013, 1016, 974, 975, 976, 981, 977,
    978, 979, 980, 1018, 1019, 1021, 1022, 982, 983, 984, 986, 987, 993, 996, 992, 1023, 1024, 1025, 1001, 1004, 1009,
    1026, 1028, 1029, 1031, 1037, 1014, 1032, 1039, 1041, 1038, 1047, 1045, 1051, 1052)
POOL = tuple(range(0, 8)) + tuple(range(16, 32))      # the caller-saved V registers
DEFS = {'fadd': 1, 'fsub': 1, 'fmul': 1, 'ld1': 2, 'st1': 0, 'st2': 0, 'subs': 0,      # vector results, first in the text
        'add': 0, 'mov': 0}                                                            # only in the body of x4 (GPRs)
LISTS = ('ld1', 'st1', 'st2')
RE_V = re.compile(r'\bv\d+\b')


class Op:
    """one instruction of a loop body (or of the body of x4): vals = the values of its V operands in text order, the first
    ndef of them its results; acc = the value that a fused operation accumulates to, in the register of its result"""
    acc = None

    def __init__(self, ent, first_value, cur):
        if len(ent['a64']) != 1 or ent['a64'][0].split()[0] not in DEFS:
            raise SystemExit('line %d: not one instruction of the loop-body vocabulary: %s' % (ent['line'], ent['a64']))
        self.ent, self.line, self.text = ent, ent['line'], ent['a64'][0]
        self.mn = self.text.split()[0]
        self.ndef = DEFS[self.mn]
        regs = RE_V.findall(self.text)
        for r in regs[self.ndef:]:
            if r not in cur:
                raise SystemExit('line %d: %s reads a vector value of the iteration before' % (self.line, self.text))
        self.vals = list(range(first_value, first_value + self.ndef)) + [cur[r] for r in regs[self.ndef:]]
        cur.update(zip(regs[:self.ndef], self.vals))
        self.gprs = set(re.findall(r'\bx\d+\b', self.text))
        self.post = self.mn in LISTS and not self.text.endswith(']')
        self.flags = self.mn == 'subs'

    defs = property(lambda self: self.vals[:self.ndef])
    uses = property(lambda self: self.vals[self.ndef:] + ([] if self.acc is None else [self.acc]))

    def rewrite(self, mn, vals, acc=None, **ent):
        """another arithmetic operation of three .4s registers in the place of this one"""
        self.mn, self.vals, self.acc = mn, vals, acc
        self.text = mn + ' v0.4s, v0.4s, v0.4s'                     # the registers come from emit()
        self.ent = dict(self.ent, c64=[C64[mn]], **ent)

    def emit(self, reg):
        it = iter(self.vals)
        return RE_V.sub(lambda m: 'v%d' % reg[next(it)], self.text)


def ssa(ents):
    ops, cur, n = [], {}, 0
    for e in ents:
        ops.append(Op(e, n, cur))
        n += ops[-1].ndef
    return ops


def forward_spills(ops, name):
    """drops the two spills and their reloads; the readers of a reload get the spilled values. Returns (the remaining
    instructions, the entries of the four dropped ones with the reason as their note)"""
    dropped, gone = [], set()
    for i, s in enumerate(ops):
        if s.mn != 'st1' or s.post:
            continue
        row = next(iter(s.gprs))
        r = next((o for o in ops[i + 1:] if row in o.gprs), None)
        if r is None or r.mn != 'ld1' or r.post:
            raise SystemExit('%s: the store of line %d is not followed by its reload' % (name, s.line))
        fwd = dict(zip(r.vals, s.vals))
        for o in ops:
            o.vals = [fwd.get(v, v) if o is not r else v for v in o.vals]
        gone |= {id(s), id(r)}
        for o, why in ((s, 'the pair stays in registers up to the readers of its reload, line %d' % r.line),
                       (r, 'its readers use the pair of line %d, kept in registers' % s.line)):
            dropped.append(dict(o.ent, a64=[], c64=[], note='no A64 code: ' + why))
    if len(dropped) != 4:
        raise SystemExit('%s: %d spill instructions in the loop body, 4 expected' % (name, len(dropped)))
    return [o for o in ops if id(o) not in gone], sorted(dropped, key=lambda e: e['line'])


def fuse(ops, ws, name):
    """the fused form of a body: every sum of two products becomes the rounded product with the real part of the data (its
    fmul stays) and a fused multiply-add with the other one, whose fmul goes. The value zi*wr - zr*wi is computed negated,
    zr*wi - zi*wr, and its readers exchange fadd and fsub. The data are the vectors that ld1 loads through any base
    register but ws, the first of the two the real parts. Refuses a product that is not in such a sum, a product with
    another reader and a reader that cannot take the negated value. Returns (the remaining instructions, the entries of
    the products that were fused, with the line of the sum in their note)"""
    by = {v: o for o in ops for v in o.defs}
    readers = {v: [o for o in ops if v in o.uses] for v in by}

    def data_part(p):
        """0 or 1: the product p has the real or the imaginary part of the data"""
        parts = [by[v].vals.index(v) for v in p.uses if v in by and by[v].mn == 'ld1' and ws not in by[v].gprs]
        if p.mn != 'fmul' or len(parts) != 1:
            raise SystemExit('%s: line %d: not a product of loaded data and a twiddle' % (name, p.line))
        return parts[0]

    folded, negated = [], {}
    for o in ops:
        prods = [by[v] for v in o.uses if v in by and by[v].mn == 'fmul']
        if not prods:
            continue
        if o.mn not in ('fadd', 'fsub') or len(prods) != 2 or sorted(map(data_part, prods)) != [0, 1]:
            raise SystemExit('%s: line %d: a product is read outside a sum of two twiddle products' % (name, o.line))
        for p in prods:
            if len(readers[p.defs[0]]) != 1:
                raise SystemExit('%s: line %d: a product with more than one reader' % (name, p.line))
        rounded, other = sorted(prods, key=data_part)
        minus = o.mn == 'fsub'
        neg = minus and rounded is prods[1]
        if neg:
            negated[o.defs[0]] = o
        o.rewrite('fmls' if minus else 'fmla', o.defs + other.uses, rounded.defs[0],
                  more='%s; %d: %s' % (' (negated)' if neg else '', other.line, other.ent['a32']),
                  note='fused: the product of line %d rounded, that of line %d fused%s' % (
                      rounded.line, other.line, '; the A32 value negated' if neg else ''))
        folded.append(dict(other.ent, a64=[], c64=[], note='no A64 code: fused in the sum of line %d' % o.line))
    for v, s in negated.items():
        for o in readers[v]:
            if o.mn not in ('fadd', 'fsub') or o.uses[1] != v or o.uses[0] in negated:
                raise SystemExit('%s: line %d: cannot read the negated value of line %d' % (name, o.line, s.line))
            q = s.ent['a32'].split()[1].rstrip(',')
            o.rewrite('fsub' if o.mn == 'fadd' else 'fadd', o.vals, more=' (%s negated)' % q,
                      note='%s of the value that line %d gives negated' % ('fsub' if o.mn == 'fadd' else 'fadd', s.line))
    gone, accs = {e['line'] for e in folded}, {o.acc for o in ops}
    ops = [o for o in ops if o.line not in gone]
    for o in ops:
        if o.mn == 'fmul' and o.defs[0] not in accs:
            raise SystemExit('%s: line %d: a product that no sum reads' % (name, o.line))
    return ops, folded


def reorder(ops, order, name, one_buffer=False):
    """the instructions in the given order (A32 lines); refuses a table that is not a permutation of them or that breaks
    a dependency. one_buffer: different base registers may name the same bytes, so an access keeps its place before or
    after every store"""
    lines, count = {o.line: o for o in ops}, collections.Counter(order)
    bad = ['%s %s' % (what, ' '.join(map(str, ls))) for what, ls in (
        ('missing', sorted(set(lines) - set(count))), ('not in the body', sorted(set(count) - set(lines))),
        ('twice', sorted(ln for ln, c in count.items() if c > 1))) if ls]
    if bad:
        raise SystemExit('%s: the order is not a permutation of the loop body: %s' % (name, '; '.join(bad)))
    at = {ln: i for i, ln in enumerate(order)}
    for i, a in enumerate(ops):
        for b in ops[i + 1:]:
            why = (['a vector value'] if set(a.defs) & set(b.uses) else []) + (['the flags'] if a.flags and b.flags else []) \
                + (['memory'] if one_buffer and {a.mn, b.mn} <= set(LISTS) and {a.mn, b.mn} != {'ld1'} else []) \
                + sorted(a.gprs & b.gprs)
            if why and at[a.line] > at[b.line]:
                raise SystemExit('%s: the order breaks a dependency: line %d before line %d, which it depends on (%s)' % (
                    name, b.line, a.line, ', '.join(why)))
    return [lines[ln] for ln in order]


def allocate(ops, name):
    """{value: register}. Values are served by their first definition, pairs before single values: a pair gets the lowest
    free even register and the next one, both from the first definition to the last use of either; a single value a free
    register whose pair partner is taken, if there is one, so that pairs stay free, and the lowest of these. A register
    is free again for the instruction that reads its last value. The result of a fused operation and its accumulator are
    one value here, from the definition of the accumulator to the last use of the result."""
    start, end, pair = {}, {}, {}
    tied = {o.defs[0]: o.acc for o in ops if o.acc is not None}
    for i, o in enumerate(ops):
        start.update((v, i) for v in o.defs if v not in tied)
        end.update((tied.get(v, v), i) for v in o.vals)
        if o.mn in LISTS:
            for v in o.vals:
                if pair.setdefault(v, tuple(o.vals)) != tuple(o.vals):
                    raise SystemExit('%s: line %d: a value of two register lists' % (name, o.line))
    if any(start[v] == end[v] for v in start):
        raise SystemExit('%s: a value that nothing reads' % name)
    groups = dict.fromkeys(pair.get(v, (v,)) for v in sorted(start, key=start.get))
    items = sorted(((min(start[v] for v in g), max(end[v] for v in g), g) for g in groups), key=lambda t: (t[0], -len(t[2])))
    busy, reg = {r: [] for r in POOL}, {}
    for s, e, g in items:
        free = [r for r in POOL if all(e <= a or b <= s for a, b in busy[r])]
        if len(g) == 2:
            free = [r for r in free if r % 2 == 0 and r + 1 in free]
        else:
            free = sorted(free, key=lambda r: (r ^ 1 in free, r))
        if not free:
            raise SystemExit('%s: out of vector registers at line %d' % (name, ops[s].line))
        for k, v in enumerate(g):
            reg[v] = free[0] + k
            busy[free[0] + k].append((s, e))
    return {**reg, **{v: reg[acc] for v, acc in tied.items()}}


def place(ops, order, name, one_buffer=False):
    """the entries of a body in the given order with its registers allocated"""
    ops = reorder(ops, order, name, one_buffer)
    reg = allocate(ops, name)
    new = []
    for o in ops:
        if o.mn in LISTS:
            note = 'list v%d,v%d consecutive' % tuple(reg[v] for v in o.vals)
            if o.mn == 'st2':
                note += '; split -> interleaved (only x8_t)'
        elif o.ndef and 'more' not in o.ent:
            note = 'same operation and operand order; registers allocated'
        else:
            note = o.ent['note']
        new.append(dict(o.ent, a64=[o.emit(reg)], note=note))
    return new


def x4_body(res, order):
    """the fused form of x4, both directions: its instructions except the return. The A32 instructions without A64 code
    come first. x0, x2 and x3 all point into data"""
    first = None
    for fw in (1, 0):
        ents, name = res['x4', fw], 'neon_static_x4_%s' % ('f' if fw else 'i')
        a = next(i for i, e in enumerate(ents) if e['kind'] == 'insn')
        b = next(i for i, e in enumerate(ents) if e['a64'] == ['ret'])
        body = [e for e in ents[a:b] if e['a64']]
        first = first or [e['line'] for e in body]
        to = dict(zip(first, (e['line'] for e in body)))
        ops, folded = fuse(ssa(body), 'x1', name)
        res['x4', fw] = ents[:a] + sorted([e for e in ents[a:b] if not e['a64']] + folded, key=lambda e: e['line']) \
            + place(ops, [to.get(ln, ln) for ln in order], name, one_buffer=True) + ents[b:]


def loop_body(res, order, fused=False):
    """stage 2 on the entries of generate(): x8 and x8_t, both directions; the four dropped spill instructions (and the
    products that the fused form drops) come first in the loop"""
    first = None                                  # the A32 lines of the x8 forward body, in the A32 order
    for k, fw in (('x8', 1), ('x8', 0), ('x8_t', 1), ('x8_t', 0)):
        ents, name = res[k, fw], 'neon_static_%s_%s' % (k, 'f' if fw else 'i')
        a = next(i for i, e in enumerate(ents) if e['kind'] == 'label') + 1
        b = next(i for i, e in enumerate(ents) if e['kind'] == 'insn' and e['a32'].startswith('bne'))
        body = [e['line'] for e in ents[a:b]]
        first = first or body
        to = dict(zip(first, body))
        ops, dropped = forward_spills(ssa(ents[a:b]), name)
        if fused:
            ops, folded = fuse(ops, 'x2', name)
            dropped = sorted(dropped + folded, key=lambda e: e['line'])
        res[k, fw] = ents[:a] + dropped + place(ops, [to.get(ln, ln) for ln in order], name) + ents[b:]


LICENCE_RE = re.compile(r'^/\*.*?\*/', re.S)
NEW_COPYRIGHT = 'Copyright (c) 2025–2026 Wojciech Czaplejewicz'


def regs_text(ents):
    """the V registers that the entries name, as ranges: v0-v7, v16-v21"""
    regs, out = sorted({int(r[1:]) for e in ents for x in e['a64'] for r in RE_V.findall(x)}), []
    for r in regs:
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return ', '.join('v%d-v%d' % (a, b) if a != b else 'v%d' % a for a, b in out)


def emit_S(src_text, res, prefix, image, split, src_sha, one_to_one, fused):
    lic = LICENCE_RE.match(src_text)
    if not lic:
        raise SystemExit('gen_x48: no licence notice at the top of --src')
    S = ['// SPDX-License-Identifier: BSD-3-Clause', '// ' + NEW_COPYRIGHT, lic.group(0),
         '// generated by tools/neon64/gen_x48.py from tools/upstream/neon_static.s; do not edit']
    S += ['// AArch64 (A64 AdvSIMD) port of neon_static_x4, neon_static_x8 and neon_static_x8_t.',
          '// Source: src/neon_static.s:817-1224 (b22d839, sha256 %s); regenerate, then run --check-asm.' % src_sha[:16]]
    if one_to_one:
        S += ['// Register image: A32 q0-q7 -> v0-v7, q8-q15 -> v16-v23; every A32 Q operation is one A64 .4s'
              if image == 'dp5' else '// NEGATIVE CONTROL image q n -> v n: writes callee-saved v8-v15. NOT A PORT.',
              '// operation with the same operand order; no fused arithmetic. AAPCS64: only x0-x8, x12 and v0-v7, v16-v23',
              '// are written; x18-x30, SP, v8-v15 and FPCR are never touched, so there is no frame.']
    elif fused:
        S += ['// The kernels use fused multiply-add. With z = data, w = twiddle and fl = a product rounded by fmul, every',
              '// twiddle product rounds the product with the real part of the data and fuses the one with the imaginary part:',
              '//   re(z*w)       = fl(zr*wr) - zi*wi   fmul, fmls',
              '//   im(z*w)       = fl(zr*wi) + zi*wr   fmul, fmla',
              '//   re(z*conj w)  = fl(zr*wr) + zi*wi   fmul, fmla',
              '//   -im(z*conj w) = fl(zr*wi) - zi*wr   fmul, fmls; its readers exchange fadd and fsub',
              '// Every other A32 Q operation is one A64 .4s operation with the same operand order. The results differ from',
              '// those of the A32 code in the last bits; the plain form (gen_x48.py --form plain), which the gate generates',
              '// and tests, gives them bit for bit. The instructions follow fixed orders (X4_FUSED_ORDER and',
              '// X8_FUSED_ORDER of the generator); the two register pairs that x8 and x8_t of the A32 code spill into their',
              '// output rows stay in registers; the vector registers are allocated anew. AAPCS64: only x0-x8, x12 and',
              '// %s are written; x18-x30, SP, v8-v15 and FPCR are never touched, so there is no frame.' % regs_text(
                  [e for es in res.values() for e in es]),
              '// A fused operation carries the A32 line of the sum, then that of the product it fuses.']
    else:
        S += ['// Every A32 Q operation is one A64 .4s operation with the same operand order; no fused arithmetic.',
              '// x4: the A32 order, register image q0-q7 -> v0-v7, q8-q15 -> v16-v23. x8 and x8_t: the loop body follows a',
              '// fixed order (X8_ORDER of the generator), the two register pairs that the A32 code spills into its output',
              '// rows stay in registers, and v0-v7, v16-v31 are allocated anew. AAPCS64: only x0-x8, x12 and v0-v7, v16-v31',
              '// are written; x18-x30, SP, v8-v15 and FPCR are never touched, so there is no frame.']
    S += ['// Every A64 line carries "// <line>: <A32 source text>" of src/neon_static.s@b22d839.',
          ('// --split-lists: every register list goes through the q7/q8 fallback (LDP/STP, MOV+ST2). PROBE ONLY.'
           if split else '// No register list of the source spans q7/q8, so every list maps to one LD1/ST1/ST2.'),
          '', '#include "neon64_asm.h"', '\t.arch armv8-a', '\t.text', '']
    sig = {'x4': ('void %s(float *data, const float *ws)',
                  'x0 = data (16 complex = 4 blocked-split blocks, 128 B, in place), x1 = ws (layout A level 0: 8 floats)',
                  'reads data[0,32) ws[0,8) floats; writes data[0,32); clobbers x0 (+32), x2, x3, v0-v7, v16-v23'),
           'x8': ('void %s(float *data, size_t n, const float *ws)',
                  'x0 = data (n complex, blocked split, in place), x1 = n (32..N/4, multiple of 32; also the byte '
                  'stride of the 8 regions and the loop counter), x2 = ws (layout A slice, 24 floats per iteration)',
                  'reads ws[0,3n/4); writes data[0,2n) (spills to regions 1 and 3); clobbers x0-x8, x12, v0-v7, v16-v23'),
           'x8_t': ('void %s(float *data, size_t N, const float *ws)',
                    'as x8 with n = N, called once, last; the 8 final stores interleave (ST2), the spills stay split (ST1)',
                    'reads ws[0,3N/4); writes data[0,2N) as interleaved complex; clobbers x0-x8, x12, v0-v7, v16-v23')}
    if not one_to_one:
        sig['x8'] = (*sig['x8'][:2], 'reads ws[0,3n/4); writes data[0,2n), each word once; no spill, no carried vector '
                     'register; clobbers x0-x8, x12, v0-v7, v16-v31')
        sig['x8_t'] = (sig['x8_t'][0], 'as x8 with n = N, called once, last; its 8 stores interleave (ST2)',
                       'reads ws[0,3N/4); writes data[0,2N) as interleaved complex, each word once; no spill, no carried '
                       'vector register; clobbers x0-x8, x12, v0-v7, v16-v31')
    if fused:
        sig = {k: (*s[:2], re.sub(r'v0-v7, v16-v\d+$', regs_text(res[k, 1] + res[k, 0]), s[2])) for k, s in sig.items()}
    for k, a, b in KERNELS:
        for fw in (1, 0):
            name = '%s_%s_%s' % (prefix, k, 'f' if fw else 'i')
            s0, s1, s2 = sig[k]
            S += ['// ' + '-' * 110,
                  '// ' + (s0 % name) + '    src/neon_static.s:%d-%d, forward=%d' % (a, b, fw),
                  '//   ' + s1, '//   ' + s2,
                  '\tffts_a64_func %s' % name]
            for e in res[k, fw]:
                if e['kind'] == 'label':
                    S.append('%s:%s// %d: %s:' % (e['a32'], ' ' * (46 - len(e['a32']) - 1), e['line'], e['a32']))
                elif e['kind'] == 'insn':
                    if not e['a64']:
                        S.append('\t// %d: %s -- %s' % (e['line'], e['a32'], e['note']))
                    for x in e['a64']:
                        S.append('\t%-44s// %d: %s%s' % (x, e['line'], e['a32'], e.get('more', '')))
            S += ['\tffts_a64_endfunc %s' % name, '']
    return '\n'.join(S) + '\n'


def esc(t):
    return t.replace('|', '\\|')


def emit_rows(src, res, image):
    """one row per non-blank source line 817-1224 (both .if branches); A64 from the expansion that executes it"""
    by = {}
    for (k, fw), ents in res.items():
        for e in ents:
            by.setdefault(e['line'], e)
    I = image_fn(image)
    rows = ['| L | A32 (`src/neon_static.s@b22d839`) | A64 | ISA A32 → A64 | Notes |', '|---|---|---|---|---|']
    cur = None
    for ln in range(FIRST, LAST + 1):
        raw = src[ln - 1].rstrip()
        t = strip(raw)
        kern = next((k for k, a, b in KERNELS if a <= ln <= b), None)
        if kern != cur and kern:
            rows.append('| | **`neon_static_%s` (%d–%d)** | | | |' % (kern, *[(a, b) for k, a, b in KERNELS if k == kern][0]))
            cur = kern
        if not t:
            continue
        e = by.get(ln)
        if t.startswith('#'):
            rows.append('| %d | `%s` | — | — | `.s` is not preprocessed: a comment in GAS, so A32 emits both `_sym` and `sym`; '
                        'the `.S` emits only `sym` |' % (ln, esc(t)))
            continue
        if t.startswith('.if') or t in ('.else', '.endif'):
            rows.append('| %d | `%s` | — | — | expanded by the generator: `_f` takes the `.if` branch, `_i` the `.else` branch |'
                        % (ln, esc(t)))
            continue
        if t.startswith('.macro') or t == '.endm':
            rows.append('| %d | `%s` | — | — | expanded: six separate functions in the `.S` |' % (ln, esc(t)))
            continue
        if e is None:
            raise SystemExit('line %d not covered: %s' % (ln, t))
        tag = {None: '', 'f': ' *(f)*', 'i': ' *(i)*'}[e['branch']]
        if e['kind'] == 'dir':
            if t.startswith('.align'):
                rows.append('| %d | `%s` | `.p2align 4` (in `ffts_a64_func`) | — | A32 GAS `.align 4` = 2^4 B; same 16-B alignment |' % (ln, esc(t)))
            elif t.startswith('.globl'):
                nm = t.split()[1]
                suf = nm.lstrip('_')[len('neon_static_'):]
                if nm.startswith('_'):
                    rows.append('| %d%s | `%s` | — | — | Apple spelling: not emitted |' % (ln, tag, esc(t)))
                else:
                    rows.append('| %d%s | `%s` | `ffts_a64_func P_%s` | — | neon64_asm.h macro: `.global`, `.hidden`, `.type`, '
                                'BTI landing pad with branch protection; `ffts_a64_endfunc P_%s` adds `.size`; '
                                'P = `--prefix` (default `neon_static`) |' % (ln, tag, esc(t), suf, suf))
            else:
                rows.append('| %d | `%s` | — | — | directive |' % (ln, esc(t)))
            continue
        if e['kind'] == 'sym':
            nm = e['a32']
            suf = nm.lstrip('_')[len('neon_static_'):]
            if nm.startswith('_'):
                rows.append('| %d%s | `%s:` | — | — | Apple spelling: not emitted |' % (ln, tag, nm))
            else:
                rows.append('| %d%s | `%s:` | `P_%s:` (in `ffts_a64_func`) | — | entry symbol |' % (ln, tag, nm, suf))
            continue
        if e['kind'] == 'label':
            rows.append('| %d | `%s:` | `%s:` | — | loop head (local numeric label) |' % (ln, e['a32'], e['a32']))
            continue
        a64 = '<br>'.join('`%s`' % x for x in e['a64']) if e['a64'] else '— (no code)'
        cites = '[%s] → %s' % (e['c32'], ', '.join('[%s]' % c for c in e['c64']) if e['c64'] else '—')
        rows.append('| %d%s | `%s` | %s | %s | %s |' % (ln, tag, esc(e['a32']), a64, cites, esc(e['note'])))
    return '\n'.join(rows) + '\n'


def count_ins(ents, a=None, b=None):
    es = [e for e in ents if e['kind'] == 'insn' and (a is None or a <= e['line'] <= b)]
    return len(es), sum(len(e['a64']) for e in es)


def blocks(ents):
    """prologue (before the loop label), loop body (label .. bne), epilogue; x4 has no loop"""
    lab = [e['line'] for e in ents if e['kind'] == 'label']
    bne = [e['line'] for e in ents if e['kind'] == 'insn' and e['a32'].startswith('bne')]
    first = min(e['line'] for e in ents)
    last = max(e['line'] for e in ents)
    if not lab:
        return [('whole function', first, last)]
    return [('prologue', first, lab[0] - 1), ('loop body (1 iteration)', lab[0], bne[0]), ('epilogue', bne[0] + 1, last)]


def emit_counts(res, low):
    C = ['| Kernel | Block | A32 (f) | A64 (f) | A32 (i) | A64 (i) |', '|---|---|---|---|---|---|']
    formulas = {}
    for k, a, b in KERNELS:
        tot = {}
        for name, x, y in blocks(res[k, 1]):
            r = []
            for fw in (1, 0):
                n32, n64 = count_ins(res[k, fw], x, y)
                r += [n32, n64]
                tot.setdefault(fw, [0, 0]); tot[fw][0] += n32; tot[fw][1] += n64
            C.append('| %s | %s (%d–%d) | %d | %d | %d | %d |' % (k, name, x, y, *r))
            formulas.setdefault(k, {})[name] = r
        C.append('| **%s** | **static total** | **%d** | **%d** | **%d** | **%d** |' % (k, tot[1][0], tot[1][1], tot[0][0], tot[0][1]))
    C.append('')
    C.append('Executed instructions per call (both directions identical):')
    C.append('')
    C.append('| Kernel | A32 | A64 | A64 / A32 at n = 32 | n = 1024 | n → ∞ |')
    C.append('|---|---|---|---|---|---|')
    exe = {}
    for k, a, b in KERNELS:
        f = formulas[k]
        if 'whole function' in f:
            r = f['whole function']
            exe[k] = ((r[0], 0), (r[1], 0))
            C.append('| %s | %d | %d | %.3f | — | — |' % (k, r[0], r[1], r[1] / r[0]))
        else:
            p, l, e = f['prologue'], f['loop body (1 iteration)'], f['epilogue']
            c32, c64 = (p[0] + e[0], l[0]), (p[1] + e[1], l[1])
            exe[k] = (c32, c64)
            r32 = lambda n: c32[0] + c32[1] * n // 32
            r64 = lambda n: c64[0] + c64[1] * n // 32
            C.append('| %s | %d + %d·n/32 | %d + %d·n/32 | %.3f | %.3f | %.3f |' % (
                k, c32[0], c32[1], c64[0], c64[1], r64(32) / r32(32), r64(1024) / r32(1024), c64[1] / c32[1]))
    C.append('')
    C.append('EXEC lines (kernel, n, A32, A64) for the measurement in run_p03.sh step 5:')
    for k in ('x4', 'x8', 'x8_t'):
        for n in ((16,) if k == 'x4' else (32, 64, 256, 1024)):
            c32, c64 = exe[k]
            C.append('  EXEC %s %d %d %d' % (k, n, c32[0] + c32[1] * n // 32, c64[0] + c64[1] * n // 32))
    # A64 mnemonic histogram per kernel (forward), A32 mnemonic histogram
    C.append('')
    for k, a, b in KERNELS:
        h32 = collections.Counter(e['a32'].split()[0] for e in res[k, 1] if e['kind'] == 'insn')
        h64 = collections.Counter(x.split()[0] for e in res[k, 1] if e['kind'] == 'insn' for x in e['a64'])
        C.append('%s_f A32 mnemonics: %s' % (k, ', '.join('%s %d' % kv for kv in sorted(h32.items(), key=lambda kv: (-kv[1], kv[0])))))
        C.append('%s_f A64 mnemonics: %s' % (k, ', '.join('%s %d' % kv for kv in sorted(h64.items(), key=lambda kv: (-kv[1], kv[0])))))
    # f vs i differences
    C.append('')
    for k, a, b in KERNELS:
        f = [x for e in res[k, 1] if e['kind'] == 'insn' for x in e['a64']]
        i = [x for e in res[k, 0] if e['kind'] == 'insn' for x in e['a64']]
        d = [(p, q) for p, q in zip(f, i) if p != q]
        swaps = all(p.split()[0] in ('fadd', 'fsub') and q.split()[0] in ('fadd', 'fsub') and p.split()[1:] == q.split()[1:]
                    for p, q in d)
        C.append('%s: _f vs _i A64 differences: %d lines, %s' % (k, len(d), 'all fadd<->fsub with identical operands' if swaps else 'OTHER'))
    C.append('')
    C.append('Register lists lowered through the q7/q8 fallback: %s' % (
        ', '.join('%d (%s)' % x for x in sorted(set(low.fallbacks))) if low.fallbacks else 'none'))
    return '\n'.join(C) + '\n', exe


def forms(res):
    seen = collections.OrderedDict()
    for (k, fw), ents in res.items():
        for e in ents:
            if e['kind'] == 'insn':
                seen.setdefault(e['form'], dict(form=e['form'], line=e['line'], a32=e['a32'], a64=e['a64'], n=0))
                seen[e['form']]['n'] += 1
    return list(seen.values())


def check_form(a, path):
    """the symbolic checks of the form the options select, on a file: prints the reports, returns the findings"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import check_x48
    env = dict(include_dir=a.include_dir, cpp=a.cpp)
    if a.one_to_one:
        f = check_x48.check(a.src, path, a.prefix, **env)
        check_x48.report(f, path, a.prefix)
        return f
    if a.form == 'fused':
        f, details = check_x48.check_final(a.src, path, a.prefix, form='fused', **env)
        check_x48.report_final(f, details, path, a.prefix, form='fused')
        return f
    f, details = check_x48.check_final(a.src, path, a.prefix, **env)
    check_x48.report_final(f, details, path, a.prefix)
    f4 = check_x48.check(a.src, path, a.prefix, kernels=('x4',), **env)
    check_x48.report(f4, path, a.prefix, ('x4',))
    return f + f4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out')
    ap.add_argument('--prefix', default='neon_static')
    ap.add_argument('--form', choices=('fused', 'plain'), help='fused (default): twiddle products with fmla and fmls; '
                    'plain: the operations of the A32 source (the default with --one-to-one)')
    ap.add_argument('--one-to-one', action='store_true', help='every function in the A32 order, x8/x8_t with the spills')
    ap.add_argument('--order', help='file with the order of the x8 and x8_t loop bodies (default: the table of the form)')
    ap.add_argument('--split-lists', action='store_true')
    ap.add_argument('--image', default='dp5', choices=('dp5', 'identity'))
    ap.add_argument('--check-asm')
    ap.add_argument('--include-dir', help='directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of this tree)')
    ap.add_argument('--cpp', default='gcc', help='C preprocessor driver of the checker (default gcc)')
    a = ap.parse_args()
    a.form = a.form or ('plain' if a.one_to_one else 'fused')
    fused = a.form == 'fused'
    if fused and a.one_to_one:
        ap.error('--form fused and --one-to-one exclude each other')
    if a.check_asm:
        sys.exit(1 if check_form(a, a.check_asm) else 0)
    if not a.out:
        ap.error('--out or --check-asm required')
    if (a.split_lists or a.image != 'dp5') and not a.one_to_one:
        ap.error('--split-lists and --image need --one-to-one')
    if a.order and a.one_to_one:
        ap.error('--order and --one-to-one exclude each other')
    text = open(a.src).read()
    src = text.split('\n')
    sha = hashlib.sha256(text.encode()).hexdigest()
    res, low = generate(src, a.image, a.split_lists)
    if fused:
        x4_body(res, X4_FUSED_ORDER)
    if not a.one_to_one:
        loop_body(res, [int(x) for x in open(a.order).read().split()] if a.order else X8_FUSED_ORDER if fused else X8_ORDER,
                  fused)
    os.makedirs(a.out, exist_ok=True)
    S = emit_S(text, res, a.prefix, a.image, a.split_lists, sha, a.one_to_one, fused)
    path = os.path.join(a.out, 'x48.S')
    open(path, 'w', encoding='utf-8').write(S)
    open(os.path.join(a.out, 'mapping_rows.md'), 'w').write(emit_rows(src, res, a.image))
    counts, exe = emit_counts(res, low)
    open(os.path.join(a.out, 'counts.md'), 'w').write(counts)
    json.dump(forms(res), open(os.path.join(a.out, 'forms.json'), 'w'), indent=1)
    n32 = sum(count_ins(res[k, fw])[0] for k, _, _ in KERNELS for fw in (1, 0))
    n64 = sum(count_ins(res[k, fw])[1] for k, _, _ in KERNELS for fw in (1, 0))
    print('gen_x48: %d A32 -> %d A64 instructions (6 functions), %d distinct forms, fallback lists: %d, image %s%s%s' % (
        n32, n64, len(forms(res)), len(set(low.fallbacks)), a.image, ', split-lists' if a.split_lists else '',
        ', form %s' % a.form))
    if check_form(a, path) and a.image == 'dp5':
        sys.exit('check-asm of the emitted .S failed')


if __name__ == '__main__':
    main()
