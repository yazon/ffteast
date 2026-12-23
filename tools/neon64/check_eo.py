#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""check_eo.py -- independent final-state equivalence checker for A64 versions of the leaf kernels
neon_static_e_{f,i} and neon_static_o_{f,i}.

Independence: this file has its OWN A32 front end (macro expansion of tools/upstream/neon_static.s, parsing, instruction
semantics written from the ISA pseudocode) and its OWN A64 front end; it imports nothing from gen_dsplit.py (a checker
that shares the generator's A32 lowering is common-mode with it). It reads that source, <include-dir>/ffts_asm_offsets.h
(the plan fields, by name, for the ILP32 literals of the A32 source and the .equ names of the A64 source) and the .S
under test.

What it proves: for every plan of the enumeration below, both directions, every output word ends with the same symbolic
expression as in the A32 source (the same operations with the same operand order, which also fixes the NaN payload
when FPCR.DN is 0), the same words are written, and the final ABI state is intact, for any memory contents that satisfy
the printed preconditions. The A64 code may store, load and order its accesses differently from the A32 source, use
other loop shapes (unrolled loops, tails) and other lanes (.4s, .2d element moves), as long as the final state agrees.

Model (both sides):
  * Values. Vector lanes hold hash-consed symbolic expressions: ('fadd'|'fsub'|'fmul', a, b) with the operand order of
    the instruction, leaves M[address] for the initial content of a memory word, the entry content of a register, and
    the constant 0. A32: 32 D registers of two 32-bit words [ISA32 shared_pseudocode.txt:538]. A64: 32 V registers of
    four 32-bit words; a write of a 64-bit arrangement (.2s, .8b, .1d, a d register) zeroes words 2-3, an element
    insert keeps the other words [A64 shared_pseudocode.txt:2660, ins_advsimd_elt.txt:93]; .2d / .d elements are word
    pairs.
  * GPRs hold normalised linear integer expressions over the symbols plan, in, out, offs (the value of plan->offsets),
    ee_ws, eo_ws, oe_ws, offsets[k] (the value of entry k), sp (the entry SP) and the entry contents of the other
    registers, plus a constant. The plan fields i0, i1 and N are concrete: every walk runs one concrete plan.
  * Memory is word-granular. Every access address is classified by its symbols and constant into exactly one region:
      in[0,8N)                      the eight input streams in + k*N + [0,N), k = 0..7 (read only)
      out + 4*offsets[k] + [0,64)   output block k, k < N/8 (the only region that may be written)
      ee_ws[0,16), eo_ws[0,16), oe_ws[0,16)   the leaf constants (read only)
      plan + field                  a plan field of src/ffts_asm_offsets.h (ILP32 on A32, LP64 on A64; GPR loads only)
      offs + stride*k               offsets[k], k < N/8 (stride 4 on A32, 8 on A64; GPR loads only)
      sp - c, c > 0                 the stack below the entry SP (the kernel's own frame)
    An address outside them (or a write into a read-only region) is a finding: "aliasing cannot be decided" for an
    address that no region places, "write outside the output blocks" for a store. Inside a region two addresses name
    the same word iff their normalised offsets are equal, so every alias question is decided; the read-only regions may
    overlap each other (a load from them returns a leaf that no store can change). A load returns the last value stored
    to its word, otherwise the initial content M[address]. The store map is the final content of every written word of
    the output blocks.
  * Preconditions (printed in the EQUIVALENT line): N = 16*(i0 + 1 + 2*i1) and i0 >= 1; the N/8 output blocks pairwise
    disjoint; in[0,8N), the plan, offsets[0,N/8) and the leaf constants disjoint from every output block; the stack
    below the entry SP disjoint from all of them. They are decided per access as above, never taken from distinct
    register names.
  * The plans. Each loop iteration of the A32 source consumes 16 bytes of each of the 8 input streams and two
    offsets[] entries and writes two 64-byte output blocks; EE runs i0 times, the seam block (EO in e, OE in o) once, OO
    and EE2 i1 times each, so each stream of N bytes and the N/8 offsets[] entries are consumed exactly when
    N = 16*(i0 + 1 + 2*i1) (real plans: ffts_init_1d of src/ffts.c). The walks run every
    (i0, i1) in {1..5} x {0..4} with that N (32..224) and offsets[k] symbolic, so every parity of every loop count and
    the i1 = 0 skip are taken, and each loop runs up to 5 (EE) or 4 (OO, EE2) times. Branches are decided by the
    concrete flags; a branch on a symbolic value is a finding. This is an enumeration, not an induction: the proof holds
    for these 25 plans per function, not for every count.
  * Compared per function and plan: the store maps (lost words, extra words, words with another expression) and, for
    the A64 code at ret, the ABI state: SP back at its entry value, x19-x30 unchanged, the low halves of v8-v15
    unchanged, x18 never named, x0 (the plan pointer) never written, no stack access below SP (AAPCS64 has no red
    zone) and SP 16-byte aligned wherever it is a base. The A32 walk must write every word of the N/8 blocks (a check
    of this front end).
  * Every statement that could make the assembler see other instructions than the walk is a finding: a preprocessor line
    other than the #include, a directive inside a function other than an alignment (.if, .inst, .word, .rept, ...), a
    statement outside the functions other than .arch armv8-a, .text and the .equ of the plan fields (so a macro named
    like a mnemonic), a second statement on a line, and a statement of neon64_asm.h other than its two macros and their
    symbol directives. The file is preprocessed with the AArch64 target macros in the place of the driver's own.

A64 vocabulary (anything else is a finding): fadd/fsub/fmul (vector, .2s or .4s); trn1/trn2, zip1/zip2, uzp1/uzp2
(.2s, .4s, .2d); ext (.8b, .16b, word multiples); dup (element; .2s, .4s, .2d); ins and mov (element .s/.d; whole
register .8b/.16b, also orr with equal sources); ld1/st1 (1-4 registers), ld2/st2, ld3/st3, ld4/st4 (multiple
structures; .2s, .4s, .2d; ld1/st1 also .1d, .8b, .16b), their single-structure forms {..}[i] (.s, .d), ld1r; post-index
#imm (the transfer size) or a register; ldr/str/ldp/stp of s, d, q (offset, pre- and post-index) and of x (plan fields,
offsets[], the stack); add/sub (immediate, shifted register; also SP), adds/subs/cmp/cmn, mov (register, immediate),
lsl/lsr/asr (immediate), and/ands/tst (immediate); b, b.<cond>, cbz/cbnz, tbz/tbnz to numeric local or named labels,
forward and backward; ret; nop. The .S must be in the neon64_asm.h form, with plan offsets only as
`.equ PLAN_X, FFTS_PLAN_X` names (a literal plan offset is a finding).

usage: check_eo.py --src tools/upstream/neon_static.s --func e|o --asm FILE.S [--prefix P] [--include-dir DIR]
                   [--cpp CMD] [--i0 LIST] [--i1 LIST] [--all]
       (--include-dir: neon64_asm.h and ffts_asm_offsets.h, default src/ of this tree; --i0/--i1: comma-separated
        counts instead of 1,2,3,4,5 and 0,1,2,3,4; --all: print every finding)
"""
import argparse, os, re, shlex, subprocess, sys

TREE_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
KERN = {'e': (36, 420), 'o': (422, 815)}
I0S, I1S = (1, 2, 3, 4, 5), (0, 1, 2, 3, 4)
WS = ('ee_ws', 'eo_ws', 'oe_ws')
WS_BYTES, BLOCK = 16, 64
EO_PRE = ('N = 16*(i0 + 1 + 2*i1), i0 >= 1; the N/8 output blocks out + 4*offsets[k] + [0,64) (k < N/8) pairwise '
          'disjoint; in[0,8N), the plan, offsets[0,N/8) and the leaf constants ee_ws[0,16), eo_ws[0,16), oe_ws[0,16) '
          'disjoint from every output block; the stack below the entry SP disjoint from all of them')

# ------------------------------------------------------------------ hash-consed expressions
_TAB, _NODES = {}, []
FPOPS = ('fadd', 'fsub', 'fmul')


def mk(*node):
    i = _TAB.get(node)
    if i is None:
        i = len(_NODES); _TAB[node] = i; _NODES.append(node)
    return i


ZERO = mk('zero')


# ------------------------------------------------------------------ linear integer expressions
def L(sym=None, c=0):
    return (((sym, 1),) if sym is not None else (), c)


def ladd(a, b):
    d = dict(a[0])
    for s, k in b[0]:
        d[s] = d.get(s, 0) + k
    return (tuple(sorted(((s, k) for s, k in d.items() if k), key=repr)), a[1] + b[1])


def lmul(a, k):
    return (tuple((s, c * k) for s, c in a[0] if c * k), a[1] * k)


def lc(a, c):
    return (a[0], a[1] + c)


def concrete(a):
    return a[1] if not a[0] else None


def symname(s):
    if isinstance(s, str):
        return s
    if s[0] == 'off':
        return 'offsets[%d]' % s[1]
    if s[0] == 'entry':
        return '%s(entry)' % s[1]
    return '%s(%s)' % (s[0], ','.join(str(x) for x in s[1:]))


ORDER = {'out': 0, 'in': 1, 'plan': 2, 'offs': 3, 'ee_ws': 4, 'eo_ws': 5, 'oe_ws': 6, 'sp': 7}


def ashow(a):
    """a linear expression as text: out + 4*offsets[3] + 8"""
    parts = []
    for s, k in sorted(a[0], key=lambda sk: (ORDER.get(sk[0], 9) if isinstance(sk[0], str) else 8, repr(sk[0]))):
        nm = symname(s)
        parts.append(('-' if k < 0 else '+', nm if abs(k) == 1 else '%d*%s' % (abs(k), nm)))
    if a[1] or not parts:
        parts.append(('-' if a[1] < 0 else '+', str(abs(a[1]))))
    return ('-' if parts[0][0] == '-' else '') + parts[0][1] + ''.join(' %s %s' % p for p in parts[1:])


def fshow(i, depth=3):
    n = _NODES[i]
    if n[0] in FPOPS:
        return '%s(%s, %s)' % (n[0], fshow(n[1], depth - 1), fshow(n[2], depth - 1)) if depth > 0 else n[0] + '(...)'
    if n[0] == 'm':
        return 'M[%s]' % kshow(n[1:])
    if n[0] == 'undecided':
        return 'M[%s]?' % ashow(n[1])
    if n[0] == 'zero':
        return '0'
    if n[0] in ('d32', 'v64'):
        return '%s%d.%d(entry)' % ('d' if n[0] == 'd32' else 'v', n[1], n[2])
    return repr(n)


def kshow(k):
    """a classified word (region key) as text"""
    if k[0] == 'out':
        return 'out + 4*offsets[%d] + %d' % (k[1], k[2])
    if k[0] == 'in':
        return 'in + %d' % k[1]
    if k[0] == 'ws':
        return '%s + %d' % (k[1], k[2])
    if k[0] == 'stack':
        return 'sp - %d' % -k[1]
    return repr(k)


def fs_first_diff(a, b):
    """the outermost pair of differing subexpressions"""
    while True:
        na, nb = _NODES[a], _NODES[b]
        if na[0] != nb[0] or na[0] not in FPOPS or (na[1] != nb[1]) == (na[2] != nb[2]):
            return a, b
        a, b = (na[1], nb[1]) if na[1] != nb[1] else (na[2], nb[2])


# ------------------------------------------------------------------ the plan fields (src/ffts_asm_offsets.h)
def read_offsets_header(path):
    """{'lp64': {offset: field}, 'ilp32': {offset: field}, 'macro': {FFTS_PLAN_X: (field, lp64 offset)}}; field names
    as in struct _ffts_plan_t (offsets, oe_ws, eo_ws, ee_ws, i0, i1, N)"""
    tabs, cur = {'lp64': {}, 'ilp32': {}}, None
    for raw in open(path, encoding='utf-8'):
        t = raw.strip()
        if t.startswith('#if defined(__aarch64__)'):
            cur = 'lp64'; continue
        if t.startswith('#elif defined(__arm__)'):
            cur = 'ilp32'; continue
        if t.startswith(('#endif', '#else', '#elif')):
            cur = None; continue
        m = re.match(r'#define\s+FFTS_PLAN_(\w+)\s+(\d+)\b', t)
        if m and cur:
            tabs[cur][m.group(1)] = int(m.group(2))
    if not tabs['lp64'] or set(tabs['lp64']) != set(tabs['ilp32']):
        raise ValueError('%s: no matching __aarch64__ and __arm__ blocks of FFTS_PLAN_* defines' % path)
    fld = {x: (x if x == 'N' else x.lower()) for x in tabs['lp64']}
    return {'lp64': {v: fld[x] for x, v in tabs['lp64'].items()}, 'ilp32': {v: fld[x] for x, v in tabs['ilp32'].items()},
            'macro': {'FFTS_PLAN_' + x: (fld[x], v) for x, v in tabs['lp64'].items()}}


def field_value(f, plan):
    if f in ('i0', 'i1', 'N'):
        return L(None, plan[f])
    if f == 'offsets':
        return L('offs')
    if f in WS:
        return L(f)
    return L(('field', f))


# ------------------------------------------------------------------ memory model
class Mem:
    """word-granular memory of one walk of one side. smap: output word key -> final value id, in the order of first
    write; stack: offset below the entry SP -> ('v', value id) or ('x', linear, half)"""
    def __init__(self, side, plan, fields, stride):
        self.side, self.plan, self.fields, self.stride = side, plan, fields, stride
        self.N = plan['N']
        self.smap, self.stack, self.notes = {}, {}, {}

    def note(self, msg, a):
        if msg in self.notes:
            self.notes[msg][0] += 1
        else:
            self.notes[msg] = [1, a]

    @property
    def findings(self):
        return ['%s: %d %s; first %s' % (self.side, c, m, ashow(a)) for m, (c, a) in self.notes.items()]

    def classify(self, a, size=4):
        """(region key) or ('bad', why) for the access of `size` bytes at a"""
        s, c = dict(a[0]), a[1]
        if c % 4:
            return ('bad', 'at an address that is not word-aligned')
        if s == {'in': 1}:
            return ('in', c) if 0 <= c and c + size <= 8 * self.N else ('bad', 'outside in[0,8N)')
        if len(s) == 2 and s.get('out') == 1:
            k = [x for x in s if x != 'out'][0]
            if isinstance(k, tuple) and k[0] == 'off' and s[k] == 4:
                if 0 <= c and c + size <= BLOCK:
                    return ('out', k[1], c)
                return ('bad', 'outside the 64-byte block of offsets[%d]' % k[1])
            return ('bad', 'at an address that no region of the preconditions places')
        if len(s) == 1 and list(s)[0] in WS and s[list(s)[0]] == 1:
            w = list(s)[0]
            return ('ws', w, c) if 0 <= c and c + size <= WS_BYTES else ('bad', 'outside %s[0,16)' % w)
        if s == {'plan': 1}:
            return ('plan', c) if c in self.fields else ('bad', 'at a plan offset that is no field')
        if s == {'offs': 1}:
            if c % self.stride == 0 and 0 <= c // self.stride < self.N // 8:
                return ('offs', c // self.stride)
            return ('bad', 'outside offsets[0,N/8)')
        if s == {'sp': 1}:
            return ('stack', c) if c < 0 else ('bad', 'at or above the entry SP (the caller\'s frame)')
        return ('bad', 'at an address that no region of the preconditions places')

    # vector words
    def vload(self, a):
        k = self.classify(a)
        if k[0] == 'bad':
            self.note('load(s) %s: aliasing cannot be decided' % k[1], a)
            return mk('undecided', a)
        if k[0] in ('plan', 'offs'):
            self.note('vector load(s) from the %s' % ('plan' if k[0] == 'plan' else 'offsets[] table'), a)
            return mk('undecided', a)
        if k[0] == 'out':
            return self.smap[k] if k in self.smap else mk('m', *k)
        if k[0] == 'stack':
            w = self.stack.get(k[1])
            return w[1] if w and w[0] == 'v' else mk('m', *k)
        return mk('m', *k)

    def vstore(self, a, v):
        k = self.classify(a)
        if k[0] == 'out':
            self.smap[k] = v
        elif k[0] == 'stack':
            self.stack[k[1]] = ('v', v)
        elif k[0] == 'bad':
            self.note('write(s) outside the output blocks (%s)' % k[1], a)
        else:
            self.note('write(s) outside the output blocks (into %s)' % {'in': 'in', 'ws': 'the leaf constants',
                                                                        'plan': 'the plan', 'offs': 'offsets[]'}[k[0]], a)

    # GPR doublewords (A64, 8 bytes) and words (A32, 4 bytes)
    def gload(self, a, size):
        k = self.classify(a, size)
        if k[0] == 'plan':
            if size != self.stride:
                self.note('plan field load(s) of %d bytes' % size, a)
            return field_value(self.fields[k[1]], self.plan)
        if k[0] == 'offs':
            if size != self.stride:
                self.note('offsets[] load(s) of %d bytes' % size, a)
            return L(('off', k[1]))
        if k[0] == 'stack' and size == 8:
            lo, hi = self.stack.get(k[1]), self.stack.get(k[1] + 4)
            if lo and hi and lo[0] == hi[0] == 'x' and lo[1] == hi[1] and (lo[2], hi[2]) == (0, 1):
                return lo[1]
            return L(('stackjunk', k[1]))
        self.note('GPR load(s) outside the plan fields and offsets[]' + ('' if k[0] != 'bad' else ' (%s)' % k[1]), a)
        return L(('junk', ashow(a)))

    def gstore(self, a, v, size):
        k = self.classify(a, size)
        if k[0] == 'stack' and size == 8:
            self.stack[k[1]] = ('x', v, 0); self.stack[k[1] + 4] = ('x', v, 1)
            return
        self.note('GPR store(s) outside the stack', a)


# ------------------------------------------------------------------ flags
def nzcv(x, y, bits, sub):
    """AddWithCarry(x, sub ? NOT(y) : y, sub) [A64 shared_pseudocode.txt:5456] on concrete integers"""
    M = 1 << bits
    ux, uy = x % M, y % M
    if sub:
        usum, ssum = ux + (M - 1 - uy) + 1, sgn(ux, bits) + sgn(M - 1 - uy, bits) + 1
    else:
        usum, ssum = ux + uy, sgn(ux, bits) + sgn(uy, bits)
    res = usum % M
    return (res >> (bits - 1) == 1, res == 0, res != usum, sgn(res, bits) != ssum)


def sgn(u, bits):
    return u - (1 << bits) if u >> (bits - 1) else u


def cond_holds(cond, f):
    """ConditionHolds [A64 shared_pseudocode.txt:5964]; f = (N, Z, C, V)"""
    n, z, c, v = f
    base = {'eq': z, 'ne': z, 'cs': c, 'hs': c, 'cc': c, 'lo': c, 'mi': n, 'pl': n, 'vs': v, 'vc': v,
            'hi': c and not z, 'ls': c and not z, 'ge': n == v, 'lt': n == v, 'gt': n == v and not z,
            'le': n == v and not z, 'al': True}
    if cond not in base:
        return None
    return (not base[cond]) if cond in ('ne', 'cc', 'lo', 'pl', 'vc', 'ls', 'lt', 'le') else base[cond]


# ------------------------------------------------------------------ A32 front end (own parser)
def a32_program(src, kernel, forward):
    """[('label', name) | ('i', text, line)] of one expansion of the macro of `kernel`"""
    first, last = KERN[kernel]
    prog, stack, act = [], [], True
    for ln in range(first, last + 1):
        t = src[ln - 1].split('@')[0].strip()
        if not t or t.startswith('#'):
            continue
        if re.match(r'^\.if\b', t):
            stack.append(act); act = act and bool(forward); continue
        if t == '.else':
            act = stack[-1] and not forward; continue
        if t == '.endif':
            act = stack.pop(); continue
        if not act or t.startswith('.'):
            continue
        m = re.match(r'^(\w+):$', t)
        if m:
            if m.group(1).isdigit():
                prog.append(('label', m.group(1)))
            continue
        t = re.sub(r'\[\s*', '[', re.sub(r'\s*\]', ']', re.sub(r'\s+', ' ', t)))
        prog.append(('i', t, ln))
    return prog


def a32_dlist(txt):
    """the D register numbers of an A32 register list {d8,d9}, {q0, q1}, {q0-q3}; consecutive"""
    ds = []
    for tok in txt.split(','):
        tok = tok.strip()
        m = re.fullmatch(r'([dq])(\d+)(?:-([dq])(\d+))?', tok)
        if not m:
            raise ValueError('A32 register list element ' + tok)
        a, b = int(m.group(2)), int(m.group(4) or m.group(2))
        for r in range(a, b + 1):
            ds += [2 * r, 2 * r + 1] if m.group(1) == 'q' else [r]
    if any(ds[j] != ds[0] + j for j in range(len(ds))):
        raise ValueError('A32 register list not consecutive: ' + txt)
    return ds


def a32_regs(tok):
    """the D registers of a d or q operand"""
    m = re.fullmatch(r'([dq])(\d+)', tok.strip())
    if not m:
        raise ValueError('A32 operand ' + tok)
    r = int(m.group(2))
    return [2 * r, 2 * r + 1] if m.group(1) == 'q' else [r]


class A32Sim:
    """A32 semantics from the ISA pseudocode: D[n] = half n MOD 2 of Q[n DIV 2] [ISA32 shared_pseudocode.txt:538]"""
    def __init__(self, mem, entry_r):
        self.D = [[mk('d32', d, e) for e in range(2)] for d in range(32)]
        self.R = dict(entry_r)
        self.mem, self.flags, self.steps = mem, None, 0

    def setr(self, r, v):
        self.R[r] = v

    def step(self, t):
        """executes t; returns None or a control tuple ('ret',) / ('b', taken, label)"""
        self.steps += 1
        m = re.match(r'^v(add|sub|mul)\.f32 ([dq]\d+), ?([dq]\d+), ?([dq]\d+)$', t)
        if m:   # [ISA32 vadd_f.txt:179] etc.: for r, for e: Elem[D[d+r],e] = FPop(Elem[D[n+r],e], Elem[D[m+r],e])
            d, n, mm = a32_regs(m.group(2)), a32_regs(m.group(3)), a32_regs(m.group(4))
            if not len(d) == len(n) == len(mm):
                raise ValueError('A32 operand sizes: ' + t)
            res = [[mk('f' + m.group(1), self.D[n[r]][e], self.D[mm[r]][e]) for e in range(2)] for r in range(len(d))]
            for r, x in zip(d, res):
                self.D[r] = x
            return None
        m = re.match(r'^vtrn\.32 ([dq]\d+), ?([dq]\d+)$', t)
        if m:   # [ISA32 vtrn.txt:98]: Elem[D[d+r],1] = Elem[Din[m+r],0]; Elem[D[m+r],0] = Elem[Din[d+r],1]
            for x, y in zip(a32_regs(m.group(1)), a32_regs(m.group(2))):
                dx, dy = self.D[x], self.D[y]
                self.D[x], self.D[y] = [dx[0], dy[0]], [dx[1], dy[1]]
            return None
        m = re.match(r'^vswp ([dq]\d+), ?([dq]\d+)$', t)
        if m:   # [ISA32 vswp.txt:86]: D[d+r] = Din[m+r]; D[m+r] = Din[d+r]
            for x, y in zip(a32_regs(m.group(1)), a32_regs(m.group(2))):
                self.D[x], self.D[y] = self.D[y], self.D[x]
            return None
        m = re.match(r'^vorr ([dq]\d+), ?([dq]\d+), ?([dq]\d+)$', t)
        if m:   # [ISA32 vorr_r.txt:102]: D[d+r] = D[n+r] OR D[m+r]; with n = m a copy
            if m.group(2) != m.group(3):
                raise ValueError('A32 vorr with different sources: ' + t)
            for x, y in zip(a32_regs(m.group(1)), a32_regs(m.group(2))):
                self.D[x] = list(self.D[y])
            return None
        m = re.match(r'^v(ld1|ld2|st1|st2)\.32 \{([^}]*)\}, \[(\w+)(?:, ?:\d+)?\](!?)$', t)
        if m:
            op, ds, rn, wb = m.group(1), a32_dlist(m.group(2)), m.group(3), m.group(4)
            a = self.R[rn]
            if op in ('ld1', 'st1'):   # [ISA32 vld1_m.txt:324, vst1_m.txt:324]: for r < regs, for e < 2: 4 bytes each
                for d in ds:
                    if op == 'ld1':
                        self.D[d] = [self.mem.vload(a), self.mem.vload(lc(a, 4))]
                    else:
                        self.mem.vstore(a, self.D[d][0]); self.mem.vstore(lc(a, 4), self.D[d][1])
                    a = lc(a, 8)
                inc = 8 * len(ds)   # writeback R[n] + 8*regs
            else:
                # [ISA32 vld2_m.txt:42,72] {d, d+1}: pairs = 1, inc = 1; {d..d+3}: pairs = 2, inc = 2; d2 = d + inc;
                # [ISA32 vld2_m.txt:224, vst2_m.txt:224]: for r < pairs, for e < 2: D[d+r][e] <-> M[a], D[d2+r][e]
                # <-> M[a+4]; a += 8; writeback 16*pairs
                if len(ds) == 2:
                    pairs, inc = 1, 1
                elif len(ds) == 4:
                    pairs, inc = 2, 2
                else:
                    raise ValueError('A32 vld2/vst2 list: ' + t)
                d0 = ds[0]
                if op == 'ld2':
                    for r in range(pairs):
                        self.D[d0 + r] = list(self.D[d0 + r]); self.D[d0 + inc + r] = list(self.D[d0 + inc + r])
                for r in range(pairs):
                    for e in range(2):
                        if op == 'ld2':
                            self.D[d0 + r][e] = self.mem.vload(a); self.D[d0 + inc + r][e] = self.mem.vload(lc(a, 4))
                        else:
                            self.mem.vstore(a, self.D[d0 + r][e]); self.mem.vstore(lc(a, 4), self.D[d0 + inc + r][e])
                        a = lc(a, 8)
                inc = 16 * pairs
            if wb:
                self.setr(rn, lc(self.R[rn], inc))
            return None
        m = re.match(r'^vstmia (\w+)(!?), ?\{([^}]*)\}$', t)
        if m:   # [ISA32 vstm.txt:42,209]: regs = imm8 DIV 2; D[d+r]<31:0> at address, <63:32> at address+4; += 8
            rn, wb, ds = m.group(1), m.group(2), a32_dlist(m.group(3))
            a = self.R[rn]
            for d in ds:
                self.mem.vstore(a, self.D[d][0]); self.mem.vstore(lc(a, 4), self.D[d][1]); a = lc(a, 8)
            if wb:
                self.setr(rn, lc(self.R[rn], 8 * len(ds)))
            return None
        m = re.match(r'^ldr (\w+), ?\[(\w+)(?:, ?#(\d+))?\](?:, ?#(\d+))?$', t)
        if m:   # [ISA32 ldr_i.txt:188]: offset_addr = R[n] + imm32; address = index ? offset_addr : R[n]; wback
            rt, rn = m.group(1), m.group(2)
            if m.group(3) and m.group(4):
                raise ValueError('A32 addressing: ' + t)
            base = self.R[rn]
            addr = lc(base, int(m.group(3) or 0))
            v = self.mem.gload(addr, 4)
            if m.group(4):
                self.setr(rn, lc(base, int(m.group(4))))
            self.setr(rt, v)
            return None
        m = re.match(r'^add (\w+), ?(\w+), ?#(\d+)$', t)
        if m:   # [ISA32 add_i.txt:174]
            self.setr(m.group(1), lc(self.R[m.group(2)], int(m.group(3)))); return None
        m = re.match(r'^add (\w+), ?(\w+), ?(\w+)(?:, ?lsl ?#(\d+))?$', t)
        if m:   # [ISA32 add_r.txt:198] shifted = Shift(R[m], LSL, n); AddWithCarry(R[n], shifted, '0')
            sh = int(m.group(4) or 0)
            self.setr(m.group(1), ladd(self.R[m.group(2)], lmul(self.R[m.group(3)], 1 << sh))); return None
        m = re.match(r'^(subs|cmp) (\w+), ?(?:(\w+), ?)?#(\d+)$', t)
        if m:   # [ISA32 sub_i.txt:189, cmp_i.txt:90]: AddWithCarry(R[n], NOT(imm32), '1'); NZCV
            if m.group(1) == 'subs' and not m.group(3):
                raise ValueError('A32 subs form: ' + t)
            src = m.group(3) if m.group(1) == 'subs' else m.group(2)
            a, imm = self.R[src], int(m.group(4))
            x = concrete(a)
            self.flags = nzcv(x, imm, 32, True) if x is not None else None
            if m.group(1) == 'subs':
                self.setr(m.group(2), lc(a, -imm))
            return None
        m = re.match(r'^b(ne|eq)? (\w+)$', t)
        if m:   # [ISA32 b.txt:131]: if ConditionPassed() then BranchWritePC
            if m.group(1) is None:
                return ('b', True, m.group(2))
            if self.flags is None:
                return ('b', None, m.group(2))
            return ('b', cond_holds(m.group(1), self.flags), m.group(2))
        if t == 'bx lr' or re.match(r'^pop \{.*pc\}$', t):
            return ('ret',)
        if re.match(r'^(push|vpush|vpop) ', t):
            return None   # the A32 frame: r4-r12, lr and q4-q7 saved and restored; not part of the kernel's effect
        raise ValueError('A32 instruction outside the checker vocabulary: ' + t)


# ------------------------------------------------------------------ A64 front end (own parser)
INCLUDE = '#include "neon64_asm.h"'
# the AArch64 target's predefined macros (-undef drops those of the <cpp> driver's own target)
TARGET_DEFS = ['-undef'] + ['-D%s=1' % m for m in ('__aarch64__', '__AARCH64EL__', '__LP64__', '_LP64', '__ELF__',
                                                  '__linux__', '__ARM_NEON')]


def cpp_statements(cpp, include_dir, arg, text=None):
    """the statements (one per non-blank line, blanks normalised) of a .S as the assembler of an AArch64 build sees it"""
    try:
        r = subprocess.run(shlex.split(cpp) + ['-E', '-P'] + TARGET_DEFS + ['-x', 'assembler-with-cpp', '-I', include_dir, arg],
                           input=text, capture_output=True, text=True)
    except OSError as ex:
        raise ValueError('%s: %s' % (cpp, ex))
    if r.returncode:
        raise ValueError('%s -E failed: %s' % (cpp, ' '.join(r.stderr.split())[:200]))
    lines = (' '.join(raw.split('//')[0].split()) for raw in r.stdout.split('\n'))
    return [t for t in lines if t]


def preprocess(path, include_dir, cpp):
    """(statements of neon64_asm.h, statements of the file after them)"""
    head, full = cpp_statements(cpp, include_dir, '-', INCLUDE + '\n'), cpp_statements(cpp, include_dir, path)
    if not head or full[:len(head)] != head:
        raise ValueError('not in the neon64_asm.h form: the text does not start with that of neon64_asm.h')
    return head, full[len(head):]


def text_findings(head, body):
    """the statements that could make the assembler see other instructions than the walk: anything in neon64_asm.h but
    its two macros and their symbol directives; outside the functions anything but .arch armv8-a, .text and the .equ of
    the plan fields (so a macro named like a mnemonic); inside a function a directive other than an alignment (.if,
    .rept, .inst, ...) and a second statement on a line"""
    f, fn = [], None
    for t in head:
        if not (re.fullmatch(r'\.macro ffts_a64_(end)?func name|\\name:', t) or
                re.match(r'\.(text|p2align|global|hidden|type|size|endm|pushsection|popsection)\b[^;]*$', t)):
            f.append('neon64_asm.h: statement other than its two macros and their symbol directives: ' + t)
    for t in body:
        w = t.split()
        if w[0] in ('ffts_a64_func', 'ffts_a64_endfunc') and len(w) == 2:
            if fn != (None if w[0] == 'ffts_a64_func' else w[1]):
                f.append('ffts_a64_func and ffts_a64_endfunc do not alternate: ' + t)
            fn = w[1] if w[0] == 'ffts_a64_func' else None
        elif fn is None:
            if t not in ('.arch armv8-a', '.text') and not re.fullmatch(r'\.equ PLAN_\w+, \d+', t):
                f.append('statement outside the functions (only .arch armv8-a, .text and .equ PLAN_X are allowed): ' + t)
        else:
            s = re.sub(r'^([\w.$]+: ?)+', '', t)
            if s.startswith('.') and not re.fullmatch(r'\.(p2align|balign|align) \d+', s):
                f.append('%s: directive inside the function (only alignment directives are allowed): %s' % (fn, s))
            elif ';' in s:
                f.append('%s: more than one statement on a line: %s' % (fn, s))
    return f


def form_findings(path, names, hdr):
    """the neon64_asm.h form, on the file text before preprocessing; plan offsets only as .equ PLAN_X, FFTS_PLAN_X"""
    raws = open(path, encoding='utf-8').read().split('\n')
    lines = [re.sub(r'\s+', ' ', raw.split('//')[0].strip()) for raw in raws]
    f = []
    if INCLUDE not in lines:
        f.append('not in the neon64_asm.h form: no ' + INCLUDE)
    for raw in raws:        # in comments too: a '#' is an immediate or the #include line, never another preprocessor line
        t = ' '.join(raw.split())
        if t != INCLUDE and (t.startswith('#') or re.search(r'#(?!-?\d|PLAN_[A-Z])', t)):
            f.append('preprocessor line (only %s is allowed): %s' % (INCLUDE, t.split('//')[0].strip() or t))
    for t in lines:
        if re.match(r'^\.(global|globl|type|size|hidden)\b', t) or re.match(r'^\.section \.note\.GNU-stack\b', t):
            f.append('not in the neon64_asm.h form: own directive "%s"' % t)
        m = re.match(r'^\.(equ|set) (\w+), ?(.*)$', t)
        if m and not (m.group(3) in hdr['macro'] and m.group(2) == m.group(3)[len('FFTS_'):]):
            f.append('not a plan field name of ffts_asm_offsets.h: "%s"' % t)
    for n in names:
        a = [i for i, t in enumerate(lines) if t == 'ffts_a64_func ' + n]
        b = [i for i, t in enumerate(lines) if t == 'ffts_a64_endfunc ' + n]
        if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
            f.append('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair (%d, %d)' % (n, len(a), len(b)))
    return f


def equ_map(text, hdr):
    """.equ NAME, VALUE of the preprocessed text -> NAME: LP64 offset (VALUE an FFTS_PLAN_X name or a number)"""
    eq = {}
    for t in text:
        m = re.match(r'^\.(?:equ|set) (\w+) ?, ?(\S+)$', t)
        if m:
            v = m.group(2)
            if v in hdr['macro']:
                eq[m.group(1)] = hdr['macro'][v][1]
            elif re.fullmatch(r'\d+|0x[0-9a-fA-F]+', v):
                eq[m.group(1)] = int(v, 0)
    return eq


def a64_function(text, name, path):
    """one function of the statements of preprocess(), from `ffts_a64_func name` to `ffts_a64_endfunc`; directives inside
    it are skipped here and judged by text_findings()"""
    out, inside = [], False
    for k, t in enumerate(text, 1):
        if not inside:
            inside = t == 'ffts_a64_func ' + name
            continue
        if t.startswith(('ffts_a64_endfunc', 'ffts_a64_func')):
            break
        while True:
            m = re.match(r'^([A-Za-z_.$0-9]+):\s*(.*)$', t)
            if not m:
                break
            out.append(('label', m.group(1))); t = m.group(2).strip()
        if t and not t.startswith('.'):
            out.append(('i', t, k))
    if not out:
        raise ValueError('function %s (ffts_a64_func %s) not found in %s' % (name, name, path))
    return out


# arrangements: (datasize in words, element size in words); byte arrangements only where the word layout is exact
ARR = {'2s': (2, 1), '4s': (4, 1), '1d': (2, 2), '2d': (4, 2), '8b': (2, None), '16b': (4, None)}
RV = re.compile(r'^v(\d+)\.(\d*)([bhsd])(?:\[(\d+)\])?$')
COND = ('eq', 'ne', 'cs', 'hs', 'cc', 'lo', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le', 'al')


class Bad(Exception):
    pass


def split_ops(rest):
    out, depth, cur = [], 0, ''
    for ch in rest:
        if ch in '[{':
            depth += 1
        elif ch in ']}':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def vreg(tok):
    """(register, arrangement or None, element letter, index or None)"""
    m = RV.match(tok.strip())
    if not m:
        raise Bad('vector operand %r' % tok)
    arr = (m.group(2) + m.group(3)) if m.group(2) else None
    return int(m.group(1)), arr, m.group(3), (int(m.group(4)) if m.group(4) is not None else None)


def varr(tok, allowed):
    r, arr, _, idx = vreg(tok)
    if arr is None or idx is not None or arr not in allowed:
        raise Bad('arrangement of %r (allowed: %s)' % (tok, ', '.join(allowed)))
    return r, arr


def vlist(tok):
    """({v..}, arrangement or element letter, index or None): a list of 1-4 registers, consecutive mod 32
    [A64 ld1_advsimd_mult.txt:175: tt = (t + r) MOD 32]"""
    m = re.match(r'^\{(.*)\}(?:\[(\d+)\])?$', tok.strip())
    if not m:
        raise Bad('register list %r' % tok)
    parts = [p.strip() for p in m.group(1).split(',')]
    if len(parts) == 1 and '-' in parts[0]:
        a, b = [vreg(x) for x in parts[0].split('-')]
        if a[1:] != b[1:]:
            raise Bad('register list %r' % tok)
        regs = [((a[0] + j) % 32,) + a[1:] for j in range(((b[0] - a[0]) % 32) + 1)]
    else:
        regs = [vreg(p) for p in parts]
    if not 1 <= len(regs) <= 4 or any(r[1:] != regs[0][1:] for r in regs):
        raise Bad('register list %r' % tok)
    if any(regs[j][0] != (regs[0][0] + j) % 32 for j in range(len(regs))):
        raise Bad('register list not consecutive mod 32: %r' % tok)
    if any(r[3] is not None for r in regs):
        raise Bad('register list %r' % tok)
    idx = int(m.group(2)) if m.group(2) is not None else None
    return [r[0] for r in regs], (regs[0][1] or regs[0][2]), idx


def gpr(tok, allow_sp=False, allow_zr=False):
    t = tok.strip()
    if t in ('x18', 'w18'):
        raise Bad('names x18 (reserved for the platform)')
    if re.fullmatch(r'x([0-9]|[12][0-9]|30)', t):
        return t
    if allow_sp and t == 'sp':
        return t
    if allow_zr and t == 'xzr':
        return t
    raise Bad('GPR operand %r (64-bit x0-x30%s only)' % (t, ', sp' if allow_sp else ''))


class A64Sim:
    def __init__(self, mem, entry_x, equ):
        self.V = [[mk('v64', r, e) for e in range(4)] for r in range(32)]
        self.X = dict(entry_x)
        self.mem, self.equ, self.flags, self.steps = mem, equ, None, 0
        self.viol = []

    # ---- registers
    def setv(self, r, words):
        """V[d, datasize] = result: a 64-bit result zeroes words 2-3 [A64 shared_pseudocode.txt:2660]"""
        self.V[r] = list(words) + [ZERO] * (4 - len(words))

    def getx(self, r):
        if r == 'xzr':
            return L()
        return self.X[r]

    def setx(self, r, v, ins):
        if r == 'xzr':
            return
        if r == 'x0':
            self.viol.append('writes the plan pointer x0: ' + ins)
        self.X[r] = v

    def imm(self, tok, ins):
        """#imm: a number or an .equ name -> (value, symbolic)"""
        t = tok.strip().lstrip('#')
        if re.fullmatch(r'-?(\d+|0x[0-9a-fA-F]+)', t):
            return int(t, 0), False
        if t in self.equ:
            return self.equ[t], True
        raise Bad('immediate %r' % tok)

    def addr(self, toks, ins, offset_forms=True):
        """the memory operand: (base, address, writeback or None), writeback ('pre', new base) / ('imm', n) /
        ('reg', xM); toks = ['[xN, #imm]!'] or ['[xN]', '#imm'|'xM']; offset_forms False: [xN] and post-index only
        (the structure loads and stores)"""
        m = re.match(r'^\[(x\d+|sp)(?:, ?(#[^\]]+))?\](!?)$', toks[0].strip())
        if not m or len(toks) > 2 or (not offset_forms and (m.group(2) or m.group(3))):
            raise Bad('addressing form')
        base = gpr(m.group(1), allow_sp=True)
        b = self.getx(base)
        off, sym = self.imm(m.group(2), ins) if m.group(2) else (0, False)
        if base == 'sp' and (dict(b[0]) != {'sp': 1} or b[1] % 16):
            self.viol.append('SP used as a base while not 16-byte aligned (CheckSPAlignment): ' + ins)
        if dict(b[0]).get('plan') and not sym:
            self.viol.append('literal plan offset (not an .equ PLAN_X name): ' + ins)
        if m.group(3):
            if len(toks) > 1:
                raise Bad('addressing form')
            return base, lc(b, off), ('pre', lc(b, off))
        if len(toks) == 2:
            if m.group(2):
                raise Bad('addressing form')
            p = toks[1].strip()
            if p.startswith('#'):
                return base, b, ('imm', self.imm(p, ins)[0])
            return base, b, ('reg', gpr(p))
        return base, lc(b, off), None

    def below_sp(self, a, sp0, ins):
        """a stack access must not lie below both the SP before and the SP after the instruction: memory below SP
        can be overwritten asynchronously (AAPCS64 has no red zone)"""
        if dict(a[0]) == {'sp': 1} and dict(sp0[0]) == dict(self.X['sp'][0]) == {'sp': 1} and \
                a[1] < min(sp0[1], self.X['sp'][1]):
            self.viol.append('stack access below SP (no red zone): ' + ins)

    def writeback(self, base, wb, a, nbytes, ins):
        """[A64 ld1_advsimd_mult.txt:175]: offs = (m != 31) ? X[m] : the transfer size; X[n] = address + offs"""
        if wb is None:
            return
        if wb[0] == 'imm':
            if nbytes is not None and wb[1] != nbytes:
                raise Bad('post-index immediate %d != transfer size %d' % (wb[1], nbytes))
            self.setx(base, lc(a, wb[1]), ins)
        elif wb[0] == 'reg':
            self.setx(base, ladd(a, self.getx(wb[1])), ins)
        else:
            self.setx(base, wb[1], ins)

    # ---- one instruction
    def step(self, t):
        self.steps += 1
        mn, _, rest = t.partition(' ')
        ops = split_ops(rest)
        if re.search(r'\b[xw]18\b', rest):
            self.viol.append('names x18 (reserved for the platform): ' + t)
            return None
        try:
            return self.exec(mn, ops, t)
        except Bad as ex:
            self.viol.append('%s: %s' % (ex, t))
        except (IndexError, KeyError, ValueError) as ex:
            self.viol.append('malformed operands (%s): %s' % (type(ex).__name__, t))
        return None

    def exec(self, mn, ops, t):
        V = self.V
        if mn in FPOPS:
            if len(ops) != 3:
                raise Bad('FP operand count')
            (d, ad), (n, an), (m, am) = [varr(x, ('2s', '4s')) for x in ops]
            if not ad == an == am:
                raise Bad('mixed arrangements')
            ne = ARR[ad][0]
            # [A64 fadd_advsimd.txt:87, fsub_advsimd.txt:87, fmul_advsimd_vec.txt:87]: for e < elements:
            # Elem[result, e] = FPop(Elem[operand1 = V[n], e], Elem[operand2 = V[m], e])
            self.setv(d, [mk(mn, V[n][e], V[m][e]) for e in range(ne)])
            return None
        if mn in ('trn1', 'trn2', 'zip1', 'zip2', 'uzp1', 'uzp2'):
            (d, ad), (n, an), (m, am) = [varr(x, ('2s', '4s', '2d')) for x in ops]
            if not ad == an == am:
                raise Bad('mixed arrangements')
            W, es = ARR[ad]
            el = W // es
            E = lambda r, e: V[r][e * es:(e + 1) * es]
            part = int(mn[3])  - 1
            res = [None] * el
            if mn.startswith('trn'):    # [A64 trn1_advsimd.txt:72]
                for p in range(el // 2):
                    res[2 * p], res[2 * p + 1] = E(n, 2 * p + part), E(m, 2 * p + part)
            elif mn.startswith('zip'):  # [A64 zip1_advsimd.txt:72]: base = part * pairs
                base = part * (el // 2)
                for p in range(el // 2):
                    res[2 * p], res[2 * p + 1] = E(n, base + p), E(m, base + p)
            else:                       # [A64 uzp1_advsimd.txt:72]: zipped = operandh:operandl; Elem[zipped, 2e+part]
                zipped = [E(n, e) for e in range(el)] + [E(m, e) for e in range(el)]
                res = [zipped[2 * e + part] for e in range(el)]
            self.setv(d, [w for x in res for w in x])
            return None
        if mn == 'ext':
            (d, ad), (n, an), (m, am) = [varr(x, ('8b', '16b')) for x in ops[:3]]
            if not ad == an == am or len(ops) != 4:
                raise Bad('ext form')
            pos, _ = self.imm(ops[3], t)
            W = ARR[ad][0]
            if pos % 4 or not 0 <= pos < 4 * W:
                raise Bad('ext position not a word multiple')
            # [A64 ext_advsimd.txt:67]: concat = V[m]:V[n]; result = concat<position+datasize-1:position>
            concat = V[n][:W] + V[m][:W]
            self.setv(d, concat[pos // 4:pos // 4 + W])
            return None
        if mn == 'dup':
            d, ad = varr(ops[0], ('2s', '4s', '2d'))
            n, _, el, idx = vreg(ops[1])
            W, es = ARR[ad]
            if idx is None or {1: 's', 2: 'd'}[es] != el or not 0 <= idx < 4 // es:
                raise Bad('dup (element) form')
            # [A64 dup_advsimd_elt.txt:146]: element = Elem[V[n], index]; for e < elements: Elem[result, e] = element
            elem = V[n][idx * es:(idx + 1) * es]
            self.setv(d, elem * (W // es))
            return None
        if mn in ('ins', 'mov') and len(ops) == 2 and RV.match(ops[0]) and vreg(ops[0])[3] is not None:
            d, _, el, di = vreg(ops[0])
            n, _, el2, si = vreg(ops[1])
            if el != el2 or el not in ('s', 'd') or si is None:
                raise Bad('ins (element) form')
            es = 1 if el == 's' else 2
            if not (0 <= di < 4 // es and 0 <= si < 4 // es):
                raise Bad('element index')
            # [A64 ins_advsimd_elt.txt:93]: result = V[d, 128]; Elem[result, dst_index] = Elem[V[n], src_index]
            res = list(V[d])
            res[di * es:(di + 1) * es] = V[n][si * es:(si + 1) * es]
            self.setv(d, res)
            return None
        if mn in ('mov', 'orr') and ops and ops[0].startswith('v'):
            regs = [varr(x, ('8b', '16b')) for x in ops]
            if (mn == 'mov' and len(regs) != 2) or (mn == 'orr' and (len(regs) != 3 or regs[1] != regs[2])):
                raise Bad('vector mov/orr form (orr only with equal sources)')
            if len({a for _, a in regs}) != 1:
                raise Bad('mixed arrangements')
            # [A64 mov_orr_advsimd_reg.txt, orr_advsimd_reg.txt:62]: result = V[n] OR V[n] = V[n]
            self.setv(regs[0][0], V[regs[1][0]][:ARR[regs[0][1]][0]])
            return None
        if re.fullmatch(r'(ld|st)[1-4]', mn) or mn == 'ld1r':
            return self.simd_struct(mn, ops, t)
        if mn in ('ldr', 'str', 'ldp', 'stp') and ops and re.fullmatch(r'[sdq]\d+', ops[0]):
            return self.simd_reg(mn, ops, t)
        if mn in ('ldr', 'str', 'ldp', 'stp'):
            return self.gpr_mem(mn, ops, t)
        if mn in ('add', 'sub', 'adds', 'subs', 'cmp', 'cmn'):
            return self.arith(mn, ops, t)
        if mn == 'mov':
            d = gpr(ops[0], allow_sp=True)
            if ops[1].startswith('#'):
                self.setx(d, L(None, self.imm(ops[1], t)[0]), t)   # [A64 mov_movz.txt] MOVZ
            else:   # [A64 mov_orr_log_shift.txt:68], [A64 mov_add_addsub_imm.txt:68] (to/from SP)
                self.setx(d, self.getx(gpr(ops[1], allow_sp=True, allow_zr=True)), t)
            return None
        if mn in ('lsl', 'lsr', 'asr'):
            d, n = gpr(ops[0]), gpr(ops[1])
            sh, _ = self.imm(ops[2], t)
            a = self.getx(n)
            if mn == 'lsl':      # [A64 lsl_ubfm.txt:74] (UBFM)
                self.setx(d, (tuple((s, k << sh) for s, k in a[0]), (a[1] << sh) % (1 << 64)), t)
            elif concrete(a) is None:
                raise Bad('%s of a symbolic value' % mn)
            else:                # [A64 lsr_ubfm.txt:74]
                u = a[1] % (1 << 64)
                self.setx(d, L(None, (u >> sh) if mn == 'lsr' else (sgn(u, 64) >> sh) % (1 << 64)), t)
            return None
        if mn in ('and', 'ands', 'tst'):
            if mn == 'tst':
                ops = ['xzr'] + ops
            d, n = gpr(ops[0], allow_zr=True), gpr(ops[1])
            iv, _ = self.imm(ops[2], t)
            a = concrete(self.getx(n))
            if a is None:
                raise Bad('%s of a symbolic value' % mn)
            r = (a % (1 << 64)) & iv
            if mn != 'and':      # [A64 ands_log_imm.txt:66]: N = result<63>, Z = IsZeroBit(result), C = V = 0
                self.flags = (r >> 63 == 1, r == 0, False, False)
            self.setx(d, L(None, r), t)    # [A64 and_log_imm.txt:58]
            return None
        if mn.startswith('b.') or mn == 'b':
            cond = mn[2:] if mn != 'b' else 'al'
            if cond not in COND or len(ops) != 1:
                raise Bad('branch form')
            if cond == 'al':
                return ('b', True, ops[0])       # [A64 b_uncond.txt:37]
            if self.flags is None:
                return ('b', None, ops[0])
            return ('b', cond_holds(cond, self.flags), ops[0])   # [A64 b_cond.txt:74]
        if mn in ('cbz', 'cbnz'):
            v = concrete(self.getx(gpr(ops[0])))
            if v is None:
                return ('b', None, ops[1])
            # [A64 cbz.txt:49, cbnz.txt:49]
            return ('b', (v % (1 << 64) == 0) == (mn == 'cbz'), ops[1])
        if mn in ('tbz', 'tbnz'):
            v = concrete(self.getx(gpr(ops[0])))
            bit, _ = self.imm(ops[1], t)
            if v is None:
                return ('b', None, ops[2])
            # [A64 tbz.txt:54]: if operand<bit_pos> == op then branch
            return ('b', (((v % (1 << 64)) >> bit) & 1) == (1 if mn == 'tbnz' else 0), ops[2])
        if mn == 'ret':
            if ops and ops != ['x30']:
                raise Bad('ret through another register')
            return ('ret',)
        if mn in ('nop',) or (mn == 'hint' and ops == ['#34']) or (mn == 'bti' and ops == ['c']):
            return None
        raise Bad('instruction outside the checker vocabulary')

    def simd_struct(self, mn, ops, t):
        regs, arr, idx = vlist(ops[0])
        base, a, wb = self.addr(ops[1:], t, offset_forms=False)
        self.below_sp(a, self.X['sp'], t)
        load = mn.startswith('ld')
        V = self.V
        if mn == 'ld1r':
            if idx is not None or arr not in ('2s', '4s', '1d', '2d') or len(regs) != 1:
                raise Bad('ld1r form')
            W, es = ARR[arr]
            # [A64 ld1r_advsimd.txt:105]: element = Mem[address, ebytes]; V[t] = Replicate(element)
            elem = [self.mem.vload(lc(a, 4 * j)) for j in range(es)]
            self.setv(regs[0], elem * (W // es))
            self.writeback(base, wb, self.getx(base), 4 * es, t)
            return None
        selem = int(mn[2])
        if idx is not None:
            # single structure [A64 st4_advsimd_sngl.txt:130, ld1_advsimd_sngl.txt:121]: for s < selem: Elem[V[t+s],
            # index] <-> Mem[address + offs]; offs += ebytes
            if arr not in ('s', 'd') or len(regs) != selem:
                raise Bad('single-structure form')
            es = 1 if arr == 's' else 2
            if not 0 <= idx < 4 // es:
                raise Bad('element index')
            off = 0
            for r in regs:
                for w in range(es):
                    if load:
                        x = list(V[r]); x[idx * es + w] = self.mem.vload(lc(a, off)); V[r] = x
                    else:
                        self.mem.vstore(lc(a, off), V[r][idx * es + w])
                    off += 4
            self.writeback(base, wb, self.getx(base), off, t)
            return None
        if arr not in ARR or (ARR[arr][1] is None and selem != 1) or (arr == '1d' and selem != 1):
            raise Bad('arrangement .%s of %s' % (arr, mn))
        W, es = ARR[arr]
        es = es or 1
        if selem > 1 and len(regs) != selem:
            raise Bad('%s needs %d registers' % (mn, selem))
        rpt = len(regs) if selem == 1 else 1
        # [A64 ld1_advsimd_mult.txt:175, ld2_advsimd_mult.txt:106, st2_advsimd_mult.txt:104]: for r < rpt, for e <
        # elements, tt = (t + r) MOD 32, for s < selem: Elem[V[tt], e] <-> Mem[address + offs]; offs += ebytes; tt += 1
        new = {r: list(V[r][:W]) for r in regs} if load else None
        off = 0
        for r in range(rpt):
            for e in range(W // es):
                for s in range(selem):
                    tt = regs[(r + s) % len(regs)] if selem > 1 else regs[r]
                    for w in range(es):
                        if load:
                            new[tt][e * es + w] = self.mem.vload(lc(a, off))
                        else:
                            self.mem.vstore(lc(a, off), V[tt][e * es + w])
                        off += 4
        if load:
            for r in regs:
                self.setv(r, new[r])
        self.writeback(base, wb, self.getx(base), off, t)
        return None

    def simd_reg(self, mn, ops, t):
        pair = mn in ('ldp', 'stp')
        regs = ops[:2] if pair else ops[:1]
        sz = {'s': 1, 'd': 2, 'q': 4}
        if len({r[0] for r in regs}) != 1:
            raise Bad('mixed register sizes')
        W = sz[regs[0][0]]
        rn = [int(r[1:]) for r in regs]
        sp0 = self.X['sp']
        base, a, wb = self.addr(ops[len(regs):], t)
        # [A64 ldp_fpsimd.txt:139, stp_fpsimd.txt:137, ldr_imm_fpsimd.txt:158]: data1 at address, data2 at address +
        # dbytes; V[t, datasize] = data (zero-extended)
        off = 0
        for r in rn:
            if mn.startswith('ld'):
                self.setv(r, [self.mem.vload(lc(a, off + 4 * w)) for w in range(W)])
            else:
                for w in range(W):
                    self.mem.vstore(lc(a, off + 4 * w), self.V[r][w])
            off += 4 * W
        if wb is not None:
            self.writeback(base, wb, self.getx(base), None, t)
        self.below_sp(a, sp0, t)
        return None

    def gpr_mem(self, mn, ops, t):
        pair = mn in ('ldp', 'stp')
        regs = [gpr(x, allow_zr=not mn.startswith('ld')) for x in (ops[:2] if pair else ops[:1])]
        sp0 = self.X['sp']
        base, a, wb = self.addr(ops[len(regs):], t)
        # [A64 ldr_imm_gen.txt:104, ldp_gen.txt:113]: data = Mem[address, 8]; X[t] = data; writeback
        vals = []
        for j, r in enumerate(regs):
            if mn.startswith('ld'):
                vals.append(self.mem.gload(lc(a, 8 * j), 8))
            else:
                self.mem.gstore(lc(a, 8 * j), self.getx(r), 8)
        if wb is not None:
            self.writeback(base, wb, self.getx(base), None, t)
        self.below_sp(a, sp0, t)
        for r, v in zip(regs, vals):
            self.setx(r, v, t)
        return None

    def arith(self, mn, ops, t):
        if mn in ('cmp', 'cmn'):
            ops = ['xzr'] + ops
            mn = 'subs' if mn == 'cmp' else 'adds'
        if len(ops) < 3:
            raise Bad('operand count')
        setf = mn.endswith('s')
        d = gpr(ops[0], allow_sp=not setf, allow_zr=setf)
        n = gpr(ops[1], allow_sp=True)
        a = self.getx(n)
        if ops[2].startswith('#'):
            b, _ = self.imm(ops[2], t)
            if len(ops) == 4:
                m = re.fullmatch(r'lsl ?#(0|12)', ops[3])
                if not m:
                    raise Bad('immediate shift')
                b <<= int(m.group(1))
            b = L(None, b)
        else:
            b = self.getx(gpr(ops[2]))
            if len(ops) == 4:
                m = re.fullmatch(r'(lsl|lsr|asr) ?#(\d+)', ops[3])
                if not m:
                    raise Bad('shift form')
                sh = int(m.group(2))
                if m.group(1) == 'lsl':
                    b = lmul(b, 1 << sh)
                elif concrete(b) is None:
                    raise Bad('%s of a symbolic value' % m.group(1))
                else:
                    u = b[1] % (1 << 64)
                    b = L(None, (u >> sh) if m.group(1) == 'lsr' else (sgn(u, 64) >> sh) % (1 << 64))
        sub = mn.startswith('sub')
        # [A64 add_addsub_imm.txt:72, add_addsub_shift.txt:77, sub_addsub_imm.txt:64, sub_addsub_shift.txt:85,
        # subs_addsub_imm.txt:72, subs_addsub_shift.txt:87]: AddWithCarry(op1, sub ? NOT(op2) : op2, sub)
        r = ladd(a, lmul(b, -1)) if sub else ladd(a, b)
        if setf:
            x, y = concrete(a), concrete(b)
            self.flags = nzcv(x, y, 64, sub) if x is not None and y is not None else None
        self.setx(d, r, t)
        return None


# ------------------------------------------------------------------ walks
def resolve(prog, i, ref):
    """the program index of label ref (numeric local Nb / Nf, or a name) referenced at index i"""
    m = re.fullmatch(r'(\d+)([bf])', ref)
    if m:
        idx = [k for k, p in enumerate(prog) if p == ('label', m.group(1))]
        idx = [k for k in idx if k < i] if m.group(2) == 'b' else [k for k in idx if k > i]
        return (idx[-1] if m.group(2) == 'b' else idx[0]) if idx else None
    idx = [k for k, p in enumerate(prog) if p == ('label', ref)]
    return idx[0] if len(idx) == 1 else None


def walk(sim, prog, arch, out, limit=200000):
    """runs prog from its entry to the return, each branch decided by the concrete flags or register; returns 'ret' or
    'stuck' (with a finding in out)"""
    i, side = 0, 'A%d' % arch
    while i < len(prog):
        if sim.steps > limit:
            out.append('%s walk does not terminate (%d instructions)' % (side, limit)); return 'stuck'
        p = prog[i]
        if p[0] == 'label':
            i += 1; continue
        try:
            r = sim.step(p[1])
        except ValueError as ex:
            out.append('%s front end: %s' % (side, ex)); return 'stuck'
        if r is None:
            i += 1; continue
        if r[0] == 'ret':
            return 'ret'
        _, taken, ref = r
        if taken is None:
            out.append('%s %s: the branch condition is not decidable (no flag setter or a symbolic value)' % (side, p[1]))
            return 'stuck'
        if taken:
            j = resolve(prog, i, ref)
            if j is None:
                out.append('%s %s: no label %s' % (side, p[1], ref)); return 'stuck'
            i = j
        else:
            i += 1
    out.append('%s walk fell off the end (no return)' % side)
    return 'stuck'


def entry_state(plan, regs, args):
    st = {r: L(('entry', r)) for r in regs}
    for r, s in zip(regs, args):
        st[r] = L(s)
    return st


def compare(tag, m32, m64, out):
    s32, s64 = m32.smap, m64.smap
    lost = [a for a in s32 if a not in s64]
    extra = [a for a in s64 if a not in s32]
    diff = [a for a in s32 if a in s64 and s32[a] != s64[a]]
    if lost:
        out.append('%s: %d output word(s) written by the A32 source are not written by the A64 code, first %s' % (
            tag, len(lost), kshow(lost[0])))
    if extra:
        out.append('%s: %d word(s) written by the A64 code only, first %s' % (tag, len(extra), kshow(extra[0])))
    if diff:
        a = diff[0]
        d32, d64 = fs_first_diff(s32[a], s64[a])
        out.append('%s: %d output word(s) end with a different value; first %s: A32 %s vs A64 %s; they differ in A32 %s '
                   'vs A64 %s' % (tag, len(diff), kshow(a), fshow(s32[a], 2), fshow(s64[a], 2), fshow(d32, 2),
                                  fshow(d64, 2)))


def abi(tag, B, x0, out):
    """the A64 ABI state at ret: SP at its entry value, x19-x30 unchanged, the low halves of v8-v15 unchanged"""
    if B.X.get('sp') != x0['sp']:
        out.append('%s: SP is not restored (%s at ret)' % (tag, ashow(B.X.get('sp'))))
    for r in range(19, 31):
        if B.X.get('x%d' % r) != x0['x%d' % r]:
            out.append('%s: x%d is not preserved' % (tag, r))
    for r in range(8, 16):
        if B.V[r][:2] != [mk('v64', r, 0), mk('v64', r, 1)]:
            out.append('%s: the low half of v%d (d%d) is not preserved' % (tag, r, r))


def check(src_path, asm_path, func, prefix='neon_static', include_dir=None, cpp='gcc', i0s=I0S, i1s=I1S):
    """(findings by function: {name: [(plan, [finding])]}, global findings, details)"""
    inc = include_dir or TREE_SRC
    hdr = read_offsets_header(os.path.join(inc, 'ffts_asm_offsets.h'))
    src = open(src_path, encoding='utf-8').read().split('\n')
    names = ['%s_%s_%s' % (prefix, func, d) for d in 'fi']
    glob = form_findings(asm_path, names, hdr)
    per, details = {}, []
    try:
        head, text = preprocess(asm_path, inc, cpp)
    except ValueError as ex:
        return per, glob + [str(ex)], details
    glob += text_findings(head, text)
    equ = equ_map(text, hdr)
    for fw, name in zip((1, 0), names):
        try:
            prog64 = a64_function(text, name, asm_path)
        except ValueError as ex:
            glob.append(str(ex)); continue
        prog32 = a32_program(src, func, fw)
        res, words, n32, n64 = [], 0, 0, 0
        for i0 in i0s:
            for i1 in i1s:
                N = 16 * (i0 + 1 + 2 * i1)
                plan = {'i0': i0, 'i1': i1, 'N': N}
                out = []
                m32 = Mem('A32', plan, hdr['ilp32'], 4)
                m64 = Mem('A64', plan, hdr['lp64'], 8)
                r0 = entry_state(plan, ['r%d' % k for k in range(13)] + ['lr', 'sp'], ('plan', 'in', 'out'))
                x0 = entry_state(plan, ['x%d' % k for k in range(31)] + ['sp'], ('plan', 'in', 'out'))
                x0['sp'] = L('sp')
                A, B = A32Sim(m32, r0), A64Sim(m64, x0, equ)
                e32 = walk(A, prog32, 32, out)
                e64 = walk(B, prog64, 64, out)
                n32 += A.steps; n64 += B.steps
                if e32 == 'ret':
                    want = {('out', k, c) for k in range(N // 8) for c in range(0, BLOCK, 4)}
                    if set(m32.smap) != want or m32.notes:
                        out.append('A32 source: does not write exactly the %d words of the N/8 output blocks, or '
                                   'accesses outside the regions (a front-end defect)' % len(want))
                out += m32.findings + m64.findings + list(dict.fromkeys(B.viol))
                if e64 == 'ret':
                    abi('A64', B, x0, out)
                if e32 == 'ret' and e64 == 'ret':
                    compare('A64', m32, m64, out)
                words += len(m32.smap)
                res.append(((i0, i1, N), list(dict.fromkeys(out))))
        per[name] = res
        details.append('%s: %d plans, N = %d..%d, %d output words, %d A32 and %d A64 instructions executed' % (
            name, len(res), min(p[2] for p, _ in res), max(p[2] for p, _ in res), words, n32, n64))
    return per, glob, details


def plan_tag(name, p):
    return '%s (i0 = %d, i1 = %d, N = %d)' % (name, p[0], p[1], p[2])


def counts_text(i0s, i1s):
    """the enumeration as text: (i0, i1) in {1..5} x {0..4}, N = 16*(i0 + 1 + 2*i1) = 32..224, 25 plans per function:
    every parity of the loop counts and the i1 = 0 skip"""
    def cs(v):
        v = sorted(set(v))
        return '{%d..%d}' % (v[0], v[-1]) if v == list(range(v[0], v[-1] + 1)) and len(v) > 2 else \
            '{%s}' % ', '.join(map(str, v))
    ns = [16 * (a + 1 + 2 * b) for a in i0s for b in i1s]
    t = '(i0, i1) in %s x %s, N = 16*(i0 + 1 + 2*i1) = %d..%d, %d plans per function' % (
        cs(i0s), cs(i1s), min(ns), max(ns), len(ns))
    if {x % 2 for x in i0s} == {x % 2 for x in i1s if x} == {0, 1} and 0 in i1s:
        t += ': every parity of the loop counts and the i1 = 0 skip'
    return t


def report(per, glob, details, path, prefix, func, show_all=False, i0s=I0S, i1s=I1S):
    nf = len(glob) + sum(len(f) for res in per.values() for _, f in res)
    head = 'check-asm %s %s_%s_{f,i}' % (os.path.basename(path), prefix, func)
    if not nf:
        print('%s: EQUIVALENT in the final state under the preconditions %s (every output word: the same expression with '
              'the same operations and operand order, the same written words; %s; SP, x19-x30 and the low halves of '
              'v8-v15 restored, x18 never named, x0 never written; neon64_asm.h form)' % (
                  head, EO_PRE, counts_text(i0s, i1s)))
        for d in details:
            print('   ' + d)
        return 0
    print('%s: %d finding(s) in the final state' % (head, nf))
    lines = list(glob)
    for name, res in per.items():
        bad = [(p, f) for p, f in res if f]
        if not bad:
            continue
        lines.append('%s: refused at %d of %d plans: (i0, i1) = %s' % (
            name, len(bad), len(res), 'all' if len(bad) == len(res) else ' '.join('(%d,%d)' % p[:2] for p, _ in bad)))
        for p, f in (bad if show_all else bad[:1]):
            lines += ['%s: %s' % (plan_tag(name, p), x) for x in f]
    for x in (lines if show_all else lines[:16]):
        print('   ' + x)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--asm', required=True)
    ap.add_argument('--func', required=True, choices=('e', 'o'))
    ap.add_argument('--prefix', default='neon_static')
    ap.add_argument('--include-dir', help='directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of this tree)')
    ap.add_argument('--cpp', default='gcc', help='C preprocessor driver (default gcc)')
    ap.add_argument('--i0', default=','.join(map(str, I0S)))
    ap.add_argument('--i1', default=','.join(map(str, I1S)))
    ap.add_argument('--all', action='store_true', help='print every finding of every plan')
    a = ap.parse_args()
    i0s = tuple(int(x) for x in a.i0.split(','))
    i1s = tuple(int(x) for x in a.i1.split(','))
    if min(i0s) < 1 or min(i1s) < 0:
        ap.error('i0 >= 1 and i1 >= 0')
    try:
        per, glob, details = check(a.src, a.asm, a.func, a.prefix, a.include_dir, a.cpp, i0s, i1s)
    except (OSError, ValueError) as ex:
        print('check-asm %s %s_%s_{f,i}: 1 finding(s) in the final state' % (os.path.basename(a.asm), a.prefix, a.func))
        print('   %s' % ex)
        sys.exit(1)
    sys.exit(report(per, glob, details, a.asm, a.prefix, a.func, a.all, i0s, i1s))


if __name__ == '__main__':
    main()
