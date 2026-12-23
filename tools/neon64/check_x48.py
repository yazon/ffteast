#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""check_x48.py -- independent symbolic equivalence checker for A64 versions of neon_static_x4 / _x8 / _x8_t.

Independence: this file has its OWN A32 front end (macro expansion, parsing, instruction semantics written from the
ISA pseudocode) and its OWN A64 front end; it imports nothing from gen_x48.py (a checker that shares the generator's
A32 lowering is common-mode with it). It reads only tools/upstream/neon_static.s and the .S text under test.

Model (both sides):
  * vector lanes hold hash-consed symbolic expressions: ('fadd'|'fsub'|'fmul', a, b) with the operand order of the
    instruction (operand order decides the NaN payload when DN = 0), leaves for loaded words and for the
    entry contents of registers;
  * GPRs hold linear integer expressions over the argument symbols (a0 = data, a1 = n or ws, a2 = ws);
  * memory is a TRACE of 4-byte word events in architectural order: ('L', address) or ('S', address, value). The
    value of a load is a leaf named by the load's position in the trace. Two traces that are equal event by event
    give equal concrete results for ANY memory contents and ANY aliasing between the 8 regions, the spill rows and
    ws, so no alias assumption is needed (this requires the same access order, which a 1:1 mapping has);
  * branch conditions: the linear expression whose zero-ness the b.ne / bne tests (flags of the last flag setter).
Checks per function (_f and _i): whole-function walks with the loop taken 1, 2 and 3 times; for x8/x8_t also an
induction step (one loop body from a fully symbolic loop-head state, GPRs rN <-> xN). Compared: the memory trace, the
branch conditions, the final 16 Q registers against their image registers, the final written GPRs (rN <-> xN, same
written set). A64-only rules: closed vocabulary (fadd/fsub/fmul .4s, ld1/st1/st2 .4s, ldp/stp/ldr/str q, add, mov,
subs, b.ne, ret, mov .16b), register lists consecutive mod 32 [A64 ld1_advsimd_mult.txt:122], no write to v8-v15,
x18-x30 or SP, a reachable ret, no other vector arrangement.
Form: the .S must be in the neon64_asm.h form (checked on the file text): #include "neon64_asm.h", one
ffts_a64_func <name> ... ffts_a64_endfunc <name> pair per function, no own .global/.globl/.type/.size/.hidden and no
own .note.GNU-stack (the macros emit them). The file is then run through <cpp> -E -P -I <include-dir>, with the
AArch64 target macros in the place of the driver's own, and each function is walked from `ffts_a64_func <name>` to
`ffts_a64_endfunc <name>`. A file in the raw form is a finding.
Both modes also refuse every statement that could make the assembler see other instructions than the walk: a
preprocessor line other than the #include, a directive inside a function other than an alignment (.if, .rept, .inst,
...), a statement outside the functions other than .arch armv8-a and .text (so a macro named like a mnemonic), a second
statement on a line, and a statement of neon64_asm.h other than its two macros and their symbol directives.

The trace mode holds for code that keeps the A32 order of the accesses and the A32 operations: x4 in the plain form
(gen_x48.py --form plain), and all three kernels as gen_x48.py --one-to-one writes them. The committed kernels, which
are in the fused form, need the final-state mode with --form fused. --kernels names the kernels to check (default all
three).

Final-state mode (--mode final-state; the trace mode above is the default). It proves that every output word ends with
the same symbolic expression (the same operations with the same operand order) as in the A32 source, and that the
final ABI state is intact, for any memory contents, under explicit preconditions. The A64 code may then store, reload
and order its accesses differently from the A32 source (for example keep a spilled value in a register).
  * Memory is word-granular. An address is a normalised linear expression over data, n, ws (and the iteration index j
    of the induction step) plus a constant. Every access must fall into a region of the preconditions:
      x4(data, ws):      data + [0,128) and ws + [0,32);
      x8/x8_t(data, n, ws): data + [0,8n) and ws + [0,3n) at n = 32, 64, 96; in the induction step, iteration j
                         (0 <= j < n/32) may touch only data + k*n + 32*j + c (row k = 0..7, 0 <= c < 32) and
                         ws + 96*j + c (0 <= c < 96).
    Inside the regions two addresses name the same word iff they are equal, so every alias question is decided; an
    address outside them is a finding (a load: "aliasing cannot be decided"; a store outside data: "write outside the
    output rows"). A load returns the last value stored to its word, else the initial content M[address].
  * The preconditions (printed in the EQUIVALENT line): x4: ws[0,32) disjoint from data[0,128); x8, x8_t: n >= 32 and
    n = 0 mod 32, the eight rows data + k*n + [0,n) (k = 0..7) pairwise disjoint, ws[0,3n) disjoint from data[0,8n).
    They are decided over the loop-head state, not assumed from distinct register names: each side's loop-head GPRs
    are derived (entry walk, then one body walk gives a constant step per GPR) and proven by induction to be
    H(j) = H(0) + j*step; every access of the body at symbolic j must then classify into iteration j's chunks, which
    lie inside their rows (32*j + c < n because j < n/32) and are disjoint for different j; the exit condition of both
    sides must be n - 32*(j+1), so both run exactly n/32 iterations. A fact that cannot be shown is a finding.
  * Compared per function: the store map (the final content of every written word, and the set of written words) of
    whole-function walks at n = 32, 64, 96 (branches decided by the flags) and of one iteration at symbolic j from
    fresh vector registers (no value may be carried across iterations in registers); the final ABI state at ret:
    x19-x30 and SP unchanged, the low halves of v8-v15 unchanged, x18 never named; v0-v7 and v16-v31 are free. The
    rules of the A64 front end above (vocabulary, no write to v8-v15, x18-x30, SP) apply as well. The entry and exit
    segments of a loop kernel must not access memory.

The fused form, which src/neon64_static_x.S has (--mode final-state --form fused; the default, --form plain, refuses every
fused operation). The A64 code is compared with what the A32 source computes after one rule: every sum of two twiddle
products becomes a product rounded by fmul, the one with the REAL part of the data, and the other product fused to it by
fmla or fmls. The rule is applied here (FusedForm, FUSE_RULE) to the A32 expressions; what is a real part, an imaginary
part, data or a twiddle comes from the address that the A32 side loaded the word from. im(z*conj w) is computed negated,
so its readers must exchange fadd and fsub. An fmla or fmls is a node of its own with the accumulator, not a sum of an
fmul, so the mode sees which of the two products is rounded. It refuses a pair that is not fused, a pair with the other
product rounded, fmla for fmls, a reader that did not change, and a fused operation anywhere else, also one that no
output word depends on. Everything else (memory, preconditions, ABI state, the other rules of the front end) is as in
the plain form.

usage: check_x48.py --src tools/upstream/neon_static.s --asm FILE.S [--mode trace|final-state] [--form plain|fused]
                    [--kernels x4,x8,x8_t] [--prefix P] [--image dp5|identity] [--include-dir DIR] [--cpp CMD]
                    (--include-dir: neon64_asm.h and ffts_asm_offsets.h, default src/ of this tree; --image: trace mode)
"""
import argparse, os, re, shlex, subprocess, sys

TREE_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
KERN = {'x4': (817, 890), 'x8': (892, 1057), 'x8_t': (1059, 1224)}

# ------------------------------------------------------------------ hash-consed expressions
_TAB, _NODES = {}, []


def mk(*node):
    i = _TAB.get(node)
    if i is None:
        i = len(_NODES); _TAB[node] = i; _NODES.append(node)
    return i


ARITH = ('fadd', 'fsub', 'fmul', 'fmla', 'fmls')      # the operations; fmla and fmls only in the fused form: (op, a, n, m)


def show(i, depth=3):
    n = _NODES[i]
    if n[0] in ARITH and depth > 0:
        return '%s(%s)' % (n[0], ', '.join(show(x, depth - 1) for x in n[1:]))
    return repr(n) if n[0] not in ARITH else n[0] + '(...)'


# ------------------------------------------------------------------ linear integer expressions
def L(sym=None, c=0):
    return (tuple([(sym, 1)]) if sym is not None else (), c)


def ladd(a, b):
    d = dict(a[0])
    for s, k in b[0]:
        d[s] = d.get(s, 0) + k
    return (tuple(sorted(((s, k) for s, k in d.items() if k), key=repr)), a[1] + b[1])


def lmul(a, k):
    return (tuple((s, c * k) for s, c in a[0] if c * k), a[1] * k)


def lc(a, c):
    return (a[0], a[1] + c)


def lshow(a):
    t = ' + '.join(('%d*%s' % (k, s) if k != 1 else str(s)) for s, k in a[0])
    return (t + (' %+d' % a[1] if a[1] else '')) if t else str(a[1])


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
        prog.append(('i', re.sub(r'\s+', ' ', t), ln))
    return prog


class A32Sim:
    """A32 semantics from the ISA pseudocode: D[n] = half n MOD 2 of Q[n DIV 2] [ISA32 shared_pseudocode.txt:538]"""
    def __init__(self, entry_q, entry_r):
        self.Q = [list(x) for x in entry_q]
        self.R = dict(entry_r)
        self.trace, self.conds, self.flags = [], [], None
        self.wq, self.wr = set(), set()

    def Delem(self, d, e):
        return self.Q[d // 2][2 * (d % 2) + e]

    def Dset(self, d, e, v):
        self.Q[d // 2][2 * (d % 2) + e] = v; self.wq.add(d // 2)

    def load(self, addr):
        v = mk('ld', len(self.trace)); self.trace.append(('L', addr)); return v

    def store(self, addr, v):
        self.trace.append(('S', addr, v))

    def setr(self, r, v):
        self.R[r] = v; self.wr.add(r)

    def step(self, t):
        m = re.match(r'^v(add|sub|mul)\.f32 q(\d+), ?q(\d+), ?q(\d+)$', t)
        if m:   # [ISA32 vadd_f.txt:179] etc.: for r, for e: Elem[D[d+r],e] = FPop(Elem[D[n+r],e], Elem[D[m+r],e])
            op, d, n, mm = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            res = [mk('f' + op, self.Q[n][e], self.Q[mm][e]) for e in range(4)]
            self.Q[d] = res; self.wq.add(d); return
        m = re.match(r'^v(ld1|st1|st2)\.32 \{q(\d+), ?q(\d+)\}, \[(\w+), ?:128\](!?)$', t)
        if m:
            op, qa, qb, rn, wb = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
            if qb != qa + 1:
                raise ValueError('A32 list not consecutive: ' + t)
            d = 2 * qa
            a = self.R[rn]
            if op == 'ld1':      # [ISA32 vld1_m.txt:324] regs = 4 D, elements = 2, address += 4 per element
                for r in range(4):
                    for e in range(2):
                        self.Dset(d + r, e, self.load(a)); a = lc(a, 4)
            elif op == 'st1':    # [ISA32 vst1_m.txt:324]
                for r in range(4):
                    for e in range(2):
                        self.store(a, self.Delem(d + r, e)); a = lc(a, 4)
            else:                # [ISA32 vst2_m.txt:72,224] A2: pairs = 2, inc = 2, d2 = d + 2
                d2 = d + 2
                for r in range(2):
                    for e in range(2):
                        self.store(a, self.Delem(d + r, e)); self.store(lc(a, 4), self.Delem(d2 + r, e)); a = lc(a, 8)
            if wb:               # R[n] = R[n] + 8*regs (vld1/vst1) or 16*pairs (vst2) = 32
                self.setr(rn, lc(self.R[rn], 32))
            return
        m = re.match(r'^add (\w+), ?(\w+), ?#(\d+)$', t)
        if m:   # [ISA32 add_i.txt:174]
            self.setr(m.group(1), lc(self.R[m.group(2)], int(m.group(3)))); return
        m = re.match(r'^add (\w+), ?(\w+), ?(\w+)(?:, ?lsl ?#(\d+))?$', t)
        if m:   # [ISA32 add_r.txt:198] shifted = Shift(R[m], LSL, n)
            sh = int(m.group(4) or 0)
            self.setr(m.group(1), ladd(self.R[m.group(2)], lmul(self.R[m.group(3)], 1 << sh))); return
        m = re.match(r'^mov (\w+), ?(\w+)$', t)
        if m:   # [ISA32 mov_r.txt:249]
            self.setr(m.group(1), self.R[m.group(2)]); return
        m = re.match(r'^subs (\w+), ?(\w+), ?#(\d+)$', t)
        if m:   # [ISA32 sub_i.txt:189] AddWithCarry(R[n], NOT(imm), 1); Z = (result == 0)
            v = lc(self.R[m.group(2)], -int(m.group(3))); self.setr(m.group(1), v); self.flags = v; return
        if t.startswith('push') or t.startswith('vpush') or t.startswith('vpop'):
            return   # frame of the A32 ABI: q4-q7 / r4-r8, lr saved and restored; not part of the kernel's effect
        raise ValueError('A32 instruction outside the checker vocabulary: ' + t)

    def run(self, prog, iters, start=0, stop_at_branch=False):
        taken, i, guard = {}, start, 0
        while i < len(prog):
            guard += 1
            if guard > 100000:
                raise ValueError('A32 walk does not terminate')
            p = prog[i]
            if p[0] == 'label':
                i += 1; continue
            t = p[1]
            m = re.match(r'^bne (\d+)b$', t)
            if m:
                self.conds.append(('ne', self.flags))
                if stop_at_branch:
                    return 'branch'
                tgt = max(j for j in range(i) if prog[j] == ('label', m.group(1)))
                if taken.get(i, 0) < iters - 1:
                    taken[i] = taken.get(i, 0) + 1; i = tgt; continue
                i += 1; continue
            if t == 'bx lr' or re.match(r'^pop \{.*pc\}$', t):
                return 'ret'
            self.step(t); i += 1
        raise ValueError('A32 walk fell off the end')


# ------------------------------------------------------------------ A64 front end (own parser)
# the predefined macros of the AArch64 target, in the place of those of the <cpp> driver's own target (-undef)
A64_TARGET = ('__aarch64__', '__AARCH64EL__', '__LP64__', '_LP64', '__ELF__', '__linux__', '__ARM_NEON')
INCLUDE = '#include "neon64_asm.h"'
# the statements neon64_asm.h may expand to: its two macros and the directives of their bodies and of the stack note
HEADER_OK = re.compile(r'\.macro ffts_a64_(end)?func name|\\name:|\.(text|p2align|global|hidden|type|size|endm|pushsection|'
                       r'popsection)( [^;]*)?')


def preprocess(path, include_dir, cpp):
    """the .S as the assembler sees it after `<cpp> -E -P -I <include_dir>` with the AArch64 target macros: (the
    statements of neon64_asm.h, those of the file after them), one per non-blank line; ValueError on failure"""
    def run(arg, text):
        try:
            r = subprocess.run(shlex.split(cpp) + ['-E', '-P', '-undef'] + ['-D%s=1' % m for m in A64_TARGET] +
                               ['-x', 'assembler-with-cpp', '-I', include_dir, arg], input=text, capture_output=True, text=True)
        except OSError as ex:
            raise ValueError('%s: %s' % (cpp, ex))
        if r.returncode:
            raise ValueError('%s -E failed: %s' % (cpp, ' '.join(r.stderr.split())[:200]))
        return [t for t in (' '.join(raw.split('//')[0].split()) for raw in r.stdout.split('\n')) if t]
    head, full = run('-', INCLUDE + '\n'), run(path, None)
    if not head or full[:len(head)] != head:
        raise ValueError('not in the neon64_asm.h form: the text does not start with that of neon64_asm.h')
    return head, full[len(head):]


def text_findings(head, body):
    """the preprocessed text, statement by statement: only known statements, so that every instruction the assembler
    sees is one the walks below see. A directive could hide, repeat or insert instructions (.if, .rept, .inst), a macro
    could give a mnemonic another meaning"""
    f, fn = ['neon64_asm.h: statement other than its two macros and their symbol directives: ' + t
             for t in head if not HEADER_OK.fullmatch(t)], None
    for t in body:
        m = re.fullmatch(r'ffts_a64_(end)?func (\w+)', t)
        if m:
            if fn != (m.group(2) if m.group(1) else None):
                f.append('ffts_a64_func and ffts_a64_endfunc do not alternate: ' + t)
            fn = None if m.group(1) else m.group(2)
            continue
        if fn is None:
            if t not in ('.arch armv8-a', '.text'):
                f.append('statement outside the functions (only .arch armv8-a and .text are allowed): ' + t)
            continue
        t = re.sub(r'^(\w+: ?)+', '', t)
        if t.startswith('.') and not re.fullmatch(r'\.(p2align|balign|align) \d+', t):
            f.append('%s: directive inside the function (only alignment directives are allowed): %s' % (fn, t))
        elif ';' in t:
            f.append('%s: more than one statement on a line: %s' % (fn, t))
    return f


def form_findings(path, names):
    """the neon64_asm.h form, on the file text before preprocessing"""
    raws = open(path, encoding='utf-8').read().split('\n')
    lines = [re.sub(r'\s+', ' ', raw.split('//')[0].strip()) for raw in raws]
    f = []
    if INCLUDE not in lines:
        f.append('not in the neon64_asm.h form: no ' + INCLUDE)
    for raw in raws:        # in comments too: a '#' is an immediate or the #include line, never another preprocessor line
        t = ' '.join(raw.split())
        if t != INCLUDE and (t.startswith('#') or re.search(r'#(?!\d)', t)):
            f.append('preprocessor line (only %s is allowed): %s' % (INCLUDE, t.split('//')[0].strip() or t))
    for t in lines:
        if re.match(r'^\.(global|globl|type|size|hidden)\b', t) or re.match(r'^\.section \.note\.GNU-stack\b', t):
            f.append('not in the neon64_asm.h form: own directive "%s"' % t)
    for n in names:
        a = [i for i, t in enumerate(lines) if t == 'ffts_a64_func ' + n]
        b = [i for i, t in enumerate(lines) if t == 'ffts_a64_endfunc ' + n]
        if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
            f.append('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair (%d, %d)' % (n, len(a), len(b)))
    return f


def a64_function(body, name, path):
    """one function of the statements of preprocess(), from `ffts_a64_func name` to `ffts_a64_endfunc`; the directives
    inside it are skipped here and judged by text_findings()"""
    out, inside = [], False
    for k, t in enumerate(body, 1):
        if not inside:
            inside = t == 'ffts_a64_func ' + name
            continue
        if t.startswith(('ffts_a64_endfunc', 'ffts_a64_func')):
            break
        m = re.match(r'^(\w+): ?(.*)$', t)
        while m:
            out.append(('label', m.group(1))); t = m.group(2)
            m = re.match(r'^(\w+): ?(.*)$', t)
        if t and not t.startswith('.'):
            out.append(('i', t, k))
    if not out:
        raise ValueError('function %s (ffts_a64_func %s) not found in %s' % (name, name, path))
    return out


class A64Sim:
    FPOPS = ('fadd', 'fsub', 'fmul')

    def __init__(self, entry_v, entry_x):
        self.V = [list(x) for x in entry_v]
        self.X = dict(entry_x)
        self.trace, self.conds, self.flags = [], [], None
        self.wv, self.wx, self.viol = set(), set(), []

    def load(self, addr):
        v = mk('ld', len(self.trace)); self.trace.append(('L', addr)); return v

    def store(self, addr, v):
        self.trace.append(('S', addr, v))

    def setv(self, r, lanes, ins):
        if 8 <= r <= 15:
            self.viol.append('writes callee-saved v%d: %s' % (r, ins))
        self.V[r] = lanes; self.wv.add(r)

    def setx(self, r, v, ins):
        if r == 'sp' or (r.startswith('x') and int(r[1:]) >= 18):
            self.viol.append('writes %s (x18-x30 and SP must stay untouched): %s' % (r, ins))
        self.X[r] = v; self.wx.add(r)

    def getx(self, r, ins):
        if r not in self.X:
            self.viol.append('reads %s: %s' % (r, ins)); self.X[r] = L(('bad', r))
        return self.X[r]

    def vlist(self, txt, ins, arr='4s'):
        regs = []
        for tok in txt.split(','):
            m = re.fullmatch(r'\s*v(\d+)\.(\w+)\s*', tok)
            if not m or m.group(2) != arr:
                self.viol.append('register list element %r is not v<n>.%s: %s' % (tok.strip(), arr, ins)); return None
            regs.append(int(m.group(1)))
        for j in range(1, len(regs)):   # [A64 ld1_advsimd_mult.txt:122] "Rt plus j modulo 32"
            if regs[j] != (regs[0] + j) % 32:
                self.viol.append('register list not consecutive mod 32: %s' % ins); return None
        return regs

    def step(self, t):
        m = re.match(r'^(\w+(?:\.\w+)?) ?(.*)$', t)
        mn, rest = m.group(1), m.group(2)
        if mn in self.FPOPS:
            m = re.match(r'^v(\d+)\.(\w+), ?v(\d+)\.(\w+), ?v(\d+)\.(\w+)$', rest)
            if not m or not (m.group(2) == m.group(4) == m.group(6) == '4s'):
                self.viol.append('FP operation not on .4s vectors: ' + t); return
            d, n, mm = int(m.group(1)), int(m.group(3)), int(m.group(5))
            # [A64 fadd_advsimd.txt:87] etc.: element1 = Elem[operand1 = V[n], e], element2 = Elem[V[m], e]
            self.setv(d, [mk(mn, self.V[n][e], self.V[mm][e]) for e in range(4)], t); return
        if mn == 'mov' and rest.startswith('v'):
            m = re.match(r'^v(\d+)\.16b, ?v(\d+)\.16b$', rest)
            if not m:
                self.viol.append('vector mov form: ' + t); return
            self.setv(int(m.group(1)), list(self.V[int(m.group(2))]), t); return
        if mn in ('ld1', 'st1', 'st2'):
            m = re.match(r'^\{([^}]*)\}, ?\[(x\d+)\](?:, ?#(\d+))?$', rest)
            if not m:
                self.viol.append('addressing form: ' + t); return
            regs = self.vlist(m.group(1), t)
            if regs is None:
                return
            a = self.getx(m.group(2), t)
            nb = 16 * len(regs)
            if m.group(3) is not None and int(m.group(3)) != nb:
                self.viol.append('post-index immediate != transfer size: ' + t)
            if mn == 'st2' and len(regs) != 2:
                self.viol.append('st2 list length: ' + t); return
            # [A64 ld1_advsimd_mult.txt:175] / [A64 st2_advsimd_mult.txt:104]: for r < rpt, for e < elements,
            # tt = (t + r) MOD 32, for s < selem: Mem[addr + offs] <-> Elem[V[tt], e]; offs += 4; tt += 1
            if mn == 'ld1':
                for r in regs:
                    lanes = []
                    for e in range(4):
                        lanes.append(self.load(a)); a = lc(a, 4)
                    self.setv(r, lanes, t)
            elif mn == 'st1':
                for r in regs:
                    for e in range(4):
                        self.store(a, self.V[r][e]); a = lc(a, 4)
            else:
                for e in range(4):
                    for r in regs:
                        self.store(a, self.V[r][e]); a = lc(a, 4)
            if m.group(3) is not None:
                self.setx(m.group(2), lc(self.X[m.group(2)], int(m.group(3))), t)
            return
        if mn in ('ldp', 'stp', 'ldr', 'str') and re.match(r'^q\d+', rest):
            m = re.match(r'^q(\d+)(?:, ?q(\d+))?, ?\[(x\d+)(?:, ?#(-?\d+))?\](!?)(?:, ?#(-?\d+))?$', rest)
            if not m or (mn in ('ldp', 'stp')) != (m.group(2) is not None):
                self.viol.append('addressing form: ' + t); return
            regs = [int(m.group(1))] + ([int(m.group(2))] if m.group(2) else [])
            base = m.group(3); off = int(m.group(4) or 0)
            a = lc(self.getx(base, t), off if not m.group(6) else 0)
            if m.group(6) and m.group(4):
                self.viol.append('addressing form: ' + t); return
            # [A64 ldp_fpsimd.txt:139]: data1 = Mem[address], data2 = Mem[address + dbytes]
            for r in regs:
                if mn.startswith('ld'):
                    lanes = []
                    for e in range(4):
                        lanes.append(self.load(a)); a = lc(a, 4)
                    self.setv(r, lanes, t)
                else:
                    for e in range(4):
                        self.store(a, self.V[r][e]); a = lc(a, 4)
            if m.group(5):
                self.setx(base, lc(self.X[base], off), t)
            if m.group(6):
                self.setx(base, lc(self.X[base], int(m.group(6))), t)
            return
        if mn == 'add':
            m = re.match(r'^(x\d+), ?(x\d+), ?#(\d+)$', rest)
            if m:   # [A64 add_addsub_imm.txt:72]
                self.setx(m.group(1), lc(self.getx(m.group(2), t), int(m.group(3))), t); return
            m = re.match(r'^(x\d+), ?(x\d+), ?(x\d+)(?:, ?lsl ?#(\d+))?$', rest)
            if m:   # [A64 add_addsub_shift.txt:77]
                sh = int(m.group(4) or 0)
                self.setx(m.group(1), ladd(self.getx(m.group(2), t), lmul(self.getx(m.group(3), t), 1 << sh)), t); return
        if mn == 'mov':
            m = re.match(r'^(x\d+), ?(x\d+)$', rest)
            if m:   # [A64 mov_orr_log_shift.txt:68]
                self.setx(m.group(1), self.getx(m.group(2), t), t); return
        if mn == 'subs':
            m = re.match(r'^(x\d+), ?(x\d+), ?#(\d+)$', rest)
            if m:   # [A64 subs_addsub_imm.txt:72] AddWithCarry(op1, NOT(imm), 1); Z = (result == 0)
                v = lc(self.getx(m.group(2), t), -int(m.group(3))); self.setx(m.group(1), v, t); self.flags = v; return
        if t == 'nop':
            return
        self.viol.append('instruction outside the checker vocabulary: ' + t)

    def run(self, prog, iters, start=0, stop_at_branch=False):
        taken, i, guard = {}, start, 0
        while i < len(prog):
            guard += 1
            if guard > 100000:
                self.viol.append('A64 walk does not terminate'); return 'loop'
            p = prog[i]
            if p[0] == 'label':
                i += 1; continue
            t = p[1]
            m = re.match(r'^b\.(\w+) (\d+)([bf])$', t)
            if m:
                if m.group(1) != 'ne':
                    self.viol.append('branch condition other than ne: ' + t)
                self.conds.append((m.group(1), self.flags))
                if stop_at_branch:
                    return 'branch'
                if m.group(3) != 'b':
                    self.viol.append('forward branch: ' + t); i += 1; continue
                tgt = max(j for j in range(i) if prog[j] == ('label', m.group(2)))
                if taken.get(i, 0) < iters - 1:
                    taken[i] = taken.get(i, 0) + 1; i = tgt; continue
                i += 1; continue
            if t == 'ret':
                return 'ret'
            if re.match(r'^(b|bl|blr|br|cbz|cbnz|tbz|tbnz)\b', t):
                self.viol.append('control flow outside the checker vocabulary: ' + t); i += 1; continue
            self.step(t); i += 1
        self.viol.append('A64 walk fell off the end (no ret)')
        return 'end'


def image_fn(name):
    return (lambda q: q if q < 8 else q + 8) if name == 'dp5' else (lambda q: q)


def compare(tag, A, B, img, findings, gprs):
    fs = []
    fs += ['%s: %s' % (tag, v) for v in dict.fromkeys(B.viol)]
    if len(A.trace) != len(B.trace):
        fs.append('%s: memory trace length A32 %d vs A64 %d words' % (tag, len(A.trace), len(B.trace)))
    for k, (x, y) in enumerate(zip(A.trace, B.trace)):
        if x != y:
            if x[:2] == y[:2]:
                fs.append('%s: memory event #%d (%s %s): stored value differs: A32 %s vs A64 %s' % (
                    tag, k, x[0], lshow(x[1]), show(x[2]), show(y[2])))
            else:
                fs.append('%s: memory event #%d differs: A32 %s %s vs A64 %s %s' % (
                    tag, k, x[0], lshow(x[1]), y[0], lshow(y[1])))
            break
    if A.conds != B.conds:
        fs.append('%s: branch conditions differ: A32 %s vs A64 %s' % (
            tag, [(c, lshow(f)) for c, f in A.conds], [(c, lshow(f)) for c, f in B.conds]))
    for q in range(16):
        if A.Q[q] != B.V[img(q)]:
            fs.append('%s: final q%d != v%d' % (tag, q, img(q))); break
    exp = {gprs[r] for r in A.wr if r in gprs}
    if exp != B.wx:
        fs.append('%s: written GPRs differ: A32 %s -> expected %s, A64 %s' % (
            tag, sorted(A.wr), sorted(exp), sorted(B.wx)))
    for r in A.wr:
        x = gprs.get(r)
        if x and x in B.X and A.R[r] != B.X[x]:
            fs.append('%s: final %s (%s) != A32 %s (%s)' % (tag, x, lshow(B.X[x]), r, lshow(A.R[r])))
    findings += fs


def check(src_path, asm_path, prefix='neon_static', image='dp5', kernels=('x4', 'x8', 'x8_t'), include_dir=None,
          cpp='gcc'):
    src = open(src_path).read().split('\n')
    img = image_fn(image)
    gprs = {'r%d' % i: 'x%d' % i for i in range(13)}
    findings = form_findings(asm_path, ['%s_%s_%s' % (prefix, k, d) for k in kernels for d in 'fi'])
    try:
        head, text = preprocess(asm_path, include_dir or TREE_SRC, cpp)
    except ValueError as ex:
        return findings + [str(ex)]
    findings += text_findings(head, text)
    for k in kernels:
        for fw in (1, 0):
            name = '%s_%s_%s' % (prefix, k, 'f' if fw else 'i')
            try:
                prog64 = a64_function(text, name, asm_path)
            except ValueError as ex:
                findings.append(str(ex)); continue
            prog32 = a32_program(src, k, fw)
            loops = any(p[0] == 'label' for p in prog32)
            # whole-function walks
            for it in ((1, 2, 3) if loops else (1,)):
                q0 = [[mk('q', q, e) for e in range(4)] for q in range(16)]
                v0 = [[mk('vj', r, e) for e in range(4)] for r in range(32)]
                for q in range(16):
                    v0[img(q)] = list(q0[q])
                r0 = {r: L(('J32', r)) for r in list(gprs) + ['lr', 'sp']}
                x0 = {x: L(('J64', x)) for x in ['x%d' % i for i in range(31)]}
                for i, s in enumerate(('a0', 'a1', 'a2')):
                    r0['r%d' % i] = L(s); x0['x%d' % i] = L(s)
                A, B = A32Sim(q0, r0), A64Sim(v0, x0)
                try:
                    e32 = A.run(prog32, it)
                except ValueError as ex:
                    findings.append('%s: A32 front end: %s' % (name, ex)); continue
                B.run(prog64, it)
                compare('%s (loop x%d)' % (name, it) if loops else name, A, B, img, findings, gprs)
                for r in range(32):
                    if r not in [img(q) for q in range(16)] and B.V[r] != v0[r] and not (24 <= r <= 31):
                        findings.append('%s: v%d (outside the image) changed' % (name, r))
            if loops:   # induction step: one loop body from a fully symbolic loop-head state
                h32 = next(j for j, p in enumerate(prog32) if p[0] == 'label')
                h64 = [j for j, p in enumerate(prog64) if p[0] == 'label']
                if len(h64) != 1:
                    findings.append('%s: expected exactly one loop label, found %d' % (name, len(h64))); continue
                q0 = [[mk('Q', q, e) for e in range(4)] for q in range(16)]
                v0 = [[mk('VJ', r, e) for e in range(4)] for r in range(32)]
                for q in range(16):
                    v0[img(q)] = list(q0[q])
                r0 = {r: L(('R', r)) for r in gprs}
                x0 = {gprs[r]: L(('R', r)) for r in gprs}
                A, B = A32Sim(q0, r0), A64Sim(v0, x0)
                A.run(prog32, 1, start=h32 + 1, stop_at_branch=True)
                B.run(prog64, 1, start=h64[0] + 1, stop_at_branch=True)
                compare('%s (induction step)' % name, A, B, img, findings, gprs)
    return findings


def report(f, path, prefix, kernels=('x4', 'x8', 'x8_t')):
    if not f:
        print('check-asm %s %s_{%s}_{f,i}: EQUIVALENT (memory trace word by word incl. spills and ST2 order, '
              'branch conditions, final Q image and GPRs; loop x1/x2/x3 + induction step; no write to v8-v15/x18-x30/SP; '
              'closed vocabulary, .4s only; neon64_asm.h form)' % (os.path.basename(path), prefix, ','.join(kernels)))
    else:
        print('check-asm %s %s: %d finding(s)' % (os.path.basename(path), prefix, len(f)))
        for x in f[:14]:
            print('   ' + x)


# ------------------------------------------------------------------ final-state mode
# The regions of the preconditions. x4(data, ws): data + [0,128), ws + [0,32) bytes. x8/x8_t(data, n, ws): iteration j
# (0 <= j < n/32) touches the 32-byte chunk data + k*n + 32*j + [0,32) of each row k = 0..7 and the 96-byte chunk
# ws + 96*j + [0,96); over all iterations data + [0,8n) and ws + [0,3n).
FS_ARGS = {'x4': ('data', 'ws'), 'x8': ('data', 'n', 'ws'), 'x8_t': ('data', 'n', 'ws')}
FS_ROWS, FS_CHUNK, FS_WS_CHUNK, FS_X4_DATA, FS_X4_WS = 8, 32, 96, 128, 32
FS_PRE = ('x4: ws[0,32) disjoint from data[0,128); x8, x8_t: n >= 32 and n = 0 mod 32, the eight rows data + k*n + [0,n) '
          '(k = 0..7) pairwise disjoint, ws[0,3n) disjoint from data[0,8n)')
FS_ORDER = {'data': 0, 'ws': 1, 'n': 2, 'j': 3}
FS_ENTRY = ('q32', 'v64', 'QH', 'VH')      # leaves for the contents of vector registers at entry or at the loop head
FS_WANT = {'plain': 'A32', 'fused': 'the fused form of A32'}      # what the A64 values are compared with


def ashow(a):
    """a linear expression as text: data + 3*n + 32*j + 4"""
    parts = []
    for s, k in sorted(a[0], key=lambda sk: (FS_ORDER.get(sk[0], 9), repr(sk[0]))):
        nm = s if isinstance(s, str) else '%s(%s)' % (s[0], s[1])
        parts.append(('-' if k < 0 else '+', nm if abs(k) == 1 else '%d*%s' % (abs(k), nm)))
    if a[1] or not parts:
        parts.append(('-' if a[1] < 0 else '+', str(abs(a[1]))))
    return ('-' if parts[0][0] == '-' else '') + parts[0][1] + ''.join(' %s %s' % p for p in parts[1:])


def fshow(i, depth=3):
    n = _NODES[i]
    if n[0] in ARITH:
        return '%s(%s)' % (n[0], ', '.join(fshow(x, depth - 1) for x in n[1:])) if depth > 0 else n[0] + '(...)'
    if n[0] in ('m', 'undecided'):
        return 'M[%s]' % ashow(n[1])
    if n[0] in FS_ENTRY:
        return '%s%d.%d(%s)' % ('q' if n[0] in ('q32', 'QH') else 'v', n[1], n[2],
                                'entry' if n[0] in ('q32', 'v64') else 'loop head')
    return repr(n)


def fs_first_diff(a, b):
    """the outermost pair of differing subexpressions: descends while the operation is the same and exactly one
    operand differs"""
    while True:
        na, nb = _NODES[a], _NODES[b]
        d = [(x, y) for x, y in zip(na[1:], nb[1:]) if x != y]
        if na[0] != nb[0] or na[0] not in ARITH or len(d) != 1:
            return a, b
        a, b = d[0]


def fs_carried(i):
    """the first leaf (depth first, left to right) of expression i that is the entry or loop-head content of a vector
    register, or None"""
    seen, stack = set(), [i]
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        n = _NODES[k]
        if n[0] in FS_ENTRY:
            return n
        if n[0] in ARITH:
            stack += reversed(n[1:])
    return None


def fs_cls_x4(a):
    s, c = dict(a[0]), a[1]
    if c % 4 == 0 and s == {'data': 1} and 0 <= c <= FS_X4_DATA - 4:
        return 'data'
    if c % 4 == 0 and s == {'ws': 1} and 0 <= c <= FS_X4_WS - 4:
        return 'ws'
    return None


def fs_cls_x8(n):
    def cls(a):
        s, c = dict(a[0]), a[1]
        if c % 4 == 0 and s == {'data': 1} and 0 <= c <= FS_ROWS * n - 4:
            return 'data'
        if c % 4 == 0 and s == {'ws': 1} and 0 <= c <= FS_WS_CHUNK // FS_CHUNK * n - 4:
            return 'ws'
        return None
    return cls


def fs_cls_iter(a):
    """iteration j of x8/x8_t (n, j symbolic): data + k*n + 32*j + c, 0 <= k < 8, 0 <= c < 32, is the word 32*j + c of
    row k, inside [0, n) because j <= n/32 - 1; ws + 96*j + c, 0 <= c < 96, lies inside ws[0,3n). Equal words <=>
    equal (k, c), and the chunks of different iterations are disjoint."""
    s, c = dict(a[0]), a[1]
    if c % 4:
        return None
    if (set(s) <= {'data', 'n', 'j'} and s.get('data') == 1 and s.get('j') == FS_CHUNK
            and 0 <= s.get('n', 0) < FS_ROWS and 0 <= c <= FS_CHUNK - 4):
        return 'data'
    if set(s) <= {'ws', 'j'} and s.get('ws') == 1 and s.get('j') == FS_WS_CHUNK and 0 <= c <= FS_WS_CHUNK - 4:
        return 'ws'
    return None


class FSMem:
    """word-granular memory of one walk. cls(address) -> 'data', 'ws' or None (outside the regions); cls None: no
    access allowed (the entry and exit segments of a loop kernel); cls 'any': accepted unchecked (the walk that only
    derives the GPR step). smap: address -> final symbolic content of each written word, in the order of first write."""
    def __init__(self, side, cls, where):
        self.side, self.cls, self.where = side, cls, where
        self.smap, self.notes = {}, {}

    def note(self, msg, a):
        """one finding per kind of bad access: the count and the first address"""
        if msg in self.notes:
            self.notes[msg][0] += 1
        else:
            self.notes[msg] = [1, a]

    @property
    def findings(self):
        return ['%s: %d %s; first %s' % (self.side, c, m, ashow(a)) for m, (c, a) in self.notes.items()]

    def load(self, a):
        if self.cls == 'any':
            return mk('m', a)
        if self.cls is None:
            self.note('load(s) %s' % self.where, a)
            return mk('undecided', a)
        if self.cls(a) is None:
            self.note('load(s) outside %s: aliasing cannot be decided' % self.where, a)
            return mk('undecided', a)
        return self.smap[a] if a in self.smap else mk('m', a)

    def store(self, a, v):
        if self.cls == 'any':
            return
        if self.cls is None:
            self.note('store(s) %s' % self.where, a)
            return
        r = self.cls(a)
        if r == 'ws' or (r is None and self.cls is not fs_cls_iter):
            self.note('write(s) outside the output rows (%s, %s)' % ('into ws' if r else 'outside the regions',
                                                                     self.where), a)
            return
        if r is None:
            self.note('store(s) outside %s: aliasing cannot be decided' % self.where, a)
            return
        self.smap[a] = v


class FS32(A32Sim):
    def __init__(self, entry_q, entry_r, mem):
        A32Sim.__init__(self, entry_q, entry_r)
        self.mem = mem

    def load(self, addr):
        return self.mem.load(addr)

    def store(self, addr, v):
        self.mem.store(addr, v)


class FS64(A64Sim):
    def __init__(self, entry_v, entry_x, mem):
        A64Sim.__init__(self, entry_v, entry_x)
        self.mem = mem

    def load(self, addr):
        return self.mem.load(addr)

    def store(self, addr, v):
        self.mem.store(addr, v)

    def getx(self, r, ins):
        if r == 'x18':
            self.viol.append('reads x18 (reserved for the platform): ' + ins)
        return A64Sim.getx(self, r, ins)


class FS64Fused(FS64):
    """the A64 side of the fused form: FMLA and FMLS of .4s vectors are operations of their own, of three operands"""
    def __init__(self, entry_v, entry_x, mem):
        FS64.__init__(self, entry_v, entry_x, mem)
        self.fused = {}                          # every fused value of the walk: its instruction

    def step(self, t):
        m = re.fullmatch(r'(fmla|fmls) v(\d+)\.4s, ?v(\d+)\.4s, ?v(\d+)\.4s', t)
        if not m:
            return FS64.step(self, t)
        # [A64 fmla_advsimd_vec.txt:87, fmls_advsimd_vec.txt:87] FPMulAdd(Elem[V[d], e], +-Elem[V[n], e], Elem[V[m], e]),
        # one rounding: a node with the accumulator first, never a sum of an fmul
        d, n, mm = (int(x) for x in m.groups()[1:])
        lanes = [mk(m.group(1), self.V[d][e], self.V[n][e], self.V[mm][e]) for e in range(4)]
        self.fused.update((v, t) for v in lanes)
        self.setv(d, lanes, t)


# The fused form. z = data, w = twiddle; the product with the real part of the data is rounded, that with the imaginary
# part is fused. A sum of two A32 products, each written as (part of z, part of w), is one of:
#   re(z*w)       = zr*wr - zi*wi   -> fmls(fmul(zr, wr), zi, wi)
#   im(z*w)       = zi*wr + zr*wi   -> fmla(fmul(zr, wi), zi, wr)       (its operands and those of the next in any order)
#   re(z*conj w)  = zr*wr + zi*wi   -> fmla(fmul(zr, wr), zi, wi)
#   im(z*conj w)  = zi*wr - zr*wi   -> fmls(fmul(zr, wi), zi, wr) = the A32 value negated: its readers x + v and x - v
#                                      become x - t and x + t
FUSE_RULE = {('fsub', ('re', 're'), ('im', 'im')): ('fmls', False),
             ('fadd', ('im', 're'), ('re', 'im')): ('fmla', False), ('fadd', ('re', 'im'), ('im', 're')): ('fmla', False),
             ('fadd', ('re', 're'), ('im', 'im')): ('fmla', False), ('fadd', ('im', 'im'), ('re', 're')): ('fmla', False),
             ('fsub', ('im', 're'), ('re', 'im')): ('fmls', True)}
FS_SPLIT, FS_HALF = 32, 16      # blocked split: 16 bytes of real parts, then the 16 bytes of their imaginary parts


class FusedForm:
    """the expressions that the fused form must compute, derived from those of the A32 side by FUSE_RULE. The parts of data
    and twiddle are read off the address that the A32 side loaded the word from: byte 32*i + c of data or ws holds a real
    part for c < 16, an imaginary part otherwise (32 divides n, and every loop-head pointer moves by multiples of 32)."""
    def __init__(self):
        self.memo, self.fused, self.bad = {}, {}, {}

    def note(self, msg, i):
        self.bad.setdefault(msg, i)
        return False, i

    @property
    def findings(self):
        return ['the A32 value %s: %s' % (fshow(i, 2), msg) for msg, i in self.bad.items()]

    @staticmethod
    def word(i):
        """(region, part, address) of a loaded word, or None"""
        n = _NODES[i]
        if n[0] != 'm':
            return None
        s = dict(n[1][0])
        if ('data' in s) == ('ws' in s) or any(k % FS_SPLIT for r, k in s.items() if r == 'j'):
            return None
        return 'z' if 'data' in s else 'w', 'im' if n[1][1] % FS_SPLIT >= FS_HALF else 're', n[1]

    def product(self, i):
        """(part of z, part of w, address of z, address of w) of the product of a data word and a twiddle, or None"""
        n = _NODES[i]
        w = {x[0]: x for x in map(self.word, n[1:]) if x} if n[0] == 'fmul' else {}
        return (w['z'][1], w['w'][1], w['z'][2], w['w'][2]) if len(w) == 2 else None

    def value(self, i):
        """(negated, expression): the fused form of the A32 value i, or of its negation"""
        if i not in self.memo:
            self.memo[i] = self.derive(i)
        return self.memo[i]

    def derive(self, i):
        n = _NODES[i]
        if n[0] not in ARITH:
            return False, i
        if n[0] == 'fmul':
            return self.note('a product outside a sum of two twiddle products', i)
        p = [self.product(x) for x in n[1:]]
        if any(p):
            rule = FUSE_RULE.get((n[0], p[0][:2], p[1][:2])) if all(p) else None
            if rule is None:
                return self.note('not a component of z*w or z*conj w', i)
            r, m = (0, 1) if p[0][0] == 're' else (1, 0)                       # the operand with zr, the one with zi
            wr, wi = (r, m) if p[r][1] == 're' else (m, r)
            if p[m][2] != lc(p[r][2], FS_HALF) or p[wi][3] != lc(p[wr][3], FS_HALF):
                return self.note('the parts of different data or twiddles', i)
            v = mk(rule[0], n[1 + r], *_NODES[n[1 + m]][1:])
            self.fused[v] = i
            return rule[1], v
        (na, a), (nb, b) = self.value(n[1]), self.value(n[2])
        if na:
            return self.note('the first operand is negated in the fused form', i)
        return False, mk({'fadd': 'fsub', 'fsub': 'fadd'}[n[0]] if nb else n[0], a, b)


def fs_expect(tag, m32, B, out):
    """the store map of the A32 side in the fused form; and every fused operation of the A64 walk must be one of it"""
    form = FusedForm()
    for a, v in m32.smap.items():
        neg, m32.smap[a] = form.value(v)
        if neg:
            form.note('negated in the fused form, but stored', v)
    out += ['%s: %s' % (tag, x) for x in form.findings]
    extra = [t for v, t in B.fused.items() if v not in form.fused]
    if extra:
        out.append('%s: %d fused value(s) that the fused form does not have (operand order included), first: %s' % (
            tag, len(extra), extra[0]))
    return len(form.fused)


def fs_walk(sim, prog, arch, start, until, out):
    """walks prog from index start: until 'head' stops at the first label, 'branch' at the first conditional branch
    (not taken; the flags stay in sim.flags), 'ret' runs to the return and decides each b.ne / bne by the flags, which
    must then be a constant (ne: taken iff the result of the flag setter is not 0 [A64 subs_addsub_imm.txt:72]).
    Returns (event, index), event 'head', 'branch', 'ret' or 'stuck' (with a finding in out)."""
    i, steps = start, 0
    while i < len(prog):
        steps += 1
        if steps > 100000:
            out.append('A%d walk does not terminate' % arch)
            return 'stuck', i
        p = prog[i]
        if p[0] == 'label':
            if until == 'head':
                return 'head', i
            i += 1; continue
        t, lab = p[1], None
        if arch == 32:
            if t == 'bx lr' or re.match(r'^pop \{.*pc\}$', t):
                return 'ret', i
            m = re.match(r'^bne (\d+)b$', t)
            lab = m.group(1) if m else None
        else:
            if t == 'ret':
                return 'ret', i
            m = re.match(r'^b\.(\w+) (\d+)([bf])$', t)
            if m:
                if m.group(1) != 'ne' or m.group(3) != 'b':
                    out.append('A64 branch other than b.ne to a backward label: ' + t)
                    return 'stuck', i
                lab = m.group(2)
            elif re.match(r'^(b|bl|blr|br|cbz|cbnz|tbz|tbnz|ret)\b', t):
                out.append('A64 control flow outside the checker vocabulary: ' + t)
                return 'stuck', i
        if lab is not None:
            if until == 'branch':
                return 'branch', i
            f = sim.flags
            if f is None or f[0]:
                out.append('A%d %s: the branch condition (%s) is not decidable' % (
                    arch, t, 'no flag setter' if f is None else ashow(f)))
                return 'stuck', i
            if f[1] != 0:
                tg = [k for k in range(i) if prog[k] == ('label', lab)]
                if not tg:
                    out.append('A%d %s: no backward label %s' % (arch, t, lab))
                    return 'stuck', i
                i = tg[-1]; continue
            i += 1; continue
        sim.step(t); i += 1
    out.append('A%d walk fell off the end (no return)' % arch)
    return 'end', i


def fs_entry(kernel, argv):
    """entry states: A32 Q / R and A64 V / X; arguments in r0-r2 / x0-x2, every other register its own leaf"""
    q0 = [[mk('q32', q, e) for e in range(4)] for q in range(16)]
    v0 = [[mk('v64', r, e) for e in range(4)] for r in range(32)]
    r0 = {r: L(('entry', r)) for r in ['r%d' % i for i in range(13)] + ['lr', 'sp']}
    x0 = {x: L(('entry', x)) for x in ['x%d' % i for i in range(31)]}
    for i, s in enumerate(FS_ARGS[kernel]):
        r0['r%d' % i] = argv[s]; x0['x%d' % i] = argv[s]
    return q0, r0, v0, x0


def fs_side_findings(tag, sims, walk_out):
    fs = []
    for s in sims:
        fs += s.mem.findings
        fs += getattr(s, 'viol', [])
    return ['%s: %s' % (tag, v) for v in dict.fromkeys(fs + walk_out)]


def fs_compare(tag, m32, m64, out, want='A32'):
    """the store maps of the two sides: the same written words, each with the same final expression. want: what the
    findings call the expression of the A32 side"""
    s32, s64 = m32.smap, m64.smap
    lost = [a for a in s32 if a not in s64]
    extra = [a for a in s64 if a not in s32]
    diff = [a for a in s32 if a in s64 and s32[a] != s64[a]]
    if lost:
        out.append('%s: %d output word(s) written by the A32 source are not written by the A64 code, first %s' % (
            tag, len(lost), ashow(lost[0])))
    if extra:
        out.append('%s: %d word(s) written by the A64 code only, first %s' % (tag, len(extra), ashow(extra[0])))
    if diff:
        a = diff[0]
        c = fs_carried(s64[a])
        d32, d64 = fs_first_diff(s32[a], s64[a])
        out.append('%s: %d output word(s) end with a different value; first %s: %s %s vs A64 %s; they differ in '
                   '%s %s vs A64 %s%s' % (
                       tag, len(diff), ashow(a), want, fshow(s32[a], 2), fshow(s64[a], 2), want, fshow(d32, 2),
                       fshow(d64, 2), '' if c is None else ' (the A64 value depends on %s)' % fshow(mk(*c))))


def fs_abi(tag, B, x0, v0, out):
    """the final ABI state of the A64 side at ret: x19-x30 (x29 FP, x30 LR) unchanged, the low halves of v8-v15
    unchanged; SP cannot change (no instruction of the vocabulary names it) and x18 is refused by the front end"""
    for r in range(19, 31):
        if B.X.get('x%d' % r) != x0['x%d' % r]:
            out.append('%s: x%d is not preserved' % (tag, r))
    for r in range(8, 16):
        if B.V[r][:2] != v0[r][:2]:
            out.append('%s: the low half of v%d is not preserved' % (tag, r))


def fs_induction(kernel, name, prog32, prog64, out, form='plain'):
    """the loop of x8/x8_t for every n: loop-head GPR state H(j) = H(0) + j*step proven by induction on each side,
    one iteration at symbolic j compared word by word, the exit conditions compared and decided; returns a detail
    line (the A64 loop-head state) or None"""
    A64 = FS64Fused if form == 'fused' else FS64
    heads = [[i for i, p in enumerate(prog) if p[0] == 'label'] for prog in (prog32, prog64)]
    if len(heads[0]) != 1 or len(heads[1]) != 1:
        out.append('%s: expected exactly one loop label (A32 %d, A64 %d)' % (name, len(heads[0]), len(heads[1])))
        return None
    argv = {s: L(s) for s in ('data', 'n', 'ws')}
    want_f = ladd(L('n'), ((('j', -FS_CHUNK),), -FS_CHUNK))      # n - 32*(j+1)
    res, tag = {}, '%s (induction)' % name
    for arch, prog, h in ((32, prog32, heads[0][0]), (64, prog64, heads[1][0])):
        side = 'A%d' % arch
        q0, r0, v0, x0 = fs_entry(kernel, argv)
        # fresh vector registers at the loop head (v8-v15 keep their entry contents: the front end refuses writes)
        fresh = [[mk('QH' if arch == 32 else 'VH', r, e) for e in range(4)] for r in range(16 if arch == 32 else 32)]
        if arch == 64:
            fresh[8:16] = v0[8:16]
        sims, mems, wo, msgs = [], [], [], []

        def sim(regs, vec, mem):
            s = FS32(vec, regs, mem) if arch == 32 else A64(vec, regs, mem)
            sims.append(s); mems.append(mem)
            return s

        def gprs(s):
            return s.R if arch == 32 else s.X

        def flush():
            fs = [m for mem in mems for m in mem.findings] + ['%s: %s' % (side, v) for s in sims
                                                              for v in getattr(s, 'viol', [])]
            out.extend('%s: %s' % (tag, m) for m in dict.fromkeys(fs + wo + ['%s: %s' % (side, m) for m in msgs]))

        try:
            # the entry segment: H(0)
            S0 = sim(r0 if arch == 32 else x0, q0 if arch == 32 else v0,
                     FSMem(side, None, 'before the loop (the induction step covers loop bodies only)'))
            ev, _ = fs_walk(S0, prog, arch, 0, 'head', wo)
            if ev != 'head':
                msgs.append('the entry walk ends with %s, not at the loop head' % ev); flush(); return None
            H0 = dict(gprs(S0))
            # the GPR step: one body walk from H(0), memory unchecked
            S1 = sim(dict(H0), fresh, FSMem(side, 'any', ''))
            ev, b = fs_walk(S1, prog, arch, h + 1, 'branch', wo)
            if ev != 'branch':
                msgs.append('the loop body ends with %s, not at the branch' % ev); flush(); return None
            step, bad = {}, []
            for r in H0:
                d = ladd(gprs(S1)[r], lmul(H0[r], -1))
                if d[0]:
                    bad.append('%s (%s per iteration)' % (r, ashow(d)))
                step[r] = d[1]
            if bad:
                msgs.append('loop-head GPRs not affine in the iteration count: ' + ', '.join(bad)); flush(); return None
            # iteration j from H(j) = H(0) + j*step; after it the invariant must give H(j+1)
            Hj = {r: ladd(H0[r], ((('j', step[r]),), 0)) if step[r] else H0[r] for r in H0}
            body = FSMem(side, fs_cls_iter, 'the chunks of iteration j')
            S = sim(dict(Hj), fresh, body)
            ev, b = fs_walk(S, prog, arch, h + 1, 'branch', wo)
            if ev != 'branch':
                msgs.append('the loop body ends with %s, not at the branch' % ev); flush(); return None
            msgs += ['the loop-head invariant fails for %s: %s after one iteration, %s expected' % (
                r, ashow(gprs(S)[r]), ashow(lc(Hj[r], step[r]))) for r in H0 if gprs(S)[r] != lc(Hj[r], step[r])]
            f = S.flags
            # the exit segment, from the state after iteration j
            S.mem = FSMem(side, None, 'after the loop (the induction step covers loop bodies only)')
            mems.append(S.mem)
            ev, _ = fs_walk(S, prog, arch, b + 1, 'ret', wo)
        except ValueError as ex:
            wo.append('A32 front end: %s' % ex); flush(); return None
        if ev != 'ret':
            msgs.append('the exit walk ends with %s, not at the return' % ev)
        flush()
        if arch == 64 and ev == 'ret':
            fs_abi(tag, S, x0, v0, out)
        res[arch] = (Hj, step, f, body, S)
    f32, f64 = res[32][2], res[64][2]
    if f32 != want_f:
        out.append('%s: the A32 exit condition is %s, not n - 32*(j+1): the trip count cannot be decided' % (
            name, 'unset' if f32 is None else ashow(f32)))
    if f64 != f32:
        out.append('%s: the exit conditions differ: A32 %s vs A64 %s' % (
            name, 'unset' if f32 is None else ashow(f32), 'unset' if f64 is None else ashow(f64)))
    tag, nf = '%s (iteration j)' % name, 0
    if form == 'fused':
        nf = fs_expect(tag, res[32][3], res[64][4], out)
    fs_compare(tag, res[32][3], res[64][3], out, FS_WANT[form])
    Hj, step, body = res[64][0], res[64][1], res[64][3]
    if not res[32][3].smap:
        out.append('%s: the A32 loop body writes no word: nothing to compare' % name)
    moving = sorted((r for r in Hj if step[r]), key=lambda r: int(r[1:]))
    return '%s: A64 loop head j: %s; exit when n - 32*(j+1) = 0; iteration j writes %d words in rows %s%s' % (
        name, ', '.join('%s = %s' % (r, ashow(Hj[r])) for r in moving), len(body.smap),
        ','.join(str(k) for k in sorted({dict(a[0]).get('n', 0) for a in body.smap})),
        '; %d fused values' % nf if form == 'fused' else '')


def check_final(src_path, asm_path, prefix='neon_static', kernels=('x4', 'x8', 'x8_t'), include_dir=None, cpp='gcc',
                form='plain'):
    """the final-state mode: (findings, detail lines)"""
    A64 = FS64Fused if form == 'fused' else FS64
    src = open(src_path).read().split('\n')
    findings, details = form_findings(asm_path, ['%s_%s_%s' % (prefix, k, d) for k in kernels for d in 'fi']), []
    try:
        head, text = preprocess(asm_path, include_dir or TREE_SRC, cpp)
    except ValueError as ex:
        return findings + [str(ex)], details
    findings += text_findings(head, text)
    for k in kernels:
        for fw in (1, 0):
            name = '%s_%s_%s' % (prefix, k, 'f' if fw else 'i')
            try:
                prog64 = a64_function(text, name, asm_path)
            except ValueError as ex:
                findings.append(str(ex)); continue
            prog32 = a32_program(src, k, fw)
            loops = any(p[0] == 'label' for p in prog32)
            words, nf = [], 0
            for J in ((1, 2, 3) if loops else (0,)):
                n = FS_CHUNK * J
                argv = {'data': L('data'), 'ws': L('ws'), 'n': L(None, n)}
                cls = fs_cls_x8(n) if loops else fs_cls_x4
                where = ('data[0,%d) and ws[0,%d) at n = %d' % (FS_ROWS * n, FS_WS_CHUNK // FS_CHUNK * n, n) if loops
                         else 'data[0,%d) and ws[0,%d)' % (FS_X4_DATA, FS_X4_WS))
                tag = '%s (n = %d)' % (name, n) if loops else name
                q0, r0, v0, x0 = fs_entry(k, argv)
                A = FS32(q0, r0, FSMem('A32', cls, where))
                B = A64(v0, x0, FSMem('A64', cls, where))
                wo = []
                try:
                    e32, _ = fs_walk(A, prog32, 32, 0, 'ret', wo)
                except ValueError as ex:
                    findings.append('%s: A32 front end: %s' % (tag, ex)); continue
                e64, _ = fs_walk(B, prog64, 64, 0, 'ret', wo)
                findings += fs_side_findings(tag, (A, B), wo)
                if e64 == 'ret':
                    fs_abi(tag, B, x0, v0, findings)
                if form == 'fused':
                    nf = fs_expect(tag, A.mem, B, findings)
                fs_compare(tag, A.mem, B.mem, findings, FS_WANT[form])
                words.append(len(A.mem.smap))
            if loops:
                d = fs_induction(k, name, prog32, prog64, findings, form)
                if d:
                    details.append(d + '; n = 32, 64, 96: %s output words' % ', '.join(map(str, words)))
            else:
                details.append('%s: %s output words%s' % (name, ', '.join(map(str, words)),
                                                          '; %d fused values' % nf if form == 'fused' else ''))
    return findings, details


def report_final(f, details, path, prefix, kernels=('x4', 'x8', 'x8_t'), form='plain'):
    if not f:
        print('check-asm %s %s_{%s}_{f,i}: EQUIVALENT in the final state %sunder the preconditions %s (every output '
              'word: the same expression with the same operations and operand order, the same written words; whole '
              'functions at n = 32, 64, 96 and one iteration j from the induction-proven loop-head state; x19-x30, SP '
              'and the low halves of v8-v15 preserved, no x18; closed vocabulary, .4s only; neon64_asm.h form)' % (
                  os.path.basename(path), prefix, ','.join(kernels),
                  'to the fused form of the A32 source ' if form == 'fused' else '', FS_PRE))
        for d in details:
            print('   ' + d)
    else:
        print('check-asm %s %s: %d finding(s) in the final state' % (os.path.basename(path), prefix, len(f)))
        for x in f[:14]:
            print('   ' + x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--asm', required=True)
    ap.add_argument('--prefix', default='neon_static')
    ap.add_argument('--image', default='dp5', choices=('dp5', 'identity'))
    ap.add_argument('--include-dir', help='directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of this tree)')
    ap.add_argument('--cpp', default='gcc', help='C preprocessor driver (default gcc)')
    ap.add_argument('--mode', default='trace', choices=('trace', 'final-state'),
                    help='trace (default): the same word events in the same order; final-state: the same final content '
                         'of every output word and the final ABI state, under the printed preconditions')
    ap.add_argument('--kernels', default=','.join(KERN), help='the kernels to check, separated by commas (default all)')
    ap.add_argument('--form', default='plain', choices=('plain', 'fused'),
                    help='fused (final-state mode only): compare with the A32 source in the fused form')
    a = ap.parse_args()
    if a.form == 'fused' and a.mode != 'final-state':
        ap.error('--form fused needs --mode final-state')
    kernels = tuple(a.kernels.split(','))
    if len(set(kernels)) != len(kernels) or not set(kernels) <= set(KERN):
        ap.error('--kernels: expected distinct names of %s' % ', '.join(KERN))
    if a.mode == 'final-state':
        f, details = check_final(a.src, a.asm, a.prefix, kernels, include_dir=a.include_dir, cpp=a.cpp, form=a.form)
        report_final(f, details, a.asm, a.prefix, kernels, a.form)
    else:
        f = check(a.src, a.asm, a.prefix, a.image, kernels, include_dir=a.include_dir, cpp=a.cpp)
        report(f, a.asm, a.prefix, kernels)
    sys.exit(1 if f else 0)


if __name__ == '__main__':
    main()
