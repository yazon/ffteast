#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""check_x48.py -- independent symbolic equivalence checker for A64 versions of neon_static_x4 / _x8 / _x8_t.

Independence: this file has its OWN A32 front end (macro expansion, parsing, instruction semantics written from the
ISA pseudocode) and its OWN A64 front end; it imports nothing from gen_x48.py (a checker that shares the generator's
A32 lowering is common-mode with it). It reads only src/neon_static.s and the .S text under test.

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
own .note.GNU-stack (the macros emit them). The file is then run through <cpp> -E -P -I <include-dir>, and each
function is walked from `ffts_a64_func <name>` to `ffts_a64_endfunc <name>`. A file in the raw form is a finding.

usage: check_x48.py --src src/neon_static.s --asm FILE.S [--prefix P] [--image dp5|identity] [--include-dir DIR]
                    [--cpp CMD]      (--include-dir: neon64_asm.h and ffts_asm_offsets.h, default the dir of --src)
"""
import argparse, os, re, shlex, subprocess, sys

KERN = {'x4': (817, 890), 'x8': (892, 1057), 'x8_t': (1059, 1224)}

# ------------------------------------------------------------------ hash-consed expressions
_TAB, _NODES = {}, []


def mk(*node):
    i = _TAB.get(node)
    if i is None:
        i = len(_NODES); _TAB[node] = i; _NODES.append(node)
    return i


def show(i, depth=3):
    n = _NODES[i]
    if n[0] in ('fadd', 'fsub', 'fmul') and depth > 0:
        return '%s(%s, %s)' % (n[0], show(n[1], depth - 1), show(n[2], depth - 1))
    return repr(n) if n[0] not in ('fadd', 'fsub', 'fmul') else n[0] + '(...)'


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
def preprocess(path, include_dir, cpp):
    """the .S as the assembler sees it after `<cpp> -E -P -I <include_dir>`; ValueError on failure"""
    try:
        r = subprocess.run(shlex.split(cpp) + ['-E', '-P', '-x', 'assembler-with-cpp', '-I', include_dir, path],
                           capture_output=True, text=True)
    except OSError as ex:
        raise ValueError('%s: %s' % (cpp, ex))
    if r.returncode:
        raise ValueError('%s -E failed: %s' % (cpp, ' '.join(r.stderr.split())[:200]))
    return r.stdout


def form_findings(path, names):
    """the neon64_asm.h form, on the file text before preprocessing"""
    lines = [re.sub(r'\s+', ' ', raw.split('//')[0].strip()) for raw in open(path, encoding='utf-8').read().split('\n')]
    f = []
    if '#include "neon64_asm.h"' not in lines:
        f.append('not in the neon64_asm.h form: no #include "neon64_asm.h"')
    for t in lines:
        if re.match(r'^\.(global|globl|type|size|hidden)\b', t) or re.match(r'^\.section \.note\.GNU-stack\b', t):
            f.append('not in the neon64_asm.h form: own directive "%s"' % t)
    for n in names:
        a = [i for i, t in enumerate(lines) if t == 'ffts_a64_func ' + n]
        b = [i for i, t in enumerate(lines) if t == 'ffts_a64_endfunc ' + n]
        if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
            f.append('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair (%d, %d)' % (n, len(a), len(b)))
    return f


def a64_function(text, name, path):
    """one function of the preprocessed text, from `ffts_a64_func name` to `ffts_a64_endfunc`"""
    out, inside = [], False
    for k, raw in enumerate(text.split('\n'), 1):
        t = raw.split('//')[0].strip()
        if not inside:
            if re.fullmatch(r'ffts_a64_func\s+' + re.escape(name), t):
                inside = True
            continue
        if t.startswith(('ffts_a64_endfunc', 'ffts_a64_func', '.size')):
            break
        if not t:
            continue
        m = re.match(r'^(\w+):\s*(.*)$', t)
        if m:
            out.append(('label', m.group(1))); t = m.group(2).strip()
            if not t:
                continue
        if t.startswith('.'):
            if t.startswith('.global') or t.startswith('.type'):
                break
            continue
        out.append(('i', re.sub(r'\s+', ' ', t), k))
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
        if mn == 'nop':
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
        text = preprocess(asm_path, include_dir or os.path.dirname(os.path.abspath(src_path)), cpp)
    except ValueError as ex:
        return findings + [str(ex)]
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


def report(f, path, prefix):
    if not f:
        print('check-asm %s %s_{x4,x8,x8_t}_{f,i}: EQUIVALENT (memory trace word by word incl. spills and ST2 order, '
              'branch conditions, final Q image and GPRs; loop x1/x2/x3 + induction step; no write to v8-v15/x18-x30/SP; '
              'closed vocabulary, .4s only; neon64_asm.h form)' % (os.path.basename(path), prefix))
    else:
        print('check-asm %s %s: %d finding(s)' % (os.path.basename(path), prefix, len(f)))
        for x in f[:14]:
            print('   ' + x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--asm', required=True)
    ap.add_argument('--prefix', default='neon_static')
    ap.add_argument('--image', default='dp5', choices=('dp5', 'identity'))
    ap.add_argument('--include-dir', help='directory of neon64_asm.h and ffts_asm_offsets.h (default: that of --src)')
    ap.add_argument('--cpp', default='gcc', help='C preprocessor driver (default gcc)')
    a = ap.parse_args()
    f = check(a.src, a.asm, a.prefix, a.image, include_dir=a.include_dir, cpp=a.cpp)
    report(f, a.asm, a.prefix)
    sys.exit(1 if f else 0)


if __name__ == '__main__':
    main()
