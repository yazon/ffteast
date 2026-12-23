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
"""gen_dsplit.py -- D-split A32 -> A64 mapping of neon_static_o (src/neon_static.s:422-815@b22d839)
and neon_static_e (src/neon_static.s:36-420@b22d839).

  --func o|e        the o-function, or the e-function (EE loop, EO seam e:165-261, OO loop, EE2 loop; a single
                    i1 == 0 guard (e:257/261) skips OO and EE2).
  --check-asm FILE  independent symbolic checker of the two-leaf D-split form only (the form of the loops before
                    the four-leaf stage, below): walks the A64 control flow (labels/branches), and compares with the
                    A32 source: store streams, vector-load footprints (address expression + byte count), GPR
                    effects, branch-condition expressions, plan fields, and the A64-only ABI facts (d8-d15 restored,
                    SP restored, x18-x30 never written, .2s/.8b only). It refuses the four-leaf kernels this
                    generator writes (.4s, other loop shapes and stores); tools/neon64/check_eo.py proves those.
                    FILE must be in the neon64_asm.h form (below): it is run through the C preprocessor
                    (<cpp> -E -P -I <include-dir>) and each function is walked from `ffts_a64_func <name>` to
                    `ffts_a64_endfunc <name>`. The raw form (own .global/.type/.size, own .note.GNU-stack,
                    literal plan offsets, no #include "neon64_asm.h") is a finding.
  --include-dir DIR directory of neon64_asm.h and ffts_asm_offsets.h (default: src/ of this tree)
  --cpp CMD         the C preprocessor driver (default gcc)

D-split: every A32 D register value lives in its own A64 V register, used as .2s (low 64 bits).
A Q operation becomes two .2s operations, one per D half. vswp / vorr become renames (0
instructions). vtrn.32 becomes trn1/trn2 .2s pairs; outputs that are never read are not emitted.
Register choice is a small constraint search: every value prefers its "home" vN (N = A32 D index),
ld2/st2 operands must be consecutive (Rt, Rt+1 mod 32), values live at a loop head stay at home.

Four leaves per iteration: the loops EE, OO and EE2 run two A32 iterations per A64 iteration (section "four-leaf
emission" below). The D-split body is widened lane by lane to .4s (iteration k in lanes 0-1, k+1 in lanes 2-3), each
vst2 becomes trn (as before) + zip1/zip2 + one stp q per destination block, ee_ws is duplicated as a 64-bit pair
(dup .2d, after the loop-skip cbz); a count c runs c/2 four-leaf iterations (x16) and, if c is odd, one two-leaf
iteration, the tail (the D-split body without subs/b.ne), last. The stage asserts its liveness conditions (only ee_ws
live at a loop head, no loop value live after the loop, the stored values dead at their st2, a scatter temporary that
holds no live value and is not callee-saved, x3/x13/x11 written before they are read after the loop). The seams, the
prologue, the reloads, the guards and the epilogue are the D-split code unchanged.

Outputs (all to --out DIR):
  <f>_dsplit.S      A64 functions <prefix>_<f>_f / <prefix>_<f>_i in the neon64_asm.h form: licence header (SPDX,
                    copyright, the notice of the A32 source), a generated-by line, #include "neon64_asm.h",
                    .arch armv8-a, `.equ PLAN_X, FFTS_PLAN_X` for the plan fields (the generator's own LP64 offsets
                    must equal the __aarch64__ values of <include-dir>/ffts_asm_offsets.h, else it fails), and
                    ffts_a64_func / ffts_a64_endfunc around each function (the macros add .hidden, the BTI
                    landing pad and the property notes). Every instruction line carries the comment
                    "// <A32 line>: <A32 text>", the lines the four-leaf form adds also a tag in brackets.
  mapping_rows.md   per-source-line table rows of the D-split form (both .if \\forward branches)   [e: e_mapping_rows.md]
  stats.txt         per-block counts, register pressure, renames, callee-saved registers, four-leaf loops [e: e_stats.txt]
  extra.txt         executed-instruction formula per block (A32 and A64), live ranges; executed A64 instructions of
                    the four-leaf code at the real plans   [e: e_extra.txt]
Self-check: a symbolic simulation of the A32 micro-ops and of the emitted two-leaf A64 instructions must
produce identical store streams (address expression -> lane values) and identical GPR effects.

usage: gen_dsplit.py --src tools/upstream/neon_static.s --out DIR [--func o|e] [--prefix P] [--include-dir DIR]
                     [--cpp CMD]
       gen_dsplit.py --src tools/upstream/neon_static.s --func e --check-asm FILE.S [--prefix P] [--include-dir DIR]
                     [--cpp CMD]
"""
import argparse, re, shlex, subprocess, sys, os
from collections import defaultdict, OrderedDict

FIRST, LAST = 422, 815
FUNC = 'o'
NEW_COPYRIGHT = 'Copyright (c) 2025–2026 Wojciech Czaplejewicz'
# per-function source range, label regex, blocks and default symbol prefix
FUNCS = {
    'o': dict(first=422, last=815, label=r'^_?neon_static_o_[fi]:$', prefix='neon_static',
              blocks=[('prologue', 442, 460), ('EE loop (1:)', 461, 549), ('OO guard + loop (2:)', 551, 614),
                      ('OE seam (3:)', 616, 721), ('EE2 loop (4:)', 722, 810), ('epilogue (5:)', 812, 814)]),
    'e': dict(first=36, last=420, label=r'^_?neon_static_e_[fi]:$', prefix='neon_static',
              blocks=[('prologue', 56, 74), ('EE loop (1:)', 75, 163), ('EO seam', 165, 261),
                      ('OO loop (2:)', 263, 322), ('EE2 reload + loop (3:)', 324, 415), ('epilogue (4:)', 417, 419)]),
}
def select(func):
    """switch the module to one function (o or e); everything below reads these globals"""
    global FIRST, LAST, FUNC, BLOCKS, LABEL_RE
    F = FUNCS[func]
    FUNC, FIRST, LAST, BLOCKS, LABEL_RE = func, F['first'], F['last'], F['blocks'], F['label']
select('o')
GPR = {f'r{i}': f'x{i}' for i in range(13)}
GPR['lr'] = 'x13'
# ILP32 DYNAMIC_DISABLED offset -> (LP64 symbol, LP64 DYNAMIC_DISABLED offset) of struct _ffts_plan_t
PLAN = {0: ('PLAN_OFFSETS', 0), 8: ('PLAN_OE_WS', 16), 12: ('PLAN_EO_WS', 24), 16: ('PLAN_EE_WS', 32),
        28: ('PLAN_I0', 56), 32: ('PLAN_I1', 64), 40: ('PLAN_N', 80)}
PLAN_FIELD = {0: 'p->offsets', 8: 'p->oe_ws', 12: 'p->eo_ws', 16: 'p->ee_ws', 28: 'p->i0', 32: 'p->i1', 40: 'p->N'}

# ---------------------------------------------------------------- source expansion
def read_src(path):
    L = open(path).read().split('\n')
    return {i: L[i - 1] for i in range(FIRST, LAST + 1)}

def strip(t):
    return t.split('@')[0].strip()

def expand(src, forward):
    """executed (line, text) of one macro expansion, plus .if-branch info per line"""
    out, stack, active = [], [], True
    branch = {}  # line -> 'fwd' | 'inv' | None
    cur = None
    for ln in range(FIRST, LAST + 1):
        t = strip(src[ln])
        if not t or t.startswith('#'):
            continue
        if t.startswith('.if'):
            stack.append((active, cur)); cur = 'fwd'; active = active and forward; continue
        if t == '.else':
            pa, _ = stack[-1]; cur = 'inv'; active = pa and not forward; continue
        if t == '.endif':
            active, cur = stack.pop(); continue
        if t.startswith(('.macro', '.endm', '.align', '.globl')):
            continue
        branch[ln] = cur
        if not active:
            continue
        if re.match(LABEL_RE, t):
            continue                      # function labels (both spellings, #ifdef is a comment)
        out.append((ln, t))
    return out, branch

# ---------------------------------------------------------------- micro-ops
def dreg_of(tok):
    tok = tok.strip()
    m = re.fullmatch(r'd(\d+)', tok)
    if m: return ('d', int(m.group(1)))
    m = re.fullmatch(r'q(\d+)', tok)
    if m: return ('q', int(m.group(1)))
    raise ValueError(tok)

def halves(r):
    k, n = r
    return [n] if k == 'd' else [2 * n, 2 * n + 1]

def reglist(s):
    s = s.strip().strip('{}')
    regs = []
    for part in s.split(','):
        part = part.strip()
        m = re.fullmatch(r'([dq])(\d+)-[dq](\d+)', part)
        if m:
            for i in range(int(m.group(2)), int(m.group(3)) + 1):
                regs.append((m.group(1), i))
        else:
            regs.append(dreg_of(part))
    ds = []
    for r in regs: ds += halves(r)
    return ds

class Op:
    def __init__(self, kind, line, a32, **kw):
        self.kind, self.line, self.a32 = kind, line, a32
        self.__dict__.update(kw)
        self.uses, self.defs = [], []
        self.a64 = []           # emitted instructions
        self.note = ''
    def __repr__(self):
        return f'<{self.kind} {self.line} {self.a32}>'

def lower(instrs):
    ops = []
    for ln, t in instrs:
        m = re.match(r'^(\w+):$', t)
        if m:
            ops.append(Op('label', ln, t, name=m.group(1))); continue
        mn, _, rest = t.partition(' ')
        rest = rest.strip()
        if mn == 'push':
            ops.append(Op('prologue', ln, t)); continue
        if mn == 'vpush':
            ops.append(Op('prologue2', ln, t)); continue
        if mn == 'vpop':
            ops.append(Op('epilogue2', ln, t)); continue
        if mn == 'pop':
            ops.append(Op('epilogue', ln, t)); continue
        if mn in ('vadd.f32', 'vsub.f32', 'vmul.f32'):
            d, n, mm = [dreg_of(x) for x in rest.split(',')]
            f = {'vadd.f32': 'fadd', 'vsub.f32': 'fsub', 'vmul.f32': 'fmul'}[mn]
            hd, hn, hm = halves(d), halves(n), halves(mm)
            for i in range(len(hd)):
                o = Op('dop', ln, t, op=f, d=hd[i], n=hn[i], m=hm[i], part=i, nparts=len(hd))
                o.uses, o.defs = [hn[i], hm[i]], [hd[i]]
                ops.append(o)
            continue
        if mn == 'vtrn.32':
            a, b = [dreg_of(x) for x in rest.split(',')]
            ha, hb = halves(a), halves(b)
            for i in range(len(ha)):
                o = Op('trn', ln, t, x=ha[i], y=hb[i], part=i, nparts=len(ha))
                o.uses, o.defs = [ha[i], hb[i]], [ha[i], hb[i]]
                ops.append(o)
            continue
        if mn == 'vswp':
            a, b = [dreg_of(x) for x in rest.split(',')]
            o = Op('swp', ln, t, a=a[1], b=b[1]); o.uses = [a[1], b[1]]; o.defs = [a[1], b[1]]
            ops.append(o); continue
        if mn == 'vorr':
            a, b, c = [dreg_of(x) for x in rest.split(',')]
            assert b == c and a[0] == 'd'
            o = Op('mov', ln, t, a=a[1], b=b[1]); o.uses = [b[1]]; o.defs = [a[1]]
            ops.append(o); continue
        m = re.match(r'^(\{[^}]*\}),\s*\[(\w+)\s*,\s*:128\](!?)$', rest)
        if mn in ('vld2.32', 'vld1.32', 'vst2.32', 'vst1.32') and m:
            ds, base, wb = reglist(m.group(1)), m.group(2), m.group(3) == '!'
            if mn == 'vld2.32':
                assert len(ds) == 2 and wb
                o = Op('ld2', ln, t, base=base, post=16); o.defs = ds; ops.append(o)
            elif mn == 'vld1.32':
                assert len(ds) == 2
                o = Op('ld1', ln, t, base=base, post=16 if wb else 0); o.defs = ds; ops.append(o)
            elif mn == 'vst2.32':
                assert len(ds) == 4 and wb        # {qA,qB} = {d2A,d2A+1,d2B,d2B+1}; pairs (d+r, d2+r), d2=d+2
                for r in range(2):
                    o = Op('st2', ln, t, base=base, part=r, nparts=2); o.uses = [ds[r], ds[r + 2]]; ops.append(o)
            else:
                assert len(ds) == 4 and wb
                for r in range(2):
                    o = Op('stp', ln, t, base=base, part=r, nparts=2); o.uses = [ds[2 * r], ds[2 * r + 1]]; ops.append(o)
            continue
        if mn == 'vstmia':
            m = re.match(r'^(\w+)!,\s*(\{.*\})$', rest)
            ds = reglist(m.group(2)); assert len(ds) == 8
            for r in range(4):
                o = Op('stp', ln, t, base=m.group(1), part=r, nparts=4); o.uses = [ds[2 * r], ds[2 * r + 1]]; ops.append(o)
            continue
        if mn == 'ldr':
            m = re.match(r'^(\w+),\s*\[(\w+)\s*(?:,\s*#(\d+))?\s*\]$', rest)
            if m:
                ops.append(Op('ldrplan', ln, t, rd=m.group(1), rn=m.group(2), off=int(m.group(3) or 0))); continue
            m = re.match(r'^(\w+),\s*\[(\w+)\],\s*#4$', rest)
            ops.append(Op('ldroff', ln, t, rd=m.group(1), rn=m.group(2))); continue
        if mn == 'add':
            p = [x.strip() for x in rest.split(',')]
            sh = None
            if len(p) == 4:
                sh = int(re.match(r'lsl\s*#(\d+)', p[3]).group(1))
            ops.append(Op('add', ln, t, rd=p[0], rn=p[1], rm=p[2], sh=sh)); continue
        if mn == 'subs':
            p = [x.strip() for x in rest.split(',')]
            ops.append(Op('subs', ln, t, rd=p[0], rn=p[1], imm=int(p[2].lstrip('#')))); continue
        if mn == 'cmp':
            p = [x.strip() for x in rest.split(',')]
            ops.append(Op('cmp', ln, t, rn=p[0], imm=int(p[1].lstrip('#')))); continue
        if mn in ('bne', 'beq'):
            ops.append(Op('branch', ln, t, cond=mn[1:], target=rest)); continue
        raise ValueError(f'unhandled {ln}: {t}')
    return ops

# ---------------------------------------------------------------- liveness on D names
def label_index(ops):
    idx = {}
    for i, o in enumerate(ops):
        if o.kind == 'label': idx[o.name] = i
    return idx

def succs(ops, i, lab):
    o = ops[i]
    s = [i + 1] if i + 1 < len(ops) else []
    if o.kind == 'branch':
        t = o.target
        name = t[:-1]
        if t.endswith('b'):
            j = max(k for k in range(i) if ops[k].kind == 'label' and ops[k].name == name)
        else:
            j = min(k for k in range(i + 1, len(ops)) if ops[k].kind == 'label' and ops[k].name == name)
        s.append(j)
    return s

def liveness(ops):
    lab = label_index(ops)
    n = len(ops)
    lin = [set() for _ in range(n)]; lout = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            o = ops[i]
            out = set()
            for s in succs(ops, i, lab): out |= lin[s]
            inn = (out - set(o.defs)) | set(o.uses)
            if o.kind == 'swp':        # rename: value of a after = b before, and vice versa
                inn = (out - {o.a, o.b})
                if o.a in out: inn.add(o.b)
                if o.b in out: inn.add(o.a)
            if o.kind == 'mov':
                inn = out - {o.a}
                if o.a in out: inn.add(o.b)
                if o.b in out: inn.add(o.b)
            if o.kind == 'trn':        # x' needs x,y; y' needs x,y
                inn = out - {o.x, o.y}
                if o.x in out or o.y in out: inn |= {o.x, o.y}
            if out != lout[i] or inn != lin[i]:
                lout[i], lin[i] = out, inn; changed = True
    return lin, lout

# ---------------------------------------------------------------- SSA values and timing
class Val:
    __slots__ = ('id', 'name', 'deftime', 'last', 'op', 'reg', 'pinned', 'uses', 'pair', 'st2', 'kind', '_resv')
    def __init__(self, vid, name, op):
        self.id, self.name, self.op = vid, name, op
        self.deftime, self.last, self.reg, self.pinned = None, None, None, False
        self.uses, self.st2, self.kind = [], [], op.kind

def build_values(ops, lin, lout):
    """SSA over the linear op order. Returns list of values; annotates ops with value refs."""
    vals = []
    cur = {}                                     # D name -> Val
    def new(name, op):
        v = Val(len(vals), name, op); vals.append(v); return v
    for i, o in enumerate(ops):
        o.uvals, o.dvals = [], []
        if o.kind == 'label':
            for d in lin[i]:
                assert d in cur, (o, d)
            continue
        if o.kind == 'swp':
            cur[o.a], cur[o.b] = cur.get(o.b), cur.get(o.a)
            o.after = (cur[o.a], cur[o.b])
            continue
        if o.kind == 'mov':
            cur[o.a] = cur[o.b]
            o.after = (cur[o.a],)
            continue
        o.uvals = [cur[d] for d in o.uses]
        if o.kind == 'trn':
            xl, yl = o.x in lout[i], o.y in lout[i]
            o.live = (xl, yl)
            o.dvals = [new(o.x, o) if xl else None, new(o.y, o) if yl else None]
            if xl: cur[o.x] = o.dvals[0]
            if yl: cur[o.y] = o.dvals[1]
            continue
        for d in o.defs:
            v = new(d, o); o.dvals.append(v); cur[d] = v
            if d not in lout[i]:
                print(f'WARNING: dead def {o}', file=sys.stderr)
    return vals

def assign_times(ops, lout):
    t = 0
    for i, o in enumerate(ops):
        o.t0 = t
        if o.kind == 'trn':
            o.ninstr = sum(1 for v in o.dvals if v is not None)
        elif o.kind in ('swp', 'mov', 'label'):
            o.ninstr = 0
        elif o.kind == 'cmp':
            o.ninstr = 1
        else:
            o.ninstr = 1
        t += o.ninstr
    return t

def value_intervals(ops, vals, lin, lout):
    for v in vals:
        v.deftime = v.op.t0; v.last = v.op.t0
    for i, o in enumerate(ops):
        if o.kind in ('swp', 'mov', 'label'): continue
        tu = o.t0 + max(o.ninstr, 1) - 1          # last instruction of the op reads the sources
        for v in o.uvals:
            v.uses.append(o)
            v.last = max(v.last, tu)
        if o.kind == 'st2':
            a, b = o.uvals
            a.st2.append((o, 0, b)); b.st2.append((o, 1, a))
    # values live across a back edge or at a label: pinned home, live through the branch
    for i, o in enumerate(ops):
        if o.kind == 'branch' and o.target.endswith('b'):
            # find values live-out at the branch via SSA names at that point
            pass
    return vals

# ---------------------------------------------------------------- allocation (constraint search)
def opt_def(v):
    """latest possible definition time of v (a both-live trn output may be the 2nd instruction);
    used only for pruning/reservations, so it must be optimistic"""
    if v.kind == 'trn' and v.op.ninstr == 2:
        return v.op.t0 + 1
    return v.op.t0

class Alloc:
    def __init__(self, ops, vals, lin, lout):
        self.ops, self.vals, self.lin, self.lout = ops, vals, lin, lout
        self.occ = defaultdict(list)   # reg -> list of (deftime, last, val)
        self.steps = 0
        # names of future defs for "home claim" heuristic: name -> sorted def times
        self.claims = defaultdict(list)
        for v in vals: self.claims[v.name].append(v.deftime)

    def claimed(self, r, d0, d1):
        return any(d0 < t < d1 for t in self.claims[r])

    def place(self, v, r):
        """place v in r; reserve the st2 partner's slot (r+-1) if the partner is not placed yet"""
        v.reg = r; self.occ[r].append((v.deftime, v.last, v))
        v._resv = []
        for (o, pos, partner) in v.st2:
            if partner.reg is None:
                pr = (r + 1) % 32 if pos == 0 else (r - 1) % 32
                ent = (opt_def(partner), partner.last, ('resv', partner))
                self.occ[pr].append(ent); v._resv.append((pr, ent))
    def unplace(self, v):
        for (pr, ent) in v._resv: self.occ[pr].remove(ent)
        v._resv = []
        self.occ[v.reg].remove((v.deftime, v.last, v)); v.reg = None

    def free(self, r, d0, d1, ignore=()):
        for (a0, a1, w) in self.occ[r]:
            if isinstance(w, tuple) and w[1] in ignore: continue
            if w in ignore: continue
            if a0 < d1 and d0 < a1:
                return False
        return True

    def candidates(self, v, extra_pref=()):
        if v.pinned:
            return [v.name] if self.free(v.name, v.deftime, v.last) else []
        forced = None
        for (o, pos, partner) in v.st2:
            if partner.reg is not None:
                want = (partner.reg + 1) % 32 if pos == 1 else (partner.reg - 1) % 32
                if forced is not None and forced != want: return []
                forced = want
        if forced is not None:
            return [forced] if self.free(forced, v.deftime, v.last, ignore=(v,)) else []
        if self.strict and v.kind != 'trn':        # strict: arithmetic/load results stay at home
            return [v.name] if self.free(v.name, v.deftime, v.last) else []
        order = [v.name] + list(extra_pref) + list(range(32))
        seen, good, meh = set(), [], []
        for r in order:
            if r in seen: continue
            seen.add(r)
            if not self.free(r, v.deftime, v.last): continue
            ok = True
            for (o, pos, partner) in v.st2:          # partner must be placeable next to r
                pr = (r + 1) % 32 if pos == 0 else (r - 1) % 32
                if not self.free(pr, opt_def(partner), partner.last): ok = False
                if self.strict and pr != partner.name and self.claimed(pr, opt_def(partner), partner.last): ok = False
            if not ok: continue
            (meh if (r != v.name and self.claimed(r, v.deftime, v.last)) else good).append(r)
        return good if self.strict else good + meh

    def run(self):
        ops = self.ops
        # decision list: (op, kind)
        self.dec = [o for o in ops if o.kind in ('dop', 'ld2', 'ld1', 'trn')]
        sys.setrecursionlimit(20000)
        self.strict = True                   # first try: only vtrn outputs may leave their home
        try:
            ok = self.dfs(0)
        except SystemExit:
            ok = False
        if not ok:
            print('strict allocation failed; relaxing', file=sys.stderr)
            for v in self.vals:
                if v.reg is not None: self.unplace(v)
            self.strict, self.steps = False, 0
            ok = self.dfs(0)
        if not ok:
            raise SystemExit('allocation failed')
        return self.steps

    def dfs(self, k):
        self.steps += 1
        if self.steps > 200000: raise SystemExit('search limit')
        if k == len(self.dec): return True
        o = self.dec[k]
        if o.kind in ('dop', 'ld1') or (o.kind == 'trn' and o.ninstr == 1):
            vs = [v for v in o.dvals if v is not None]
            return self.dfs_vals(k, vs, 0)
        if o.kind == 'ld2':
            a, b = o.dvals
            for r in self.candidates(a):
                r2 = (r + 1) % 32
                if b.pinned and r2 != b.name: continue
                if not self.free(r2, b.deftime, b.last): continue
                self.place(a, r); self.place(b, r2)
                if self.dfs(k + 1): return True
                self.unplace(b); self.unplace(a)
            return False
        if o.kind == 'trn':           # both outputs live: choose order, then registers
            X, Y = o.dvals
            for first in (0, 1):
                f, s = (X, Y) if first == 0 else (Y, X)
                f.deftime, s.deftime = o.t0, o.t0 + 1
                o.first = first
                if self.dfs_vals(k, [f, s], 0): return True
            X.deftime = Y.deftime = o.t0
            return False
        raise AssertionError(o)

    def dfs_vals(self, k, vs, j):
        if j == len(vs): return self.dfs(k + 1)
        v = vs[j]
        src = [u.reg for u in v.op.uvals if u.reg is not None]
        for r in self.candidates(v, extra_pref=src):
            self.place(v, r)
            if self.dfs_vals(k, vs, j + 1): return True
            self.unplace(v)
        return False

# ---------------------------------------------------------------- emission
def vr(v): return f'v{v.reg}'
def dr(v): return f'd{v.reg}'

def emit(ops, forward):
    for i, o in enumerate(ops):
        k = o.kind
        if k == 'label':
            o.a64 = [f'{o.name}:']
        elif k == 'prologue':
            o.a64 = []; o.note = 'GPRs: x0-x13 only, all caller-saved; x30 untouched (leaf function, no BL)'
        elif k == 'prologue2':
            o.a64 = ['stp d8, d9, [sp, #-64]!', 'stp d10, d11, [sp, #16]', 'stp d12, d13, [sp, #32]', 'stp d14, d15, [sp, #48]']
        elif k == 'epilogue2':
            o.a64 = ['ldp d10, d11, [sp, #16]', 'ldp d12, d13, [sp, #32]', 'ldp d14, d15, [sp, #48]', 'ldp d8, d9, [sp], #64']
        elif k == 'epilogue':
            o.a64 = ['ret']
        elif k == 'ldrplan':
            sym, off = PLAN[o.off]
            o.a64 = [f'ldr {GPR[o.rd]}, [{GPR[o.rn]}, #{sym}]']
            o.note = f'{PLAN_FIELD[o.off]}: ILP32 #{o.off} -> LP64 #{off}'
        elif k == 'ldroff':
            o.a64 = [f'ldr {GPR[o.rd]}, [{GPR[o.rn]}], #8']; o.note = 'offsets[] is ptrdiff_t: 8-byte entries on LP64'
        elif k == 'add':
            sh = f', lsl #{o.sh}' if o.sh is not None else ''
            o.a64 = [f'add {GPR[o.rd]}, {GPR[o.rn]}, {GPR[o.rm]}{sh}']
        elif k == 'subs':
            o.a64 = [f'subs {GPR[o.rd]}, {GPR[o.rn]}, #{o.imm}']
        elif k == 'cmp':
            o.a64 = [f'cmp {GPR[o.rn]}, #{o.imm}']
        elif k == 'branch':
            o.a64 = [f'b.{o.cond} {o.target}']
        elif k == 'dop':
            d = o.dvals[0]; a, b = o.uvals
            o.a64 = [f'{o.op} {vr(d)}.2s, {vr(a)}.2s, {vr(b)}.2s']
        elif k == 'ld2':
            a, b = o.dvals
            assert b.reg == (a.reg + 1) % 32
            o.a64 = [f'ld2 {{{vr(a)}.2s, {vr(b)}.2s}}, [{GPR[o.base]}], #16']
        elif k == 'ld1':
            a, b = o.dvals
            post = f', #{o.post}' if o.post else ''
            if b.reg == (a.reg + 1) % 32:
                o.a64 = [f'ld1 {{{vr(a)}.2s, {vr(b)}.2s}}, [{GPR[o.base]}]{post}']
            else:
                o.a64 = [f'ldp {dr(a)}, {dr(b)}, [{GPR[o.base]}]{post}']
        elif k == 'trn':
            X, Y = o.dvals; sx, sy = o.uvals
            ins = []
            if o.ninstr == 1:
                if X is not None: ins = [f'trn1 {vr(X)}.2s, {vr(sx)}.2s, {vr(sy)}.2s']
                else:             ins = [f'trn2 {vr(Y)}.2s, {vr(sx)}.2s, {vr(sy)}.2s']
            else:
                i1 = f'trn1 {vr(X)}.2s, {vr(sx)}.2s, {vr(sy)}.2s'
                i2 = f'trn2 {vr(Y)}.2s, {vr(sx)}.2s, {vr(sy)}.2s'
                ins = [i1, i2] if o.first == 0 else [i2, i1]
            o.a64 = ins
        elif k == 'swp':
            o.a64 = []
        elif k == 'mov':
            o.a64 = []
        elif k == 'st2':
            a, b = o.uvals
            assert b.reg == (a.reg + 1) % 32, o
            o.a64 = [f'st2 {{{vr(a)}.2s, {vr(b)}.2s}}, [{GPR[o.base]}], #16']
        elif k == 'stp':
            a, b = o.uvals
            o.a64 = [f'stp {dr(a)}, {dr(b)}, [{GPR[o.base]}], #16']
        else:
            raise AssertionError(o)

# ---------------------------------------------------------------- symbolic self-check
class Sym:
    """Simulate A32 micro-ops on D names and the emitted A64 on V regs; compare effects."""
    @staticmethod
    def run_a32(ops, path):
        D = {d: (('in', 'd', d, 0), ('in', 'd', d, 1)) for d in range(32)}
        G = {g: ('g', g) for g in list(GPR.keys())}
        stores, cnt = [], defaultdict(int)
        for o in path:
            k = o.kind
            if k == 'dop':
                D[o.d] = tuple((o.op, D[o.n][e], D[o.m][e]) for e in range(2))
            elif k == 'trn':
                x, y = D[o.x], D[o.y]
                D[o.x], D[o.y] = (x[0], y[0]), (x[1], y[1])
            elif k == 'swp':
                D[o.a], D[o.b] = D[o.b], D[o.a]
            elif k == 'mov':
                D[o.a] = D[o.b]
            elif k in ('ld2', 'ld1'):
                b = G[o.base]; c = cnt[o.base]
                if k == 'ld2':   # element e of d0 = mem[2e], of d1 = mem[2e+1]
                    D[o.defs[0]] = (('m', b, 0), ('m', b, 2)); D[o.defs[1]] = (('m', b, 1), ('m', b, 3))
                else:
                    D[o.defs[0]] = (('m', b, 0), ('m', b, 1)); D[o.defs[1]] = (('m', b, 2), ('m', b, 3))
                if o.post: G[o.base] = ('add', b, o.post)
            elif k == 'st2':
                a, c2 = o.uses; b = G[o.base]
                stores.append((b, (D[a][0], D[c2][0], D[a][1], D[c2][1])))
                G[o.base] = ('add', b, 16)
            elif k == 'stp':
                a, c2 = o.uses; b = G[o.base]
                stores.append((b, (D[a][0], D[a][1], D[c2][0], D[c2][1])))
                G[o.base] = ('add', b, 16)
            elif k == 'ldrplan':
                G[o.rd] = ('plan', PLAN_FIELD[o.off], G[o.rn])
            elif k == 'ldroff':
                G[o.rd] = ('off', G[o.rn]); G[o.rn] = ('next', G[o.rn])
            elif k == 'add':
                G[o.rd] = ('add', G[o.rn], (G[o.rm], o.sh))
            elif k == 'subs':
                G[o.rd] = ('dec', G[o.rn])
        Sym.last_D = D
        return stores, G

    @staticmethod
    def run_a64(path, V0=None):
        V = dict(V0) if V0 else {r: None for r in range(32)}
        X = {f'x{i}': ('g', g) for i, g in [(int(GPR[g][1:]), g) for g in GPR]}
        stores = []
        rv = lambda s: int(s.strip().lstrip('vd').split('.')[0])
        inv = {v: k for k, v in GPR.items()}
        for ins in path:
            mnem, _, rest = ins.partition(' ')
            if mnem in ('fadd', 'fsub', 'fmul'):
                d, n, m = [rv(x) for x in rest.split(',')]
                V[d] = tuple((mnem, V[n][e], V[m][e]) for e in range(2))
            elif mnem in ('trn1', 'trn2'):
                d, n, m = [rv(x) for x in rest.split(',')]
                p = 0 if mnem == 'trn1' else 1
                V[d] = (V[n][p], V[m][p])
            elif mnem in ('ld2', 'ld1', 'ldp'):
                mm = re.match(r'^\{?(.*?)\}?,\s*\[(x\d+)\](?:,\s*#(\d+))?$', rest)
                regs = [rv(x) for x in mm.group(1).split(',')]; b = X[mm.group(2)]
                if mnem == 'ld2':
                    V[regs[0]] = (('m', b, 0), ('m', b, 2)); V[regs[1]] = (('m', b, 1), ('m', b, 3))
                else:
                    V[regs[0]] = (('m', b, 0), ('m', b, 1)); V[regs[1]] = (('m', b, 2), ('m', b, 3))
                if mm.group(3): X[mm.group(2)] = ('add', b, int(mm.group(3)))
            elif mnem in ('st2', 'stp'):
                mm = re.match(r'^\{?(.*?)\}?,\s*\[(x\d+)\],\s*#(\d+)$', rest)
                a, c = [rv(x) for x in mm.group(1).split(',')]; b = X[mm.group(2)]
                if mnem == 'st2': stores.append((b, (V[a][0], V[c][0], V[a][1], V[c][1])))
                else:             stores.append((b, (V[a][0], V[a][1], V[c][0], V[c][1])))
                X[mm.group(2)] = ('add', b, int(mm.group(3)))
            elif mnem == 'ldr':
                mm = re.match(r'^(x\d+),\s*\[(x\d+)\],\s*#8$', rest)
                if mm:
                    X[mm.group(1)] = ('off', X[mm.group(2)]); X[mm.group(2)] = ('next', X[mm.group(2)])
                else:
                    mm = re.match(r'^(x\d+),\s*\[(x\d+),\s*#(\w+)\]$', rest)
                    fld = {s: PLAN_FIELD[k] for k, (s, _) in PLAN.items()}[mm.group(3)]
                    X[mm.group(1)] = ('plan', fld, X[mm.group(2)])
            elif mnem == 'add':
                p = [x.strip() for x in rest.split(',')]
                sh = int(p[3].split('#')[1]) if len(p) == 4 else None
                X[p[0]] = ('add', X[p[1]], (X[p[2]], sh))
            elif mnem == 'subs':
                p = [x.strip() for x in rest.split(',')]
                X[p[0]] = ('dec', X[p[1]])
        Sym.last_V = V
        return stores, X

def paths(ops):
    """straight-line paths through the function for the symbolic check: every loop body runs
    twice (one back edge taken, so loop-carried registers are checked), with and without the
    i1 == 0 skips. Returns list of op lists."""
    res = []
    for skip in (False, True):
        p, i, taken = [], 0, defaultdict(int)
        while i < len(ops):
            o = ops[i]; p.append(o)
            if o.kind == 'branch':
                tgt = o.target[:-1]
                if o.target.endswith('b'):
                    if taken[i] < 1:
                        taken[i] += 1
                        i = max(k for k in range(i) if ops[k].kind == 'label' and ops[k].name == tgt); continue
                elif skip:
                    i = min(k for k in range(i + 1, len(ops)) if ops[k].kind == 'label' and ops[k].name == tgt); continue
            i += 1
        res.append(p)
    return res

def selfcheck(ops):
    for p in paths(ops):
        s32, g32 = Sym.run_a32(ops, p)
        ins = []
        for o in p:
            if o.kind not in ('prologue', 'prologue2', 'epilogue', 'epilogue2', 'label', 'branch', 'cmp'):
                ins += o.a64
        s64, g64 = Sym.run_a64(ins)
        assert len(s32) == len(s64), (len(s32), len(s64))
        for (a, b) in zip(s32, s64):
            # translate GPR names in the A32 address expressions: both start from ('g', name)
            assert a == b, f'store mismatch\nA32 {a}\nA64 {b}'
        for g, x in GPR.items():
            assert g32[g] == g64[x], (g, g32[g], g64[x])
    return True

# ---------------------------------------------------------------- four-leaf emission
# The loops EE, OO and EE2 run two A32 iterations per A64 iteration. The four-leaf body is the two-leaf (D-split) body
# above, widened lane by lane: every .2s operation becomes the same operation on .4s, iteration k in lanes 0-1 and k+1
# in lanes 2-3. ld2 {.4s} #32 puts structure element e into lane e [A64 ld2_advsimd_mult.txt:106] (the post-index is
# the transfer size, #32 for Q = 1, :88-95), and the k-th 16 bytes of a stream are lanes 0-1 of today's ld2 {.2s} #16;
# fadd/fsub/fmul work element by element [A64 fadd_advsimd.txt:87, fsub_advsimd.txt:87, fmul_advsimd_vec.txt:87] and
# trn1/trn2 within 64-bit lane pairs [A64 trn1_advsimd.txt:72, trn2_advsimd.txt:72], so lanes 2-3 compute iteration
# k+1 exactly as lanes 0-1 compute k. Each A32 vst2 (two st2 .2s to consecutive 16-byte chunks of one block) becomes
# the store scatter: zip1 gives A[0], B[0], A[1], B[1] (what st2 {A.2s, B.2s} writes, iteration k) and zip2
# A[2], B[2], A[3], B[3] (iteration k+1) [A64 zip1_advsimd.txt:72, zip2_advsimd.txt:72; st2_advsimd_mult.txt:104],
# then one stp q per destination block [A64 stp_fpsimd.txt:137]. Iteration t consumes offsets[2t] (x3) and
# offsets[2t+1] (x13); iterations k and k+1 load them with two ldp [A64 ldp_gen.txt:113] into x3, x13 and x14, x15.
# The loop-invariant ee_ws (d16, d17) is duplicated as a 64-bit pair [A64 dup_advsimd_elt.txt:146], so iteration k+1
# multiplies by the words iteration k uses, whatever the table holds; the tail reads the low halves only.
# Control, for the count c >= 1 in x11: lsr x16, x11, #1 [A64 lsr_ubfm.txt:74]; cbz x16 [A64 cbz.txt:49] past the
# four-leaf loop (then also past the dup); the four-leaf loop counts x16 down (subs at today's subs position, b.ne);
# tbz x11, #0 [A64 tbz.txt:54] past the tail when c is even; the tail is the two-leaf body without subs and b.ne.
# The seams, the prologue, the reloads, the guards and the epilogue stay the D-split code, byte for byte.
LOOP_KINDS = {'ld2', 'dop', 'trn', 'ldroff', 'add', 'subs', 'st2'}
BODY_VEC = ('fadd', 'fsub', 'fmul', 'trn1', 'trn2')
NEXT_BLOCK = {'x3': 'x14', 'x13': 'x15'}        # the block pointer of iteration k -> that of iteration k+1

def body_du(ins):
    """(V registers written, V registers read) of one two-leaf loop-body instruction; any other form is an error"""
    mn, _, rest = ins.partition(' ')
    if mn in BODY_VEC:
        m = re.fullmatch(r'v(\d+)\.2s, v(\d+)\.2s, v(\d+)\.2s', rest)
        assert m, ('four-leaf: unexpected loop-body form', ins)
        return {int(m.group(1))}, {int(m.group(2)), int(m.group(3))}
    m = re.fullmatch(r'(ld2|st2) \{v(\d+)\.2s, v(\d+)\.2s\}, \[x\d+\], #16', ins)
    if m:
        r = {int(m.group(2)), int(m.group(3))}
        return (r, set()) if m.group(1) == 'ld2' else (set(), r)
    assert re.fullmatch(r'ldr x\d+, \[x12\], #8|add x\d+, x2, x\d+, lsl #2|subs x11, x11, #1', ins), \
        ('four-leaf: unexpected loop-body form', ins)
    return set(), set()

def widen(ins):
    """the .4s form of a two-leaf loop-body load or vector operation"""
    mn = ins.split()[0]
    if mn == 'ld2':
        assert ins.endswith('], #16'), ins
        return ins.replace('.2s', '.4s')[:-len('#16')] + '#32'
    assert mn in BODY_VEC and ins.count('.2s') == 3, ins
    return ins.replace('.2s', '.4s')

def gpr_rw(o):
    """(A32 GPRs read, A32 GPRs written) of one op outside a loop body"""
    k = o.kind
    if k == 'ldrplan': return {o.rn}, {o.rd}
    if k == 'ldroff': return {o.rn}, {o.rd, o.rn}
    if k == 'add': return {o.rn, o.rm}, {o.rd}
    if k == 'subs': return {o.rn}, {o.rd}
    if k == 'cmp': return {o.rn}, set()
    if k in ('ld2', 'ld1', 'st2', 'stp'):
        return {o.base}, ({o.base} if getattr(o, 'post', 16) else set())
    return set(), set()

def scatter(flat, k, live_in, live_out, cmt):
    """the four-leaf form of one A32 vst2 = the two st2 flat[k], flat[k+1]: four zip and two stp q, with one
    temporary F that holds no live value; returns (lines, F)"""
    (o1, t1), (o2, t2) = flat[k], flat[k + 1]
    assert o1.kind == o2.kind == 'st2' and o1.line == o2.line and (o1.part, o2.part) == (0, 1), (o1, o2)
    pat = r'st2 \{v(\d+)\.2s, v(\d+)\.2s\}, \[(x3|x13)\], #16'
    m1, m2 = re.fullmatch(pat, t1), re.fullmatch(pat, t2)
    assert m1 and m2 and m1.group(3) == m2.group(3), (t1, t2)
    A1, B1, A2, B2, P = int(m1.group(1)), int(m1.group(2)), int(m2.group(1)), int(m2.group(2)), m1.group(3)
    # zip2 B1 overwrites B1 before zip1 A1 reads A2, B2, and zip1 A1 overwrites A1: the two pairs must be distinct, and
    # the stored values must die at their st2 (around the back edge and into the tail included)
    assert not ({A1, B1} & {A2, B2}), (t1, t2)
    assert not ({A1, B1} & live_out[k]) and not ({A2, B2} & live_out[k + 1]), (t1, t2, live_out[k], live_out[k + 1])
    busy = live_in[k] | {A1, B1, A2, B2}
    F = min(r for r in range(32) if r not in busy and not 8 <= r <= 15)    # no callee-saved temporary
    Pn = NEXT_BLOCK[P]
    return [(f'zip1 v{F}.4s, v{A1}.4s, v{B1}.4s', cmt(o1, 'k')),
            (f'zip2 v{B1}.4s, v{A1}.4s, v{B1}.4s', cmt(o1, 'k+1')),
            (f'zip1 v{A1}.4s, v{A2}.4s, v{B2}.4s', cmt(o1, 'k')),
            (f'zip2 v{B2}.4s, v{A2}.4s, v{B2}.4s', cmt(o1, 'k+1')),
            (f'stp q{F}, q{A1}, [{P}], #32', cmt(o1, 'k')),
            (f'stp q{B1}, q{B2}, [{Pn}], #32', cmt(o1, 'k+1'))], F

def cmt(o, tag=''):
    """the comment of an emitted line: '<A32 line>: <A32 text>', and a tag for the lines the four-leaf form adds"""
    return f'{o.line}: {o.a32}' + (f' [{tag}]' if tag else '')

def four_leaf_loop(ops, lin, i, j):
    """the lines (text, comment or None for a label) of the loop ops[i] (its label) .. ops[j] (its back edge) in the
    four-leaf form, and a report"""
    lab, br = ops[i], ops[j]
    name, body = lab.name, ops[i + 1:j]
    kinds = {o.kind for o in body}
    assert kinds <= LOOP_KINDS, ('four-leaf: loop', name, 'has ops', kinds - LOOP_KINDS)
    # D-name liveness: only the loop invariants ee_ws (d16, d17, pinned at home) are live at the head, no value
    # defined in the loop is live after it, and what is live after it passes through the head
    head = set(lin[i])
    after = set(lin[j + 1]) if j + 1 < len(ops) else set()
    defs = set().union(*(set(o.defs) for o in body))
    assert head <= {16, 17}, ('four-leaf: values live at the head of loop', name, head)
    assert not (after & defs), ('four-leaf: a value of loop', name, 'is live after it', after & defs)
    assert after <= head, ('four-leaf: a value live after loop', name, 'does not pass its head', after - head)
    # GPRs: the four-leaf code also uses x14 (iteration k+1's first block), x15 (its second) and x16 (the four-leaf
    # count); x11 (the count) and the block pointers x3 and x13 end the loop with other values than the two-leaf
    # loop, so each is written before it is read again (or the function returns)
    for t in (x for o in ops for x in o.a64):
        assert not re.search(r'\bx1[4-7]\b', t), ('four-leaf: the D-split code names x14-x17', t)
    for r in ('r11', 'r3', 'lr'):                   # every path from the loop exit
        todo, seen = [j + 1], set()
        while todo:
            n = todo.pop()
            if n >= len(ops) or n in seen:
                continue
            seen.add(n)
            rd, wr = gpr_rw(ops[n])
            assert r not in rd, ('four-leaf:', r, 'is read after loop', name, ops[n])
            if r not in wr and ops[n].kind != 'epilogue':
                todo += succs(ops, n, None)
    flat = [(o, t) for o in body for t in o.a64]
    texts = [t for _, t in flat]
    du = [body_du(t) for t in texts]
    exposed, written = set(), set()
    for d, u in du:
        exposed |= u - written; written |= d
    assert exposed == head, ('four-leaf: loop', name, 'reads', exposed, 'before writing them; live at its head', head)
    # register liveness over the two-leaf body; at its end the back edge, the tail (both start with the body) and the
    # code after the loop (what is live there is live at the head) read exactly the head's values
    live, live_in = set(head), [None] * len(flat)
    for k in range(len(flat) - 1, -1, -1):
        d, u = du[k]
        live = (live - d) | u
        live_in[k] = set(live)
    live_out = live_in[1:] + [set(head)]
    L1, L2 = name + '1', name + '2'
    out = [('lsr x16, x11, #1', cmt(br, 'four-leaf iterations: count / 2')),
           (f'cbz x16, {L1}f', cmt(br, 'no four-leaf iteration'))]
    for r in sorted(head):                          # after the cbz: a call without a four-leaf iteration skips them
        src = ops[max(k for k in range(i) if r in ops[k].defs)]
        out.append((f'dup v{r}.2d, v{r}.d[0]', cmt(src, f'd{r} also in lanes 2-3')))
    out.append((f'{name}:', None))
    nldr, k, temps = 0, 0, []
    while k < len(flat):
        o, t = flat[k]
        if o.kind in ('ld2', 'dop', 'trn'):
            out.append((widen(t), cmt(o)))
        elif o.kind == 'ldroff':
            nldr += 1
            if nldr == 1:
                assert t == 'ldr x3, [x12], #8', t
                out.append(('ldp x3, x13, [x12], #16', cmt(o, 'k: offsets[2t], offsets[2t+1]')))
                m = k + 1                           # the ldp writes x13 earlier than the two-leaf body's second ldr
                while flat[m][0].kind != 'ldroff':
                    assert not re.search(r'\bx13\b', flat[m][1]), ('four-leaf: x13 read before its ldr', flat[m][1])
                    m += 1
            else:
                assert nldr == 2 and t == 'ldr x13, [x12], #8', t
                out.append(('ldp x14, x15, [x12], #16', cmt(o, 'k+1: offsets[2t+2], offsets[2t+3]')))
        elif o.kind == 'add':
            m = re.fullmatch(r'add (x3|x13), x2, \1, lsl #2', t)
            assert m and nldr == 2, t
            x = NEXT_BLOCK[m.group(1)]
            out += [(t, cmt(o)), (f'add {x}, x2, {x}, lsl #2', cmt(o, 'k+1'))]
        elif o.kind == 'subs':
            assert t == 'subs x11, x11, #1', t
            out.append(('subs x16, x16, #1', cmt(o, 'four-leaf count')))
        else:
            lines, F = scatter(flat, k, live_in, live_out, cmt)
            out += lines; temps.append(F)
            k += 2
            continue
        k += 1
    assert nldr == 2, ('four-leaf: loop', name, 'loads', nldr, 'offsets[] entries')
    nbody = len(out) - out.index((f'{name}:', None)) - 1
    out.append((f'b.ne {name}b', cmt(br)))
    out.append((f'{L1}:', None))
    out.append((f'tbz x11, #0, {L2}f', cmt(br, 'odd count: one two-leaf iteration')))
    tail = [(t, cmt(o)) for o in body if o.kind != 'subs' for t in o.a64]
    out += tail
    out.append((f'{L2}:', None))
    rep = dict(name=name, block=block_of(lab.line), body=nbody + 1, tail=len(tail), dsplit=len(texts) + 1, temps=temps,
               dup=len(head))
    return out, rep

def four_leaf(ops, lin):
    """the lines (text, comment or None) of one function: every loop in the four-leaf form, every other op as the
    D-split code; and the loop reports"""
    out, reps, i = [], [], 0
    while i < len(ops):
        o = ops[i]
        back = [j for j in range(i + 1, len(ops)) if o.kind == 'label' and ops[j].kind == 'branch'
                and ops[j].target == o.name + 'b'] if o.kind == 'label' else []
        if back:
            lines, rep = four_leaf_loop(ops, lin, i, back[0])
            out += lines; reps.append(rep)
            i = back[0] + 1
            continue
        if o.kind == 'label':
            out.append((f'{o.name}:', None))
        else:
            out += [(x, cmt(o)) for x in o.a64]
        i += 1
    assert len(reps) == 3, ('four-leaf: expected the loops EE, OO and EE2, found', [r['name'] for r in reps])
    return out, reps

def exec_count4(lines, i0, i1):
    """concrete walk of the emitted lines with the plan's loop counts: executed A64 instructions of one call"""
    def target(lbl, n):
        nm = lbl[:-1]
        ks = [m for m, (t, c) in enumerate(lines) if c is None and t == nm + ':']
        return max(m for m in ks if m < n) if lbl.endswith('b') else min(m for m in ks if m > n)
    X, flags, cnt, n = {}, None, 0, 0
    while n < len(lines):
        t, c = lines[n]
        if c is None:
            n += 1; continue
        cnt += 1
        mn, _, rest = t.partition(' ')
        p = [x.strip() for x in rest.split(',')]
        if mn == 'ldr' and p[0] == 'x11' and p[-1] in ('#PLAN_I0]', '#PLAN_I1]'):
            X['x11'] = i0 if p[-1] == '#PLAN_I0]' else i1
        elif mn == 'lsr' and p[0] == 'x16':
            X['x16'] = X['x11'] >> 1
        elif mn == 'subs' and p[0] in ('x11', 'x16'):
            X[p[0]] -= 1; flags = X[p[0]]
        elif mn == 'cmp' and p[0] == 'x11':
            flags = X['x11'] - int(p[1].lstrip('#'))
        elif mn in ('b.ne', 'b.eq', 'cbz', 'tbz'):
            take = {'b.ne': lambda: flags != 0, 'b.eq': lambda: flags == 0, 'cbz': lambda: X[p[0]] == 0,
                    'tbz': lambda: (X[p[0]] >> int(p[1].lstrip('#'))) & 1 == 0}[mn]()
            if take:
                n = target(p[-1], n); continue
        elif mn == 'ret':
            break
        n += 1
    return cnt

# ---------------------------------------------------------------- driver
def block_of(ln):
    for b, a, z in BLOCKS:
        if a <= ln <= z: return b
    return None

def build(src, forward):
    instrs, branch = expand(src, forward)
    ops = lower(instrs)
    lin, lout = liveness(ops)
    vals = build_values(ops, lin, lout)
    assign_times(ops, lout)
    value_intervals(ops, vals, lin, lout)
    pin_live_at_labels(ops, vals, lin, lout)     # loop-carried values: home register, live to the back edge
    return ops, vals, lin, lout, branch

def pin_live_at_labels(ops, vals, lin, lout):
    cur = {}
    lab_pins = {}
    for i, o in enumerate(ops):
        if o.kind == 'label':
            lab_pins[o.name] = {d: cur[d] for d in lin[i]}
            for d, v in lab_pins[o.name].items():
                v.pinned = True
                assert v.name == d, ('value live at label under a renamed name', o, d)
        if o.kind == 'swp': cur[o.a], cur[o.b] = cur.get(o.b), cur.get(o.a)
        elif o.kind == 'mov': cur[o.a] = cur[o.b]
        else:
            for v in getattr(o, 'dvals', []):
                if v is not None: cur[v.name] = v
        if o.kind == 'branch' and o.target.endswith('b'):
            # back edge: the values live at the loop head must still be current, live to here
            for d, v in lab_pins[o.target[:-1]].items():
                assert cur[d] is v, ('loop-carried value redefined', o, d)
                v.last = max(v.last, o.t0)

# ---------------------------------------------------------------- asm-level symbolic checker
LP64_FIELD = {0: 'p->offsets', 8: 'p->ws', 16: 'p->oe_ws', 24: 'p->eo_ws', 32: 'p->ee_ws', 40: 'p->is',
              48: 'p->ws_is', 56: 'p->i0', 64: 'p->i1', 72: 'p->n_luts', 80: 'p->N', 88: 'p->lastlut'}
SYM_FIELD = {sym: PLAN_FIELD[k] for k, (sym, _) in PLAN.items()}
X_OF_A32 = {int(x[1:]): g for g, x in GPR.items()}          # A64 x number -> A32 name

def preprocess(path, include_dir, cpp):
    """(text, None): the .S as the assembler sees it after `<cpp> -E -P -I <include_dir>`; (None, error) on failure"""
    try:
        r = subprocess.run(shlex.split(cpp) + ['-E', '-P', '-x', 'assembler-with-cpp', '-I', include_dir, path],
                           capture_output=True, text=True)
    except OSError as ex:
        return None, f'{cpp}: {ex}'
    if r.returncode:
        return None, f'{cpp} -E failed: ' + ' '.join(r.stderr.split())[:200]
    return r.stdout, None

def form_findings(path, names):
    """the neon64_asm.h form, checked on the file text before preprocessing: #include "neon64_asm.h"; the plan
    offsets as `.equ PLAN_X, FFTS_PLAN_X` (exactly the fields of PLAN); one ffts_a64_func / ffts_a64_endfunc pair
    per function; no own symbol directive and no own .note.GNU-stack (both come from the macros)"""
    L = [re.sub(r'\s+', ' ', raw.split('//')[0].strip()) for raw in open(path, encoding='utf-8').read().split('\n')]
    f = []
    if '#include "neon64_asm.h"' not in L:
        f.append('not in the neon64_asm.h form: no #include "neon64_asm.h"')
    for l in L:
        if re.match(r'^\.(global|globl|type|size|hidden)\b', l) or re.match(r'^\.section \.note\.GNU-stack\b', l):
            f.append(f'not in the neon64_asm.h form: own directive "{l}"')
    equ = sorted(l for l in L if l.startswith('.equ '))
    want = sorted(f'.equ {sym}, FFTS_{sym}' for sym, _ in PLAN.values())
    if equ != want:
        f.append(f'plan offsets are not exactly the {len(want)} lines ".equ PLAN_X, FFTS_PLAN_X": {equ}')
    for n in names:
        a = [i for i, l in enumerate(L) if l == f'ffts_a64_func {n}']
        b = [i for i, l in enumerate(L) if l == f'ffts_a64_endfunc {n}']
        if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
            f.append(f'{n}: not exactly one ffts_a64_func ... ffts_a64_endfunc pair ({len(a)}, {len(b)})')
    return f

def parse_asm_function(text, name, path):
    """instruction list of one function of the preprocessed .S text, from `ffts_a64_func name` to `ffts_a64_endfunc`:
    [('label', l) | ('ins', text, line of the preprocessed text)]"""
    out, inside = [], False
    for k, raw in enumerate(text.split('\n'), 1):
        t = raw.split('//')[0].strip()
        if not t: continue
        if not inside:
            if re.fullmatch(r'ffts_a64_func\s+' + re.escape(name), t): inside = True
            continue
        if t.startswith(('ffts_a64_endfunc', 'ffts_a64_func', '.size')) or (t.startswith('.global') and inside and out): break
        while True:
            m = re.match(r'^([A-Za-z_.$0-9]+):\s*(.*)$', t)
            if not m: break
            out.append(('label', m.group(1))); t = m.group(2).strip()
        if not t or t.startswith('.'): continue
        out.append(('ins', re.sub(r'\s+', ' ', t), k))
    if not out: raise ValueError(f'function {name} (ffts_a64_func {name}) not found in {path}')
    return out

class ASim:
    """symbolic A32 (micro-ops) and A64 (text) execution recording every effect the checker compares"""
    @staticmethod
    def a32(path):
        D = {d: (('in', 'd', d, 0), ('in', 'd', d, 1)) for d in range(32)}
        G = {g: ('g', g) for g in GPR}
        st, ld, conds, flags = [], [], [], None
        for o in path:
            k = o.kind
            if k == 'dop':   D[o.d] = tuple((o.op, D[o.n][e], D[o.m][e]) for e in range(2))
            elif k == 'trn': x, y = D[o.x], D[o.y]; D[o.x], D[o.y] = (x[0], y[0]), (x[1], y[1])
            elif k == 'swp': D[o.a], D[o.b] = D[o.b], D[o.a]
            elif k == 'mov': D[o.a] = D[o.b]
            elif k in ('ld2', 'ld1'):
                b = G[o.base]; ld.append((b, 16))
                if k == 'ld2': D[o.defs[0]] = (('m', b, 0), ('m', b, 2)); D[o.defs[1]] = (('m', b, 1), ('m', b, 3))
                else:          D[o.defs[0]] = (('m', b, 0), ('m', b, 1)); D[o.defs[1]] = (('m', b, 2), ('m', b, 3))
                if o.post: G[o.base] = ('add', b, o.post)
            elif k in ('st2', 'stp'):
                a, c = o.uses; b = G[o.base]
                st.append((b, (D[a][0], D[c][0], D[a][1], D[c][1]) if k == 'st2' else (D[a][0], D[a][1], D[c][0], D[c][1])))
                G[o.base] = ('add', b, 16)
            elif k == 'ldrplan': G[o.rd] = ('plan', PLAN_FIELD[o.off], G[o.rn])
            elif k == 'ldroff':  G[o.rd] = ('off', G[o.rn]); G[o.rn] = ('next', G[o.rn])
            elif k == 'add':     G[o.rd] = ('add', G[o.rn], (G[o.rm], o.sh))
            elif k == 'subs':    G[o.rd] = ('dec', G[o.rn]); flags = G[o.rd]
            elif k == 'cmp':     flags = ('sub', G[o.rn], o.imm)
            elif k == 'branch':  conds.append((o.cond, flags))
        return dict(st=st, ld=ld, G=G, conds=conds)

    @staticmethod
    def a64(code, skip):
        """walk the A64 text: every backward branch is taken once per site, a forward conditional branch is
        taken iff skip (the same policy as paths()); returns the effects and a list of ABI/form violations"""
        V = {r: (('junk', r, 0), ('junk', r, 1)) for r in range(32)}
        V0 = dict(V)
        X = {f'x{i}': ('g', X_OF_A32[i]) if i in X_OF_A32 else ('xinit', i) for i in range(31)}
        sp, stack, st, ld, conds, flags, viol = 0, {}, [], [], [], None, []
        labels = [(j, c[1]) for j, c in enumerate(code) if c[0] == 'label']
        taken, i, n = defaultdict(int), 0, 0
        def reg(tok):
            tok = tok.strip()
            m = re.fullmatch(r'v(\d+)\.(\w+)', tok)
            if m:
                if m.group(2) not in ('2s', '8b'): viol.append(f'non-D-split arrangement .{m.group(2)}: {ins}')
                return int(m.group(1))
            m = re.fullmatch(r'd(\d+)', tok)
            if m: return int(m.group(1))
            viol.append(f'unexpected vector operand {tok}: {ins}'); return 0
        def wx(r, val):
            if r in ('xzr', 'wzr'): return
            if not re.fullmatch(r'x\d+', r): viol.append(f'non-64-bit GPR write {r}: {ins}'); return
            if int(r[1:]) >= 18: viol.append(f'writes {r} (x18-x30 must stay untouched): {ins}')
            X[r] = val
        def target(lbl, j):
            nm, d = lbl[:-1], lbl[-1]
            if d == 'b': return max(k for k, l in labels if l == nm and k < j)
            if d == 'f': return min(k for k, l in labels if l == nm and k > j)
            return [k for k, l in labels if l == lbl][0]
        while i < len(code):
            n += 1
            if n > 100000: viol.append('walk did not terminate'); break
            c = code[i]
            if c[0] == 'label': i += 1; continue
            ins = c[1]; mn, _, rest = ins.partition(' ')
            ops_ = [x.strip() for x in re.split(r',(?![^\[]*\])(?![^{]*\})', rest)] if rest else []
            if mn in ('fadd', 'fsub', 'fmul'):
                d, a, b = [reg(x) for x in ops_]; V[d] = tuple((mn, V[a][e], V[b][e]) for e in range(2))
            elif mn in ('trn1', 'trn2', 'zip1', 'zip2'):
                d, a, b = [reg(x) for x in ops_]; q = 0 if mn.endswith('1') else 1; V[d] = (V[a][q], V[b][q])
            elif mn == 'mov' and ops_[0].startswith('v'):
                d, a = [reg(x) for x in ops_]; V[d] = V[a]
            elif mn == 'orr' and ops_[0].startswith('v'):
                d, a, b = [reg(x) for x in ops_]
                if a != b: viol.append(f'orr with different sources: {ins}')
                V[d] = V[a]
            elif mn in ('ld1', 'ld2', 'ldp', 'ldr') and (ops_[0].startswith('{') or re.fullmatch(r'[dq]\d+', ops_[0])):
                mm = re.match(r'^\{?(.*?)\}?,\s*\[(x\d+|sp)(?:,\s*#(-?\w+))?\](!?)(?:,\s*#(-?\d+))?$', rest)
                regs = [reg(x) for x in mm.group(1).split(',')]; base = mm.group(2)
                if base == 'sp':
                    off = int(mm.group(3) or 0)
                    if mm.group(4): sp += off; off = 0
                    for j, r in enumerate(regs):
                        V[r] = stack.get(sp + off + 8 * j, (('stack?', sp + off + 8 * j), None))
                    if mm.group(5): sp += int(mm.group(5))
                else:
                    if mm.group(3) or mm.group(4): viol.append(f'unexpected addressing: {ins}')
                    b = X[base]; nb = 8 * len(regs); ld.append((b, nb))
                    if mn == 'ld2':
                        if len(regs) != 2 or regs[1] != (regs[0] + 1) % 32: viol.append(f'ld2 list: {ins}')
                        V[regs[0]] = (('m', b, 0), ('m', b, 2)); V[regs[1]] = (('m', b, 1), ('m', b, 3))
                    else:
                        for j, r in enumerate(regs): V[r] = (('m', b, 2 * j), ('m', b, 2 * j + 1))
                    if mm.group(5): X[base] = ('add', b, int(mm.group(5)))
            elif mn in ('st2', 'stp', 'st1', 'str') and (ops_[0].startswith('{') or re.fullmatch(r'[dq]\d+', ops_[0])):
                mm = re.match(r'^\{?(.*?)\}?,\s*\[(x\d+|sp)(?:,\s*#(-?\w+))?\](!?)(?:,\s*#(-?\d+))?$', rest)
                regs = [reg(x) for x in mm.group(1).split(',')]; base = mm.group(2)
                if base == 'sp':
                    off = int(mm.group(3) or 0)
                    if mm.group(4): sp += off; off = 0
                    for j, r in enumerate(regs): stack[sp + off + 8 * j] = V[r]
                    if mm.group(5): sp += int(mm.group(5))
                else:
                    if mm.group(3) or mm.group(4): viol.append(f'unexpected addressing: {ins}')
                    b = X[base]
                    if mn == 'st2':
                        if len(regs) != 2 or regs[1] != (regs[0] + 1) % 32: viol.append(f'st2 list: {ins}')
                        a_, c_ = regs; st.append((b, (V[a_][0], V[c_][0], V[a_][1], V[c_][1])))
                    else:
                        if len(regs) != 2: viol.append(f'store of {len(regs)} registers: {ins}')
                        a_, c_ = regs[0], regs[-1]; st.append((b, (V[a_][0], V[a_][1], V[c_][0], V[c_][1])))
                    X[base] = ('add', b, int(mm.group(5))) if mm.group(5) else b
                    if not mm.group(5): viol.append(f'store without post-increment: {ins}')
            elif mn == 'ldr':
                mm = re.match(r'^(x\d+),\s*\[(x\d+)\],\s*#(\d+)$', rest)
                if mm:
                    stride = int(mm.group(3)); b = X[mm.group(2)]
                    wx(mm.group(1), ('off', b) if stride == 8 else ('off', b, 'stride', stride))
                    X[mm.group(2)] = ('next', b) if stride == 8 else ('next', b, 'stride', stride)
                else:
                    mm = re.match(r'^(x\d+),\s*\[(x\d+)(?:,\s*#(\w+))?\]$', rest)
                    f = mm.group(3) or '0'
                    fld = SYM_FIELD.get(f) or LP64_FIELD.get(int(f, 0) if re.fullmatch(r'-?\d+|0x[0-9a-f]+', f) else -1, f'?{f}')
                    wx(mm.group(1), ('plan', fld, X[mm.group(2)]))
            elif mn == 'add':
                p = ops_; sh = int(p[3].split('#')[1]) if len(p) == 4 else None
                if len(p) == 3 and p[2].startswith('#'): wx(p[0], ('add', X[p[1]], int(p[2][1:])))
                else: wx(p[0], ('add', X[p[1]], (X[p[2]], sh)))
            elif mn == 'subs':
                p = ops_
                if p[2] != '#1': viol.append(f'unexpected subs: {ins}')
                wx(p[0], ('dec', X[p[1]])); flags = X[p[0]]
            elif mn == 'cmp':
                flags = ('sub', X[ops_[0]], int(ops_[1].lstrip('#'), 0))
            elif mn in ('b.ne', 'b.eq', 'cbz', 'cbnz'):
                if mn in ('cbz', 'cbnz'):
                    conds.append(('eq' if mn == 'cbz' else 'ne', ('sub', X[ops_[0]], 0))); lbl = ops_[1]
                else:
                    conds.append((mn[2:], flags)); lbl = ops_[0]
                j = target(lbl, i)
                if j < i:
                    if taken[i] < 1: taken[i] += 1; i = j; continue
                elif skip:
                    i = j; continue
            elif mn == 'ret':
                break
            elif mn == 'nop':
                pass
            else:
                viol.append(f'unhandled instruction: {ins}')
            i += 1
        if sp != 0: viol.append(f'SP not restored: {sp:+d}')
        for r in range(8, 16):
            if V[r] != V0[r]: viol.append(f'd{r} (callee-saved low 64 bits) not restored')
        return dict(st=st, ld=ld, X=X, conds=conds, viol=viol)

def check_asm(src, path, prefix, include_dir, cpp):
    """returns a list of findings (empty = equivalent to the A32 source on both control paths, both directions,
    and in the neon64_asm.h form)"""
    find = form_findings(path, [f'{prefix}_{FUNC}_{d}' for d in 'fi'])
    text, err = preprocess(path, include_dir, cpp)
    if err: return find + [err]
    for fwd in (True, False):
        name = f'{prefix}_{FUNC}_{"f" if fwd else "i"}'
        try:
            code = parse_asm_function(text, name, path)
        except ValueError as ex:
            find.append(str(ex)); continue
        ops = lower(expand(src, fwd)[0])
        for pi, p in enumerate(paths(ops)):
            tag = f'{name} path {"skip" if pi else "full"}'
            A = ASim.a32(p)
            try:
                B = ASim.a64(code, skip=bool(pi))
            except Exception as ex:                       # malformed operand etc.
                find.append(f'{tag}: simulation error {type(ex).__name__}: {ex}'); continue
            find += [f'{tag}: {v}' for v in dict.fromkeys(B['viol'])]
            if len(A['st']) != len(B['st']): find.append(f'{tag}: {len(A["st"])} A32 stores vs {len(B["st"])} A64 stores')
            for k, (a, b) in enumerate(zip(A['st'], B['st'])):
                if a != b: find.append(f'{tag}: store #{k} differs (address or lane contents/operand order)'); break
            if sorted(map(repr, A['ld'])) != sorted(map(repr, B['ld'])):
                find.append(f'{tag}: vector-load footprint differs ({len(A["ld"])} A32 loads, {len(B["ld"])} A64 loads, '
                            f'{sum(n for _, n in A["ld"])} vs {sum(n for _, n in B["ld"])} bytes)')
            if A['conds'] != B['conds']: find.append(f'{tag}: branch conditions differ')
            for g, x in GPR.items():
                if A['G'][g] != B['X'][x]: find.append(f'{tag}: final {x} differs from A32 {g}')
    return find

def check_asm_main(src, path, prefix, include_dir, cpp, quiet=False):
    f = check_asm(src, path, prefix, include_dir, cpp)
    if not quiet or f:
        print(f'check-asm {os.path.basename(path)} {prefix}_{FUNC}_{{f,i}}: ' + ('EQUIVALENT (stores, load footprint, GPR effects, '
              'branch conditions; d8-d15/SP restored; x18-x30 untouched; .2s only), 2 directions x 2 control paths; '
              'neon64_asm.h form'
              if not f else f'{len(f)} finding(s)'))
        for x in f[:12]: print('   ' + x)
    return 1 if f else 0

# ---------------------------------------------------------------- executed-instruction counts and live ranges
def a32_len(ops):
    """A32 instructions per op: 1 for the first micro-op of each source line, 0 for labels and later micro-ops"""
    n, prev = [], None
    for o in ops:
        n.append(0 if o.kind == 'label' or o.line == prev else 1); prev = o.line
    return n

def exec_count(ops, i0, i1):
    """concrete walk with the plan's loop counts: executed (A32, A64) instructions of one call"""
    n32 = a32_len(ops); c32 = c64 = 0; x11 = None; flags = None; i = 0
    while i < len(ops):
        o = ops[i]; c32 += n32[i]; c64 += sum(1 for x in o.a64 if not x.endswith(':'))
        if o.kind == 'ldrplan' and o.rd == 'r11' and o.off in (28, 32): x11 = i0 if o.off == 28 else i1
        elif o.kind == 'subs': x11 -= 1; flags = x11
        elif o.kind == 'cmp': flags = x11 - o.imm
        elif o.kind == 'branch':
            take = (flags != 0) if o.cond == 'ne' else (flags == 0)
            if take:
                nm = o.target[:-1]
                i = (max(k for k in range(i) if ops[k].kind == 'label' and ops[k].name == nm) if o.target.endswith('b')
                     else min(k for k in range(i + 1, len(ops)) if ops[k].kind == 'label' and ops[k].name == nm)); continue
        i += 1
    return c32, c64

def write_extra(a, src, R, nswap):
    F = R[True]; ops = F['ops']; out = []
    out.append(f'function {FUNC}: allocation mode {"strict (only vtrn outputs leave their home register)" if F["strict"] else "RELAXED"}; '
               f'fadd<->fsub differences fwd vs inv: {nswap}')
    # per-block static counts and per-iteration counts (label .. back edge)
    n32 = a32_len(ops)
    out.append('the two-leaf D-split code (the loops before their four-leaf form; the seams, prologue and epilogue as '
               'emitted), static instructions per block (A32 / A64):')
    for b, a0, a1 in BLOCKS:
        s32 = sum(n32[i] for i, o in enumerate(ops) if a0 <= o.line <= a1)
        s64 = sum(len([x for x in o.a64 if not x.endswith(':')]) for o in ops if a0 <= o.line <= a1)
        out.append(f'  {b:26s} {s32:4d} / {s64:4d}')
    loops = []
    for i, o in enumerate(ops):
        if o.kind == 'branch' and o.target.endswith('b'):
            j = max(k for k in range(i) if ops[k].kind == 'label' and ops[k].name == o.target[:-1])
            loops.append((o.target[:-1], ops[j].line, o.line, sum(n32[j:i + 1]),
                          sum(len([x for x in q.a64 if not x.endswith(':')]) for q in ops[j:i + 1])))
    out.append('loop bodies (label .. back-edge branch), per iteration A32 / A64:')
    for nm, l0, l1, c32, c64 in loops: out.append(f'  {nm}: lines {l0}-{l1}: {c32} / {c64}')
    # executed counts: closed form from a concrete walk at three points, then checked at more points
    pts = [(1, 1), (2, 1), (1, 2), (3, 0), (4, 0)]
    vals = {p: exec_count(ops, *p) for p in pts}
    form = []
    for k in (0, 1):
        b = vals[(2, 1)][k] - vals[(1, 1)][k]; c = vals[(1, 2)][k] - vals[(1, 1)][k]; a0 = vals[(1, 1)][k] - b - c
        z = vals[(3, 0)][k] - 3 * b
        form.append((a0, b, c, z))
    for p in [(5, 5), (21, 21), (85, 85), (341, 341), (1365, 1365), (5461, 5461), (11, 10), (43, 42), (15, 0), (1, 7)]:
        v = exec_count(ops, *p)
        for k in (0, 1):
            a0, b, c, z = form[k]
            assert v[k] == (a0 + b * p[0] + c * p[1] if p[1] else z + b * p[0]), ('formula', p, k, v)
    for k, nm in ((0, 'A32'), (1, 'A64')):
        a0, b, c, z = form[k]
        out.append(f'executed {nm} per call: {a0} + {b}*i0 + {c}*i1 (i1 > 0);  {z} + {b}*i0 (i1 == 0)')
    out.append('executed per call at the real plans (i0, i1):  N  i0  i1  A32  A64  ratio')
    reals = [(64, 1, 1), (256, 5, 5), (1024, 21, 21), (4096, 85, 85), (16384, 341, 341), (65536, 1365, 1365), (262144, 5461, 5461)] \
        if FUNC == 'e' else [(32, 1, 0), (128, 3, 2), (512, 11, 10), (2048, 43, 42), (8192, 171, 170), (32768, 683, 682), (131072, 2731, 2730)]
    for N, i0, i1 in reals:
        c32, c64 = exec_count(ops, i0, i1)
        out.append(f'  {N:7d} {i0:5d} {i1:5d} {c32:8d} {c64:8d}  {c64 / c32:.3f}')
    out.append('executed A64 per call of the emitted four-leaf code at the real plans:  N  i0  i1  two-leaf  four-leaf  ratio')
    for N, i0, i1 in reals:
        c2, c4 = exec_count(ops, i0, i1)[1], exec_count4(F['lines'], i0, i1)
        out.append(f'  {N:7d} {i0:5d} {i1:5d} {c2:8d} {c4:8d}  {c4 / c2:.3f}')
    out.append('exec-count probe points (i0 i1 A32 A64):')
    for p in [(1, 1), (5, 5), (21, 21), (3, 0), (15, 0), (1, 7)]:
        out.append(f'  EXEC {p[0]} {p[1]} {exec_count(ops, *p)[0]} {exec_count(ops, *p)[1]}')
    # live ranges of the values that are not in their home register, and long-lived trn outputs
    vals_ = F['vals']; line_at = {}
    for o in ops:
        for t in range(o.t0, o.t0 + max(o.ninstr, 1)): line_at[t] = o.line
    out.append('values not in their home register: def line -> last-use line (A64 instruction distance)')
    for v in vals_:
        if v.reg is not None and v.reg != v.name:
            out.append(f'  d{v.name}\' @v{v.reg}: {v.op.line} -> {line_at.get(v.last, "?")} ({v.last - v.deftime})')
    out.append('vtrn outputs live for more than 12 A64 instructions (home or not):')
    for v in vals_:
        if v.kind == 'trn' and v.reg is not None and v.last - v.deftime > 12:
            out.append(f'  d{v.name}\' @v{v.reg}: {v.op.line} -> {line_at.get(v.last, "?")} ({v.last - v.deftime})')
    # pressure peaks per block
    for b, a0, a1 in BLOCKS:
        ts = [o.t0 for o in ops if a0 <= o.line <= a1]
        if not ts: continue
        t0, t1 = min(ts), max(o.t0 + max(o.ninstr, 1) for o in ops if a0 <= o.line <= a1)
        best, at = -1, None
        for t in range(t0, t1):
            live = sum(1 for v in vals_ if v.reg is not None and v.deftime <= t < v.last)
            if live > best: best, at = live, t
        out.append(f'pressure peak {b:26s} {best:2d} live values at line {line_at.get(at)}')
    pre = '' if FUNC == 'o' else f'{FUNC}_'
    open(os.path.join(a.out, pre + 'extra.txt'), 'w').write('\n'.join(out) + '\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--out', default=None)
    ap.add_argument('--func', default='o', choices=sorted(FUNCS))
    ap.add_argument('--prefix', default=None)
    ap.add_argument('--check-asm', default=None, help='symbolically check <prefix>_<func>_{f,i} in this .S file')
    ap.add_argument('--include-dir', default=None, help='directory of neon64_asm.h and ffts_asm_offsets.h '
                    '(default: src/ of this tree)')
    ap.add_argument('--cpp', default='gcc', help='C preprocessor driver for --check-asm (default gcc)')
    a = ap.parse_args()
    select(a.func)
    if a.prefix is None: a.prefix = FUNCS[a.func]['prefix']
    if a.include_dir is None:
        a.include_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
    src = read_src(a.src)
    if a.check_asm:
        sys.exit(check_asm_main(src, a.check_asm, a.prefix, a.include_dir, a.cpp))
    if a.out is None: ap.error('--out is required')
    check_offsets_header(os.path.join(a.include_dir, 'ffts_asm_offsets.h'))
    os.makedirs(a.out, exist_ok=True)
    R = {}
    for fwd in (True, False):
        ops, vals, lin, lout, branch = build(src, fwd)
        al = Alloc(ops, vals, lin, lout)
        steps = al.run()
        al_strict = al.strict
        emit(ops, fwd)
        selfcheck(ops)                      # the two-leaf code: the tails, the seams, prologue and epilogue
        lines, reps = four_leaf(ops, lin)
        R[fwd] = dict(ops=ops, vals=vals, lin=lin, lout=lout, branch=branch, steps=steps, strict=al_strict,
                      lines=lines, reps=reps)
    # forward/inverse must have identical register assignment; only fadd<->fsub may differ
    f_ops, i_ops = R[True]['ops'], R[False]['ops']
    assert len(f_ops) == len(i_ops)
    nswap = 0
    for of, oi in zip(f_ops, i_ops):
        assert len(of.a64) == len(oi.a64)
        for x, y in zip(of.a64, oi.a64):
            if x != y:
                assert {x.split()[0], y.split()[0]} == {'fadd', 'fsub'} and x.split(None, 1)[1] == y.split(None, 1)[1], (x, y)
                nswap += 1
    # the same for the four-leaf lines (the scatter temporaries follow the register liveness, which f and i share)
    f_l, i_l = R[True]['lines'], R[False]['lines']
    assert len(f_l) == len(i_l)
    for (x, _), (y, _) in zip(f_l, i_l):
        assert x == y or ({x.split()[0], y.split()[0]} == {'fadd', 'fsub'} and x.split(None, 1)[1] == y.split(None, 1)[1]), (x, y)
    write_outputs(a, src, R, nswap)
    write_extra(a, src, R, nswap)
    # the emitted .S is four-leaf: --check-asm (two-leaf D-split form only) cannot check it; regen.sh runs check_eo.py

def check_offsets_header(path):
    """the generator's LP64 plan offsets (PLAN) must equal the __aarch64__ block of ffts_asm_offsets.h, which the
    emitted `.equ PLAN_X, FFTS_PLAN_X` lines refer to; exit on any difference"""
    H, in_a64 = {}, False
    try:
        lines = open(path, encoding='utf-8').read().split('\n')
    except OSError as ex:
        raise SystemExit(f'gen_dsplit: cannot read {path}: {ex}')
    for l in lines:
        if l.startswith('#if defined(__aarch64__)'): in_a64 = True; continue
        if l.startswith(('#elif', '#else', '#endif')): in_a64 = False; continue
        m = re.match(r'#define (FFTS_PLAN_\w+)\s+(\d+)', l)
        if m and in_a64: H[m.group(1)] = int(m.group(2))
    want = {f'FFTS_{sym}': off for sym, off in PLAN.values()}
    if H != want:
        diff = sorted(f'{k}: generator {want.get(k)}, header {H.get(k)}' for k in set(H) | set(want) if H.get(k) != want.get(k))
        raise SystemExit(f'gen_dsplit: LP64 plan offsets differ from {path}: ' + '; '.join(diff))

def isa_cite(o):
    k = o.kind
    return {
        'dop': {'fadd': '[A64 fadd_advsimd.txt:87]', 'fsub': '[A64 fsub_advsimd.txt:87]', 'fmul': '[A64 fmul_advsimd_vec.txt:87]'}[getattr(o, 'op', 'fadd')],
        'ld2': '[A64 ld2_advsimd_mult.txt:48,106]', 'ld1': '[A64 ld1_advsimd_mult.txt:175]',
        'trn': '[A64 trn1_advsimd.txt:72], [A64 trn2_advsimd.txt:72]', 'st2': '[A64 st2_advsimd_mult.txt:46,104]',
        'stp': '[A64 stp_fpsimd.txt:38,137]', 'ldrplan': '[A64 ldr_imm_gen.txt:104]', 'ldroff': '[A64 ldr_imm_gen.txt:36,104]',
        'add': '[A64 add_addsub_shift.txt:77]', 'subs': '[A64 subs_addsub_imm.txt:72]', 'cmp': '[A64 cmp_subs_addsub_imm.txt:74]',
        'branch': '[A64 b_cond.txt:74]', 'swp': 'rename, no A64 instruction', 'mov': 'rename, no A64 instruction',
        'prologue2': '[A64 stp_fpsimd.txt:60,137]', 'epilogue2': '[A64 ldp_fpsimd.txt:38,139]', 'epilogue': '[A64 ret.txt:37]',
        'prologue': 'no A64 instruction', 'label': '-',
    }[k]

ISA32 = {'vld2.32': 'vld2_m.txt:224', 'vld1.32': 'vld1_m.txt:324', 'vst2.32': 'vst2_m.txt:224', 'vst1.32': 'vst1_m.txt:324',
         'vstmia': 'vstm.txt:209', 'vadd.f32': 'vadd_f.txt:179', 'vsub.f32': 'vsub_f.txt:179', 'vmul.f32': 'vmul_f.txt:179',
         'vtrn.32': 'vtrn.txt:98', 'vswp': 'vswp.txt:86', 'vorr': 'vorr_r.txt:102', 'ldr': 'ldr_i.txt:188',
         'add': 'add_r.txt:198', 'subs': 'sub_i.txt:189', 'cmp': 'cmp_i.txt:90', 'bne': 'b.txt:131', 'beq': 'b.txt:131',
         'push': 'push.txt:61', 'pop': 'pop_ldm.txt:94', 'vpush': 'vpush_vstm.txt:117', 'vpop': 'vpop_vldm.txt:117'}
def isa32_cite(t):
    m = t.split()[0]
    return f'[ISA32 {ISA32[m]}]' if m in ISA32 else '-'

def half(d):
    return f'q{d // 2}.{"hi" if d & 1 else "lo"}'

def loc(v):
    return f"d{v.name}'@v{v.reg}" if v.reg != v.name else None

def row_notes(ops):
    if not ops: return []
    k = ops[0].kind; n = []
    if k == 'dop':
        o0 = ops[0]
        if o0.nparts == 2:
            n.append('Q op → 2 × .2s (one per D half, lane-wise, halves independent)')
        else:
            n.append(f'D op: d{o0.d}={half(o0.d)} ← d{o0.n}={half(o0.n)} {"+-*"[["fadd","fsub","fmul"].index(o0.op)]} d{o0.m}={half(o0.m)}; 1 × .2s')
        r = [loc(v) for o in ops for v in list(o.uvals) + o.dvals if loc(v)]
        if r: n.append('renamed operands: ' + ', '.join(dict.fromkeys(r)))
    elif k == 'trn':
        for o in ops:
            X, Y = o.dvals; sx, sy = o.uvals
            src = f'd{o.x}@v{sx.reg}, d{o.y}@v{sy.reg}'
            if X is not None and Y is not None:
                n.append(f"pair ({src}): d{o.x}'→v{X.reg}, d{o.y}'→v{Y.reg}, {'trn1' if o.first == 0 else 'trn2'} first")
            elif X is not None:
                n.append(f"pair ({src}): d{o.x}'→v{X.reg}; d{o.y}' dead, not materialised")
            else:
                n.append(f"pair ({src}): d{o.y}'→v{Y.reg}; d{o.x}' dead, not materialised")
    elif k == 'swp':
        o = ops[0]; A, Bv = o.after
        n.append(f'rename only: d{o.a} now read from v{A.reg}, d{o.b} from v{Bv.reg}; both consumed by the next store')
    elif k == 'mov':
        o = ops[0]; (A,) = o.after
        n.append(f'rename only: d{o.a} := value in v{A.reg} (d{o.b} not read again before it is rewritten)')
    elif k in ('st2', 'stp'):
        r = [f'd{d}←v{v.reg}' for o in ops for d, v in zip(o.uses, o.uvals) if v.reg != d]
        if k == 'st2': n.append('vst2 {qA,qB} = pairs (d2A+r, d2B+r), r = 0,1; operands must be Vt, Vt+1')
        else: n.append('D registers stored in list order, 2 per stp (any register numbers)')
        if r: n.append('slots read from renamed registers: ' + ', '.join(r))
    elif k in ('ld2',):
        n.append('d2N, d2N+1 → consecutive Vt, Vt+1 (home registers v2N, v2N+1)')
    elif k == 'ld1':
        n.append('2 × 64-bit, consecutive registers; no de-interleave' if ops[0].post else 'twiddles, 2 × 64-bit; no writeback')
    elif k == 'subs':
        n.append('only NZCV writer in the loop body; ld/st/fadd/trn/add do not write flags')
    elif k == 'branch':
        n.append('do-while back edge' if ops[0].target.endswith('b') else 'i1 == 0 skip (cbz x11 is an equivalent 1-instruction form)')
    elif k == 'epilogue':
        n.append('x30 never written in the body, so no reload; frame already popped by the ldp above')
    return n

def class_counts(ops, a0, a1):
    c = OrderedDict()
    for o in ops:
        if not (a0 <= o.line <= a1): continue
        for x in o.a64:
            if x.endswith(':'): continue
            m = x.split()[0]
            m = {'fadd': 'fadd/fsub', 'fsub': 'fadd/fsub', 'trn1': 'trn1/trn2', 'trn2': 'trn1/trn2', 'b.ne': 'b.cond', 'b.eq': 'b.cond'}.get(m, m)
            c[m] = c.get(m, 0) + 1
    return c

def write_outputs(a, src, R, nswap):
    F, I = R[True], R[False]
    # ---- per-line rows, source order, both branches
    byline = {}
    for fwd, r in ((True, F), (False, I)):
        for o in r['ops']:
            byline.setdefault((o.line, fwd), []).append(o)
    rows = []
    cur_block = None
    counts = OrderedDict((b, [0, 0]) for b, _, _ in BLOCKS)   # A32 instrs, A64 instrs (forward)
    counts_i = OrderedDict((b, [0, 0]) for b, _, _ in BLOCKS)
    for ln in range(FIRST, LAST + 1):
        t = strip(src[ln])
        if not t or t.startswith(('#', '.macro', '.endm', '.align', '.globl', '.if', '.else', '.endif')):
            continue
        if re.match(LABEL_RE, t):
            continue
        br = F['branch'].get(ln)
        fwd = (br != 'inv')
        ops = byline.get((ln, fwd), [])
        blk = block_of(ln)
        if blk != cur_block:
            rows.append(f'| | **{blk}** | | | |'); cur_block = blk
        a64 = []
        notes = []
        for o in ops:
            a64 += o.a64
            if o.note and o.note not in notes: notes.append(o.note)
        cite = '-' if (not ops or all(o.kind == 'label' for o in ops)) else (isa32_cite(t) + ' → ' + ', '.join(dict.fromkeys(isa_cite(o) for o in ops)))
        notes += row_notes(ops)
        brtag = {'fwd': ' (fwd)', 'inv': ' (inv)'}.get(br, '')
        rows.append(f'| {ln}{brtag} | `{t}` | ' + ('<br>'.join(f'`{x}`' for x in a64) if a64 else '— (0 instructions)')
                    + f' | {cite} | ' + '; '.join(notes) + ' |')
        if br in (None, 'fwd'):
            counts[blk][0] += 1; counts[blk][1] += len([x for x in a64 if not x.endswith(':')])
        if br in (None, 'inv'):
            ops_i = byline.get((ln, False), [])
            a64i = [x for o in ops_i for x in o.a64]
            counts_i[blk][0] += 1; counts_i[blk][1] += len([x for x in a64i if not x.endswith(':')])
    # labels do not count as instructions; remove label lines from A32 counts
    for cdict in (counts, counts_i):
        for b in cdict:
            pass
    pre = '' if FUNC == 'o' else f'{FUNC}_'
    open(os.path.join(a.out, pre + 'mapping_rows.md'), 'w').write('\n'.join(rows) + '\n')

    # ---- .S in the neon64_asm.h form; every instruction line as before
    lic = re.match(r'/\*.*?\*/', open(a.src, encoding='utf-8').read(), re.S)
    if not lic: raise SystemExit(f'gen_dsplit: no licence notice at the top of {a.src}')
    S = ['// SPDX-License-Identifier: BSD-3-Clause', f'// {NEW_COPYRIGHT}', lic.group(0),
         '// generated by tools/neon64/gen_dsplit.py from tools/upstream/neon_static.s; do not edit',
         f'// {a.prefix}_{FUNC}_{{f,i}}: src/neon_static.s:{FIRST}-{LAST}@b22d839, D-split mapping (each A32 D register '
         'in its own V register, used as .2s); the loops EE, OO and EE2 run two A32 iterations per iteration on .4s '
         '(iteration k in lanes 0-1, k+1 in lanes 2-3) and, for an odd count, one two-leaf iteration (the tail)',
         '#include "neon64_asm.h"',
         '\t.arch armv8-a', '\t.text']
    for k, (sym, off) in sorted(PLAN.items()):
        S.append(f'\t.equ {sym}, FFTS_{sym}')
    for fwd, r in ((True, F), (False, I)):
        name = f'{a.prefix}_{FUNC}_{"f" if fwd else "i"}'
        S += ['', f'\tffts_a64_func {name}']
        for x, c in r['lines']:
            S.append(x if c is None else f'\t{x:<44}// {c}')
        S.append(f'\tffts_a64_endfunc {name}')
    open(os.path.join(a.out, f'{FUNC}_dsplit.S'), 'w', encoding='utf-8').write('\n'.join(S) + '\n')

    # ---- stats
    out = []
    out.append(f'search steps: fwd {F["steps"]}, inv {I["steps"]}; fadd<->fsub differences fwd vs inv: {nswap}')
    out.append('per block (forward expansion; inverse identical): A32 instructions (labels excluded) / A64 instructions')
    tot = [0, 0]
    for b in counts:
        a32 = counts[b][0]
        # subtract label lines
        labs = sum(1 for o in F['ops'] if o.kind == 'label' and block_of(o.line) == b)
        out.append(f'  {b:24s} {a32 - labs:4d} -> {counts[b][1]:4d}    (inv: {counts_i[b][0] - labs} -> {counts_i[b][1]})')
        tot[0] += a32 - labs; tot[1] += counts[b][1]
    out.append(f'  {"total":24s} {tot[0]:4d} -> {tot[1]:4d}')
    # register pressure: max number of simultaneously live values per block
    ops = F['ops']; vals = F['vals']
    tmax = max(o.t0 + o.ninstr for o in ops)
    for b, a0, a1 in BLOCKS:
        ts = [o.t0 for o in ops if a0 <= o.line <= a1]
        if not ts: continue
        t0, t1 = min(ts), max(o.t0 + max(o.ninstr, 1) for o in ops if a0 <= o.line <= a1)
        best = 0
        for t in range(t0, t1):
            live = [v for v in vals if v.reg is not None and v.deftime <= t < v.last]
            best = max(best, len(live))
        regs = sorted({v.reg for v in vals if v.reg is not None and any(a0 <= u.line <= a1 for u in v.uses + [v.op])})
        out.append(f'  pressure {b:24s} max live values {best:2d}; V regs touched {len(regs)}')
    out.append('A64 instruction classes per block (forward):')
    for b, a0, a1 in BLOCKS:
        out.append(f'  {b:24s} ' + ', '.join(f'{k} {v}' for k, v in class_counts(ops, a0, a1).items()))
    ren = [(v.op.line, v.name, v.reg) for v in vals if v.reg is not None and v.reg != v.name]
    out.append(f'values not in their home register: {len(ren)}')
    for ln, n, r in ren:
        out.append(f'  line {ln}: d{n} -> v{r}')
    used = sorted({v.reg for v in vals if v.reg is not None})
    out.append(f'V registers used: {len(used)}: {used}')
    out.append(f'callee-saved V (low 64 bits) used: {[r for r in used if 8 <= r <= 15]}')
    trn_dead = [(o.line, o.x, o.y, o.live) for o in ops if o.kind == 'trn' and o.ninstr == 1]
    out.append(f'trn pairs with one dead output (1 instruction): {len(trn_dead)}: {trn_dead}')
    out.append('four-leaf loops (forward; inverse identical): A64 instructions of the four-leaf body (with b.ne), of the '
               'two-leaf body it widens (with subs and b.ne) and of the tail; dup; the scatter temporaries per vst2')
    for r in F['reps']:
        out.append(f'  {r["block"]:24s} four-leaf body {r["body"]:3d}, two-leaf body {r["dsplit"]:3d}, tail {r["tail"]:3d}, '
                   f'dup {r["dup"]}, temporaries {" ".join("v%d" % t for t in r["temps"])}')
    open(os.path.join(a.out, pre + 'stats.txt'), 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))

if __name__ == '__main__':
    main()
