#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""variants.py - the fixtures and plants of tools/neon64/check_eo.py, the final-state checker of the e and o leaf
kernels (gate stage S8).

Each variant is derived from a committed kernel source, src/neon64_static_e.S or src/neon64_static_o.S, by
deterministic edits, so it tracks the kernel: an edit that does not apply exactly (an anchor that matches no
instruction or more than one, a loop that does not have the expected form, a register the transformation needs that
the kernel already uses) is an error, never a silent pass. run_gate.sh writes the variants into its work directory;
none is committed and none is built into a library.

usage:
  variants.py list                          one line "<name> fixture|plant e|o" per variant
  variants.py make <name> <in.S> <out.S>    writes the variant of the kernel source in.S (the e or o source, as list
                                            says); exit 1 with the reason on stderr if an edit does not apply

Transformations (all four functions of the kernel):
  unroll   every loop (EE, OO, EE2) unrolled twice at the A64 level, still .2s: on entry "cmp x11, #1; b.eq <tail>";
           the loop body loads the four offsets[] entries of iterations k and k+1 with two ldp into x3, x13, x14, x15
           and forms their four block addresses, then runs body k (stores through x3, x13) and body k+1 (stores
           through x14, x15) without their offsets loads and subs, then "sub x11, x11, #2; cbz x11, <done>;
           sub x17, x11, #1; cbnz x17, <loop>"; the tail <7L> is the original body (a two-leaf iteration for an odd
           count), <8L> is done
  sink     every post-indexed store of every basic block moved down as far as its registers allow (past loads and
           stores of other streams and blocks, so the order of independent accesses changes)
  lanes    on the unrolled OO loop (label 2), with v28-v31 and x16 free: the first ld2 pair of body k and its copy in
           body k+1 become one "ld2 {v28.4s, v29.4s}, [x], x16" (x16 = 32, set before the loop) and element moves
           (k: zip1/uzp1 .2d of lanes 0-1; k+1: ext .16b #8 and dup .2d of lanes 2-3); the first st2 of body k becomes
           zip1 .4s + st1 .4s, that of body k+1 ext .16b #8 twice + zip2 .4s + st1 .4s; in the tail the first ld2
           loads v28, v29 (.2s) and moves lanes 0-1 with ins .d and mov .8b, and the first st2 becomes mov .8b twice,
           ext .8b #4 twice and st4 {v28.s-v31.s}[0]
Fixtures (EQUIVALENT by check_eo.py; gen_dsplit.py --check-asm refuses each, because its loop shape, store order or
arrangements differ from the A32 source): e_unroll, o_unroll, e_reorder (sink), o_reorder, e_unroll_reorder,
o_unroll_reorder, e_lanes (unroll + lanes), o_lanes.
Plants (refused by check_eo.py, each with its own finding):
  zip_swap    e_lanes, e_f: the zip1 of body k's store made zip2 (stores the zero upper lanes)
  dest_swap   o_unroll, o_i: the two ldp of the EE loop swapped, so iteration k+1 stores into k's blocks and k into
              k+1's
  tail_lanes  o_lanes, o_f: the tail's ins reads lanes 2-3 (d[1], zero after the .2s load) instead of lanes 0-1
  post16      e_lanes, e_i: x16 = 16, so the four-leaf ld2 advances its stream by 16 bytes instead of 32
  swap_fsub   e_unroll, e_f: the operands of an fsub of the EE tail swapped (refused only where the tail runs: odd i0)
  swap_fadd   o, o_i: the operands of an fadd of the EE loop swapped
  lost        e, e_i: the last store of the OO loop replaced by its pointer increment (the words stay unwritten)
  outside     o, o_f: one more store after the last one of the EE loop (64 bytes past its block)
  d8          e, e_f: d8 not restored (ldp d16, d9 for ldp d8, d9 at the return)
  noexit      e_unroll, e_i: the even-count exit of the unrolled OO loop branches to the tail (an extra iteration
              for even i1 >= 2, the case that no real e plan has)
  field       o, o_f: eo_ws loaded where the A32 source loads oe_ws
  undecided   e, e_f: an EE load through x14, which no precondition places
"""
import re, sys

E = ('neon_static_e_f', 'neon_static_e_i')
O = ('neon_static_o_f', 'neon_static_o_i')
TMP = 28                       # lanes: v28-v31
X16 = 'x16'

VARIANTS = {
    'e_unroll': ('fixture', 'e', [('unroll', E)]),
    'o_unroll': ('fixture', 'o', [('unroll', O)]),
    'e_reorder': ('fixture', 'e', [('sink', E)]),
    'o_reorder': ('fixture', 'o', [('sink', O)]),
    'e_unroll_reorder': ('fixture', 'e', [('unroll', E), ('sink', E)]),
    'o_unroll_reorder': ('fixture', 'o', [('unroll', O), ('sink', O)]),
    'e_lanes': ('fixture', 'e', [('unroll', E), ('lanes', E)]),
    'o_lanes': ('fixture', 'o', [('unroll', O), ('lanes', O)]),
    'zip_swap': ('plant', 'e', [('unroll', E), ('lanes', E),
                                ('resub', 'neon_static_e_f', None, r'^zip1 (v30\.4s, .*)$', r'zip2 \1')]),
    'dest_swap': ('plant', 'o', [('unroll', O),
                                 ('swap', 'neon_static_o_i', '1', 'ldp x3, x13, [x12], #16', 'ldp x14, x15, [x12], #16')]),
    'tail_lanes': ('plant', 'o', [('unroll', O), ('lanes', O),
                                  ('resub', 'neon_static_o_f', 'tail:2', r'^ins (v\d+)\.d\[0\], v28\.d\[0\]$',
                                   r'ins \1.d[0], v28.d[1]')]),
    'post16': ('plant', 'e', [('unroll', E), ('lanes', E), ('subst', 'neon_static_e_i', None, 'mov x16, #32',
                                                             'mov x16, #16')]),
    'swap_fsub': ('plant', 'e', [('unroll', E), ('subst', 'neon_static_e_f', 'tail:1', 'fsub v2.2s, v28.2s, v26.2s',
                                                 'fsub v2.2s, v26.2s, v28.2s')]),
    'swap_fadd': ('plant', 'o', [('subst', 'neon_static_o_i', '1', 'fadd v0.2s, v0.2s, v30.2s',
                                  'fadd v0.2s, v30.2s, v0.2s')]),
    'lost': ('plant', 'e', [('subst', 'neon_static_e_i', '2', 'st2 {v9.2s, v10.2s}, [x13], #16', 'add x13, x13, #16')]),
    'outside': ('plant', 'o', [('after', 'neon_static_o_f', '1', 'st2 {v9.2s, v10.2s}, [x13], #16',
                                'st2 {v9.2s, v10.2s}, [x13]')]),
    'd8': ('plant', 'e', [('subst', 'neon_static_e_f', None, 'ldp d8, d9, [sp], #64', 'ldp d16, d9, [sp], #64')]),
    'noexit': ('plant', 'e', [('unroll', E), ('subst', 'neon_static_e_i', None, 'cbz x11, 82f', 'cbz x11, 72f')]),
    'field': ('plant', 'o', [('subst', 'neon_static_o_f', None, 'ldr x11, [x0, #PLAN_OE_WS]',
                              'ldr x11, [x0, #PLAN_EO_WS]')]),
    'undecided': ('plant', 'e', [('subst', 'neon_static_e_f', '1', 'ld2 {v20.2s, v21.2s}, [x1], #16',
                                  'ld2 {v20.2s, v21.2s}, [x14], #16')]),
}


class EditError(Exception):
    pass


class Ins:
    """one instruction line: code (the text before //, blanks normalised) and its comment"""
    def __init__(self, code, comment=''):
        self.code, self.comment = code, comment

    def text(self):
        return '\t' + (self.code.ljust(44) + self.comment if self.comment else self.code)

    def tagged(self, tag):
        return Ins(self.code, (self.comment + ' ' if self.comment else '// ') + tag)


def parse_line(raw):
    t = raw.strip()
    if not t or t.startswith('//') or re.match(r'^\w+:', t) or t.startswith(('ffts_a64_', '.', '#')):
        return None
    code, sep, com = t.partition('//')
    return Ins(re.sub(r'\s+', ' ', code.strip()), (sep + com) if sep else '')


def label_of(raw):
    m = re.match(r'^\s*(\w+):\s*$', raw)
    return m.group(1) if m else None


def vregs(code):
    """the V register numbers an instruction names (vN.<T>, vN.<T>[i], dN, qN, sN)"""
    return [int(a or b) for a, b in re.findall(r'\bv(\d+)\.|\b[dqs](\d+)\b', code.partition(' ')[2])]


def operands(code):
    """(mnemonic, V written, V read, GPRs named, post-indexed store base or None)"""
    mn, _, rest = code.partition(' ')
    vs = vregs(code)
    gp = set(re.findall(r'\b(x\d+|sp)\b', rest))
    post = None
    if mn in ('st1', 'st2', 'st3', 'st4', 'stp', 'str') and vs:
        m = re.search(r'\[(x\d+)\], (#\d+|x\d+)$', rest)
        post = m.group(1) if m else None
        return mn, set(), set(vs), gp, post
    if mn in ('ld1', 'ld2', 'ld3', 'ld4', 'ld1r', 'ldp', 'ldr') and vs:
        return mn, set(vs), set(), gp, None
    if not vs:
        return mn, set(), set(), gp, None
    if mn == 'ins' or (mn == 'mov' and re.search(r'\]\s*,', rest)):
        return mn, {vs[0]}, set(vs), gp, None
    return mn, {vs[0]}, set(vs[1:]), gp, None


def function(lines, name):
    a = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_func', name]]
    b = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_endfunc', name]]
    if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
        raise EditError('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair' % name)
    return a[0], b[0]


def loops(lines, a, b):
    """[(label, index of the label line, index of its b.ne)] of the loops of lines[a:b], each closed by b.ne <label>b"""
    out = []
    for i in range(a, b):
        lab = label_of(lines[i])
        if lab and lab.isdigit():
            br = [j for j in range(i + 1, b) if parse_line(lines[j]) and parse_line(lines[j]).code == 'b.ne %sb' % lab]
            if br:
                out.append((lab, i, br[0]))
    return out


def region(lines, name, reg):
    """(first, last) line indices of a region of function name: None the function; 'L' the loop L (to its b.ne, or to
    its done label 8L once unrolled); 'tail:L' the tail of the unrolled loop L (7L to 8L)"""
    a, b = function(lines, name)
    if reg is None:
        return a + 1, b
    tail = reg.startswith('tail:')
    lab = reg.split(':')[-1]
    labs = {label_of(lines[i]): i for i in range(a, b) if label_of(lines[i])}
    if tail:
        if '7' + lab not in labs or '8' + lab not in labs:
            raise EditError('%s: loop %s is not unrolled' % (name, lab))
        return labs['7' + lab], labs['8' + lab]
    if lab not in labs:
        raise EditError('%s: no label %s' % (name, lab))
    if '8' + lab in labs:
        return labs[lab], labs['8' + lab]
    br = [j for j in range(labs[lab], b) if parse_line(lines[j]) and parse_line(lines[j]).code == 'b.ne %sb' % lab]
    if not br:
        raise EditError('%s: no b.ne %sb' % (name, lab))
    return labs[lab], br[0] + 1


def unroll(lines, name):
    a, b = function(lines, name)
    if any(parse_line(lines[i]) and re.search(r'\bx1[457]\b', parse_line(lines[i]).code) for i in range(a, b)):
        raise EditError('%s: x14, x15 or x17 already used' % name)
    for lab, i, j in reversed(loops(lines, a, b)):
        if any(label_of(lines[k]) in ('7' + lab, '8' + lab) for k in range(a, b)):
            raise EditError('%s: labels 7%s or 8%s already used' % (name, lab, lab))
        body = [parse_line(lines[k]) for k in range(i + 1, j)]
        if any(r is None for r in body):
            raise EditError('%s: loop %s has a label or directive inside' % (name, lab))
        special = ['subs x11, x11, #1', 'ldr x3, [x12], #8', 'ldr x13, [x12], #8', 'add x3, x2, x3, lsl #2',
                   'add x13, x2, x13, lsl #2']
        for s in special:
            if sum(r.code == s for r in body) != 1:
                raise EditError('%s: loop %s does not contain "%s" exactly once' % (name, lab, s))
        core = [r for r in body if r.code not in special]
        for r in core:
            mn, _, _, gp, post = operands(r.code)
            if ({'x3', 'x13'} & gp) and post not in ('x3', 'x13'):
                raise EditError('%s: loop %s uses x3 or x13 outside a post-indexed store: %s' % (name, lab, r.code))
            if 'x11' in gp or 'x12' in gp:
                raise EditError('%s: loop %s uses x11 or x12 in its body: %s' % (name, lab, r.code))
        k1 = [r.tagged('[k]') for r in core]
        k2 = []
        for r in core:
            c = re.sub(r'\[x3\]', '[x14]', re.sub(r'\[x13\]', '[x15]', r.code)) if operands(r.code)[4] else r.code
            k2.append(Ins(c, r.comment).tagged('[k+1]'))
        new = [Ins('cmp x11, #1', '// unroll: one iteration left: the two-leaf tail').text(),
               Ins('b.eq 7%sf' % lab).text(), lab + ':',
               Ins('ldp x3, x13, [x12], #16', '// unroll: offsets[] of iteration k').text(),
               Ins('ldp x14, x15, [x12], #16', '// unroll: offsets[] of iteration k+1').text()]
        new += [Ins('add %s, x2, %s, lsl #2' % (x, x)).text() for x in ('x3', 'x13', 'x14', 'x15')]
        new += [r.text() for r in k1 + k2]
        new += [Ins('sub x11, x11, #2').text(), Ins('cbz x11, 8%sf' % lab).text(), Ins('sub x17, x11, #1').text(),
                Ins('cbnz x17, %sb' % lab).text(), '7%s:' % lab]
        new += [r.tagged('[tail]').text() for r in body]
        new += ['8%s:' % lab]
        lines = lines[:i] + new + lines[j + 1:]
        a, b = function(lines, name)
    return lines


def blocks(lines, a, b):
    """the basic blocks of lines[a:b]: runs of instruction lines between labels and branches"""
    out, cur = [], []
    for i in range(a, b):
        r = parse_line(lines[i])
        if r is None:
            if label_of(lines[i]) and cur:
                out.append(cur); cur = []
            continue
        if re.match(r'^(b|b\.\w+|cbz|cbnz|tbz|tbnz|ret)\b', r.code):
            if cur:
                out.append(cur)
            cur = []
            continue
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def sink(lines, name):
    a, b = function(lines, name)
    recs = {i: parse_line(lines[i]) for i in range(a + 1, b)}
    moved = 0
    for blk in blocks(lines, a + 1, b):
        seq = [recs[i] for i in blk]
        stores = [r for r in seq if operands(r.code)[4] and operands(r.code)[4] != 'sp']
        for st in reversed(stores):
            _, _, data, _, base = operands(st.code)
            k = seq.index(st)
            while k + 1 < len(seq):
                _, w, _, gp, _ = operands(seq[k + 1].code)
                if w & data or base in gp:
                    break
                seq[k], seq[k + 1] = seq[k + 1], seq[k]
                k += 1; moved += 1
        for i, r in zip(blk, seq):
            lines[i] = r.text()
    if not moved:
        raise EditError('%s: no store could be moved' % name)
    return lines


def lanes(lines, name):
    lo, hi = region(lines, name, '2')
    t0, t1, t2, t3 = ['v%d' % (TMP + j) for j in range(4)]
    used = {v for i in range(lo, hi) if parse_line(lines[i]) for v in vregs(parse_line(lines[i]).code)}
    if used & set(range(TMP, TMP + 4)):
        raise EditError('%s: v%d-v%d already used in the OO loop' % (name, TMP, TMP + 3))
    a, b = function(lines, name)
    if any(parse_line(lines[i]) and re.search(r'\b%s\b' % X16, parse_line(lines[i]).code) for i in range(a, b)):
        raise EditError('%s: %s already used' % (name, X16))
    recs = [(i, parse_line(lines[i])) for i in range(lo, hi)]
    part = lambda tag: [(i, r) for i, r in recs if r and r.comment.endswith(tag)]
    k1, k2, tl = part('[k]'), part('[k+1]'), part('[tail]')
    if not k1 or not k2 or not tl:
        raise EditError('%s: the OO loop is not unrolled' % name)
    first = lambda seg_, pat: next(((i, r) for i, r in seg_ if re.match(pat, r.code)), (None, None))
    ld = r'^ld2 \{v(\d+)\.2s, v(\d+)\.2s\}, \[(x\d+)\], #16$'
    st = r'^st2 \{v(\d+)\.2s, v(\d+)\.2s\}, \[(x\d+)\], #16$'
    (ia, la), (ib, lb), (it, lt) = first(k1, ld), first(k2, ld), first(tl, ld)
    (sa, sta), (sb, stb), (stt, stl) = first(k1, st), first(k2, st), first(tl, st)
    if None in (ia, ib, it, sa, sb, stt) or la.code != lb.code or la.code != lt.code:
        raise EditError('%s: the OO loop has not the expected ld2/st2 pairs' % name)
    va, vb, xs = re.match(ld, la.code).groups()
    rep = {}
    rep[ia] = [Ins('ld2 {%s.4s, %s.4s}, [%s], %s' % (t0, t1, xs, X16), la.comment + ' (lanes: iterations k, k+1)'),
               Ins('zip1 v%s.2d, %s.2d, %s.2d' % (va, t0, t0), '// lanes 0-1 of k'),
               Ins('uzp1 v%s.2d, %s.2d, %s.2d' % (vb, t1, t1), '// lanes 0-1 of k')]
    rep[ib] = [Ins('ext v%s.16b, %s.16b, %s.16b, #8' % (va, t0, t0), '// lanes 2-3 of k+1'),
               Ins('dup v%s.2d, %s.d[1]' % (vb, t1), '// lanes 2-3 of k+1')]
    rep[it] = [Ins('ld2 {%s.2s, %s.2s}, [%s], #16' % (t0, t1, xs), lt.comment),
               Ins('ins v%s.d[0], %s.d[0]' % (va, t0), '// tail: lanes 0-1'),
               Ins('mov v%s.8b, %s.8b' % (vb, t1), '// tail: lanes 0-1')]
    p, q, xa = re.match(st, sta.code).groups()
    rep[sa] = [Ins('zip1 %s.4s, v%s.4s, v%s.4s' % (t2, p, q), '// lanes: interleave as st2'),
               Ins('st1 {%s.4s}, [%s], #16' % (t2, xa), sta.comment)]
    p, q, xb = re.match(st, stb.code).groups()
    rep[sb] = [Ins('ext %s.16b, v%s.16b, v%s.16b, #8' % (t2, p, p), '// lanes: words 0-1 to lanes 2-3'),
               Ins('ext %s.16b, v%s.16b, v%s.16b, #8' % (t3, q, q), '// lanes: words 0-1 to lanes 2-3'),
               Ins('zip2 %s.4s, %s.4s, %s.4s' % (t2, t2, t3), '// lanes: interleave the upper halves'),
               Ins('st1 {%s.4s}, [%s], #16' % (t2, xb), stb.comment)]
    p, q, xt = re.match(st, stl.code).groups()
    rep[stt] = [Ins('mov %s.8b, v%s.8b' % (t0, p), '// tail: st4 by lane'), Ins('mov %s.8b, v%s.8b' % (t1, q)),
                Ins('ext %s.8b, v%s.8b, v%s.8b, #4' % (t2, p, p)), Ins('ext %s.8b, v%s.8b, v%s.8b, #4' % (t3, q, q)),
                Ins('st4 {%s.s, %s.s, %s.s, %s.s}[0], [%s], #16' % (t0, t1, t2, t3, xt), stl.comment)]
    entry = lo - 2
    if parse_line(lines[entry]) is None or parse_line(lines[entry]).code != 'cmp x11, #1':
        raise EditError('%s: no unroll entry before the OO loop' % name)
    out = []
    for i, l in enumerate(lines):
        if i == entry:
            out.append(Ins('mov %s, #32' % X16, '// lanes: the four-leaf stream step').text())
        out += [r.text() for r in rep[i]] if i in rep else [l]
    return out


def anchored(lines, name, reg, old, new, op):
    lo, hi = region(lines, name, reg)
    if op == 'resub':
        hits = [i for i in range(lo, hi) if parse_line(lines[i]) and re.match(old, parse_line(lines[i]).code)]
    else:
        hits = [i for i in range(lo, hi) if parse_line(lines[i]) and parse_line(lines[i]).code == old]
    if len(hits) != 1:
        raise EditError('%s: the anchor "%s" matches %d instructions in %s' % (name, old, len(hits), reg or 'the function'))
    i = hits[0]
    rec = parse_line(lines[i])
    if op == 'subst':
        return lines[:i] + [Ins(new, rec.comment).tagged('(planted)').text()] + lines[i + 1:]
    if op == 'resub':
        return lines[:i] + [Ins(re.sub(old, new, rec.code), rec.comment).tagged('(planted)').text()] + lines[i + 1:]
    return lines[:i + 1] + [Ins(new, '// planted').text()] + lines[i + 1:]


def swap(lines, name, reg, x, y):
    lo, hi = region(lines, name, reg)
    hx = [i for i in range(lo, hi) if parse_line(lines[i]) and parse_line(lines[i]).code == x]
    hy = [i for i in range(lo, hi) if parse_line(lines[i]) and parse_line(lines[i]).code == y]
    if len(hx) != 1 or len(hy) != 1:
        raise EditError('%s: the anchors "%s", "%s" match %d, %d instructions' % (name, x, y, len(hx), len(hy)))
    lines = list(lines)
    lines[hx[0]], lines[hy[0]] = lines[hy[0]], lines[hx[0]]
    return lines


def make(name, lines):
    if name not in VARIANTS:
        raise EditError('unknown variant ' + name)
    for step in VARIANTS[name][2]:
        if step[0] in ('unroll', 'sink', 'lanes'):
            for fn in step[1]:
                lines = {'unroll': unroll, 'sink': sink, 'lanes': lanes}[step[0]](lines, fn)
        elif step[0] == 'swap':
            lines = swap(lines, step[1], step[2], step[3], step[4])
        else:
            lines = anchored(lines, step[1], step[2], step[3], step[4], step[0])
    return lines


def main():
    a = sys.argv[1:]
    if a == ['list']:
        for n, (kind, kern, _) in VARIANTS.items():
            print(n, kind, kern)
        return 0
    if len(a) == 4 and a[0] == 'make':
        try:
            lines = open(a[2], encoding='utf-8').read().split('\n')
            out = make(a[1], lines)
        except (EditError, OSError) as ex:
            print('variants.py: %s: %s' % (a[1], ex), file=sys.stderr)
            return 1
        with open(a[3], 'w', encoding='utf-8') as f:
            f.write('\n'.join(out))
        return 0
    print(__doc__.split('\n\n')[1], file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
