#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""variants.py - the fixtures and plants of tools/neon64/check_eo.py, the final-state checker of the e and o leaf
kernels (gate stage S8).

Each variant is derived from a committed kernel source, src/neon64_static_e.S or src/neon64_static_o.S, by
deterministic edits, so it tracks the kernel: an edit that does not apply exactly (an anchor that matches no
instruction or more than one, a loop that does not have the expected form) is an error, never a silent pass.
run_gate.sh writes the variants into its work directory; none is committed and none is built into a library.

The committed loops (EE, OO, EE2; labels 1, 2, 3 in e and 1, 2, 4 in o) have the four-leaf form of gen_dsplit.py:
"lsr x16, x11, #1; cbz x16, <L>1f; [dup ...]" before the label L, the four-leaf body (.4s, the store scatter of zip1,
zip2 and stp q, ldp of the offsets[] entries of iterations k and k+1 into x3, x13, x14, x15) closed by b.ne <L>b, then
"<L>1: tbz x11, #0, <L>2f", the two-leaf tail (.2s) and "<L>2:".

usage:
  variants.py list                          one line "<name> fixture|plant e|o" per variant
  variants.py make <name> <in.S> <out.S>    writes the variant of the kernel source in.S (the e or o source, as list
                                            says); exit 1 with the reason on stderr if an edit does not apply

Transformations (all four functions of the kernel):
  sink      every post-indexed store of every basic block moved down as far as its registers allow (past loads and
            stores of other streams and blocks, so the order of independent accesses changes)
  forms     every "stp qA, qB, [x], #32" of the store scatter becomes "str qA, [x], #16; str qB, [x], #16", and every
            "dup vN.2d, vN.d[0]" becomes the element insert "mov vN.d[1], vN.d[0]"
  tailfirst every loop runs its two-leaf tail first: "tbz x11, #0, <L>1f", the tail, "<L>1:", then the four-leaf loop
            with its cbz to <L>2
Fixtures (EQUIVALENT by check_eo.py; gen_dsplit.py --check-asm, which checks the two-leaf D-split form only, refuses
each): e_reorder (sink), o_reorder, e_forms, o_forms, e_tailfirst, o_tailfirst.
Plants (refused by check_eo.py, each with its own finding; a plant in a four-leaf body only where that loop runs a
four-leaf iteration, in a tail or the no-tail exit only at its parity):
  zip_swap    e_f, EE body: the zip1 of iteration k's first chunk made zip2 (iteration k+1's words into k's block)
  dest_swap   o_i, EE body: the two ldp of the offsets[] entries swapped (iteration k+1 stores into k's blocks and k
              into k+1's)
  unwidened   e_i, OO body: one ld2 left unwidened, "ld2 {.2s}, #16" (lanes 2-3 zero, the stream advanced by 16)
  nodup       e_f, before EE2: the dup of d17 to lanes 2-3 dropped (nop)
  dup32       o_i, before EE: d16 duplicated as a 32-bit element ("dup v16.4s, v16.s[0]") instead of a 64-bit pair
  tail_lanes  o_f, OO tail: the tail's first load followed by "mov vN.d[0], vN.d[1]" (it reads lanes 2-3, zero after
              the .2s load)
  noexit      e_i, OO: the no-tail exit "tbz x11, #0, 22f" made a nop (an extra two-leaf iteration for an even count)
  swap_fsub   e_f, EE tail: the operands of an fsub swapped
  swap_fadd   o_i, EE body: the operands of an fadd swapped
  lost        e_i, OO body: the last store of the scatter replaced by its pointer increment (the words stay unwritten)
  outside     o_f, EE body: one more store after the last one of the scatter (64 bytes past its block)
  d8          e_f: d8 not restored (ldp d16, d9 for ldp d8, d9 at the return)
  field       o_f: eo_ws loaded where the A32 source loads oe_ws
  undecided   e_f, EE body: a load through x17, which no precondition places
Hidden plants (the assembler sees other instructions than a reader of the lines; refused by their statements):
  hide_inst   o_i, EE body: an fsub into the register of an fadd after it, written as .inst
  hide_ifdef  e_f, EE body: the operands of an fadd swapped under #ifdef __aarch64__, the unchanged fadd under #else
  hide_macro  o: a macro named fadd that expands to an fsub, before the first function
"""
import re, sys

E = ('neon_static_e_f', 'neon_static_e_i')
O = ('neon_static_o_f', 'neon_static_o_i')

VARIANTS = {
    'e_reorder': ('fixture', 'e', [('sink', E)]),
    'o_reorder': ('fixture', 'o', [('sink', O)]),
    'e_forms': ('fixture', 'e', [('forms', E)]),
    'o_forms': ('fixture', 'o', [('forms', O)]),
    'e_tailfirst': ('fixture', 'e', [('tailfirst', E)]),
    'o_tailfirst': ('fixture', 'o', [('tailfirst', O)]),
    'zip_swap': ('plant', 'e', [('subst', 'neon_static_e_f', '1', 'zip1 v0.4s, v18.4s, v19.4s',
                                 'zip2 v0.4s, v18.4s, v19.4s')]),
    'dest_swap': ('plant', 'o', [('swap', 'neon_static_o_i', '1', 'ldp x3, x13, [x12], #16',
                                  'ldp x14, x15, [x12], #16')]),
    'unwidened': ('plant', 'e', [('subst', 'neon_static_e_i', '2', 'ld2 {v18.4s, v19.4s}, [x5], #32',
                                  'ld2 {v18.2s, v19.2s}, [x5], #16')]),
    'nodup': ('plant', 'e', [('subst', 'neon_static_e_f', 'entry:3', 'dup v17.2d, v17.d[0]', 'nop')]),
    'dup32': ('plant', 'o', [('subst', 'neon_static_o_i', 'entry:1', 'dup v16.2d, v16.d[0]', 'dup v16.4s, v16.s[0]')]),
    'tail_lanes': ('plant', 'o', [('after', 'neon_static_o_f', 'tail:2', 'ld2 {v16.2s, v17.2s}, [x6], #16',
                                   'mov v16.d[0], v16.d[1]')]),
    'noexit': ('plant', 'e', [('subst', 'neon_static_e_i', None, 'tbz x11, #0, 22f', 'nop')]),
    'swap_fsub': ('plant', 'e', [('subst', 'neon_static_e_f', 'tail:1', 'fsub v2.2s, v28.2s, v26.2s',
                                  'fsub v2.2s, v26.2s, v28.2s')]),
    'swap_fadd': ('plant', 'o', [('subst', 'neon_static_o_i', '1', 'fadd v0.4s, v0.4s, v30.4s',
                                  'fadd v0.4s, v30.4s, v0.4s')]),
    'lost': ('plant', 'e', [('subst', 'neon_static_e_i', '2', 'stp q13, q10, [x15], #32', 'add x15, x15, #32')]),
    'outside': ('plant', 'o', [('after', 'neon_static_o_f', '1', 'stp q13, q10, [x15], #32', 'stp q13, q10, [x15]')]),
    'd8': ('plant', 'e', [('subst', 'neon_static_e_f', None, 'ldp d8, d9, [sp], #64', 'ldp d16, d9, [sp], #64')]),
    'field': ('plant', 'o', [('subst', 'neon_static_o_f', None, 'ldr x11, [x0, #PLAN_OE_WS]',
                              'ldr x11, [x0, #PLAN_EO_WS]')]),
    'undecided': ('plant', 'e', [('subst', 'neon_static_e_f', '1', 'ld2 {v20.4s, v21.4s}, [x1], #32',
                                  'ld2 {v20.4s, v21.4s}, [x17], #32')]),
    'hide_inst': ('plant', 'o', [('after', 'neon_static_o_i', '1', 'fadd v0.4s, v0.4s, v30.4s', '.inst 0x4ebed400')]),
    'hide_ifdef': ('plant', 'e', [('subst', 'neon_static_e_f', '1', 'fadd v0.4s, v0.4s, v30.4s',
                                   '#ifdef __aarch64__;fadd v0.4s, v30.4s, v0.4s;#else;fadd v0.4s, v0.4s, v30.4s;#endif')]),
    'hide_macro': ('plant', 'o', [('top', 'neon_static_o_f', '.macro fadd a, b, c;fsub \\a, \\b, \\c;.endm')]),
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


def code_at(lines, i):
    r = parse_line(lines[i]) if 0 <= i < len(lines) else None
    return r.code if r else None


def loop_shape(lines, name, lab):
    """the line indices of the four-leaf loop with label lab in function name: (lsr, cbz, label, b.ne, label <L>1, tbz,
    label <L>2); EditError if the loop does not have that form"""
    a, b = function(lines, name)
    labs = {}
    for i in range(a, b):
        if label_of(lines[i]):
            labs.setdefault(label_of(lines[i]), []).append(i)
    for x in (lab, lab + '1', lab + '2'):
        if len(labs.get(x, [])) != 1:
            raise EditError('%s: not exactly one label %s' % (name, x))
    il, i1, i2 = labs[lab][0], labs[lab + '1'][0], labs[lab + '2'][0]
    cz = [i for i in range(a, il) if code_at(lines, i) == 'cbz x16, %s1f' % lab]
    if len(cz) != 1 or code_at(lines, cz[0] - 1) != 'lsr x16, x11, #1':
        raise EditError('%s: loop %s has no "lsr x16, x11, #1; cbz x16, %s1f" before it' % (name, lab, lab))
    if any(code_at(lines, i) is None or not code_at(lines, i).startswith('dup ') for i in range(cz[0] + 1, il)):
        raise EditError('%s: loop %s: other than dup between its cbz and its label' % (name, lab))
    if not (il < i1 < i2) or code_at(lines, i1 - 1) != 'b.ne %sb' % lab or code_at(lines, i1 + 1) != 'tbz x11, #0, %s2f' % lab:
        raise EditError('%s: loop %s is not closed by "b.ne %sb; %s1: tbz x11, #0, %s2f"' % (name, lab, lab, lab, lab))
    if any(parse_line(lines[i]) is None for i in list(range(il + 1, i1 - 1)) + list(range(i1 + 2, i2))):
        raise EditError('%s: loop %s has a label or directive inside' % (name, lab))
    return cz[0] - 1, cz[0], il, i1 - 1, i1, i1 + 1, i2


def loops(lines, name):
    """the labels of the loops of function name: a numeric label closed by b.ne <label>b"""
    a, b = function(lines, name)
    out = []
    for i in range(a, b):
        lab = label_of(lines[i])
        if lab and lab.isdigit() and any(code_at(lines, j) == 'b.ne %sb' % lab for j in range(i + 1, b)):
            out.append(lab)
    return out


def region(lines, name, reg):
    """(first, last) line indices of a region of function name: None the function; 'L' the four-leaf body of loop L;
    'tail:L' its tail; 'entry:L' its entry (lsr, cbz and dup before its label)"""
    a, b = function(lines, name)
    if reg is None:
        return a + 1, b
    kind, _, lab = reg.rpartition(':')
    lsr, _, il, bne, i1, tbz, i2 = loop_shape(lines, name, lab)
    return {'': (il + 1, bne), 'tail': (tbz + 1, i2), 'entry': (lsr, il)}[kind]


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


def forms(lines, name):
    a, b = function(lines, name)
    out, nstp, ndup = [], 0, 0
    for i, l in enumerate(lines):
        r = parse_line(l) if a < i < b else None
        m = re.fullmatch(r'stp (q\d+), (q\d+), \[(x\d+)\], #32', r.code) if r else None
        if m:
            out += [Ins('str %s, [%s], #16' % (m.group(1), m.group(3)), r.comment).tagged('(str q)').text(),
                    Ins('str %s, [%s], #16' % (m.group(2), m.group(3)), r.comment).tagged('(str q)').text()]
            nstp += 1
            continue
        m = re.fullmatch(r'dup v(\d+)\.2d, v(\d+)\.d\[0\]', r.code) if r else None
        if m:
            if m.group(1) != m.group(2):
                raise EditError('%s: a dup from another register: %s' % (name, r.code))
            out.append(Ins('mov v%s.d[1], v%s.d[0]' % (m.group(1), m.group(1)), r.comment).tagged('(ins)').text())
            ndup += 1
            continue
        out.append(l)
    if not nstp or not ndup:
        raise EditError('%s: %d stp q, %d dup .2d: nothing to rewrite' % (name, nstp, ndup))
    return out


def tailfirst(lines, name):
    labs = loops(lines, name)
    if len(labs) != 3:
        raise EditError('%s: %d loops, not 3' % (name, len(labs)))
    for lab in labs:
        lsr, cbz, il, bne, i1, tbz, i2 = loop_shape(lines, name, lab)
        entry = lines[lsr:il]                       # lsr, cbz, dup
        body = lines[il:bne + 1]                    # label, four-leaf body, b.ne
        tail = lines[tbz + 1:i2]
        t = parse_line(lines[tbz])
        c = parse_line(lines[cbz])
        new = [Ins('tbz x11, #0, %s1f' % lab, t.comment).tagged('(tail first)').text()] + tail + ['%s1:' % lab]
        new += [entry[0], Ins('cbz x16, %s2f' % lab, c.comment).tagged('(tail first)').text()] + entry[2:] + body
        new += ['%s2:' % lab]
        lines = lines[:lsr] + new + lines[i2 + 1:]
    return lines


def anchored(lines, name, reg, old, new, op):
    lo, hi = region(lines, name, reg)
    hits = [i for i in range(lo, hi) if code_at(lines, i) == old]
    if len(hits) != 1:
        raise EditError('%s: the anchor "%s" matches %d instructions in %s' % (name, old, len(hits), reg or 'the function'))
    i = hits[0]
    rec = parse_line(lines[i])
    if op == 'subst' and ';' not in new:
        return lines[:i] + [Ins(new, rec.comment).tagged('(planted)').text()] + lines[i + 1:]
    return lines[:i + (op != 'subst')] + planted(new) + lines[i + 1:]


def planted(new):
    """the planted lines, separated by ';'"""
    return [Ins(x, '// planted').text() for x in new.split(';')]


def swap(lines, name, reg, x, y):
    lo, hi = region(lines, name, reg)
    hx = [i for i in range(lo, hi) if code_at(lines, i) == x]
    hy = [i for i in range(lo, hi) if code_at(lines, i) == y]
    if len(hx) != 1 or len(hy) != 1:
        raise EditError('%s: the anchors "%s", "%s" match %d, %d instructions' % (name, x, y, len(hx), len(hy)))
    lines = list(lines)
    lines[hx[0]], lines[hy[0]] = lines[hy[0]], lines[hx[0]]
    return lines


def make(name, lines):
    if name not in VARIANTS:
        raise EditError('unknown variant ' + name)
    for step in VARIANTS[name][2]:
        if step[0] in ('sink', 'forms', 'tailfirst'):
            for fn in step[1]:
                lines = {'sink': sink, 'forms': forms, 'tailfirst': tailfirst}[step[0]](lines, fn)
        elif step[0] == 'swap':
            lines = swap(lines, step[1], step[2], step[3], step[4])
        elif step[0] == 'top':
            i = next(i for i, l in enumerate(lines) if l.split() == ['ffts_a64_func', step[1]])
            lines = lines[:i] + planted(step[2]) + lines[i:]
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
    print(next(p for p in __doc__.split('\n\n') if p.startswith('usage:')), file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
