#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""variants.py - the fixtures and plants of the final-state mode of tools/neon64/check_x48.py (gate stage S8).

Each variant is derived from the committed x kernel source src/neon64_static_x.S by deterministic edits, so it tracks
the kernel: an edit that does not apply exactly (an anchor that matches no instruction or more than one, a spill or
reload that is not where the transformation expects it) is an error, never a silent pass. run_gate.sh writes the
variants into its work directory; none is committed and none is built into a library.

usage:
  variants.py list                          one line "<name> fixture|plant" per variant
  variants.py make <name> <in.S> <out.S>    writes the variant; exit 1 with the reason on stderr if an edit does not apply

Fixtures (EQUIVALENT in the final-state mode; the trace mode refuses them, because their store streams differ):
  spillfree          x8 and x8_t (all four functions) without the spill: the producers of the two spilled register pairs
                     write v24-v27 instead, the two spill stores and the two reloads are dropped, and the readers of the
                     reloaded registers read v24-v27 up to the next write of the reloaded register
  reorder            x8 and x8_t with every post-indexed store of the loop body sunk as far down as its registers allow
                     (past loads and stores of other rows, so the order of independent accesses changes)
  spillfree_reorder  both, in that order
Plants (NOT equivalent in the final-state mode, each with its own finding; anchors are exact instruction texts):
  stale        spillfree, x8_f: the reader of the kept v24 reads the stale v16 instead
  lost         spillfree, x8_t_f: a final store replaced by the pointer increment alone (the words stay unwritten)
  swap_fsub    spillfree, x8_t_i: the operands of an fsub that reads the kept v24 swapped
  swap_fadd    spillfree, x8_i: the operands of an fadd that reads the kept v24 swapped (operand order decides the NaN
               payload)
  fadd_fsub    spillfree, x8_f: that fadd made an fsub
  outside      spillfree, x8_f: one more store after the last one, 32 bytes past row 7's chunk (past data at the end)
  alias        committed, x8_f: the spill of row 1 stored into row 2, so the reload reads row 1's input instead
  undecided    spillfree, x8_i: a load through x9, which no precondition places
  x4_swap      committed, x4_i: the operands of an fsub swapped (the kernel without a loop)
"""
import re, sys

X8 = ('neon_static_x8_f', 'neon_static_x8_i', 'neon_static_x8_t_f', 'neon_static_x8_t_i')
FP = ('fadd', 'fsub', 'fmul')
KEEP = 24          # the kept registers: v24, v25 for the first spilled pair, v26, v27 for the second

VARIANTS = {
    'spillfree': ('fixture', [('spillfree', X8)]),
    'reorder': ('fixture', [('sink', X8)]),
    'spillfree_reorder': ('fixture', [('spillfree', X8), ('sink', X8)]),
    'stale': ('plant', [('spillfree', X8),
                        ('subst', 'neon_static_x8_f', 'fadd v0.4s, v24.4s, v21.4s', 'fadd v0.4s, v16.4s, v21.4s')]),
    'lost': ('plant', [('spillfree', X8),
                       ('subst', 'neon_static_x8_t_f', 'st2 {v4.4s, v5.4s}, [x7], #32', 'add x7, x7, #32')]),
    'swap_fsub': ('plant', [('spillfree', X8),
                            ('subst', 'neon_static_x8_t_i', 'fsub v4.4s, v24.4s, v21.4s', 'fsub v4.4s, v21.4s, v24.4s')]),
    'swap_fadd': ('plant', [('spillfree', X8),
                            ('subst', 'neon_static_x8_i', 'fadd v0.4s, v24.4s, v21.4s', 'fadd v0.4s, v21.4s, v24.4s')]),
    'fadd_fsub': ('plant', [('spillfree', X8),
                            ('subst', 'neon_static_x8_f', 'fadd v0.4s, v24.4s, v21.4s', 'fsub v0.4s, v24.4s, v21.4s')]),
    'outside': ('plant', [('spillfree', X8),
                          ('after', 'neon_static_x8_f', 'st1 {v6.4s, v7.4s}, [x12], #32', 'st1 {v6.4s, v7.4s}, [x12]')]),
    'alias': ('plant', [('subst', 'neon_static_x8_f', 'st1 {v4.4s, v5.4s}, [x3]', 'st1 {v4.4s, v5.4s}, [x4]')]),
    'undecided': ('plant', [('spillfree', X8),
                            ('subst', 'neon_static_x8_i', 'ld1 {v22.4s, v23.4s}, [x12]', 'ld1 {v22.4s, v23.4s}, [x9]')]),
    'x4_swap': ('plant', [('subst', 'neon_static_x4_i', 'fsub v0.4s, v5.4s, v0.4s', 'fsub v0.4s, v0.4s, v5.4s')]),
}


class EditError(Exception):
    pass


class Ins:
    """one instruction line: code (the text before //, blanks normalised) and its comment"""
    def __init__(self, code, comment):
        self.code, self.comment = code, comment

    def text(self):
        return '\t' + (self.code.ljust(44) + self.comment if self.comment else self.code)


def parse_line(raw):
    t = raw.strip()
    if not t or t.startswith('//') or re.match(r'^\d+:', t) or t.startswith(('ffts_a64_', '.', '#')):
        return None
    code, sep, com = t.partition('//')
    return Ins(re.sub(r'\s+', ' ', code.strip()), (sep + com) if sep else '')


def operands(code):
    """(mnemonic, V registers written, V registers read, base GPR, post-index) in the x kernels' vocabulary"""
    mn, _, rest = code.partition(' ')
    if mn in FP:
        r = [int(x) for x in re.findall(r'\bv(\d+)\.4s', rest)]
        if len(r) != 3:
            raise EditError('cannot parse: ' + code)
        return mn, {r[0]}, set(r[1:]), None, None
    m = re.match(r'^\{([^}]*)\}, \[(x\d+)\](, #\d+)?$', rest)
    if mn in ('ld1', 'st1', 'st2') and m:
        regs = {int(x) for x in re.findall(r'\bv(\d+)\.4s', m.group(1))}
        return mn, (regs if mn == 'ld1' else set()), (set() if mn == 'ld1' else regs), m.group(2), m.group(3)
    return mn, set(), set(), None, None


def rename(code, old, new, where):
    """code with v<old> renamed to v<new> as the destination (where 'dst') or in the source operands ('src') of an FP
    operation"""
    mn, _, rest = code.partition(' ')
    ops = rest.split(', ')
    if mn not in FP or len(ops) != 3:
        raise EditError('can rename registers of FP operations only: ' + code)
    tok, nt = 'v%d.4s' % old, 'v%d.4s' % new
    idx = [0] if where == 'dst' else [1, 2]
    for i in idx:
        if ops[i] == tok:
            ops[i] = nt
    return mn + ' ' + ', '.join(ops)


def function(lines, name):
    """the indices of the first and last line of `ffts_a64_func name` ... `ffts_a64_endfunc name`"""
    a = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_func', name]]
    b = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_endfunc', name]]
    if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
        raise EditError('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair' % name)
    return a[0], b[0]


def body(lines, name):
    """(function lines with Ins records, index of the loop label, index of the b.ne) of a loop kernel"""
    a, b = function(lines, name)
    recs = [(i, parse_line(lines[i])) for i in range(a + 1, b)]
    lab = [k for k, (i, r) in enumerate(recs) if r is None and re.match(r'^\s*\d+:', lines[i])]
    br = [k for k, (i, r) in enumerate(recs) if r is not None and r.code.startswith('b.ne ')]
    if len(lab) != 1 or len(br) != 1 or lab[0] > br[0]:
        raise EditError('%s: not one loop (label, b.ne)' % name)
    return recs, lab[0], br[0]


def writes_x(code, x):
    """the instruction writes GPR x (destination or post-indexed base)"""
    mn, _, _, base, post = operands(code)
    if base == x and post:
        return True
    return mn in ('add', 'mov', 'subs') and code.split(' ', 1)[1].split(',')[0].strip() == x


def spillfree(lines, name):
    recs, lab, br = body(lines, name)
    if any(re.search(r'\bv(2[4-9]|3[01])\.', r.code) for _, r in recs if r):
        raise EditError('%s: v24-v31 already used' % name)
    loop = [k for k in range(lab + 1, br) if recs[k][1]]
    spills = [k for k in loop if operands(recs[k][1].code)[0] == 'st1' and operands(recs[k][1].code)[4] is None]
    if len(spills) != 2:
        raise EditError('%s: %d spill stores (st1 without post-index) in the loop, 2 expected' % (name, len(spills)))
    drop, keep = set(), KEEP
    for s in spills:
        code = recs[s][1].code
        pair = [int(x) for x in re.findall(r'\bv(\d+)\.4s', code)]
        xr = operands(code)[3]
        kept = (keep, keep + 1)
        keep += 2
        # the producers: the last write of each spilled register before the spill, renamed with its readers
        for reg, kr in zip(pair, kept):
            p = [k for k in loop if k < s and reg in operands(recs[k][1].code)[1]]
            if not p or operands(recs[p[-1]][1].code)[0] not in FP:
                raise EditError('%s: the producer of v%d (spilled at "%s") is not an FP operation' % (name, reg, code))
            p = p[-1]
            recs[p][1].code = rename(recs[p][1].code, reg, kr, 'dst')
            recs[p][1].comment += ' (kept in v%d)' % kr
            for k in loop:
                if p < k < s and reg in operands(recs[k][1].code)[2]:
                    recs[k][1].code = rename(recs[k][1].code, reg, kr, 'src')
        drop.add(s)
        # the reload: the next ld1 of the same pair size from [xr] without post-index; xr unchanged and not stored to
        r = [k for k in loop if k > s and operands(recs[k][1].code)[0] == 'ld1' and operands(recs[k][1].code)[3] == xr
             and operands(recs[k][1].code)[4] is None]
        if not r:
            raise EditError('%s: no reload of the spill "%s"' % (name, code))
        r = r[0]
        for k in loop:
            if s < k < r and (writes_x(recs[k][1].code, xr) or operands(recs[k][1].code)[3] == xr):
                raise EditError('%s: [%s] accessed or changed between the spill and its reload' % (name, xr))
        lpair = [int(x) for x in re.findall(r'\bv(\d+)\.4s', recs[r][1].code)]
        if len(lpair) != 2:
            raise EditError('%s: the reload "%s" is not a pair' % (name, recs[r][1].code))
        drop.add(r)
        # the readers of the reloaded registers, up to and including the sources of their next writer
        for reg, kr in zip(lpair, kept):
            for k in loop:
                if k <= r:
                    continue
                mn, w, rd, _, _ = operands(recs[k][1].code)
                if reg in rd:
                    recs[k][1].code = rename(recs[k][1].code, reg, kr, 'src')
                if reg in w:
                    break
    a, b = function(lines, name)
    return lines[:a + 1] + [lines[i] if r is None else r.text() for k, (i, r) in enumerate(recs) if k not in drop] + \
        lines[b:]


def sink(lines, name):
    """every post-indexed store of the loop body, from the last to the first, moved down while the next instruction
    neither writes one of its data registers nor names its base register, and is not the branch"""
    recs, lab, br = body(lines, name)
    seq = [rec for rec in recs[lab + 1:br]]
    stores = [rec for rec in seq if rec[1] and operands(rec[1].code)[0] in ('st1', 'st2') and operands(rec[1].code)[4]]
    if not stores:
        raise EditError('%s: no post-indexed store in the loop' % name)
    moved = 0
    for st in reversed(stores):
        _, _, data, base, _ = operands(st[1].code)
        k = seq.index(st)
        while k + 1 < len(seq):
            nx = seq[k + 1][1]
            if nx is not None and (operands(nx.code)[1] & data or re.search(r'\b%s\b' % base, nx.code)):
                break
            seq[k], seq[k + 1] = seq[k + 1], seq[k]
            k += 1; moved += 1
    if not moved:
        raise EditError('%s: no store could be moved' % name)
    recs = recs[:lab + 1] + seq + recs[br:]
    a, b = function(lines, name)
    return lines[:a + 1] + [lines[i] if r is None else r.text() for i, r in recs] + lines[b:]


def anchored(lines, name, old, new, op):
    a, b = function(lines, name)
    hits = [i for i in range(a + 1, b) if parse_line(lines[i]) and parse_line(lines[i]).code == old]
    if len(hits) != 1:
        raise EditError('%s: the anchor "%s" matches %d instructions' % (name, old, len(hits)))
    i = hits[0]
    rec = parse_line(lines[i])
    if op == 'subst':
        rec.code = new
        rec.comment += ' (planted)'
        return lines[:i] + [rec.text()] + lines[i + 1:]
    return lines[:i + 1] + [Ins(new, '// planted').text()] + lines[i + 1:]


def make(name, lines):
    if name not in VARIANTS:
        raise EditError('unknown variant ' + name)
    for step in VARIANTS[name][1]:
        if step[0] in ('spillfree', 'sink'):
            for fn in step[1]:
                lines = (spillfree if step[0] == 'spillfree' else sink)(lines, fn)
        else:
            lines = anchored(lines, step[1], step[2], step[3], step[0])
    return lines


def main():
    a = sys.argv[1:]
    if a == ['list']:
        for n, (kind, _) in VARIANTS.items():
            print(n, kind)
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
