#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""variants.py - the fixtures and plants of the final-state mode of tools/neon64/check_x48.py (gate stage S8).

Each variant is derived by deterministic edits from one of two bases, so it tracks the kernels: an edit that does not
apply exactly (an anchor that matches no instruction or more than one, no store that can move) is an error, never a
silent pass. run_gate.sh writes the bases and the variants into its work directory; none is committed and none is built
into a library. The bases, both with every product rounded (--form plain), so that the trace mode can judge them too:
  plain       the plain form of the x kernels, tools/neon64/gen_x48.py --form plain: x8 and x8_t in their own order, the
              two register pairs that the A32 source spills into rows 1 and 3 kept in registers (in x8_f and x8_t_f, v7
              and v5 for row 1, v20 and v21 for row 3; in the inverse kernels the same registers)
  one_to_one  the same kernels as gen_x48.py --one-to-one writes them: the A32 order with the spills

usage:
  variants.py list                          one line "<name> fixture|plant <base>" per variant
  variants.py make <name> <in.S> <out.S>    writes the variant of its base <in.S>; exit 1 with the reason on stderr if an
                                            edit does not apply

Fixtures (EQUIVALENT in the final-state mode; the trace mode proves the first one and refuses the others, whose access
order differs from the A32 source's):
  one_to_one          the 1:1 form itself
  one_to_one_reorder  x8 and x8_t of the 1:1 form with every post-indexed store of the loop body sunk as far down as its
                      registers allow (past loads and stores of other rows, so the order of independent accesses changes)
  reorder             the same transformation of the plain x8 and x8_t
Plants (NOT equivalent in the final-state mode, each with its own finding; anchors are exact instruction texts):
  stale         plain, x8_f: a reader of the kept v7 reads the stale v16 instead
  wrong_pair    plain, x8_t_f: that reader reads v20, the register of the other kept pair
  early_reload  one_to_one, x8_f: the reload of row 3 made before the spill it must follow (kept in v24, v25 up to its
                place), so it reads row 3's input
  alias         one_to_one, x8_f: the spill of row 1 stored into row 2, so the reload reads row 1's input instead
  lost          plain, x8_t_f: a store replaced by the pointer increment alone (the words stay unwritten)
  swap_fsub     plain, x8_t_i: the operands of an fsub that reads the kept v7 swapped
  swap_fadd     plain, x8_i: the operands of an fadd that reads the kept v7 swapped (operand order decides the NaN
                payload)
  fadd_fsub     plain, x8_f: that fadd made an fsub
  outside       plain, x8_f: one more store after the last one, 32 bytes past row 7's chunk (past data at the end)
  undecided     plain, x8_i: a load through x9, which no precondition places
  x4_swap       plain, x4_i: the operands of an fsub swapped (the kernel without a loop)
Hidden plants (one_to_one, x8_f: the assembler sees other instructions than a reader of the lines; both modes refuse
them by their statements):
  hide_if0      an fadd inside .if 0 ... .endif: it is not assembled
  hide_inst     an fsub into the register of that fadd after it, written as .inst
  hide_ifdef    the operands of that fadd swapped under #ifdef __aarch64__, the unchanged fadd in the #else branch
  hide_macro    a macro named fadd that expands to an fsub, before the first function
"""
import re, sys

X8 = ('neon_static_x8_f', 'neon_static_x8_i', 'neon_static_x8_t_f', 'neon_static_x8_t_i')
FP = ('fadd', 'fsub', 'fmul')
KEPT = 'fadd v16.4s, v7.4s, v1.4s'          # the first reader of the kept pair of row 1
HIDE = 'fadd v1.4s, v19.4s, v18.4s'         # the fadd of the hidden plants, in the 1:1 form

# name: (kind, base, edits); an edit is ('sink', functions), ('top', lines) before the first function, or (operation,
# function, anchor, lines), operation subst, before or after; lines are separated by ';'
VARIANTS = {
    'one_to_one': ('fixture', 'one_to_one', []),
    'one_to_one_reorder': ('fixture', 'one_to_one', [('sink', X8)]),
    'reorder': ('fixture', 'plain', [('sink', X8)]),
    'stale': ('plant', 'plain', [('subst', 'neon_static_x8_f', KEPT, 'fadd v16.4s, v16.4s, v1.4s')]),
    'wrong_pair': ('plant', 'plain', [('subst', 'neon_static_x8_t_f', KEPT, 'fadd v16.4s, v20.4s, v1.4s')]),
    'early_reload': ('plant', 'one_to_one', [
        ('before', 'neon_static_x8_f', 'st1 {v6.4s, v7.4s}, [x5]', 'ld1 {v24.4s, v25.4s}, [x5]'),
        ('subst', 'neon_static_x8_f', 'ld1 {v18.4s, v19.4s}, [x5]', 'mov v18.16b, v24.16b;mov v19.16b, v25.16b')]),
    'alias': ('plant', 'one_to_one', [('subst', 'neon_static_x8_f', 'st1 {v4.4s, v5.4s}, [x3]', 'st1 {v4.4s, v5.4s}, [x4]')]),
    'lost': ('plant', 'plain', [('subst', 'neon_static_x8_t_f', 'st2 {v2.4s, v3.4s}, [x7], #32', 'add x7, x7, #32')]),
    'swap_fsub': ('plant', 'plain', [('subst', 'neon_static_x8_t_i', 'fsub v2.4s, v7.4s, v1.4s', 'fsub v2.4s, v1.4s, v7.4s')]),
    'swap_fadd': ('plant', 'plain', [('subst', 'neon_static_x8_i', KEPT, 'fadd v16.4s, v1.4s, v7.4s')]),
    'fadd_fsub': ('plant', 'plain', [('subst', 'neon_static_x8_f', KEPT, 'fsub v16.4s, v7.4s, v1.4s')]),
    'outside': ('plant', 'plain', [('after', 'neon_static_x8_f', 'st1 {v18.4s, v19.4s}, [x12], #32',
                                        'st1 {v18.4s, v19.4s}, [x12]')]),
    'undecided': ('plant', 'plain', [('subst', 'neon_static_x8_i', 'ld1 {v26.4s, v27.4s}, [x12]',
                                          'ld1 {v26.4s, v27.4s}, [x9]')]),
    'x4_swap': ('plant', 'plain', [('subst', 'neon_static_x4_i', 'fsub v0.4s, v5.4s, v0.4s', 'fsub v0.4s, v0.4s, v5.4s')]),
    'hide_if0': ('plant', 'one_to_one', [('subst', 'neon_static_x8_f', HIDE, '.if 0;' + HIDE + ';.endif')]),
    'hide_inst': ('plant', 'one_to_one', [('after', 'neon_static_x8_f', HIDE, '.inst 0x4eb2d661')]),
    'hide_ifdef': ('plant', 'one_to_one', [('subst', 'neon_static_x8_f', HIDE, '#ifdef __aarch64__;'
                                            'fadd v1.4s, v18.4s, v19.4s;#else;' + HIDE + ';#endif')]),
    'hide_macro': ('plant', 'one_to_one', [('top', '.macro fadd a, b, c;fsub \\a, \\b, \\c;.endm')]),
}


class EditError(Exception):
    pass


def code_of(raw):
    """the instruction of a line (the text before //, blanks normalised), or '' if it holds none"""
    t = raw.split('//')[0].strip()
    return '' if re.match(r'\d+:', t) or t.startswith(('ffts_a64_', '.', '#')) else re.sub(r'\s+', ' ', t)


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


def function(lines, name):
    """the indices of the first and last line of `ffts_a64_func name` ... `ffts_a64_endfunc name`"""
    a = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_func', name]]
    b = [i for i, l in enumerate(lines) if l.split() == ['ffts_a64_endfunc', name]]
    if len(a) != 1 or len(b) != 1 or a[0] > b[0]:
        raise EditError('%s: not exactly one ffts_a64_func ... ffts_a64_endfunc pair' % name)
    return a[0], b[0]


def sink(lines, name):
    """every post-indexed store of the loop body, from the last to the first, moved down while the next instruction
    neither writes one of its data registers nor names its base register, and is not the branch"""
    a, b = function(lines, name)
    lab = [i for i in range(a, b) if re.match(r'\s*\d+:', lines[i])]
    br = [i for i in range(a, b) if code_of(lines[i]).startswith('b.ne ')]
    if len(lab) != 1 or len(br) != 1 or lab[0] > br[0]:
        raise EditError('%s: not one loop (label, b.ne)' % name)
    seq = [(i, code_of(lines[i])) for i in range(lab[0] + 1, br[0])]
    stores = [s for s in seq if operands(s[1])[0] in ('st1', 'st2') and operands(s[1])[4]]
    if not stores:
        raise EditError('%s: no post-indexed store in the loop' % name)
    moved = 0
    for st in reversed(stores):
        _, _, data, base, _ = operands(st[1])
        k = seq.index(st)
        while k + 1 < len(seq):
            nx = seq[k + 1][1]
            if operands(nx)[1] & data or re.search(r'\b%s\b' % base, nx):
                break
            seq[k], seq[k + 1] = seq[k + 1], seq[k]
            k += 1; moved += 1
    if not moved:
        raise EditError('%s: no store could be moved' % name)
    return lines[:lab[0] + 1] + [lines[i] for i, _ in seq] + lines[br[0]:]


def planted(new):
    return ['\t%-44s// planted' % x.strip() for x in new.split(';')]


def anchored(lines, op, name, old, new):
    a, b = function(lines, name)
    hits = [i for i in range(a + 1, b) if code_of(lines[i]) == old]
    if len(hits) != 1:
        raise EditError('%s: the anchor "%s" matches %d instructions' % (name, old, len(hits)))
    i = hits[0]
    return lines[:i + (op == 'after')] + planted(new) + lines[i + (op != 'before'):]


def make(name, lines):
    if name not in VARIANTS:
        raise EditError('unknown variant ' + name)
    for step in VARIANTS[name][2]:
        if step[0] == 'sink':
            for fn in step[1]:
                lines = sink(lines, fn)
        elif step[0] == 'top':
            i = function(lines, 'neon_static_x4_f')[0]
            lines = lines[:i] + planted(step[1]) + lines[i:]
        else:
            lines = anchored(lines, *step)
    return lines


def main():
    a = sys.argv[1:]
    if a == ['list']:
        for n, (kind, base, _) in VARIANTS.items():
            print(n, kind, base)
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
    print(__doc__.split('\n\n')[2], file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
