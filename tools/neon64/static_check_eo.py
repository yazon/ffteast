#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""static_check_eo.py -- independent static ABI/hygiene scan of an AArch64 object (`objdump -d --no-show-raw-insn`
text), written for the e/o kernels.
usage: static_check_eo.py <objdump.txt> <offsets.txt> [expect=FIELD,FIELD,...] [dsplit]
  offsets.txt: lines "field offset" (offsetof of the real struct _ffts_plan_t, e.g. printed by a small C program).
  expect=...  the set of plan fields each function must load (exactly; e.g. e must never load oe_ws);
  dsplit      every vector operand must be 64-bit (.2s/.8b or a d register): no .4s/.2d/.16b/q operand.
Per function: instruction count; forbidden mnemonics (fused FP, msr/mrs, any system-register access);
x18/w18 use; callee-saved registers written (x19-x29, x30, d8-d15 low halves) and whether each is saved
before its first write and restored on every ret path (straight-line scan: these kernels have a single ret);
SP arithmetic (must be multiples of 16); plan loads [x0, #imm] mapped to field names via offsetof.
Exit 1 on any violation."""
import re, sys
dis, offs = sys.argv[1], sys.argv[2]
expect = next((set(a[7:].split(',')) for a in sys.argv[3:] if a.startswith('expect=')), None)
dsplit = 'dsplit' in sys.argv[3:]
field_at = {}
for l in open(offs):
    f, o = l.split()
    field_at[int(o)] = f
funcs, cur = {}, None
for l in open(dis):
    m = re.match(r'^[0-9a-f]+ <(\S+)>:', l)
    if m: cur = m.group(1); funcs[cur] = []; continue
    m = re.match(r'^\s+[0-9a-f]+:\s+(\S+)\s*(.*)$', l)
    if m and cur: funcs[cur].append((m.group(1), m.group(2).split('//')[0].strip()))
FUSED = {'fmla', 'fmls', 'fmadd', 'fmsub', 'fnmadd', 'fnmsub', 'fmlal', 'fmlsl', 'fcmla', 'fcadd'}
bad = 0
def vreg_num(tok):
    m = re.match(r'^[vqdsbh](\d+)', tok)
    return int(m.group(1)) if m else None
for fn, ins in funcs.items():
    viol = []
    written_x, written_v, saved, restored = set(), set(), set(), set()
    sp_ops, plan_loads = [], []
    first_write = {}
    for i, (mn, ops) in enumerate(ins):
        toks = [t.strip() for t in re.split(r',(?![^\[]*\])(?![^{]*\})', ops)] if ops else []
        if mn in FUSED: viol.append(f'fused op: {mn} {ops}')
        if mn in ('msr', 'mrs'): viol.append(f'system register access: {mn} {ops}')
        if re.search(r'\b[xw]18\b', ops): viol.append(f'x18 used: {mn} {ops}')
        # stores of callee-saved FP regs (prologue saves)
        if mn in ('stp', 'str') and toks and re.match(r'^d(\d+)$', toks[0]):
            for t in toks[:2 if mn == 'stp' else 1]:
                n = vreg_num(t)
                if n is not None and 8 <= n <= 15 and n not in first_write: saved.add(n)
        if mn in ('ldp', 'ldr') and toks and re.match(r'^d(\d+)$', toks[0]):
            for t in toks[:2 if mn == 'ldp' else 1]:
                n = vreg_num(t)
                if n is not None: restored.add(n)
        # destination registers
        dests = []
        if mn.startswith('st') or mn in ('cmp', 'cmn', 'tst', 'b', 'ret', 'nop') or mn.startswith('b.') or mn in ('cbz', 'cbnz'):
            dests = []
        elif mn in ('ld2', 'ld1', 'ld3', 'ld4'):
            lst = re.search(r'\{([^}]*)\}', ops).group(1)
            m2 = re.match(r'v(\d+)\.\w+\s*-\s*v(\d+)', lst)
            if m2: dests = [f'v{k}' for k in range(int(m2.group(1)), int(m2.group(2)) + 1)]
            else: dests = [t.strip() for t in lst.split(',')]
        elif mn == 'ldp':
            dests = toks[:2]
        elif toks:
            dests = [toks[0]]
        # post-index / pre-index writeback of base register
        wb = re.search(r'\[(x\d+|sp)[^\]]*\](!|,\s*#)', ops)
        if wb: dests.append(wb.group(1))
        for d in dests:
            d = d.split('.')[0].split('[')[0]
            if d == 'sp':
                sp_ops.append(f'{mn} {ops}')
            elif re.match(r'^[xw]\d+$', d):
                n = int(d[1:]); written_x.add(n); first_write.setdefault(('x', n), i)
            elif re.match(r'^[vqdsbh]\d+$', d):
                n = int(d[1:]); written_v.add(n); first_write.setdefault(n, i)
        m4 = re.match(r'^\[x0(?:, #(\d+))?\]$', toks[1] if mn == 'ldr' and len(toks) > 1 else '')
        if m4: plan_loads.append((toks[0], int(m4.group(1) or 0)))
    cs_x = sorted(n for n in written_x if 19 <= n <= 30)
    cs_v = sorted(n for n in written_v if 8 <= n <= 15)
    unsaved = [n for n in cs_v if n not in saved or n not in restored]
    if cs_x: viol.append(f'callee-saved GPRs written: {cs_x}')
    if unsaved: viol.append(f'callee-saved d-regs written without save/restore: {unsaved}')
    sp_bad = []
    for s in sp_ops:
        for imm in re.findall(r'#(-?\d+)', s):
            if int(imm) % 16: sp_bad.append(s)
    if sp_bad: viol.append(f'SP adjustment not a multiple of 16: {sp_bad}')
    pl = sorted(set((o, field_at.get(o, '??')) for _, o in plan_loads))
    if any(f == '??' for _, f in pl): viol.append(f'plan load at unknown offset: {pl}')
    if expect is not None and set(f for _, f in pl) != expect:
        viol.append(f'plan fields loaded {sorted(set(f for _, f in pl))} != expected {sorted(expect)}')
    wide = [f'{m} {o}' for m, o in ins if re.search(r'\.(4s|2d|16b|8h|4h)\b|\bq\d+\b', o)]
    if dsplit and wide: viol.append(f'128-bit or non-.2s vector operands: {wide[:3]} ({len(wide)})')
    print(f'{fn}: {len(ins)} instructions (incl. padding nops: {sum(1 for m, _ in ins if m == "nop")})')
    print(f'  GPRs written: {sorted(written_x)}; V regs written: {sorted(written_v)} ({len(written_v)})')
    print(f'  callee-saved written: x{cs_x or "-"} v{cs_v or "-"}; d-regs saved {sorted(saved) or "-"} restored {sorted(restored) or "-"}')
    print(f'  SP writes: {sp_ops or "none"}')
    print(f'  plan loads [x0,#imm]: ' + ', '.join(f'#{o}={f}' for o, f in pl))
    if dsplit: print(f'  128-bit/non-.2s vector operands: {len(wide)}')
    print(f'  violations: {viol or "none"}')
    bad |= bool(viol)
sys.exit(1 if bad else 0)
