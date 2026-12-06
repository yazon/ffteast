#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""static_check_eo.py -- independent static ABI/hygiene scan of an assembled AArch64 object (`objdump -d
--no-show-raw-insn` text, and with obj= the object itself), written for the e/o kernels.
usage: static_check_eo.py <objdump.txt> <offsets.txt> [expect=FIELD,FIELD,...] [fourleaf] [sp=N] [obj=FILE] [readelf=CMD]
  offsets.txt: lines "field offset" (the plan field offsets the kernels read, e.g. the FFTS_PLAN_* values of
               src/ffts_asm_offsets.h, or offsetof of the real struct _ffts_plan_t).
  expect=...  the set of plan fields each function must load (exactly; e.g. e must never load oe_ws);
  fourleaf    the vocabulary of the four-leaf D-split kernels: every FP instruction operates on .2s or .4s vectors
              only (no scalar or by-element operand, no .2d or other arrangement); the only permutes are trn1, trn2,
              zip1 and zip2 on .2s or .4s vectors and dup vN.2d, vM.d[i] (no 32-bit broadcast, no uzp, ext, ins, mov,
              tbl or rev); every other vector arrangement operand is .2s or .4s (d and q registers in ldr/str/ldp/stp);
  sp=N        the only SP adjustments are -N and +N, and they balance (one frame of N bytes);
  obj=FILE    ELF checks of the object itself (readelf=CMD, default aarch64-linux-gnu-readelf): every global symbol
              is a FUNC GLOBAL HIDDEN with a non-zero size, and every function is one; .note.GNU-stack present; no
              relocations in .text; a 'bti c' landing pad is the first instruction of every function exactly when
              the object carries the GNU property note with BTI (src/neon64_asm.h emits both under
              -mbranch-protection), and there is no other bti.
Per function: instruction count; forbidden mnemonics (fused FP, msr/mrs, any system-register access);
x18/w18 use; x0 (the plan pointer) neither written nor used outside a memory operand; callee-saved registers
written (x19-x29, x30, d8-d15 low halves): each d8-d15 that is written is stored before its first write, and its
last write is the reload from the stack (straight-line scan: these kernels have a single ret, at the end);
SP adjustments (multiples of 16, or exactly sp=N); plan loads ldr/ldp [x0, #imm] mapped to field names via
offsets.txt, and no other access through x0.
Exit 1 on any violation."""
import re, subprocess, sys
dis, offs = sys.argv[1], sys.argv[2]
opts = sys.argv[3:]
expect = next((set(a[7:].split(',')) for a in opts if a.startswith('expect=')), None)
fourleaf = 'fourleaf' in opts
sp_frame = next((int(a[3:]) for a in opts if a.startswith('sp=')), None)
obj = next((a[4:] for a in opts if a.startswith('obj=')), None)
readelf = next((a[8:] for a in opts if a.startswith('readelf=')), 'aarch64-linux-gnu-readelf')
for a in opts:
    if not (a.startswith(('expect=', 'sp=', 'obj=', 'readelf=')) or a == 'fourleaf'):
        sys.exit('static_check_eo.py: unknown option %r' % a)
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
SYSREG = {'msr', 'mrs', 'sys', 'sysl'}
bad = 0
elf_viol = []
bti_note = False
if obj is not None:
    def readelf_out(*args):
        return subprocess.run([readelf, *args, obj], capture_output=True, text=True, check=True).stdout
    gsyms = {}
    for l in readelf_out('-sW').split('\n'):
        p = l.split()
        if len(p) >= 8 and p[0].endswith(':') and p[4] == 'GLOBAL' and p[6] != 'UND':
            gsyms[p[7]] = (p[3], p[5], int(p[2]))
    for name, (typ, vis, size) in sorted(gsyms.items()):
        if (typ, vis) != ('FUNC', 'HIDDEN') or size == 0:
            elf_viol.append('%s: global symbol %s %s with size %d, not a FUNC GLOBAL HIDDEN with a size' % (name, typ, vis, size))
    for fn in funcs:
        if fn not in gsyms:
            elf_viol.append('%s: not a global symbol (only FUNC GLOBAL HIDDEN functions may be defined)' % fn)
    secs = readelf_out('-SW')
    if '.note.GNU-stack' not in secs: elf_viol.append('no .note.GNU-stack section')
    if '.rela.text' in secs: elf_viol.append('relocations in .text')
    bti_note = re.search(r'AArch64 feature: BTI\b', readelf_out('-nW')) is not None
def vreg_num(tok):
    m = re.match(r'^[vqdsbh](\d+)', tok)
    return int(m.group(1)) if m else None
for fn, ins in funcs.items():
    viol = []
    pad = bool(ins) and ins[0] == ('bti', 'c')
    if pad: ins = ins[1:]
    if obj is not None:
        if bti_note and not pad: viol.append('no bti c landing pad, but the object carries the BTI property note')
        if pad and not bti_note: viol.append('bti c landing pad without the BTI property note')
    written_x, written_v, saved = set(), set(), set()
    sp_ops, sp_adj, plan_loads = [], [], []
    first_write, last_is_reload = {}, {}
    for i, (mn, ops) in enumerate(ins):
        toks = [t.strip() for t in re.split(r',(?![^\[]*\])(?![^{]*\})', ops)] if ops else []
        if mn == 'bti': viol.append(f'bti outside the function entry: {mn} {ops}')
        if mn in FUSED: viol.append(f'fused op: {mn} {ops}')
        if mn in SYSREG: viol.append(f'system register access: {mn} {ops}')
        if re.search(r'\b[xw]18\b', ops): viol.append(f'x18 used: {mn} {ops}')
        # stores of callee-saved FP regs (prologue saves)
        if mn in ('stp', 'str') and toks and re.match(r'^d(\d+)$', toks[0]):
            for t in toks[:2 if mn == 'stp' else 1]:
                n = vreg_num(t)
                if n is not None and 8 <= n <= 15 and n not in first_write: saved.add(n)
        reload = mn in ('ldp', 'ldr') and bool(toks) and re.match(r'^d(\d+)$', toks[0]) is not None \
            and re.search(r'\[sp\b', ops) is not None
        # destination registers
        dests = []
        if mn.startswith('st') or mn in ('cmp', 'cmn', 'tst', 'b', 'ret', 'nop') or mn.startswith('b.') or \
                mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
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
                m3 = re.search(r'\[sp, #(-?\d+)\]!', ops) or re.search(r'\[sp\], #(-?\d+)', ops)
                if m3: sp_adj.append(int(m3.group(1)))
                elif mn in ('add', 'sub') and re.match(r'^sp, sp, #(\d+)$', ops):
                    sp_adj.append(int(ops.split('#')[1]) * (1 if mn == 'add' else -1))
                else: sp_adj.append(None)
            elif re.match(r'^[xw]\d+$', d):
                n = int(d[1:]); written_x.add(n); first_write.setdefault(('x', n), i)
            elif re.match(r'^[vqdsbh]\d+$', d):
                n = int(d[1:]); written_v.add(n); first_write.setdefault(n, i)
                last_is_reload[n] = reload
        # the plan pointer x0: read only through ldr/ldp [x0, #imm], never written or copied
        outside = re.sub(r'\[[^\]]*\]', '', ops)
        if re.search(r'\b[xw]0\b', outside): viol.append(f'plan pointer x0 used outside a memory operand: {mn} {ops}')
        if re.search(r'\[x0\b', ops):
            m4 = re.search(r'\[x0(?:, #(\d+))?\]$', ops)
            if mn == 'ldr' and m4 and re.match(r'^x\d+$', toks[0]):
                plan_loads.append(int(m4.group(1) or 0))
            elif mn == 'ldp' and m4 and re.match(r'^x\d+$', toks[0]) and re.match(r'^x\d+$', toks[1]):
                plan_loads += [int(m4.group(1) or 0), int(m4.group(1) or 0) + 8]
            else:
                viol.append(f'access through the plan pointer other than a 64-bit ldr/ldp: {mn} {ops}')
    cs_x = sorted(n for n in written_x if 19 <= n <= 30)
    cs_v = sorted(n for n in written_v if 8 <= n <= 15)
    unsaved = [n for n in cs_v if n not in saved or not last_is_reload.get(n)]
    if 0 in written_x: viol.append('plan pointer x0 written')
    if cs_x: viol.append(f'callee-saved GPRs written: {cs_x}')
    if unsaved: viol.append(f'callee-saved d-regs written without save/restore: {unsaved}')
    if sp_frame is None:
        sp_bad = [s for s, a in zip(sp_ops, sp_adj) if a is None or a % 16]
        if sp_bad: viol.append(f'SP adjustment not a multiple of 16: {sp_bad}')
    else:
        sp_bad = [s for s, a in zip(sp_ops, sp_adj) if a is None or abs(a) != sp_frame]
        if sp_bad: viol.append(f'SP adjustment other than -{sp_frame}/+{sp_frame}: {sp_bad}')
        elif sum(sp_adj): viol.append(f'SP adjustments do not balance: {sp_adj}')
    pl = sorted(set((o, field_at.get(o, '??')) for o in plan_loads))
    if any(f == '??' for _, f in pl): viol.append(f'plan load at unknown offset: {pl}')
    if expect is not None and set(f for _, f in pl) != expect:
        viol.append(f'plan fields loaded {sorted(set(f for _, f in pl))} != expected {sorted(expect)}')
    # the four-leaf vocabulary: FP on .2s/.4s vectors, the permutes trn1/trn2/zip1/zip2 and dup .2d, no other arrangement
    def ops_of(o):
        return [t.strip() for t in re.split(r',(?![^\[]*\])(?![^{]*\})', o)] if o else []
    def arrs(o):
        return re.findall(r'\bv\d+\.(\w+)', o)
    fp_elem, fp_arr, perm, other_arr = [], [], [], []
    for m, o in ins:
        t = f'{m} {o}'
        if m.startswith('f'):
            vec = [re.fullmatch(r'v\d+\.(2s|4s)', x) for x in ops_of(o)]
            if not o or any(re.search(r'\]$|^[bhsdq]\d+$', x) for x in ops_of(o)):
                fp_elem.append(t)           # scalar (s/d/h register) or by-element (v2.s[1]) operand
            elif not all(vec) or len({v.group(1) for v in vec}) != 1:
                fp_arr.append(t)            # .2d, .4h, ..., or mixed arrangements
        elif m in ('trn1', 'trn2', 'zip1', 'zip2'):
            if len(set(arrs(o))) != 1 or arrs(o)[0] not in ('2s', '4s') or len(arrs(o)) != 3:
                perm.append(t)
        elif m in ('dup', 'uzp1', 'uzp2', 'ext', 'ins', 'mov', 'umov', 'smov', 'tbl', 'tbx', 'rev16', 'rev32', 'rev64') \
                and re.search(r'\bv\d+\.', o):
            if not (m == 'dup' and re.fullmatch(r'v(\d+)\.2d, v\d+\.d\[[01]\]', o)):
                perm.append(t)
        elif any(a not in ('2s', '4s') for a in arrs(o)):
            other_arr.append(t)             # ld1/ld2/st2 and any other vector operand: .2s or .4s only
    if fourleaf and fp_elem:
        viol.append(f'FP instructions with a scalar or by-element operand: {fp_elem[:3]} ({len(fp_elem)})')
    if fourleaf and fp_arr:
        viol.append(f'FP instructions on an arrangement other than .2s or .4s: {fp_arr[:3]} ({len(fp_arr)})')
    if fourleaf and perm:
        viol.append(f'permutes other than trn1, trn2, zip1, zip2 (.2s, .4s) and dup .2d: {perm[:3]} ({len(perm)})')
    if fourleaf and other_arr:
        viol.append(f'vector operands other than .2s or .4s: {other_arr[:3]} ({len(other_arr)})')
    print(f'{fn}: {len(ins)} instructions (incl. padding nops: {sum(1 for m, _ in ins if m == "nop")})'
          + ('; bti c landing pad' if pad else ''))
    print(f'  GPRs written: {sorted(written_x)}; V regs written: {sorted(written_v)} ({len(written_v)})')
    print(f'  callee-saved written: x{cs_x or "-"} v{cs_v or "-"}; d-regs saved {sorted(saved) or "-"}'
          f' restored last {sorted(n for n in cs_v if last_is_reload.get(n)) or "-"}')
    print(f'  SP writes: {sp_ops or "none"}')
    print(f'  plan loads [x0,#imm]: ' + ', '.join(f'#{o}={f}' for o, f in pl))
    if fourleaf:
        print(f'  four-leaf vocabulary: FP scalar/by-element {len(fp_elem)}, FP other arrangement {len(fp_arr)}, other '
              f'permutes {len(perm)}, other vector operands {len(other_arr)}')
    print(f'  violations: {viol or "none"}')
    bad |= bool(viol)
if obj is not None:
    print(f'ELF: {"BTI property note" if bti_note else "no BTI property note"}; violations: {elf_viol or "none"}')
    bad |= bool(elf_viol)
if not funcs:
    print('no function found')
    bad = 1
sys.exit(1 if bad else 0)
