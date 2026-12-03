#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""static_check_x48.py -- static scan of the ASSEMBLED x4/x8/x8_t object (objdump + readelf), independent of the
generator and of the symbolic checker.

Per function <prefix>_{x4,x8,x8_t}_{f,i}:
  S1 mnemonic set within {fadd, fsub, fmul, ld1, st1, st2, add, mov, subs, b.ne, ret} (+ ldp/stp q only if allowed);
     no fused op (fmla fmls fmadd fmsub fnmadd fnmsub fmlal fmlsl fcmla fcadd fnmul); a `bti c` landing pad (built
     with branch protection) is allowed as the first instruction only and is not counted
  S2 no msr/mrs (FPCR or any system register: the library never touches FPCR)
  S3 no x18/w18 operand; no x19-x30 / w19-w30 / sp operand at all (x30 only implicitly through ret)
  S4 GPRs written (destinations and post-indexed bases) reported; must be a subset of x0-x8, x12
  S5 V registers named: must be a subset of v0-v7, v16-v23 (register image: no callee-saved v8-v15, no v24-v31)
  S6 every vector operand is .4s (no .2s/.16b/.2d/.8b, no q/d/s scalar form)
  S7 exactly one ret, at the end; numeric branches only backwards to the function's own loop head
  S8 ELF (neon64_asm.h form): each symbol FUNC GLOBAL HIDDEN with a non-zero size (never exported from a shared
     library); .note.GNU-stack present; no relocations in .text
usage: static_check_x48.py OBJ [--prefix P] [--objdump aarch64-linux-gnu-objdump] [--readelf aarch64-linux-gnu-readelf]
"""
import argparse, collections, re, subprocess, sys

FUSED = {'fmla', 'fmls', 'fmadd', 'fmsub', 'fnmadd', 'fnmsub', 'fmlal', 'fmlsl', 'fcmla', 'fcadd', 'fnmul'}
ALLOWED = {'fadd', 'fsub', 'fmul', 'ld1', 'st1', 'st2', 'add', 'mov', 'subs', 'b.ne', 'ret'}
IMAGE = set(range(0, 8)) | set(range(16, 24))
GPR_OK = {'x%d' % i for i in list(range(0, 9)) + [12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('obj'); ap.add_argument('--prefix', default='neon_static')
    ap.add_argument('--objdump', default='aarch64-linux-gnu-objdump')
    ap.add_argument('--readelf', default='aarch64-linux-gnu-readelf')
    a = ap.parse_args()
    dis = subprocess.run([a.objdump, '-d', '--no-show-raw-insn', a.obj], capture_output=True, text=True, check=True).stdout
    funcs, cur = collections.OrderedDict(), None
    for line in dis.split('\n'):
        m = re.match(r'^[0-9a-f]+ <(\w+)>:$', line)
        if m:
            cur = m.group(1); funcs[cur] = []; continue
        m = re.match(r'^\s+([0-9a-f]+):\s+(\S+)\s*(.*?)\s*(?://.*)?$', line)
        if m and cur:
            funcs[cur].append((int(m.group(1), 16), m.group(2), m.group(3).split('<')[0].strip()))
    viol, rep = [], []
    hist_all = collections.Counter()
    for k in ('x4', 'x8', 'x8_t'):
        for d in 'fi':
            name = '%s_%s_%s' % (a.prefix, k, d)
            if name not in funcs:
                viol.append('%s: not found in the object' % name); continue
            ins = [x for x in funcs[name] if x[1] != 'nop' or x is not funcs[name][-1]]
            while ins and ins[-1][1] == 'nop':       # trailing alignment padding
                ins.pop()
            bti = bool(ins) and (ins[0][1], ins[0][2]) == ('bti', 'c')
            if bti:                                  # landing pad of ffts_a64_func under branch protection
                ins = ins[1:]
            hist = collections.Counter(mn for _, mn, _ in ins)
            hist_all += hist
            wr, vregs, arr = set(), set(), collections.Counter()
            for addr, mn, ops in ins:
                tag = '%s+0x%x %s %s' % (name, addr - ins[0][0], mn, ops)
                if mn in FUSED:
                    viol.append('S1 fused op: ' + tag)
                elif mn not in ALLOWED:
                    viol.append('S1 mnemonic outside the allowed set: ' + tag)
                if mn in ('msr', 'mrs'):
                    viol.append('S2 system register access: ' + tag)
                for r in re.findall(r'\b([xw])(\d+)\b', ops):
                    if int(r[1]) >= 18:
                        viol.append('S3 %s%s operand: %s' % (r[0], r[1], tag))
                if re.search(r'\bsp\b|\bwsp\b', ops):
                    viol.append('S3 sp operand: ' + tag)
                for v, ar in re.findall(r'\bv(\d+)\.(\w+)', ops):
                    vregs.add(int(v)); arr[ar] += 1
                if re.search(r'\b[qdsbh]\d+\b', ops):
                    viol.append('S6 scalar/Q register operand: ' + tag)
                if mn in ('add', 'mov', 'subs'):
                    wr.add(ops.split(',')[0].strip())
                if mn in ('ld1', 'st1', 'st2'):
                    m = re.search(r'\[(x\d+)\],\s*#', ops)
                    if m:
                        wr.add(m.group(1))
                if mn == 'b.ne':
                    tgt = int(ops.split()[0], 16)
                    if not (ins[0][0] <= tgt < addr):
                        viol.append('S7 branch target outside the function or forward: ' + tag)
            if set(arr) - {'4s'}:
                viol.append('S6 %s: arrangements %s' % (name, dict(arr)))
            if vregs - IMAGE:
                viol.append('S5 %s: V registers outside v0-v7/v16-v23: %s' % (name, sorted(vregs - IMAGE)))
            if wr - GPR_OK:
                viol.append('S4 %s: GPRs written outside x0-x8, x12: %s' % (name, sorted(wr - GPR_OK)))
            if hist['ret'] != 1 or ins[-1][1] != 'ret':
                viol.append('S7 %s: %d ret, last instruction %s' % (name, hist['ret'], ins[-1][1]))
            rep.append('%-22s %3d instructions%s; GPRs written %s; V registers %s; arrangements %s' % (
                name, len(ins), ' + bti c' if bti else '', ','.join(sorted(wr, key=lambda r: int(r[1:]))),
                'v' + ','.join(map(str, sorted(vregs))), ','.join('.%s %d' % kv for kv in arr.items())))
    # ELF hygiene
    syms = subprocess.run([a.readelf, '-sW', a.obj], capture_output=True, text=True, check=True).stdout
    for k in ('x4', 'x8', 'x8_t'):
        for d in 'fi':
            name = '%s_%s_%s' % (a.prefix, k, d)
            m = re.search(r'\s(\d+)\s+FUNC\s+GLOBAL\s+HIDDEN\s+\d+\s+%s$' % name, syms, re.M)
            if not m or int(m.group(1)) == 0:
                viol.append('S8 %s: not a FUNC GLOBAL HIDDEN with a size' % name)
    secs = subprocess.run([a.readelf, '-SW', a.obj], capture_output=True, text=True, check=True).stdout
    if '.note.GNU-stack' not in secs:
        viol.append('S8 no .note.GNU-stack section')
    if '.rela.text' in secs:
        viol.append('S8 relocations in .text')
    for r in rep:
        print(r)
    print('mnemonics (6 functions): ' + ', '.join('%s %d' % kv for kv in sorted(hist_all.items(), key=lambda kv: (-kv[1], kv[0]))))
    print('static scan: ' + ('CLEAN (S1-S8)' if not viol else '%d violation(s)' % len(viol)))
    for v in viol[:20]:
        print('   ' + v)
    sys.exit(1 if viol else 0)


if __name__ == '__main__':
    main()
