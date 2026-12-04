# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
#
# lutdiff.py - field-by-field comparison of two lutdump.c files of the same layout (the gate's diagnostic when a
# plan-table dump differs, stage S6 and its controls). Classifies differing ws words as sign-bit-only
# (x ^ y == 0x80000000) or value (ulp distance), prints the differing records of N <= 128 and N = 2^20, and a TOTAL line.
#   python3 lutdiff.py <dump A> <dump B>
import sys, struct
def records(buf):
    off = 0
    while off < len(buf):
        N, nl, nb, i0, i1, i2 = struct.unpack_from('<6Q', buf, off); off += 48
        ws = struct.unpack_from('<%dI' % (nb // 4), buf, off); off += nb
        wsis = struct.unpack_from('<%dQ' % nl, buf, off); off += 8 * nl
        ofs = struct.unpack_from('<%dq' % (N // 8), buf, off); off += 8 * (N // 8)
        iss = struct.unpack_from('<%dq' % N, buf, off); off += 8 * N
        k = struct.unpack_from('<12I', buf, off); off += 48
        yield dict(N=N, hdr=(nl, nb, i0, i1, i2), ws=ws, ws_is=wsis, offsets=ofs, is_=iss, ee=k[0:4], eo=k[4:8], oe=k[8:12])
def ordered(u):   # float bits -> monotonic int for ulp distance
    return (0x80000000 - (u & 0x7fffffff)) if (u & 0x80000000) else (0x80000000 + u)
a = list(records(open(sys.argv[1], 'rb').read())); b = list(records(open(sys.argv[2], 'rb').read()))
assert len(a) == len(b)
tot = dict(sign=0, value=0, maxulp=0)
for idx, (ra, rb) in enumerate(zip(a, b)):
    sg = -1 if idx % 2 == 0 else 1
    msgs = []
    for fld in ('hdr', 'ws_is', 'offsets', 'is_', 'ee', 'eo', 'oe'):
        if ra[fld] != rb[fld]:
            if fld in ('ee', 'eo', 'oe'):
                msgs.append(f"{fld}: {' '.join('%08x' % x for x in ra[fld])} vs {' '.join('%08x' % x for x in rb[fld])}")
            else:
                msgs.append(f"{fld} differs")
    if ra['hdr'] == rb['hdr']:
        s = v = 0; mu = 0; sample = None
        for i, (x, y) in enumerate(zip(ra['ws'], rb['ws'])):
            if x == y: continue
            if x ^ y == 0x80000000: s += 1
            else:
                v += 1; mu = max(mu, abs(ordered(x) - ordered(y)))
                if sample is None: sample = (i, x, y)
        if s or v:
            msgs.append(f"ws: {len(ra['ws'])} words, sign-bit-only diffs {s}, value diffs {v} (max {mu} ulp)" + (f" e.g. word {sample[0]}: {sample[1]:08x} vs {sample[2]:08x}" if sample else ""))
        tot['sign'] += s; tot['value'] += v; tot['maxulp'] = max(tot['maxulp'], mu)
    if msgs and (ra['N'] <= 128 or ra['N'] == 1 << 20):
        print(f"N={ra['N']:7d} sign={sg:+d}: " + "; ".join(msgs))
print("TOTAL ws sign-bit-only word diffs:", tot['sign'], " value word diffs:", tot['value'], " max ulp:", tot['maxulp'])
