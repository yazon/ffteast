#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""cmp_hash.py -- read and compare ffts_hash outputs (stage S6 of the gate).

usage:
  cmp_hash.py A.txt B.txt KIND [KIND ...] [--min-n N]
      Compare two hash files per run (a run that occurs twice in a file is an error). KIND is a kind present in both files, or REF=TEST: the runs of kind TEST in B
      against the runs of kind REF in A (e.g. bluestein=bluestein_ip compares in-place with out-of-place runs).
      A run is (kind, shape, sign, pattern); its hash, -0 and NaN counts and chk flags must be equal in A and B.
      Prints "<identical>/<total> identical (<runs with -0 words> with -0, <NaN runs> with NaN); differing: <keys>"
      and exits 0 only if every run of the kinds exists in both files, every run is equal, every chk flag is "-",
      and B has exactly the same set of runs as A. --min-n restricts to transforms with at least N points. A line
      "LIMIT ffts_hash <points>" (option -m of the harness) in one of the files leaves larger transforms out of both.
  cmp_hash.py --runs FILE KIND [KIND ...]
      Count the runs of the kinds and their chk flags: "<n> runs, <m> with chk flags (<flag letters>)";
      exit 0 only if n > 0 and m = 0.
  cmp_hash.py --bound FILE KIND [KIND ...]
      The numeric error bound of the harness's error mode (-e) on the runs of the kinds that have an error value:
      complex runs whose every dimension is a power of two or 2^a * 3^b * 5^c with a >= 2 (a size without Bluestein's
      algorithm) are gated by f = (relRMS / 2^-24) / (1.0 + 0.15 log2 N), all others by
      r = max(relRMS, max|err|/peak) / 1e-6. The value f is recomputed here from relRMS and the shape
      and must agree with the harness's (to the printed precision), and the harness's ERR-FAIL marker must agree with
      the verdict. Prints "checked=<n> over=<m> inconsistent=<k>; worst: <kind>=<f or r> ...";
      exit 0 only if n > 0, m = 0 and k = 0.
Exit status 2: usage error or an unreadable file.
"""
import math
import sys

EPS24 = 2.0 ** -24
RELATIVE_KINDS = {'bluestein', 'r1d', 'r2d', 'r1d_even', 'r2d_even'}     # gated by the relative metrics whatever the shape


def is_direct(n):
    """whether n is a power of two or 2^a * 3^b * 5^c with a >= 2"""
    if n & (n - 1) and n % 4:
        return False
    for q in (3, 5):
        while n % q == 0:
            n //= q
    return n & (n - 1) == 0


def points(shape):
    n = 1
    for d in shape.split('x'):
        n *= int(d)
    return n


DUPS = []


def limit_of(path):
    """the smallest number after "LIMIT ffts_hash" in the file, or None"""
    with open(path) as fh:
        n = [int(line.split()[2]) for line in fh if line.startswith('LIMIT ffts_hash ')]
    return min(n) if n else None


def runs_of(path, kinds, min_n=0, max_n=None):
    """{kind: {(shape, sign, pattern): (fields, rest)}} for the lines of the given kinds; a repeated run is noted"""
    out = {k: {} for k in kinds}
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) < 8 or f[0] not in out:
                continue
            if points(f[1]) < min_n or max_n is not None and points(f[1]) > max_n:
                continue
            key = (f[1], f[2], f[3])
            if key in out[f[0]]:
                DUPS.append((path, f[0]) + key)
            out[f[0]][key] = (tuple(f[4:8]), f[8:])
    return out


def compare(args):
    min_n = 0
    if '--min-n' in args:
        i = args.index('--min-n')
        min_n = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 3:
        usage()
    a, b, specs = args[0], args[1], args[2:]
    pairs = [tuple(s.split('=', 1)) if '=' in s else (s, s) for s in specs]
    limits = [n for n in (limit_of(a), limit_of(b)) if n is not None]
    max_n = min(limits) if limits else None
    ra = runs_of(a, {p[0] for p in pairs}, min_n, max_n)
    rb = runs_of(b, {p[1] for p in pairs}, min_n, max_n)
    same, bad, flags_bad, nz, nn, total = [], [], 0, 0, 0, 0
    for ka, kb in pairs:
        keys = sorted(set(ra[ka]) | set(rb[kb]), key=lambda k: (points(k[0]), k[0], k[1], k[2]))
        for k in keys:
            total += 1
            fa = ra[ka].get(k, (None,))[0]
            fb = rb[kb].get(k, (None,))[0]
            if (fa and fa[3] != 'chk=-') or (fb and fb[3] != 'chk=-'):
                flags_bad += 1
            if fa is not None and fa == fb:
                same.append(k)
                nz += fa[1] != 'nz=0'
                nn += fa[2] != 'nan=0'
            else:
                bad.append((kb if ka == kb else ka + '=' + kb,) + k)
    desc = ' '.join('/'.join(k) for k in bad[:6]) + (' ...' if len(bad) > 6 else '')
    print(f"{len(same)}/{total} identical ({nz} with -0, {nn} with NaN); differing: {desc or 'none'}"
          + (f"; chk flags set: {flags_bad}" if flags_bad else '') + (f"; repeated runs: {len(DUPS)}" if DUPS else ''))
    return 0 if total and not bad and not flags_bad and not DUPS else 1


def count_runs(args):
    if len(args) < 2:
        usage()
    r = runs_of(args[0], set(args[1:]))
    n = sum(len(v) for v in r.values())
    letters = sorted({c for v in r.values() for fl, _ in v.values() for c in fl[3][4:] if c != '-'})
    m = sum(1 for v in r.values() for fl, _ in v.values() if fl[3] != 'chk=-')
    print(f"{n} runs, {m} with chk flags ({''.join(letters) or 'none'})" + (f"; repeated runs: {len(DUPS)}" if DUPS else ''))
    return 0 if n and not m and not DUPS else 1


def field(rest, name):
    for t in rest:
        if t.startswith(name + '='):
            return t[len(name) + 1:]
    return None


def bound(args):
    if len(args) < 2:
        usage()
    r = runs_of(args[0], set(args[1:]))
    checked = over = inconsistent = 0
    worst = {}
    for kind, runs in r.items():
        for (shape, sign, pat), (_, rest) in runs.items():
            err = field(rest, 'err')
            if err is None or err == '-':
                continue
            checked += 1
            rel, fv, rv = float(err), field(rest, 'f'), field(rest, 'r')
            formula = kind not in RELATIVE_KINDS and all(is_direct(int(d)) for d in shape.split('x'))
            ok_fields = fv is not None and rv is not None
            if formula and ok_fields and fv != '-':
                n = points(shape)
                f_re = rel / EPS24 / (1.0 + 0.15 * math.log2(n))
                fh = float(fv)
                if not abs(f_re - fh) <= 5e-4 + 1e-3 * fh:      # f printed to 3 decimals, relRMS to 4 digits
                    inconsistent += 1
                value, tag = fh, 'f'
            elif not formula and ok_fields and fv == '-':
                value, tag = float(rv), 'r'
            else:
                inconsistent += 1
                continue
            fail = not (value <= 1.0)
            if fail != ('ERR-FAIL' in rest):
                inconsistent += 1
            over += fail
            w = worst.get(kind)
            if w is None or not (value <= w[0]):
                worst[kind] = (value, tag, shape, sign)
    wdesc = ' '.join(f"{k}={t}:{v:.3f}@{s}/{sg}" for k, (v, t, s, sg) in sorted(worst.items()))
    print(f"checked={checked} over={over} inconsistent={inconsistent}; worst: {wdesc or 'none'}")
    return 0 if checked and not over and not inconsistent else 1


def usage():
    print(__doc__.strip().split('\n\n')[0], file=sys.stderr)
    sys.exit(2)


def main():
    args = sys.argv[1:]
    try:
        if args and args[0] == '--runs':
            return count_runs(args[1:])
        if args and args[0] == '--bound':
            return bound(args[1:])
        return compare(args)
    except (OSError, ValueError) as e:
        print(f"cmp_hash.py: {e}", file=sys.stderr)
        return 2


sys.exit(main())
