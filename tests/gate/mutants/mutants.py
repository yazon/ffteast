#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""mutants.py - the planted kernel defects of gate stage S8: applies the mutants of mutants.txt to copies of the kernel
sources in the gate's work directory (for e and o the committed src/neon64_static_{e,o}.S, for x the plain form of the
x kernels, gen_x48.py --form plain), and judges each mutant's stage results against the verdicts pinned in
verdicts.txt. run_gate.sh drives it; it never edits a file of the repository.
A second table, fused.txt with fused_verdicts.txt, has the mutants of the committed x source src/neon64_static_x.S, the
fused form; it is used in the same way in the place of mutants.txt and verdicts.txt.

usage:
  mutants.py list <mutants.txt> quick|full
      one line "<name> <kernel source e|o|x> <kind>" per mutant of the tier (quick: the subset; full: every mutant)
  mutants.py apply <mutants.txt> <name> <in.S> <out.S>
      writes the mutated source; exit 1, with the reason on stderr, if the mutant is unknown, an anchor matches no line
      or more than one, two edits share a line, or the result does not differ from the input in exactly the edited
      lines (a refused mutant is a fatal error for the gate, never a pass)
  mutants.py check <mutants.txt>
      parses the table and checks its own rules (exit 0 or 1)
  mutants.py judge <mutants.txt> <verdicts.txt> <result dir> quick|full [--fused-ops N] [--actual]
      classifies the stage results of every mutant of the tier (files <result dir>/<name>.<stage>.*, written by
      run_gate.sh) into one verdict per stage, and compares them with verdicts.txt. Prints one line per mutant,
          MUT <name> <family> <kind> MATCH|DIFF <verdict per stage>
      with the pinned verdicts after DIFF, then one line per family, "FAMILY <family> <matching> <mutants>".
      Exit 0 if every mutant of the tier matches, 1 otherwise. --actual prints the observed verdicts as verdicts.txt
      lines instead (for re-pinning after a deliberate change; the diff of verdicts.txt is then reviewed). --fused-ops:
      the number of fused multiply-adds the kernel object must have (default 0; the fused form: 56).

Stages and their verdicts (no blanks inside a verdict):
  C    the symbolic checker of S1 (tools/neon64/check_eo.py for e and o; check_x48.py for x: its final-state mode on
       the six functions and, if that passes, its trace mode on x4): pass | red (findings) | red:simerr (among the
       findings, an instruction the checker's simulation could not evaluate: it refuses the source, but by an internal
       error rather than a semantic difference)
  S2   the static checks of S2 on the mutant object and source: the kernel scan (static_check_eo.py or
       static_check_x48.py), the instruction scan of lib.sh (fused multiply-add, FPCR/FPSR access, x18) and the
       Armv8.0-A vocabulary: pass | red:<scan,isa,arch: the checks that report it, joined by '+'>. isa: another number
       of fused multiply-adds than --fused-ops, or any FPCR/FPSR access or x18
  S3s, S3b  the per-pass oracle g1_check -m both on golden_n32-1024 (S3s) and golden_big (S3b), the mutated kernel
       source's kinds as provider port and every other kind ref:
       pass | crash:iso | crash:chain (a fatal signal, in the mode named) | fail:<k>=<n>,... where <k> is a kind with
       <n> iso records that are not bit-exact, chain=<n> the transforms the composed schedule fails, canary=<n> the
       canary violations of the port provider
  S4   the union harness of the mutated kernel source at base offset 64 B: pass | crash:<region the fault hit> |
       fail:<n>:<flags> (o, e: <n> failing configurations) or fail:<kernel>=<n>,...:<flags> (x, per kernel), flags
       d (output words differ from ARM32), c (the canary: callee-saved, x18, SP, FPCR or the register image),
       m (memory: a red zone, gap or guard byte changed, an output word left unwritten, an input, twiddle or the plan
       copy changed)
  S5   the same harness in its special-value mode at base offset 64 B: pass | crash:<region> |
       fail:<check>=<n>,... (fzdn, dn0, rm: the failing configurations of each check)
  For fused.txt: C is the final-state mode with --form fused, S3s and S3b compare with those golden files as
  oracle/g1_rerec.c recorded them again with the fused model, and d in S4 and S5 is a difference to that model.
  Any stage also gives timeout (the process exceeded its time limit) or err (no result could be read). A mutant that
  was refused or did not assemble gives refused or noasm for every stage.
Rules checked whatever the pins say: a null control passes every stage; the equivalent rewrite passes C, S3s, S3b, S4
and S5; a mutant is red in at least one stage."""
import os, re, sys

KERNEL_FUNCS = {'e': ('neon_static_e_f', 'neon_static_e_i'), 'o': ('neon_static_o_f', 'neon_static_o_i'),
                'x': tuple('neon_static_%s_%s' % (k, d) for k in ('x4', 'x8', 'x8_t') for d in 'fi')}
KINDS = ('mutant', 'equivalent', 'null')
STAGES = ('C', 'S2', 'S3s', 'S3b', 'S4', 'S5')


class TableError(Exception):
    pass


def parse_table(path):
    """mutants.txt -> ordered dict name -> {file, tier, kind, desc, edits: [(function, tag, old, new)]}"""
    muts = {}
    for no, raw in enumerate(open(path, encoding='utf-8'), 1):
        line = raw.rstrip('\n')
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        f = [x.strip() for x in line.split('|')]
        if len(f) != 5 or not all(f):
            raise TableError('%s:%d: expected 5 non-empty fields separated by |' % (path, no))
        name = f[0]
        if f[1] in KERNEL_FUNCS:
            if not re.match(r'^[a-z]+[0-9]+$', name):
                raise TableError('%s:%d: bad mutant name %r' % (path, no, name))
            if name in muts:
                raise TableError('%s:%d: mutant %s declared twice' % (path, no, name))
            if f[2] not in ('quick', 'full') or f[3] not in KINDS:
                raise TableError('%s:%d: tier must be quick or full, kind one of %s' % (path, no, ', '.join(KINDS)))
            muts[name] = {'file': f[1], 'tier': f[2], 'kind': f[3], 'desc': f[4], 'edits': []}
        else:
            if name not in muts:
                raise TableError('%s:%d: edit of undeclared mutant %s' % (path, no, name))
            m = muts[name]
            if f[1] not in KERNEL_FUNCS[m['file']]:
                raise TableError('%s:%d: %s is not a function of the %s kernel source' % (path, no, f[1], m['file']))
            if not re.match(r'^[0-9]+$', f[2]):
                raise TableError('%s:%d: the A32 line must be a number' % (path, no))
            m['edits'].append((f[1], f[2], norm(f[3]), [norm(x) for x in f[4].split(';')]))
    for name, m in muts.items():
        if (m['kind'] == 'null') != (not m['edits']):
            raise TableError('%s: mutant %s: a null control has no edit, every other mutant at least one' % (path, name))
    return muts


def norm(s):
    return ' '.join(s.split())


def family(name):
    return re.match(r'^[a-z]+', name).group(0)


def apply(text, name, m):
    """the mutated source text; TableError if an anchor does not match exactly one line"""
    lines = text.split('\n')
    spans = {}
    for fn in KERNEL_FUNCS[m['file']]:
        starts = [i for i, l in enumerate(lines) if l.split()[:2] == ['ffts_a64_func', fn]]
        ends = [i for i, l in enumerate(lines) if l.split()[:2] == ['ffts_a64_endfunc', fn]]
        if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
            raise TableError('%s: function %s not found exactly once in the source' % (name, fn))
        spans[fn] = (starts[0], ends[0])
    hits = []
    for fn, tag, old, new in m['edits']:
        a, b = spans[fn]
        cand = []
        for i in range(a + 1, b):
            code, sep, com = lines[i].partition('//')
            if norm(code) == old and sep and com.lstrip().startswith(tag + ':'):
                cand.append(i)
        if len(cand) != 1:
            raise TableError('%s: the anchor "%s" (%s, A32 line %s) matches %d lines, not exactly one'
                             % (name, old, fn, tag, len(cand)))
        if cand[0] in [h for h, _ in hits]:
            raise TableError('%s: two edits on line %d' % (name, cand[0] + 1))
        if new == [old]:
            raise TableError('%s: the edit of "%s" changes nothing' % (name, old))
        hits.append((cand[0], new))
    out = list(lines)
    for i, new in sorted(hits, reverse=True):
        com = lines[i][lines[i].index('//'):]
        repl = ['\t' + x for x in new[:-1]] + ['\t%-43s %s [mutant %s]' % (new[-1], com, name)]
        out[i:i + 1] = repl
    res = '\n'.join(out)
    if len(out) != len(lines) + sum(len(new) - 1 for _, new in hits) or (m['edits'] and res == text):
        raise TableError('%s: the result does not differ from the input in exactly the edited lines' % name)
    return res


# ---- judging ----------------------------------------------------------------------------------------------------
def rd(path):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            return f.read()
    except OSError:
        return None


def rc_of(path):
    t = rd(path)
    try:
        return int(t.strip())
    except (AttributeError, ValueError):
        return None


def v_check(res, name):
    rc, txt = rc_of('%s/%s.c.rc' % (res, name)), rd('%s/%s.c.txt' % (res, name)) or ''
    first = txt.split('\n', 1)[0]
    if rc == 0 and ': EQUIVALENT ' in first:
        return 'pass'
    if rc == 1 and first.startswith('check-asm ') and first.endswith((' finding(s)', ' finding(s) in the final state')):
        return 'red:simerr' if re.search(r'^ +\S.*: simulation error ', txt, re.M) else 'red'
    return 'err'


def v_s2(res, name, fused_ops):
    krc, ktxt = rc_of('%s/%s.s2k.rc' % (res, name)), rd('%s/%s.s2k.txt' % (res, name)) or ''
    itxt = (rd('%s/%s.s2i.txt' % (res, name)) or '').split()
    arc = rc_of('%s/%s.s2a.rc' % (res, name))
    if krc not in (0, 1) or not re.search(r'^(static scan: |  violations: )', ktxt, re.M) or len(itxt) != 4 \
            or itxt[0] != '1' or arc not in (0, 1):
        return 'err'
    red = []
    if krc:
        red.append('scan')
    if itxt[1:] != [str(fused_ops), '0', '0']:
        red.append('isa')
    if arc:
        red.append('arch')
    return 'red:' + '+'.join(red) if red else 'pass'


def v_s3(res, name, st):
    base = '%s/%s.%s' % (res, name, st)
    rc, txt = rc_of(base + '.rc'), rd(base + '.txt')
    if rc is None or txt is None:
        return 'err'
    if rc == 124:
        return 'timeout'
    m = re.search(r'^CRASH: signal \d+ in the kernel call (iso|chain) ', txt, re.M)
    if m:
        return 'crash:' + m.group(1)
    if re.search(r'^CRASH:', txt, re.M):
        return 'err'
    s = re.findall(r'^SUMMARY iso: (.*)$', txt, re.M)
    if not s:
        return 'err'
    s = s[-1]
    if rc == 0 and s.endswith('| ALL BIT-EXACT'):
        return 'pass'
    if rc != 5:
        return 'err'
    parts = []
    for k, a, b in re.findall(r'\b(e|o|x4|x8|x8_t) (\d+)/(\d+)\b', s.split('|')[0]):
        if a != b:
            parts.append('%s=%d' % (k, int(b) - int(a)))
    m = re.search(r'\| chain (\d+)/(\d+) transforms \|', s)
    if not m:
        return 'err'
    if m.group(1) != m.group(2):
        parts.append('chain=%d' % (int(m.group(2)) - int(m.group(1))))
    m = re.search(r'^CANARY port: \d+ calls .*?\), (\d+) violations', txt, re.M)
    if m and m.group(1) != '0':
        parts.append('canary=' + m.group(1))
    return 'fail:' + ','.join(parts) if parts else 'err'


def segv(txt):
    m = re.search(r'^SIGSEGV at \S+ region=(\S+) during: ', txt, re.M)
    return 'crash:' + m.group(1) if m else None


def v_s4(res, name, h):
    base = '%s/%s.s4' % (res, name)
    rc, txt = rc_of(base + '.rc'), rd(base + '.txt')
    if rc is None or txt is None:
        return 'err'
    if rc == 124:
        return 'timeout'
    if rc == 139:
        return segv(txt) or 'err'
    if h == 'x':
        per = re.findall(r'^SUMMARY (x4|x8|x8_t) *: (\d+) configs, .*, differing words (\d+), differing bits \d+, configs with '
                         r'ref\.c != ARM32 (\d+), ABI/FPCR canary (\d+), image \(v8-v15 high, x4 v24-v31\) (\d+), red zone/gap/ws '
                         r'(\d+), failing configs (\d+)$', txt, re.M)
        tot = re.search(r'^SUMMARY xh_x48: base offset 64 B, .*, failing configs (\d+)$', txt, re.M)
        if len(per) != 3 or not tot:
            return 'err'
        if rc == 0 and tot.group(1) == '0':
            return 'pass'
        cnt, fl = [], set()
        for k, _, dw, refd, abi, img, mem, nf in per:
            if refd != '0':
                return 'err'
            if nf != '0':
                cnt.append('%s=%s' % (k, nf))
            if dw != '0':
                fl.add('d')
            if abi != '0' or img != '0':
                fl.add('c')
            if mem != '0':
                fl.add('m')
        if rc != 1 or not cnt:
            return 'err'
        return 'fail:%s:%s' % (','.join(cnt), ''.join(x for x in 'dcm' if x in fl))
    tot = re.search(r'^SUMMARY xh_%s: base offset 64 B, .*, failing configs (\d+)$' % h, txt, re.M)
    if not tot:
        return 'err'
    if rc == 0 and tot.group(1) == '0':
        return 'pass'
    fl, n = set(), 0
    for l in re.findall(r'^N=.* FAIL$', txt, re.M):
        m = re.search(r'\| L0 diff=(\d+) \(\d+ bits\) L1 diff=(\d+) \(\d+ bits\) ref diff=(\d+) \| unwritten (\d+)/(\d+) '
                      r'redzone (\d+)/(\d+) pad (\d+)/(\d+) \| canary ([0-9a-f]+)/([0-9a-f]+) mem ([0-9a-f]+)/([0-9a-f]+) \|', l)
        if not m:
            return 'err'
        g = m.groups()
        if g[2] != '0':
            return 'err'
        n += 1
        if g[0] != '0' or g[1] != '0':
            fl.add('d')
        if g[9] != '0' or g[10] != '0':
            fl.add('c')
        if any(x != '0' for x in g[3:9] + g[11:13]):
            fl.add('m')
    if rc != 1 or n == 0 or str(n) != tot.group(1):
        return 'err'
    return 'fail:%d:%s' % (n, ''.join(x for x in 'dcm' if x in fl))


def v_s5(res, name, h):
    base = '%s/%s.s5' % (res, name)
    rc, txt = rc_of(base + '.rc'), rd(base + '.txt')
    if rc is None or txt is None:
        return 'err'
    if rc == 124:
        return 'timeout'
    if rc == 139:
        return segv(txt) or 'err'
    hn = {'o': 'xh_o', 'e': 'xh_e', 'x': 'xh_x48'}[h]
    got = dict(re.findall(r'^SUMMARY %s +S5 (fzdn|dn0|rm): base offset 64 B, .*, failing configs (\d+)$' % hn, txt, re.M))
    if sorted(got) != ['dn0', 'fzdn', 'rm']:
        return 'err'
    parts = ['%s=%s' % (c, got[c]) for c in ('fzdn', 'dn0', 'rm') if got[c] != '0']
    if rc == 0 and not parts:
        return 'pass'
    if rc != 1 or not parts:
        return 'err'
    return 'fail:' + ','.join(parts)


def verdicts(res, name, m, fused_ops):
    st = rd('%s/%s.prep' % (res, name))
    st = st.strip() if st else 'err'
    if st != 'ok':                                     # refused, noasm, err
        return [st] * len(STAGES)
    return [v_check(res, name), v_s2(res, name, fused_ops), v_s3(res, name, 's3s'), v_s3(res, name, 's3b'),
            v_s4(res, name, m['file']), v_s5(res, name, m['file'])]


def rule_problems(m, v):
    if m['kind'] == 'null' and any(x != 'pass' for x in v):
        return 'a null control must pass every stage'
    if m['kind'] == 'equivalent' and any(v[i] != 'pass' for i in (0, 2, 3, 4, 5)):
        return 'the equivalent rewrite must pass C, S3s, S3b, S4 and S5'
    if m['kind'] == 'mutant' and all(x == 'pass' for x in v):
        return 'no stage sees the mutant'
    return None


def parse_verdicts(path, muts):
    pins = {}
    for no, raw in enumerate(open(path, encoding='utf-8'), 1):
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        f = raw.split()
        if len(f) != 1 + len(STAGES):
            raise TableError('%s:%d: expected a name and %d verdicts' % (path, no, len(STAGES)))
        if f[0] not in muts or f[0] in pins:
            raise TableError('%s:%d: %s is not a mutant of the table, or pinned twice' % (path, no, f[0]))
        pins[f[0]] = f[1:]
    missing = [n for n in muts if n not in pins]
    if missing:
        raise TableError('%s: no verdicts for %s' % (path, ' '.join(missing)))
    return pins


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    cmd = argv[1]
    try:
        muts = parse_table(argv[2])
        if cmd == 'check' and len(argv) == 3:
            print('%s: %d entries (%s)' % (os.path.basename(argv[2]), len(muts), ', '.join('%s %d' % (k, sum(1 for m in muts.values() if m['kind'] == k)) for k in KINDS)))
            return 0
        if cmd == 'list' and len(argv) == 4 and argv[3] in ('quick', 'full'):
            for n, m in muts.items():
                if argv[3] == 'full' or m['tier'] == 'quick':
                    print(n, m['file'], m['kind'])
            return 0
        if cmd == 'apply' and len(argv) == 6:
            if argv[3] not in muts:
                raise TableError('unknown mutant %s' % argv[3])
            text = open(argv[4], encoding='utf-8').read()
            res = apply(text, argv[3], muts[argv[3]])
            with open(argv[5], 'w', encoding='utf-8') as f:
                f.write(res)
            return 0
        opts, fused_ops = argv[6:], 0
        if opts[:1] == ['--fused-ops'] and len(opts) > 1 and opts[1].isdigit():
            fused_ops, opts = int(opts[1]), opts[2:]
        if cmd == 'judge' and len(argv) >= 6 and argv[5] in ('quick', 'full') and opts in ([], ['--actual']):
            pins = {} if opts else parse_verdicts(argv[3], muts)
            names = [n for n, m in muts.items() if argv[5] == 'full' or m['tier'] == 'quick']
            fams, bad = {}, 0
            for n in names:
                m = muts[n]
                v = verdicts(argv[4], n, m, fused_ops)
                if opts:
                    print(('%-6s %s' % (n, ' '.join('%-14s' % x for x in v))).rstrip())
                    continue
                prob = rule_problems(m, v)
                ok = v == pins[n] and prob is None
                bad += not ok
                fam = 'equiv' if m['kind'] == 'equivalent' else 'null' if m['kind'] == 'null' else family(n)
                a, t = fams.get(fam, (0, 0))
                fams[fam] = (a + ok, t + 1)
                print('MUT %s %s %s %s %s%s%s' % (n, fam, m['kind'], 'MATCH' if ok else 'DIFF',
                                                 ' '.join('%s=%s' % kv for kv in zip(STAGES, v)),
                                                 '' if v == pins[n] else ' | pinned ' + ' '.join(pins[n]),
                                                 '' if prob is None else ' | ' + prob))
            for f, (a, t) in fams.items():
                print('FAMILY %s %d %d' % (f, a, t))
            return 1 if bad else 0
    except TableError as e:
        print('mutants.py: %s' % e, file=sys.stderr)
        return 1
    except OSError as e:
        print('mutants.py: %s' % e, file=sys.stderr)
        return 2
    sys.exit(__doc__)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
