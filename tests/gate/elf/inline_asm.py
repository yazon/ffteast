#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025–2026 Wojciech Czaplejewicz
"""inline_asm.py -- the registers of the AArch64 inline assembly of a C file against its operands and clobbers (stage S2
of the gate).

usage: inline_asm.py <preprocessed file> <source name>

The input is the output of the compiler's preprocessor (-E, with line markers) for the build under test, so every macro
of the assembly is expanded as the compiler sees it. Each asm statement that a line marker places in <source name> is
read: the string literals of its template, joined and decoded, and its operands and clobbers. Every instruction of the
template must be in a closed vocabulary, which says what the instruction reads and writes: an instruction, an operand
form or a register name that it does not know is a finding, never skipped. Findings:

  - a vector or general register that the template writes and the clobber list does not name;
  - a write of v8-v15 (the caller owns their low halves), of x18 (the platform register) or of sp, declared or not;
  - an operand %[name] that is not declared, or that the template writes and whose constraint is not "+r";
  - a register named in the template that is read before the statement has written it (between two statements the
    compiler may use every clobbered register, so nothing passes from one to the next);
  - a clobber list without "memory";
  - a label or a branch, but for one loop: one label 1 and one "cbnz ..., 1b" after it. Either that is the last
    instruction, or the label 2 comes next, and then the instruction before the label 1 is "cbz ..., 2f", which leaves
    the loop out. The registers are followed in the order of the template, which is the order of the first pass through
    the loop, and with a cbz a second time without the loop.

Prints "inline_asm: <n> statements, <m> instructions, <f> fmla/fmls; written <registers and operands>; clobbered and not
written <registers>; <k> finding(s)", then one line per finding, "  statement <i> (line <l>): <finding>".
Exit status: 0 no finding, 1 findings, 2 a usage error, an unreadable file or an asm statement that does not parse.
"""
import re
import sys

TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_]\w*|\.?\d[\w.]*|\S')
MARKER = re.compile(r'#\s*(?:line\s+)?(\d+)\s+"([^"]*)"')
ESCAPES = {'n': '\n', 't': '\t', '\\': '\\', '"': '"'}

V = r'v(\d+)\.(?:4s|2s|2d|16b|8b)'
P = r'%\[(\w+)\]'                       # an operand
R = r'(%\[\w+\]|x\d+|sp)'               # an operand or a general register by name
IMM = r'#-?\d+'
# <pattern> -> what each group is: r read, w written, m read and written, b base register: written with a post-index
VOCABULARY = [(re.compile(p), g) for p, g in (
    (r'(?:fadd|fsub|fmul|zip1|zip2|trn1|trn2) %s, %s, %s' % (V, V, V), 'wrr'),
    (r'(?:fmla|fmls) %s, %s, %s' % (V, V, V), 'mrr'),
    (r'ext %s, %s, %s, %s' % (V, V, V, IMM), 'wrr'),
    (r'tbl %s, \{%s\}, %s' % (V, V, V), 'wrr'),
    (r'(?:rev64|mov) %s, %s' % (V, V), 'wr'),
    (r'fmov %s, #\d+\.\d+' % V, 'w'),
    (r'ldp q(\d+), q(\d+), \[%s(?:, %s)?\]' % (R, IMM), 'wwr'),
    (r'ldp q(\d+), q(\d+), \[%s\](, %s)' % (R, IMM), 'wwb'),
    (r'ld2 \{%s, %s\}, \[%s\](, %s)?' % (V, V, R, IMM), 'wwb'),
    (r'st2 \{%s, %s\}, \[%s\](, %s)?' % (V, V, R, IMM), 'rrb'),
    (r'ldp s(\d+), s(\d+), \[%s\](, %s)?' % (R, IMM), 'wwb'),
    (r'stp s(\d+), s(\d+), \[%s\](, %s)?' % (R, IMM), 'rrb'),
    (r'ldr q(\d+), \[%s(?:, %s)?\]' % (R, IMM), 'wr'),
    (r'ldr q(\d+), \[%s, %s\]' % (R, R), 'wrr'),
    (r'stp q(\d+), q(\d+), \[%s(?:, %s)?\]' % (R, IMM), 'rrr'),
    (r'(?:add|sub) %s, %s, %s' % (R, R, IMM), 'wr'),
    (r'(?:add|sub) %s, %s, %s' % (R, R, R), 'wrr'),
    (r'cbnz %s, 1b' % R, 'r'),
    (r'cbz %s, 2f' % R, 'r'),
)]
LABELS = ('1:', '2:')
ALIGN = re.compile(r'\.p2align \d')


class Bad(Exception):
    pass


def tokens(text, source):
    """the tokens of the preprocessed text that a line marker places in `source`, each with its line there"""
    inside, line = False, 0
    for raw in text.split('\n'):
        m = MARKER.match(raw)
        if m:
            line, inside = int(m.group(1)), m.group(2) == source
            continue
        if inside:
            for t in TOKEN.findall(raw):
                yield t, line
        line += 1


def statements(toks):
    """(line, [template, outputs, inputs, clobbers]) of each asm statement, each part a list of tokens"""
    i = 0
    while i < len(toks):
        if toks[i][0] not in ('asm', '__asm', '__asm__'):
            i += 1
            continue
        line, i = toks[i][1], i + 1
        while toks[i][0] in ('volatile', '__volatile__', '__volatile'):
            i += 1
        if toks[i][0] != '(':
            raise Bad('line %d: asm followed by %s' % (line, toks[i][0]))
        parts, depth, i = [[]], 1, i + 1
        while depth:
            if i >= len(toks):
                raise Bad('line %d: the asm statement does not end' % line)
            t = toks[i][0]
            depth += (t in '([') - (t in ')]')
            if t == ':' and depth == 1:
                parts.append([])
            elif depth:
                parts[-1].append(t)
            i += 1
        if len(parts) != 4:
            raise Bad('line %d: %d parts, not template, outputs, inputs and clobbers' % (line, len(parts)))
        yield line, parts


def string(toks, line):
    """the value of adjacent string literals"""
    out = ''
    for t in toks:
        if len(t) < 2 or t[0] != '"':
            raise Bad('line %d: %s in the place of a string literal' % (line, t))
        for e in re.findall(r'\\(.)', t[1:-1]):
            if e not in ESCAPES:
                raise Bad('line %d: the escape \\%s' % (line, e))
        out += re.sub(r'\\(.)', lambda m: ESCAPES[m.group(1)], t[1:-1])
    return out


def split(toks):
    """the comma-separated items of a part, at the top level"""
    items, depth = [[]], 0
    for t in toks:
        depth += (t in '([') - (t in ')]')
        if t == ',' and not depth:
            items.append([])
        else:
            items[-1].append(t)
    return [] if items == [[]] else items


def operands(part, line):
    """{name: constraint} of [name] "constraint" (expression), ..."""
    out = {}
    for it in split(part):
        if len(it) < 7 or it[0] != '[' or it[2] != ']' or it[4] != '(' or it[-1] != ')' or it[1] in out:
            raise Bad('line %d: the operand %s' % (line, ' '.join(it)))
        out[it[1]] = string([it[3]], line)
    return out


def check(line, parts):
    """(instructions, fused, written, clobbers, findings) of one statement"""
    ops = operands(parts[1], line)
    outputs = set(ops)
    for name, c in operands(parts[2], line).items():
        if name in outputs:
            raise Bad('line %d: the operand %s twice' % (line, name))
        ops[name] = c
    clobbers = [string(it, line) for it in split(parts[3])]
    found, written, n, fused = [], [], 0, 0

    def read(r):
        if r[0] in 'vx' and r not in written:
            found.append('%s is read before the statement writes it' % r)

    def write(r):
        if r in written:
            return
        written.append(r)
        if r[0] == '%':
            if ops.get(r[2:-1], '+r') != '+r':
                found.append('%s is written and its constraint is "%s", not "+r"' % (r, ops[r[2:-1]]))
        elif r in ('x18', 'sp') or (r[0] == 'v' and 8 <= int(r[1:]) <= 15):
            found.append('%s is written' % r)
        elif r not in clobbers:
            found.append('%s is written and not in the clobber list' % r)

    code = [' '.join(ins.split()) for ins in string(parts[0], line).split('\n')]
    code = [ins for ins in code if ins and not ALIGN.fullmatch(ins)]
    # the places of label 1, cbnz, cbz and label 2; around holds those that a cbz leaves out
    at = [[i for i, ins in enumerate(code) if ins.startswith(s)] for s in ('1:', 'cbnz ', 'cbz ', '2:')]
    around, flow = range(0), []
    if any(at):
        once = [len(x) for x in at]
        plain = once == [1, 1, 0, 0] and at[0][0] < at[1][0] == len(code) - 1
        if once == [1, 1, 1, 1] and at[2][0] + 1 == at[0][0] < at[1][0] == at[3][0] - 1:
            around = range(at[0][0], at[1][0] + 1)
        elif not plain:
            found.append('not one loop: label 1 in %d place(s), cbnz in %d, cbz in %d, label 2 in %d' % tuple(once))
    for i, ins in enumerate(code):
        if ins in LABELS:
            continue
        n += 1
        for pat, uses in VOCABULARY:
            m = pat.fullmatch(ins)
            if m:
                break
        else:
            found.append('outside the vocabulary: %s' % ins)
            continue
        fused += ins.startswith(('fmla ', 'fmls '))
        regs = [g if not g.isdigit() else 'v%d' % int(g) for g in m.groups()[:len(uses)]]
        for r in regs:
            if r[0] == '%' and r[2:-1] not in ops:
                found.append('%s is not declared' % r)
            elif r[0] == 'v' and int(r[1:]) > 31:
                found.append('outside the vocabulary: %s' % ins)
        for r, u in zip(regs, uses):
            if u in 'rmb':
                read(r)
        out = [r for r, u in zip(regs, uses) if u in 'wm' or (u == 'b' and m.group(len(uses) + 1))]
        for r in out:
            write(r)
        if i not in around:
            flow.append(([r for r, u in zip(regs, uses) if u in 'rmb'], out))
    if around:
        known, full = set(), {f.split()[0] for f in found if ' is read before ' in f}
        for reads, out in flow:
            for r in reads:
                if r[0] in 'vx' and r not in known and r not in full:
                    found.append('%s is read before the statement writes it if the loop is left out' % r)
                    known.add(r)
            known.update(out)
    if 'memory' not in clobbers:
        found.append('"memory" is not in the clobber list')
    return n, fused, written, clobbers, found


def spell(regs):
    """vector registers as ranges, then the other names"""
    v = sorted(int(r[1:]) for r in regs if re.fullmatch(r'v\d+', r))
    out, i = [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[j] + 1:
            j += 1
        out.append('v%d' % v[i] if i == j else 'v%d-v%d' % (v[i], v[j]))
        i = j + 1
    out += sorted(r for r in regs if not re.fullmatch(r'v\d+', r))
    return ' '.join(out) or 'none'


def main(argv):
    if len(argv) != 3:
        sys.stderr.write('usage: inline_asm.py <preprocessed file> <source name>\n')
        return 2
    try:
        with open(argv[1], encoding='utf-8') as f:
            text = f.read()
        res = [(line,) + check(line, parts) for line, parts in statements(list(tokens(text, argv[2])))]
    except (OSError, UnicodeDecodeError, Bad, IndexError) as e:
        print('inline_asm: %s' % e)
        return 2
    written = {r for x in res for r in x[3]}
    idle = {r for x in res for r in x[4]} - written - {'memory'}
    k = sum(len(x[5]) for x in res)
    print('inline_asm: %d statements, %d instructions, %d fmla/fmls; written %s; clobbered and not written %s; '
          '%d finding(s)' % (len(res), sum(x[1] for x in res), sum(x[2] for x in res), spell(written), spell(idle), k))
    for i, x in enumerate(res):
        for f in x[5]:
            print('  statement %d (line %d): %s' % (i + 1, x[0], f))
    return 1 if k else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
