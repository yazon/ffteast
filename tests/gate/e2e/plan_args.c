/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* plan_args.c -- which sizes and ranks the constructors of the real transforms accept, through the public API.
 *
 * A real plan must exist exactly for
 *   1d_real  N a power of two, N >= 4;
 *   2d_real  N1 >= 2 of any size and N2 a power of two, N2 >= 4 (N2, the last size, runs the real 1-D transform);
 *   nd_real  rank 2, sizes as 2d_real;
 * and every other call must return NULL: the tables of the real 1-D transform exist for powers of two only, and
 * ranks other than 2 read or write outside the plan's arrays or the output buffer.
 *
 * One line per call, both signs:
 *     <constructor> <sizes> <sign> want=<plan|null> got=<plan|null> res=<ok|bad|-> chk=<flags>
 * res: a plan that must exist is executed once, out of place, on uniform input and compared with a double-precision
 * DFT, for up to 1024 points a line and 64 lines; "-" for larger ones and where nothing runs. chk: X got differs from
 * want, D res is bad, "-" none. The last line is "END plan_args lines=<n> flagged=<n>"; the exit status is 0 whenever
 * the program reaches it, so the caller judges the flags.
 *
 * Options:
 *   -1   execute the 1-D plans only (32-bit ARM NEON and x86-64 builds, whose real 2-D transforms crash)
 *   -c   control for a library without the checks: no plan is executed or freed (ffts_free frees parts of some plans
 *        of rank 3 twice) and the odd sizes, whose construction writes outside its tables, are left out
 *   -p   control of the comparison: the first output word of every executed plan becomes a NaN
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffts.h"

#define MAXROW 1024
#define MAXROWS 64

static int only_1d, control, plant;
static long lines, flagged;

static int pow2(size_t n) { return n >= 4 && !(n & (n - 1)); }

static double *alloc_d(size_t n)
{
    double *p = calloc(n, sizeof *p);
    if (!p) { fprintf(stderr, "plan_args: out of memory\n"); exit(2); }
    return p;
}

/* n doubles cos(2 pi k / n), then n doubles sin(2 pi k / n) */
static double *circle(size_t n)
{
    double *t = alloc_d(2 * n);
    size_t k;
    for (k = 0; k < n; k++) {
        t[k] = cos(2 * 3.14159265358979323846 * (double) k / (double) n);
        t[n + k] = sin(2 * 3.14159265358979323846 * (double) k / (double) n);
    }
    return t;
}

/* n words of out against want: every one within 2e-6 of the largest |want|; a NaN is never within */
static int close_to(const float *out, const double *want, double scale, size_t n)
{
    double top = 0;
    size_t i;
    for (i = 0; i < n; i++) if (fabs(want[i] * scale) > top) top = fabs(want[i] * scale);
    for (i = 0; i < n; i++) if (!(fabs(out[i] - want[i] * scale) <= 2e-6 * top)) return 0;
    return 1;
}

/* executes p on n1 rows of n2 values and compares with the DFT: rows, then columns, in double precision */
static int right(ffts_plan_t *p, size_t n1, size_t n2, int sign)
{
    const size_t c = n2 / 2 + 1, real = n1 * n2, cplx = 2 * n1 * c;
    double *x = alloc_d(real), *row = alloc_d(cplx), *ref = alloc_d(cplx), *t1 = circle(n1), *t2 = circle(n2);
    float *in, *out;
    uint32_t seed = 1;
    size_t i, j, a, b;
    int ok;

    if (posix_memalign((void **) &in, 64, cplx * sizeof *in) ||
        posix_memalign((void **) &out, 64, cplx * sizeof *out)) {
        fprintf(stderr, "plan_args: out of memory\n");
        exit(2);
    }
    for (i = 0; i < real; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = (float) ((int32_t) seed / 2147483648.0);
    }
    for (i = 0; i < n1; i++) for (b = 0; b < c; b++) for (j = 0; j < n2; j++) {
        row[2 * (i * c + b)] += x[i * n2 + j] * t2[b * j % n2];
        row[2 * (i * c + b) + 1] -= x[i * n2 + j] * t2[n2 + b * j % n2];
    }
    for (a = 0; a < n1; a++) for (i = 0; i < n1; i++) {
        const double wr = t1[a * i % n1], wi = -t1[n1 + a * i % n1];
        for (b = 0; b < c; b++) {
            const double re = row[2 * (i * c + b)], im = row[2 * (i * c + b) + 1];
            ref[2 * (a * c + b)] += re * wr - im * wi;
            ref[2 * (a * c + b) + 1] += re * wi + im * wr;
        }
    }
    for (i = 0; i < (sign < 0 ? real : cplx); i++) in[i] = (float) (sign < 0 ? x[i] : ref[i]);
    ffts_execute(p, in, out);
    if (plant) out[0] = NAN;
    ok = sign < 0 ? close_to(out, ref, 1, cplx) : close_to(out, x, (double) real, real);
    free(x); free(row); free(ref); free(t1); free(t2); free(in); free(out);
    return ok;
}

static void one(const char *ctor, int rank, size_t *Ns, int sign)
{
    const size_t n1 = rank == 1 ? 1 : Ns[0], n2 = rank == 1 ? Ns[0] : rank >= 2 ? Ns[1] : 0;
    const int nd = !strcmp(ctor, "nd_real");
    const int want = rank == 1 && !nd ? pow2(n2) : rank == 2 && n1 >= 2 && pow2(n2);
    const char *res = "-";
    char flags[3] = "", sizes[64] = "";
    ffts_plan_t *p;
    int i;

    if (control) for (i = 0; i < rank; i++) if (Ns[i] & 1) return;
    for (i = 0; i < rank; i++) sprintf(sizes + strlen(sizes), "%s%zu", i ? "x" : "", Ns[i]);
    if (rank < 1) sprintf(sizes, "rank%d", rank);
    p = nd ? ffts_init_nd_real(rank, Ns, sign) : rank == 1 ? ffts_init_1d_real(Ns[0], sign)
                                                           : ffts_init_2d_real(Ns[0], Ns[1], sign);
    if (!!p != want) strcat(flags, "X");
    if (p && want && !control) {
        if (n2 <= MAXROW && n1 <= MAXROWS && !(only_1d && rank == 2)) {
            res = right(p, n1, n2, sign) ? "ok" : "bad";
            if (res[0] == 'b') strcat(flags, "D");
        }
        ffts_free(p);
    }
    printf("%s %s %d want=%s got=%s res=%s chk=%s\n", ctor, sizes, sign, want ? "plan" : "null", p ? "plan" : "null",
           res, flags[0] ? flags : "-");
    lines++;
    flagged += flags[0] != 0;
}

int main(int argc, char **argv)
{
    static const size_t big[] = { 96, 100, 127, 128, 129, 255, 256, 257, 384, 512, 1000, 1023, 1024, 1025, 4095, 4096,
                                  4098, 6144, 8192, 65535, 65536, 65538, 100000, 1048576 };
    static const size_t rows[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 20, 33, 64 };
    static const size_t cols[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 32, 48, 64, 100, 128 };
    size_t Ns[4], i, j;
    int a, s, r;

    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-1")) only_1d = 1;
        else if (!strcmp(argv[a], "-c")) control = 1;
        else if (!strcmp(argv[a], "-p")) plant = 1;
        else { fprintf(stderr, "usage: plan_args [-1] [-c] [-p]\n"); return 2; }
    }
    for (s = -1; s <= 1; s += 2) {
        for (i = 0; i <= 70; i++) { Ns[0] = i; one("1d_real", 1, Ns, s); }
        for (i = 0; i < sizeof big / sizeof big[0]; i++) { Ns[0] = big[i]; one("1d_real", 1, Ns, s); }
        for (i = 0; i < sizeof rows / sizeof rows[0]; i++) for (j = 0; j < sizeof cols / sizeof cols[0]; j++) {
            Ns[0] = rows[i]; Ns[1] = cols[j];
            one("2d_real", 2, Ns, s);
        }
        Ns[0] = Ns[1] = Ns[2] = Ns[3] = 8;
        for (r = -1; r <= 4; r++) one("nd_real", r, Ns, s);
        Ns[0] = 4; Ns[1] = 16; Ns[2] = 32;
        for (r = 1; r <= 3; r++) one("nd_real", r, Ns, s);
        Ns[1] = 12;
        one("nd_real", 2, Ns, s);
    }
    printf("END plan_args lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
