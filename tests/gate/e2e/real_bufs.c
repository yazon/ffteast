/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* real_bufs.c -- the real 1-D transforms for every relation of the two buffers, through the public API. The library
 * under test takes one of two paths: a short forward transform goes straight to the output if the buffers do not
 * overlap, every other one goes through the buffer of the plan. A wrong choice, or a wrong copy,
 * shows only in some of these cases.
 *
 * N = 4, 8, ..., 2048, then the even sizes that are no power of two up to 70 and some larger ones, both signs. The loop
 * of the library takes the outputs in (N/2 + 1)/2 pairs, first eight at a time and then what is left: with the sizes up
 * to 70 the number of pairs has every remainder modulo 8, below and above 8, for odd and for even N/2.
 * The input holds N or N + 2 floats, the output N + 2 or N. One line per case:
 *     <N> <sign> <case> chk=<flags>
 *   dft       out of place, against a double-precision DFT: D the relative RMS error or the largest error relative to
 *             the largest output is not below 1e-6. The output is the reference of the other cases, word for word
 *   s<b><p>   in and out apart, each in a mapping of its own: they start (p = <) 0, 4, 8 or 12 bytes (b = 0-3) after an
 *             inaccessible page, or end (p = >) that many before one, with another offset for the output
 *   i<b><p>   in place, one buffer of N + 2 floats, placed in the same way
 *   up, down  the output begins 1 ... N + 2 floats after or before the input: every shift up to N = 64, else the powers
 *             of two, their neighbours, and the shifts next to N. Most of these buffers overlap in part
 *   zero      (sign -1) 32 inputs of +-0 and small numbers, then one with a NaN and an Inf: the imaginary part of
 *             output 0 is a zero (but for the last input), that of output N/2 is +0, bit for bit, for each of them
 * Flags: B an output word differs from the reference, I the input changed (only where the buffers are apart), G a byte
 * outside both buffers changed, D and Z the checks of dft and zero, P no plan, "-" none.
 *
 * usage: real_bufs [even]     even: without the powers of two, for the builds of the other targets
 *
 * The last line is "END real_bufs lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it. An
 * access outside a buffer that reaches an inaccessible page stops it.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"

#define MAXN 2048
#define FILL 0xA5

static size_t page;
static long lines, flagged;
static float x[MAXN + 2], ref[MAXN + 2];
static size_t N, nin, nout;
static int sign;
static ffts_plan_t *p;

static uint32_t state = 1;
static uint32_t next(void) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
static float uni(void) { return (float) ((int32_t) (next() >> 8) - (1 << 23)) / (1 << 23); }

static void line(const char *name, const char *chk)
{
    lines++;
    flagged += *chk != 0;
    printf("%zu %+d %s chk=%s\n", N, sign, name, *chk ? chk : "-");
}

static void flag(char *chk, char c)
{
    size_t n = strlen(chk);
    if (!strchr(chk, c)) { chk[n] = c; chk[n + 1] = 0; }
}

/* a mapping between two inaccessible pages, and in it n floats, off bytes from its begin or its end */
struct area { unsigned char *map; size_t len; float *f; };
static struct area area(size_t n, int end, size_t off)
{
    struct area a;
    a.len = (n * 4 + 64 + page - 1) / page * page;
    a.map = mmap(NULL, a.len + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a.map == MAP_FAILED || mprotect(a.map, page, PROT_NONE) || mprotect(a.map + page + a.len, page, PROT_NONE)) {
        fprintf(stderr, "real_bufs: no memory\n");
        exit(2);
    }
    a.map += page;
    memset(a.map, FILL, a.len);
    a.f = (float *) (void *) (end ? a.map + a.len - n * 4 - off : a.map + off);
    return a;
}
static void area_free(struct area *a) { munmap(a->map - page, a->len + 2 * page); }
/* every byte of the mapping outside f[0 ... n - 1] and g[0 ... m - 1] is as area() left it */
static int outside_ok(const struct area *a, const float *f, size_t n, const float *g, size_t m)
{
    const unsigned char *b, *f0 = (const void *) f, *g0 = (const void *) g;
    for (b = a->map; b < a->map + a->len; b++)
        if (*b != FILL && !(b >= f0 && b < f0 + 4 * n) && !(b >= g0 && b < g0 + 4 * m)) return 0;
    return 1;
}

static void run_dft(void)
{
    static double c[MAXN], s[MAXN];
    double e = 0, m = 0, emax = 0, mmax = 0;
    size_t j, k;
    char chk[8] = "";
    for (k = 0; k < N; k++) {
        c[k] = cos(2 * 3.14159265358979323846 * (double) k / (double) N);
        s[k] = sin(2 * 3.14159265358979323846 * (double) k / (double) N);
    }
    ffts_execute(p, x, ref);
    if (sign < 0) {
        for (k = 0; k <= N / 2; k++) {
            double re = 0, im = 0, d, v;
            for (j = 0; j < N; j++) { re += x[j] * c[j * k % N]; im -= x[j] * s[j * k % N]; }
            v = re * re + im * im;
            d = (ref[2 * k] - re) * (ref[2 * k] - re) + (ref[2 * k + 1] - im) * (ref[2 * k + 1] - im);
            e += d; m += v; emax = fmax(emax, d); mmax = fmax(mmax, v);
            if (isnan(d)) emax = INFINITY;
        }
    } else {
        for (j = 0; j < N; j++) {
            double v = x[0] + (j & 1 ? -x[N] : x[N]), d;
            for (k = 1; k < N / 2; k++) v += 2 * (x[2 * k] * c[j * k % N] - x[2 * k + 1] * s[j * k % N]);
            d = (ref[j] - v) * (ref[j] - v);
            e += d; m += v * v; emax = fmax(emax, d); mmax = fmax(mmax, v * v);
            if (isnan(d)) emax = INFINITY;
        }
    }
    if (!(sqrt(e / m) < 1e-6 && sqrt(emax / mmax) < 1e-6)) flag(chk, 'D');
    line("dft", chk);
}

static void run_places(void)
{
    int k;
    for (k = 0; k < 8; k++) {
        int end = k >> 2;
        size_t off = 4 * (size_t) (k & 3), off2 = 4 * (size_t) (k * 3 & 3);
        struct area a = area(nin, end, off), b = area(nout, end, off2), d = area(N + 2, end, off);
        char chk[8] = "", name[8];
        memcpy(a.f, x, 4 * nin);
        ffts_execute(p, a.f, b.f);
        if (memcmp(b.f, ref, 4 * nout)) flag(chk, 'B');
        if (memcmp(a.f, x, 4 * nin)) flag(chk, 'I');
        if (!outside_ok(&a, a.f, nin, a.f, 0) || !outside_ok(&b, b.f, nout, b.f, 0)) flag(chk, 'G');
        snprintf(name, sizeof name, "s%d%c", k & 3, end ? '>' : '<');
        line(name, chk);
        chk[0] = 0;
        memcpy(d.f, x, 4 * nin);
        ffts_execute(p, d.f, d.f);
        if (memcmp(d.f, ref, 4 * nout)) flag(chk, 'B');
        if (!outside_ok(&d, d.f, N + 2, d.f, 0)) flag(chk, 'G');
        name[0] = 'i';
        line(name, chk);
        area_free(&a); area_free(&b); area_free(&d);
    }
}

static void run_shifts(int up)
{
    size_t sh;
    char chk[8] = "";
    for (sh = 1; sh <= N + 2; sh++) {
        struct area a;
        float *in, *out;
        if (N > 64 && sh & (sh - 1) && (sh + 1) & sh && (sh - 1) & (sh - 2) && sh + 3 < N) continue;
        a = area(2 * N + 4, 0, 32);
        in = up ? a.f : a.f + sh;
        out = up ? a.f + sh : a.f;
        memcpy(in, x, 4 * nin);
        ffts_execute(p, in, out);
        if (memcmp(out, ref, 4 * nout)) flag(chk, 'B');
        if ((up ? sh >= nin : sh >= nout) && memcmp(in, x, 4 * nin)) flag(chk, 'I');
        if (!outside_ok(&a, in, nin, out, nout)) flag(chk, 'G');
        area_free(&a);
    }
    line(up ? "up" : "down", chk);
}

static void run_zero(void)
{
    static float a[MAXN + 2], b[MAXN + 2];
    static const float v[8] = { 0.0f, -0.0f, 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.75f };
    size_t i;
    int k;
    char chk[8] = "";
    for (k = 0; k <= 32; k++) {
        uint32_t w;
        for (i = 0; i < N; i++) a[i] = k == 0 ? -0.0f : k == 1 ? -uni() : v[next() >> 16 & (k & 1 ? 1 : 7)];
        if (k == 32) { a[1] = NAN; a[2] = INFINITY; }
        ffts_execute(p, a, b);
        memcpy(&w, &b[N + 1], 4);
        if (w || (k < 32 && b[1] != 0.0f)) flag(chk, 'Z');
    }
    line("zero", chk);
}

int main(int argc, char **argv)
{
    /* N/2 with passes of 3 and 5, a multiple of 4 (96, 480, 960, 1000), even (100) and odd (90, 1250); without them, even
     * (92), odd (98, 258, 1246, 2046) and prime (194, 254 and 502). 254 and 258 are next to the largest size whose forward
     * transform goes straight to the output */
    static const size_t large[] = { 90, 92, 96, 98, 100, 194, 254, 258, 480, 502, 960, 1000, 1246, 1250, 2046 };
    size_t sizes[64], count = 0, c, i;
    if (argc < 2 || strcmp(argv[1], "even")) for (i = 4; i <= MAXN; i *= 2) sizes[count++] = i;
    for (i = 6; i <= 70; i += 2) if (i & (i - 1)) sizes[count++] = i;
    for (i = 0; i < sizeof large / sizeof *large; i++) sizes[count++] = large[i];
    page = (size_t) sysconf(_SC_PAGESIZE);
    for (c = 0; c < count; c++) {
        N = sizes[c];
        for (sign = -1; sign <= 1; sign += 2) {
            nin = sign < 0 ? N : N + 2;
            nout = sign < 0 ? N + 2 : N;
            p = ffts_init_1d_real(N, sign);
            if (!p) { line("plan", "P"); continue; }
            for (i = 0; i < nin; i++) x[i] = uni();
            if (sign > 0) x[1] = x[N + 1] = 0.0f;
            run_dft();
            run_places();
            run_shifts(1);
            run_shifts(0);
            if (sign < 0) run_zero();
            ffts_free(p);
        }
    }
    printf("END real_bufs lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
