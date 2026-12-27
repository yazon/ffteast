/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* small.c -- the complex transforms of 32 and 64 points, which the AArch64 NEON build does with src/ffts_small.c, through
 * the public API: their plans, their table, the error, every relation of the two buffers, the registers and the words of
 * the results. The program runs on the library under test and on its C model, whose words must be the same.
 *
 * One line per case, for N = 32 and 64 and both signs:
 *     <N> <sign> <case> [<what>] chk=<flags>
 *   plan      the plan has a transform and none of the tables of the larger sizes. F: offsets, ws, is, ws_is or lastlut
 *             is not NULL
 *   table     (not with the argument model) the table that the plan points to: w^(n*k), w = exp(-2*pi*i/N), for n = 0 ... 3
 *             and then n = 4 ... 7, for each k = 1 ... N/8 - 1, four real and four imaginary parts, each the float next to
 *             the exact value (computed with 113 bits), with -0 for the sine of 0. T: another value, or not aligned to 16
 *   dft       256 random inputs against a double-precision DFT. D: relRMS / 2^-24 is above 1 + 0.15 * log2(N), the bound of
 *             e2e/ffts_hash.c. The first output is the reference of the next cases, word for word
 *   s<b><p>   in and out apart, each in a mapping of its own: they start (p = <) 0, 4, 8 or 12 bytes (b = 0-3) after an
 *             inaccessible page, or end (p = >) that many before one, with another offset for the output
 *   i<b><p>   in place, placed in the same way
 *   up, down  the output begins 1 ... 2*N floats after or before the input: every overlap, and the buffers side by side.
 *             (In place these sizes work in this build only, and the library does not promise it. That all of the input is
 *             read before the first write is a property of the kernels, which these cases keep.)
 *   abi       one call through oracle/canary64.S. A: x19-x29, the low halves of v8-v15, SP, the FPCR or, on Android, x18
 *             changed
 *   abi2d     the same for a complex 2-D transform of N rows of 7 values and a real one of N rows of 12, both with 7
 *             columns of N values: four and a rest of three
 *   words    the hash of all output words for the inputs of one pattern under one FPCR, 0 (NaNs as one pattern), FZ|DN or
 *             RMode = RM: uniform; wide 2^[-20, 20]; sparse, with zeros of both signs; zeros, nothing else; every impulse +-1
 *             on +0 and on -0; tiny and huge numbers; NaNs and infinities. C: the FPCR has changed
 * Flags of the cases with buffers: B an output word differs from the reference, I a byte of the input that is not part of
 * the output changed, G a byte outside both buffers changed. P: no plan. "-" none.
 *
 * usage: small [model]
 *
 * The last line is "END small lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it. An access
 * outside a buffer that reaches an inaccessible page stops it. AArch64 only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"
#include "ffts_internal.h"

#define FILL 0xA5
#define PI 3.14159265358979323846264338327950288L

extern void g1_canary_call(void *fn, const void *a0, const void *a1, const void *a2, uint64_t *st);

static size_t page, N, bytes;
static long lines, flagged;
static int sign;
static float x[128], ref[128];
static ffts_plan_t *p;

static uint64_t state;
static uint64_t next(void)
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float uni(void) { return (float) ((int64_t) (next() >> 40) - (1 << 23)) / (1 << 23); }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float number(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static void line(const char *name, const char *chk)
{
    lines++;
    flagged += *chk != 0;
    printf("%zu %+d %s chk=%s\n", N, sign, name, *chk ? chk : "-");
    fflush(stdout);
}
static void flag(char *chk, char c)
{
    size_t n = strlen(chk);
    if (!strchr(chk, c)) { chk[n] = c; chk[n + 1] = 0; }
}

/* ------------------------------------------------------------------ the plan and its table */
static void run_plan(void) { line("plan", p->offsets || p->ws || p->is || p->ws_is || p->lastlut || !p->transform ? "F" : ""); }

static void run_table(void)
{
    const float *w = p->ee_ws;
    const size_t R = N / 8;
    size_t g, n, k;
    int ok = w && (uintptr_t) w % 16 == 0;
    for (g = 0; g < 2 && ok; g++) for (k = 1; k < R; k++) for (n = 4 * g; n < 4 * g + 4; n++) {
        const size_t j = n * k, at = 8 * (g * (R - 1) + k - 1) + n % 4;
        const long double a = 2 * PI * (long double) j / (long double) N;
        const float c = 4 * j == N ? 0.0f : (float) cosl(a), s = j == 0 ? -0.0f : (float) -sinl(a);
        ok = ok && bits(w[at]) == bits(c) && bits(w[at + 4]) == bits(s);
    }
    line("table", ok ? "" : "T");
}

/* ------------------------------------------------------------------ the error */
static void run_dft(void)
{
    double num = 0, den = 0, f;
    char name[32];
    size_t i, j, k;
    for (i = 0; i < 256; i++) {
        float in[128] __attribute__((aligned(64))), out[128] __attribute__((aligned(64)));
        for (j = 0; j < 2 * N; j++) in[j] = uni();
        ffts_execute(p, in, out);
        if (!i) { memcpy(x, in, bytes); memcpy(ref, out, bytes); }
        for (k = 0; k < N; k++) {
            double re = 0, im = 0;
            for (j = 0; j < N; j++) {
                const double a = sign * 2 * (double) PI * (double) (j * k % N) / (double) N;
                re += in[2 * j] * cos(a) - in[2 * j + 1] * sin(a);
                im += in[2 * j] * sin(a) + in[2 * j + 1] * cos(a);
            }
            num += (out[2 * k] - re) * (out[2 * k] - re) + (out[2 * k + 1] - im) * (out[2 * k + 1] - im);
            den += re * re + im * im;
        }
    }
    f = sqrt(num / den) * 16777216.0 / (1 + 0.15 * log2((double) N));
    snprintf(name, sizeof name, "dft f=%.3f", f);
    line(name, f <= 1 ? "" : "D");
}

/* ------------------------------------------------------------------ the buffers */
/* a mapping between two inaccessible pages, and in it n bytes, off bytes from its begin or its end */
struct area { unsigned char *map, *b; size_t len; };
static struct area area(size_t n, int end, size_t off)
{
    struct area a;
    a.len = (n + 64 + page - 1) / page * page;
    a.map = mmap(NULL, a.len + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a.map == MAP_FAILED || mprotect(a.map, page, PROT_NONE) || mprotect(a.map + page + a.len, page, PROT_NONE)) {
        fprintf(stderr, "small: no memory\n");
        exit(2);
    }
    a.map += page;
    memset(a.map, FILL, a.len);
    a.b = end ? a.map + a.len - n - off : a.map + off;
    return a;
}
static void area_free(struct area *a) { munmap(a->map - page, a->len + 2 * page); }

/* one execution from in to out, which lie in the areas a and b (the same one if they share it) */
static void run(struct area *a, unsigned char *in, struct area *b, unsigned char *out, char *chk)
{
    size_t i;
    memcpy(in, x, bytes);
    ffts_execute(p, in, out);
    if (memcmp(out, ref, bytes)) flag(chk, 'B');
    for (i = 0; i < bytes; i++) if ((in + i < out || in + i >= out + bytes) && in[i] != ((unsigned char *) x)[i]) flag(chk, 'I');
    for (i = 0; i < a->len + b->len; i++) {
        const unsigned char *q = i < a->len ? a->map + i : b->map + (i - a->len);
        if (*q != FILL && (q < in || q >= in + bytes) && (q < out || q >= out + bytes)) flag(chk, 'G');
    }
}

static void run_places(void)
{
    int k;
    for (k = 0; k < 8; k++) {
        const int end = k >> 2;
        struct area a = area(bytes, end, 4 * (size_t) (k & 3)), b = area(bytes, end, 4 * (size_t) (k * 3 & 3));
        char chk[8] = "", name[8];
        run(&a, a.b, &b, b.b, chk);
        snprintf(name, sizeof name, "s%d%c", k & 3, end ? '>' : '<');
        line(name, chk);
        area_free(&a);
        chk[0] = 0;
        a = area(bytes, end, 4 * (size_t) (k & 3));
        run(&a, a.b, &a, a.b, chk);
        name[0] = 'i';
        line(name, chk);
        area_free(&a);
        area_free(&b);
    }
}

static void run_shifts(int up)
{
    char chk[8] = "";
    size_t sh;
    for (sh = 4; sh <= bytes; sh += 4) {
        struct area a = area(sh + bytes, sh & 4 ? 1 : 0, 4);
        run(&a, up ? a.b : a.b + sh, &a, up ? a.b + sh : a.b, chk);
        area_free(&a);
    }
    line(up ? "up" : "down", chk);
}

/* ------------------------------------------------------------------ the registers */
/* one execution of the plan q through the canary: 1 if every register that it checks is kept */
static int kept(const ffts_plan_t *q)
{
    static float in[1024], out[1024];
    uint64_t st[200];
    int i, ok;
    for (i = 0; i < 200; i++) st[i] = next();
    for (i = 0; i < 1024; i++) in[i] = uni();
    g1_canary_call((void *) q->transform, q, in, out, st);
    ok = !st[196] && st[197] == st[198];
#ifdef __ANDROID__
    ok = ok && st[100] == st[18];
#endif
    for (i = 19; i <= 29; i++) ok = ok && st[100 + i - 18] == st[i];
    for (i = 8; i <= 15; i++) ok = ok && st[132 + 2 * i] == st[32 + 2 * i];
    return ok;
}

static void run_abi(void)
{
    ffts_plan_t *q[2];
    char chk[8] = "";
    int i;
    line("abi", kept(p) ? "" : "A");
    q[0] = ffts_init_2d(N, 7, sign);
    q[1] = ffts_init_2d_real(N, 12, sign);
    for (i = 0; i < 2; i++) {
        if (!q[i]) { flag(chk, 'P'); continue; }
        if (!kept(q[i])) flag(chk, 'A');
        ffts_free(q[i]);
    }
    line("abi2d", chk);
}

/* ------------------------------------------------------------------ the words */
enum { UNIFORM, WIDE, SPARSE, ZEROS, IMPULSE, TINY, HUGE_, SPECIAL, PATTERNS };
static const char *const pattern[PATTERNS] = { "uniform", "wide", "sparse", "zeros", "impulse", "tiny", "huge", "special" };
static const struct { const char *name; uint64_t v; } mode[3] = { { "0", 0 }, { "fzdn", 3u << 24 }, { "rm", 1u << 23 } };

static float value(int pat, size_t i, long t)
{
    static const uint32_t s[4] = { 0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc54321u };
    const uint64_t r = next();
    switch (pat) {
    case WIDE:    return number((uint32_t) (r >> 63) << 31 | (uint32_t) (107 + (r >> 32) % 41) << 23 | (uint32_t) (r & 0x7fffff));
    case SPARSE:  if (r % 8) return r & 256 ? -0.0f : 0.0f; return r & 512 ? 1.0f : uni();
    case ZEROS:   return r & 1 ? -0.0f : 0.0f;
    case IMPULSE: if (i == (size_t) (t / 4)) return t & 1 ? -1.0f : 1.0f; return t & 2 ? -0.0f : 0.0f;
    case TINY:    return r % 4 ? uni() * 0x1p-124f : number((uint32_t) (r >> 63) << 31 | (uint32_t) (r >> 8 & 0x7fffff));
    case HUGE_:   return uni() * 0x1p125f;
    case SPECIAL: if (r % 32 == 0) return number(s[r >> 8 & 3]); return uni();
    default:      return uni();
    }
}

static void run_words(void)
{
    int pat, m;
    for (pat = 0; pat < PATTERNS; pat++) for (m = 0; m < 3; m++) {
        const long count = pat == IMPULSE ? 8 * (long) N : 256;
        uint64_t h = 0x6a09e667f3bcc909ull, was, is;
        char chk[8] = "", name[64];
        long t;
        state = (uint64_t) (1000 * pat) + N + (uint64_t) (sign + 1);
        for (t = 0; t < count; t++) {
            float in[128] __attribute__((aligned(64))), out[128] __attribute__((aligned(64)));
            size_t i;
            for (i = 0; i < 2 * N; i++) in[i] = value(pat, i, t);
            __asm__ __volatile__ ("mrs %0, fpcr" : "=r" (was));
            __asm__ __volatile__ ("msr fpcr, %0" : : "r" (mode[m].v) : "memory");
            ffts_execute(p, in, out);
            __asm__ __volatile__ ("mrs %0, fpcr" : "=r" (is) : : "memory");
            __asm__ __volatile__ ("msr fpcr, %0" : : "r" (was) : "memory");
            if (is != mode[m].v) flag(chk, 'C');
            for (i = 0; i < 2 * N; i++) {
                uint32_t u = bits(out[i]);
                if (mode[m].v != 3u << 24 && (u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
                h ^= u; h *= 0xff51afd7ed558ccdull; h ^= h >> 32;
            }
        }
        snprintf(name, sizeof name, "words %s/%s %016llx", pattern[pat], mode[m].name, (unsigned long long) h);
        line(name, chk);
    }
}

int main(int argc, char **argv)
{
    const int model = argc > 1 && !strcmp(argv[1], "model");
    page = (size_t) sysconf(_SC_PAGESIZE);
    for (N = 32; N <= 64; N *= 2) for (sign = -1; sign <= 1; sign += 2) {
        bytes = 8 * N;
        p = ffts_init_1d(N, sign);
        if (!p) { line("plan", "P"); continue; }
        state = N + (uint64_t) (sign + 1);
        run_plan();
        if (!model) run_table();
        run_abi();                      /* before any other call, which could need the registers that it checks */
        run_dft();
        run_words();
        run_places();
        run_shifts(1);
        run_shifts(0);
        ffts_free(p);
    }
    printf("END small lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
