/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* alloc_fail.c -- lets every memory allocation of every plan constructor fail, one after the other.
 *
 * Linked with ld --wrap on malloc, calloc, aligned_alloc, memalign, posix_memalign and free. For each constructor call
 * allocation number k fails, for k = 0, 1, ... until the call succeeds: "once" lets the later ones succeed, "on" lets
 * them all fail. A call with a failed allocation returns NULL and leaves no block, or a plan that is as good as any: the
 * qsort of the C library, for one, does without its buffer. Every plan is run and compared bit for bit with a plan that
 * was made without a failure, and must leave no block when it is freed.
 *
 * Then it asks for sizes for which the amount of memory would wrap around, or that are larger than the library supports:
 * the constructor must return NULL and leave no block, and ask for no memory but its plan (mode "large"). For five
 * sizes just below the largest one it must ask for more, which it does not get (mode "limit").
 *
 * One line per constructor, sizes, sign and mode: <constructor> <sizes> <sign> <once|on|large|limit> failures=<k> chk=<flags>
 * chk: P a plan with other results, or none without a failure, L a block left, N no allocation was seen, S a size that is
 * too large was not refused at once, or one that is not was refused, "-" none. The last line is
 * "END alloc_fail lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffts.h"

void *__real_malloc(size_t n);
void *__real_calloc(size_t n, size_t m);
void *__real_aligned_alloc(size_t a, size_t n);
void *__real_memalign(size_t a, size_t n);
int __real_posix_memalign(void **p, size_t a, size_t n);
void __real_free(void *p);

static int counting, persistent;
static long left, failed, live;

static int refuse(void)
{
    if (!counting || left < 0) return 0;
    if (left > 0) { left--; return 0; }
    if (failed && !persistent) return 0;
    failed++;
    return 1;
}

static void *keep(void *p) { if (counting && p) live++; return p; }
void *__wrap_malloc(size_t n) { return refuse() ? NULL : keep(__real_malloc(n)); }
void *__wrap_calloc(size_t n, size_t m) { return refuse() ? NULL : keep(__real_calloc(n, m)); }
void *__wrap_aligned_alloc(size_t a, size_t n) { return refuse() ? NULL : keep(__real_aligned_alloc(a, n)); }
void *__wrap_memalign(size_t a, size_t n) { return refuse() ? NULL : keep(__real_memalign(a, n)); }
int __wrap_posix_memalign(void **p, size_t a, size_t n)
{
    int st;
    if (refuse()) return ENOMEM;
    st = __real_posix_memalign(p, a, n);
    if (!st) keep(*p);
    return st;
}
void __wrap_free(void *p) { if (counting && p) live--; __real_free(p); }

enum { C1, C2, C3, R1, R2, KINDS };
static const char *const name[KINDS] = { "1d", "2d", "3d", "1d_real", "2d_real" };
static const size_t size[][4] = {
    { C1, 2 }, { C1, 16 }, { C1, 32 }, { C1, 64 }, { C1, 1024 }, { C1, 32768 }, { C1, 7 }, { C1, 98 }, { C1, 1001 },
    { C1, 12 }, { C1, 60 }, { C1, 960 }, { C1, 3000 }, { C2, 48, 90 }, { R2, 12, 16 },      /* passes of 3 and 5 */
    { C1, 3 }, { C1, 15 }, { C1, 90 }, { C1, 2250 }, { C2, 9, 15 }, { C2, 5, 32 },          /* the same with a < 2 */
    { C1, 37 }, { C1, 129 }, { C1, 641 }, { R2, 37, 258 },   /* such passes inside Bluestein's algorithm, on AArch64 */
    { C2, 8, 8 }, { C2, 32, 64 }, { C2, 64, 32 }, { C2, 11, 14 }, { C2, 7, 32 }, { C3, 4, 8, 32 }, { C3, 8, 8, 8 },
    { R1, 4 }, { R1, 64 }, { R1, 1024 }, { R1, 32768 }, { R2, 8, 8 }, { R2, 5, 16 }, { R2, 33, 64 }, { R2, 64, 64 },
    { R1, 6 }, { R1, 14 }, { R1, 96 }, { R1, 98 }, { R1, 502 }, { R1, 1000 }, { R1, 3000 },
    { R2, 9, 14 }, { R2, 48, 96 }, { R2, 48, 98 }                                           /* no power of two */
};

static ffts_plan_t *make(const size_t *s, int sign)
{
    size_t n[3] = { s[1], s[2], s[3] };
    switch (s[0]) {
    case C1: return ffts_init_1d(n[0], sign);
    case C2: return ffts_init_2d(n[0], n[1], sign);
    case C3: return ffts_init_nd(3, n, sign);
    case R1: return ffts_init_1d_real(n[0], sign);
    default: return ffts_init_2d_real(n[0], n[1], sign);
    }
}

#define ROOM (2 * 32768 + 64)
static float in[ROOM] __attribute__((aligned(64))), out[ROOM] __attribute__((aligned(64))), ref[ROOM];

/* runs and frees the plan; 0 if its output is ref */
static int bad_plan(ffts_plan_t *p)
{
    memset(out, 0, sizeof out);
    ffts_execute(p, in, out);
    ffts_free(p);
    return memcmp(out, ref, sizeof out) != 0;
}

int main(void)
{
    long lines = 0, flagged = 0, k;
    size_t c, i;
    int sign;

    for (i = 0; i < ROOM; i++) in[i] = (float) (i % 13) - 6.0f;
    for (c = 0; c < sizeof size / sizeof *size; c++) {
        for (sign = -1; sign <= 1; sign += 2) {
            ffts_plan_t *p = make(size[c], sign);
            if (!p) {
                printf("alloc_fail: no plan for %s %zu\n", name[size[c][0]], size[c][1]);
                return 2;
            }
            memset(ref, 0, sizeof ref);
            ffts_execute(p, in, ref);
            ffts_free(p);
            for (persistent = 0; persistent < 2; persistent++) {
                int plan = 0, leak = 0, done = 0;
                for (k = 0; !done; k++) {
                    left = k;
                    failed = live = 0;
                    counting = 1;
                    p = make(size[c], sign);
                    done = !failed;
                    left = -1;          /* no failure while the plan runs and is freed */
                    if (p) plan |= bad_plan(p); else plan |= done;
                    counting = 0;
                    leak |= live != 0;
                }
                k--;
                lines++;
                flagged += plan || leak || !k;
                printf("%s %zux%zux%zu %d %s failures=%ld chk=%s%s%s%s\n", name[size[c][0]], size[c][1], size[c][2], size[c][3],
                       sign, persistent ? "on" : "once", k, plan ? "P" : "", leak ? "L" : "", k ? "" : "N", plan || leak || !k ? "" : "-");
                fflush(stdout);
            }
        }
    }
    for (c = 0; c < 21; c++) {
        /* the largest size, half of the bits of a size and all of them */
        const size_t m = (size_t) 1 << (sizeof m > 4 ? 28 : 26), h = (size_t) 1 << (sizeof h * 4), all = (size_t) -1;
        /* between m / 2 and m: 5^12 or 5^11, which is odd, and 2 * 3^17 or 2 * 3^14 * 5 */
        const size_t odd = sizeof m > 4 ? 244140625 : 48828125, twice = sizeof m > 4 ? 258280326 : 47829690;
        /* a real transform has the limits of the complex one of half its size. The last five are not too large, although
         * Bluestein's algorithm could not do them */
        const size_t large[21][4] = {
            { C1, 2 * m }, { C1, m + 1 }, { C1, m / 2 + 1 }, { C1, all / 2 + 1 }, { C1, all }, { C2, h, h }, { C2, all / 2 + 1, 2 },
            { C3, h, h, 2 }, { R1, 4 * m }, { R2, h, h }, { R2, all / 1024, 1024 }, { C1, m / 4 * 5 }, { C1, m / 2 + 4 },
            { R1, 2 * m + 2 }, { R1, all - 1 }, { C1, 2 * odd }, { C1, m / 4 * 3 }, { C1, m / 16 * 15 }, { R1, m / 2 * 3 },
            { C1, odd }, { C1, twice }
        };
        const int limit = c >= 16;
        for (sign = -1; sign <= 1; sign += 2) {
            ffts_plan_t *p;
            int never;
            live = failed = 0;
            left = persistent = 1;      /* the plan itself, then no more memory */
            counting = 1;
            p = make(large[c], sign);
            counting = 0;
            never = limit != (failed != 0);
            lines++;
            flagged += p || live || never;
            printf("%s %zux%zux%zu %d %s failures=%ld chk=%s%s%s%s\n", name[large[c][0]], large[c][1], large[c][2], large[c][3], sign,
                   limit ? "limit" : "large", failed, p ? "P" : "", live ? "L" : "", never ? "S" : "", p || live || never ? "" : "-");
        }
    }
    printf("END alloc_fail lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
