/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* chirp.c -- the sizes of Bluestein's algorithm (src/ffts_chirp_z.c) on both sides of every place where the length M of
 * the transforms inside it changes: the length, the error, and every relation of the two buffers, through the public API
 * and with a look into the plan.
 *
 * M is the shortest of 2^k, 9 * 2^k from 288 on, 5 * 2^k from 80 on and 3 * 2^k from 1536 on that is >= 2N - 2, in the
 * AArch64 NEON build; with the argument pow2 it is the smallest power of two >= 2N - 1, as in every other build. The table
 * below is worked out by hand from this rule: a length M does all sizes up to N = M/2 + 1. So the sizes are the last one of
 * Bluestein's algorithm up to there, mostly M/2 + 1 itself, and the first one behind it. For M = 2N - 2 two values of the
 * chirp meet at one place, which are equal; a length of 2N - 4 is too short, and the results are wrong. It would be one of
 * the rule for the sizes M/2 + 2, which the table has too.
 *
 * One line per case, for each N of the table and both signs:
 *     <N> <sign> <case> chk=<flags>
 *   plan M=<M>  the length of the plan inside. M: not that of the table
 *   dft       (N < 1300, as all that follow) one input against a double-precision DFT. D: relRMS above 1e-6, the bound of
 *             e2e/ffts_hash.c. The output is the reference of the next cases, word for word
 *   again     the same input, after another one. All blocks of the plan had a huge number in every word when the library
 *             got them, so a word that it does not set shows in one of these two cases
 *   apart     in and out apart, each in a mapping of its own: they start 0, 4, 8 or 12 bytes after an inaccessible page, or
 *             end that many before one, with another offset for the output
 *   inplace   the same with one buffer
 *   overlap   the output begins 4 bytes, one value, half the length or all but 4 bytes after and before the input
 * Flags of the cases with buffers: B an output word differs from the reference, I a byte of the input that is not part of
 * the output changed, G a byte outside both buffers changed, Z a byte behind a block that the library allocated changed.
 * P: no plan. "-" none. Then
 *     <N> +0 size M=<M> chk=<S|->      ffts_mixed_chirp_size(N) for N whose plans would take gigabytes. S: not the length of
 *                                      the second table
 *     0 +0 sweep N=<N> chk=<S|->       the same for every N from 3 to 10001, against a search from 2N - 2 or 2N - 1 upwards; N
 *                                      is the first that differs, or 0
 *     <N> +0 limit chk=<L|->           the constructor for a size on either side of the largest one, 2^27, while no block can
 *                                      be allocated. L: there is a plan, or it did not ask for a block for the smaller size,
 *                                      or it did for the larger one, which it must refuse whatever M is
 *
 * usage: chirp [pow2]
 *
 * Link with ld --wrap on aligned_alloc, memalign, posix_memalign and free. The last line is
 * "END chirp lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it. An access outside a buffer that
 * reaches an inaccessible page stops it. */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"
#include "ffts_internal.h"
#include "ffts_mixed.h"

#define FILL 0x5a                       /* 0x5a5a5a5a is 1.5e16 */
#define ZONE 256
#define BLOCKS 64
#define MAXN 1300                       /* the largest size with more than the case plan */

/* N, M and the power of two of the other builds. 73 and 74, 385 and 386 are on both sides of a limit that is half as large */
static const size_t table[][3] = {
    { 7, 16, 16 }, { 11, 32, 32 }, { 14, 32, 32 }, { 17, 32, 64 }, { 19, 64, 64 }, { 31, 64, 64 },
    { 33, 64, 128 }, { 34, 80, 128 }, { 41, 80, 128 }, { 42, 128, 128 }, { 63, 128, 128 },
    { 65, 128, 256 }, { 66, 160, 256 }, { 73, 160, 256 }, { 74, 160, 256 }, { 79, 160, 256 }, { 82, 256, 256 }, { 127, 256, 256 },
    { 129, 256, 512 }, { 130, 288, 512 }, { 145, 288, 512 }, { 146, 320, 512 }, { 161, 320, 512 }, { 163, 512, 512 },
    { 255, 512, 512 },
    { 257, 512, 1024 }, { 258, 576, 1024 }, { 289, 576, 1024 }, { 290, 640, 1024 }, { 321, 640, 1024 }, { 322, 1024, 1024 },
    { 385, 1024, 1024 }, { 386, 1024, 1024 }, { 511, 1024, 1024 },
    { 513, 1024, 2048 }, { 514, 1152, 2048 }, { 577, 1152, 2048 }, { 578, 1280, 2048 }, { 641, 1280, 2048 }, { 642, 1536, 2048 },
    { 769, 1536, 2048 }, { 770, 2048, 2048 }, { 1023, 2048, 2048 },
    { 1025, 2048, 4096 }, { 1026, 2304, 4096 }, { 1153, 2304, 4096 }, { 1154, 2560, 4096 }, { 1281, 2560, 4096 },
    { 1282, 3072, 4096 }, { 1537, 3072, 4096 }, { 1538, 4096, 4096 }, { 2047, 4096, 4096 },
    { 2049, 4096, 8192 }, { 2050, 4608, 8192 }, { 2305, 4608, 8192 }, { 2306, 5120, 8192 }, { 2561, 5120, 8192 },
    { 2562, 6144, 8192 }, { 3073, 6144, 8192 }, { 3074, 8192, 8192 },
    { 9217, 18432, 32768 }, { 9218, 20480, 32768 }, { 10241, 20480, 32768 }, { 10242, 24576, 32768 },
    { 65537, 131072, 262144 }, { 65538, 147456, 262144 }
};

/* the same around the largest sizes: M = 2^28 is the largest one that ffts_init_1d takes */
static const size_t large[][3] = {
    { 67108865, 134217728, 268435456 }, { 67108866, 150994944, 268435456 }, { 75497473, 150994944, 268435456 },
    { 75497474, 167772160, 268435456 }, { 83886081, 167772160, 268435456 }, { 83886082, 201326592, 268435456 },
    { 100663297, 201326592, 268435456 }, { 100663298, 268435456, 268435456 }, { 134217727, 268435456, 268435456 },
    { 134217729, 268435456, 536870912 }, { 134217730, 301989888, 536870912 }
};
/* the sizes of Bluestein's algorithm on both sides of 2^27 */
static const size_t limit[2] = { 134217727, 134217729 };

static size_t page, N, bytes;
static long lines, flagged;
static int sign, pow2;
static float *x, *y, *ref;
static ffts_plan_t *p;

/* ------------------------------------------------------------------ the blocks of the library */
void *__real_aligned_alloc(size_t a, size_t n);
void *__real_memalign(size_t a, size_t n);
int __real_posix_memalign(void **q, size_t a, size_t n);
void __real_free(void *q);
static struct { unsigned char *q; size_t n; } block[BLOCKS];
static int refuse;                      /* no memory for any block */
static long refused;

static void *stop(const char *what)
{
    fprintf(stderr, "chirp: %s\n", what);
    exit(2);
}

/* fills a block and the zone behind it */
static void *zone(void *q, size_t n)
{
    int i;
    for (i = 0; i < BLOCKS && block[i].q; i++) { }
    if (!q || i == BLOCKS) return stop("no memory for a block");
    memset(q, FILL, n + ZONE);
    block[i].q = q;
    block[i].n = n;
    return q;
}
void *__wrap_aligned_alloc(size_t a, size_t n)
{
    if (refuse) { refused++; return NULL; }
    return zone(__real_aligned_alloc(a, n + ZONE), n);
}
void *__wrap_memalign(size_t a, size_t n)
{
    if (refuse) { refused++; return NULL; }
    return zone(__real_memalign(a, n + ZONE), n);
}
int __wrap_posix_memalign(void **q, size_t a, size_t n)
{
    int st;
    if (refuse) { refused++; return ENOMEM; }
    st = __real_posix_memalign(q, a, n + ZONE);
    if (!st) zone(*q, n);
    return st;
}
void __wrap_free(void *q)
{
    int i;
    for (i = 0; q && i < BLOCKS; i++) if (block[i].q == q) block[i].q = NULL;
    __real_free(q);
}

static int filled(const unsigned char *b, const unsigned char *e)
{
    return b >= e || (*b == FILL && !memcmp(b, b + 1, (size_t) (e - b) - 1));
}
static int blocks_ok(void)
{
    int i, ok = 1;
    for (i = 0; i < BLOCKS; i++) if (block[i].q) ok = ok && filled(block[i].q + block[i].n, block[i].q + block[i].n + ZONE);
    return ok;
}

/* ------------------------------------------------------------------ output */
static void line(size_t n, const char *name, const char *chk)
{
    lines++;
    flagged += *chk != 0;
    printf("%zu %+d %s chk=%s\n", n, sign, name, *chk ? chk : "-");
    fflush(stdout);
}
static void flag(char *chk, char c)
{
    size_t n = strlen(chk);
    if (!strchr(chk, c)) { chk[n] = c; chk[n + 1] = 0; }
}

/* ------------------------------------------------------------------ the error */
static uint32_t state;
static float uni(void)
{
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return (float) (state >> 8) / (1 << 23) - 1;
}

static void run_dft(void)
{
    double *c = malloc(2 * N * sizeof *c), num = 0, den = 0;
    size_t j, k, a;
    char chk[4] = "";
    if (!c) stop("no memory");
    for (j = 0; j < N; j++) {
        c[2 * j] = cos(2 * M_PI * (double) j / (double) N);
        c[2 * j + 1] = sign * sin(2 * M_PI * (double) j / (double) N);
    }
    ffts_execute(p, x, ref);
    for (k = 0; k < N; k++) {
        double re = 0, im = 0;
        for (j = a = 0; j < N; j++, a = a + k < N ? a + k : a + k - N) {
            re += x[2 * j] * c[2 * a] - x[2 * j + 1] * c[2 * a + 1];
            im += x[2 * j] * c[2 * a + 1] + x[2 * j + 1] * c[2 * a];
        }
        num += (ref[2 * k] - re) * (ref[2 * k] - re) + (ref[2 * k + 1] - im) * (ref[2 * k + 1] - im);
        den += re * re + im * im;
    }
    free(c);
    if (!(sqrt(num / den) <= 1e-6)) flag(chk, 'D');
    if (!blocks_ok()) flag(chk, 'Z');
    line(N, "dft", chk);
}

static void run_again(void)
{
    size_t i;
    char chk[4] = "";
    for (i = 0; i < 2 * N; i++) y[i] = 1000 * uni();
    ffts_execute(p, y, y);
    ffts_execute(p, x, y);
    if (memcmp(y, ref, bytes)) flag(chk, 'B');
    line(N, "again", chk);
}

/* ------------------------------------------------------------------ the buffers */
/* a mapping between two inaccessible pages, and in it n bytes, off bytes from its begin or its end */
struct area { unsigned char *map, *b; size_t len; };
static struct area area(size_t n, int end, size_t off)
{
    struct area a;
    a.len = (n + 64 + page - 1) / page * page;
    a.map = mmap(NULL, a.len + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a.map == MAP_FAILED || mprotect(a.map, page, PROT_NONE) || mprotect(a.map + page + a.len, page, PROT_NONE))
        stop("no memory");
    a.map += page;
    memset(a.map, FILL, a.len);
    a.b = end ? a.map + a.len - n - off : a.map + off;
    return a;
}
static void area_free(struct area *a) { munmap(a->map - page, a->len + 2 * page); }

/* one execution from in to out, which lie in the areas a and b (the same one if they share it) */
static void run(struct area *a, unsigned char *in, struct area *b, unsigned char *out, char *chk)
{
    const unsigned char *const w = (const unsigned char *) x, *e = in + bytes, *lo = in < out ? in : out, *hi = in < out ? out : in;
    memcpy(in, x, bytes);
    ffts_execute(p, in, out);
    if (memcmp(out, ref, bytes)) flag(chk, 'B');
    /* the input before and behind the output */
    if (a != b ? memcmp(in, w, bytes) != 0
               : (out > in && memcmp(in, w, (size_t) (out - in))) ||
                 (out < in && memcmp(out + bytes, w + (out + bytes - in), (size_t) (e - (out + bytes))))) flag(chk, 'I');
    if (a != b ? !filled(a->map, in) || !filled(e, a->map + a->len) || !filled(b->map, out) || !filled(out + bytes, b->map + b->len)
               : !filled(a->map, lo) || !filled(hi + bytes, a->map + a->len)) flag(chk, 'G');
    if (!blocks_ok()) flag(chk, 'Z');
}

static void run_places(int inplace)
{
    char chk[8] = "";
    int k;
    for (k = 0; k < 8; k++) {
        struct area a = area(bytes, k >> 2, 4 * (size_t) (k & 3)), b = area(bytes, k >> 2, 4 * (size_t) (k * 3 & 3));
        if (inplace) run(&a, a.b, &a, a.b, chk); else run(&a, a.b, &b, b.b, chk);
        area_free(&a);
        area_free(&b);
    }
    line(N, inplace ? "inplace" : "apart", chk);
}

static void run_overlap(void)
{
    const size_t sh[4] = { 4, 8, N / 2 * 8, bytes - 4 };
    char chk[8] = "";
    int k;
    for (k = 0; k < 8; k++) {
        struct area a = area(sh[k / 2] + bytes, k >> 2, 4);
        run(&a, k & 1 ? a.b : a.b + sh[k / 2], &a, k & 1 ? a.b + sh[k / 2] : a.b, chk);
        area_free(&a);
    }
    line(N, "overlap", chk);
}

/* ------------------------------------------------------------------ the lengths */
/* whether M is one of the lengths of the rule */
static int length_ok(size_t M)
{
    size_t q = M;
    while (q % 2 == 0) q /= 2;
    return q == 1 || (!pow2 && ((q == 9 && M >= 288) || (q == 5 && M >= 80) || (q == 3 && M >= 1536)));
}

static void run_sizes(void)
{
    const int col = pow2 ? 2 : 1;
    char name[48];
    size_t i, n, M, first = 0;
    sign = 0;
    for (i = 0; i < sizeof large / sizeof *large; i++) {
        M = ffts_mixed_chirp_size(large[i][0]);
        snprintf(name, sizeof name, "size M=%zu", M);
        line(large[i][0], name, M == large[i][col] ? "" : "S");
    }
    for (n = 3; n <= 10001 && !first; n++) {
        for (M = 2 * n - (pow2 ? 1 : 2); !length_ok(M); M++) { }
        if (ffts_mixed_chirp_size(n) != M) first = n;
    }
    snprintf(name, sizeof name, "sweep N=%zu", first);
    line(0, name, first ? "S" : "");
    for (i = 0; i < 2; i++) {
        refused = 0;
        refuse = 1;
        p = ffts_init_1d(limit[i], -1);
        refuse = 0;
        line(limit[i], "limit", p || !refused != (i == 1) ? "L" : "");
    }
}

int main(int argc, char **argv)
{
    size_t i, c;
    pow2 = argc > 1 && !strcmp(argv[1], "pow2");
    page = (size_t) sysconf(_SC_PAGESIZE);
    x = malloc(8 * MAXN);
    y = malloc(8 * MAXN);
    ref = malloc(8 * MAXN);
    if (!x || !y || !ref) stop("no memory");
    for (c = 0; c < sizeof table / sizeof *table; c++) for (sign = -1; sign <= 1; sign += 2) {
        char name[48];
        N = table[c][0];
        bytes = 8 * N;
        p = ffts_init_1d(N, sign);
        if (!p) { line(N, "plan", "P"); continue; }
        snprintf(name, sizeof name, "plan M=%zu", p->plans[0]->N);
        line(N, name, p->plans[0]->N == table[c][pow2 ? 2 : 1] ? "" : "M");
        if (N < MAXN) {
            state = (uint32_t) (4 * N) + (uint32_t) (sign + 2);
            for (i = 0; i < 2 * N; i++) x[i] = uni();
            run_dft();
            run_again();
            run_places(0);
            run_places(1);
            run_overlap();
        }
        ffts_free(p);
    }
    run_sizes();
    printf("END chirp lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
