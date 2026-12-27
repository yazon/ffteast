/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* nd_bufs.c -- complex and real 2-D transforms for every relation of the two buffers, through the public API. The
 * library under test takes one of three paths. With 32 or 64 rows, up to a limit of the width, src/ffts_small.c does the
 * columns four at a time, in the output after the rows went there. If the two buffers have a byte in common, long rows go
 * there one by one, in an order that spares what is still to be read, and all others go to the buffer of the plan first;
 * in an inverse real transform the columns come first and go to that buffer. A large complex or
 * forward real transform of another shape whose buffers have no byte in common writes the rows straight to the output
 * and then takes the columns in batches through two small parts of the plan's buffer. Every other one goes through the
 * whole buffer of the plan. A wrong choice, or a wrong batch, shows only in some of these cases.
 *
 * The shapes h x w (h rows of w values, ffts_init_2d(h, w, sign) or ffts_init_2d_real(h, w, sign)) lie on both sides of
 * each condition, both signs; w is any size in a complex shape and even in a real one, a power of two or not. The reference is the definition with 1-D plans of the library: every row, then every
 * column, copied together, through ffts_init_1d; for the inverse real transform the columns, then the rows. It says
 * which transforms a 2-D one consists of, and a 1-D transform gives the same bits at every address, so the outputs must
 * be equal word for word. A DFT would only bound the error; the 1-D transforms themselves are tested elsewhere.
 *
 * Then complex 1-D transforms of N = 2^a * 3^b * 5^c values (ffts_init_1d), here h x w. For a >= 2, w is 2^a: they first
 * write h transforms of w values to the output, for which all of the input must have been read. For a < 2, w is the
 * number of points in the first step, h transforms of w values to the buffer of the plan, or, for h = 1, one to the
 * output. Their reference is the result with the buffers apart and aligned to 16 bytes, whose words ffts_hash.c compares
 * with a model.
 *
 * One line per case, with an r before the shape of a real transform:
 *     [r]<h>x<w> or <N> <sign> <case> chk=<flags>
 *   s<b><p>   in and out apart, each in a mapping of its own: they start (p = <) 0, 4 or 8 bytes (b = 0-2) after an
 *             inaccessible page, or end (p = >) that many before one, with another offset for the output
 *   i<b><p>   in place, placed in the same way
 *   after     the output begins where the input ends; before: it ends where the input begins
 *   up, down  the output begins some bytes after or before the input and overlaps it in part. With the rows and the
 *             length of the buffer that begins first: by all but 4 bytes, by all but one value, half a row, a row less
 *             one value and a row, by half, by one row, one value and 4 bytes
 *   special, zeros  (32 or 64 rows, less than 500 columns) other inputs, in and out apart: 16 with one infinity or NaN
 *             among other numbers, and two of zeros of both signs and nothing else. A NaN equals every NaN here. Only these
 *             show whether the product with the factor 1 - 0*i is done, as it is in the 1-D transforms
 *   way=<cccc>  how src/ffts_small.c did the columns with the buffers apart, in place, up and down: o in the output, b from
 *             another place (the buffer, or the input of an inverse real transform) to its destination, - not at all, x not
 *             always the same, . no such case. The gate pins the shapes
 * A large shape has fewer offsets and shifts, one of about 512 columns that is there for the overlap has fewer offsets but
 * every shift, and one that is there only for the choice of the path has the case s1< alone. Flags: B an output word differs from the reference, I a byte of the input that is not part of the output
 * changed, G a byte outside both buffers changed, M a byte behind a block that the library allocated changed, P no
 * plan, N no allocation was seen, "-" none.
 *
 * Link with ld --wrap on aligned_alloc, memalign, posix_memalign and free: each aligned block of the library gets ZONE
 * bytes behind it, which must keep their value. And on ffts_small_columns, which not every build has: its calls tell the
 * way.
 *
 * usage: nd_bufs [<part>...]    these parts, without an argument all of them
 *     1d      the 1-D transforms, the only ones for the builds without the batches
 *     other   the 2-D transforms with neither 32 nor 64 rows
 *     narrow  those with 32 or 64 rows and less than 500 columns
 *     rows    those of about 512 columns
 *     wide    those with the case s1< alone, about the limits of the width
 *
 * The last line is "END nd_bufs lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it. An
 * access outside a buffer that reaches an inaccessible page stops it.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"

#define FILL 0xA5
#define ZONE 16384
#define BLOCKS 64

static size_t page;
static long lines, flagged;
static size_t H, W, C;                  /* C: complex values in a row, W or W/2 + 1 */
static size_t ib, ob;                   /* bytes of the input and of the output */
/* four: 32 or 64 rows; few: 0 every case, 1 some offsets and shifts, 2 one case, 3 some offsets and every shift */
static int real, one_d, four, sign, few;
static unsigned char *x, *ref;
static ffts_plan_t *p;

/* ------------------------------------------------------------------ the blocks of the library */
void *__real_aligned_alloc(size_t a, size_t n);
void *__real_memalign(size_t a, size_t n);
int __real_posix_memalign(void **q, size_t a, size_t n);
void __real_free(void *q);
static struct { unsigned char *q; size_t n; } block[BLOCKS];
static long seen;

static void *stop(const char *what)
{
    fprintf(stderr, "nd_bufs: %s\n", what);
    exit(2);
}
/* the zone behind the n bytes at q */
static void *zone(unsigned char *q, size_t n)
{
    int i;
    for (i = 0; i < BLOCKS && block[i].q; i++) { }
    if (!q || i == BLOCKS) return stop("no memory for a block");
    memset(q + n, FILL, ZONE);
    block[i].q = q;
    block[i].n = n;
    seen++;
    return q;
}
void *__wrap_aligned_alloc(size_t a, size_t n) { return zone(__real_aligned_alloc(a, n + ZONE), n); }
void *__wrap_memalign(size_t a, size_t n) { return zone(__real_memalign(a, n + ZONE), n); }
int __wrap_posix_memalign(void **q, size_t a, size_t n)
{
    int st = __real_posix_memalign(q, a, n + ZONE);
    if (!st) zone(*q, n);
    return st;
}
void __wrap_free(void *q)
{
    int i;
    for (i = 0; q && i < BLOCKS; i++) if (block[i].q == q) block[i].q = NULL;
    __real_free(q);
}

/* ------------------------------------------------------------------ the columns of 32 or 64 values */
void __real_ffts_small_columns(const void *q, const void *in, void *out, size_t w) __attribute__((weak));
static char way;
void __wrap_ffts_small_columns(const void *q, const void *in, void *out, size_t w)
{
    way = in == out ? 'o' : 'b';
    __real_ffts_small_columns(q, in, out, w);
}

/* the bytes from b to e, none if b >= e, have the value FILL */
static int filled(const unsigned char *b, const unsigned char *e)
{
    return b >= e || (*b == FILL && !memcmp(b, b + 1, (size_t) (e - b) - 1));
}

/* no zone has changed; one that has gets its value back for the next case */
static int blocks_ok(void)
{
    int i, ok = 1;
    for (i = 0; i < BLOCKS; i++) {
        unsigned char *e;
        if (!block[i].q) continue;
        e = block[i].q + block[i].n;
        if (!filled(e, e + ZONE)) {
            memset(e, FILL, ZONE);
            ok = 0;
        }
    }
    return ok;
}

/* ------------------------------------------------------------------ output and buffers */
static void line(const char *name, const char *chk)
{
    lines++;
    flagged += *chk != 0;
    if (one_d) printf("%zu", H * W); else printf("%s%zux%zu", real ? "r" : "", H, W);
    printf(" %+d %s chk=%s\n", sign, name, *chk ? chk : "-");
    fflush(stdout);
}

static void flag(char *chk, char c)
{
    size_t n = strlen(chk);
    if (!strchr(chk, c)) { chk[n] = c; chk[n + 1] = 0; }
}

static size_t max(size_t a, size_t b) { return a > b ? a : b; }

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

/* the bytes of the area a outside the n bytes at q and the m bytes at r */
static int outside_ok(const struct area *a, const unsigned char *q, size_t n, const unsigned char *r, size_t m)
{
    const unsigned char *lo = q < r ? q : r, *hi = q < r ? r : q, *end = q + n > r + m ? q + n : r + m;
    return filled(a->map, lo) && filled(lo + (q < r ? n : m), hi) && filled(end, a->map + a->len);
}

/* the input, except where the output lies */
static int input_ok(const unsigned char *in, const unsigned char *out)
{
    const unsigned char *e = in + ib, *b1 = out < e ? out : e, *b2 = out + ob > in ? out + ob : in;
    return (b1 <= in || !memcmp(in, x, (size_t) (b1 - in))) && (b2 >= e || !memcmp(b2, x + (b2 - in), (size_t) (e - b2)));
}

/* the words of the output are those of ref; a NaN equals every NaN */
static int same(const unsigned char *out)
{
    size_t i;
    if (!memcmp(out, ref, ob)) return 1;
    for (i = 0; i < ob; i += 4) {
        uint32_t u, v;
        memcpy(&u, out + i, 4);
        memcpy(&v, ref + i, 4);
        if (u != v && ((u & 0x7fffffffu) <= 0x7f800000u || (v & 0x7fffffffu) <= 0x7f800000u)) return 0;
    }
    return 1;
}

/* the ways for the relations of the buffers of the line way= */
enum { APART, INPLACE, UP, DOWN };
static char ways[5];

/* one execution from in to out, which lie in the areas a and b (the same one if they share it) */
static void run(struct area *a, unsigned char *in, struct area *b, unsigned char *out, char *chk)
{
    char *w = ways + (in == out ? INPLACE : in + ib <= out || out + ob <= in ? APART : in < out ? UP : DOWN);
    memcpy(in, x, ib);
    way = '-';
    ffts_execute(p, in, out);
    *w = *w == '.' || *w == way ? way : 'x';
    if (!same(out)) flag(chk, 'B');
    if (!input_ok(in, out)) flag(chk, 'I');
    if (a != b ? !outside_ok(a, in, ib, in, ib) || !outside_ok(b, out, ob, out, ob) : !outside_ok(a, in, ib, out, ob)) flag(chk, 'G');
    if (!blocks_ok()) flag(chk, 'M');
}

/* ------------------------------------------------------------------ the cases */
static void run_places(void)
{
    int k;
    for (k = 0; k < 6; k++) {
        const int end = k / 3, i = k % 3;
        struct area a, b;
        char chk[8] = "", name[8];
        if (few && k != 1 && (few == 2 || k != 5)) continue;
        a = area(ib, end, 4 * (size_t) i);
        b = area(ob, end, 4 * (size_t) ((i + 1 + end) % 3));
        run(&a, a.b, &b, b.b, chk);
        area_free(&a);
        area_free(&b);
        snprintf(name, sizeof name, "s%d%c", i, end ? '>' : '<');
        line(name, chk);
        if (few == 2 || (few && k != 1)) continue;
        a = area(max(ib, ob), end, 4 * (size_t) i);
        chk[0] = 0;
        run(&a, a.b, &a, a.b, chk);
        area_free(&a);
        name[0] = 'i';
        line(name, chk);
    }
}

/* one execution whose output begins sh bytes after the input (up) or before it */
static void run_shift(size_t sh, int up, char *chk)
{
    struct area a = area(up ? max(ib, sh + ob) : max(ob, sh + ib), sh & 8 ? 1 : 0, 8);
    run(&a, up ? a.b : a.b + sh, &a, up ? a.b + sh : a.b, chk);
    area_free(&a);
}

static void run_shifts(int up)
{
    const size_t n = up ? ib : ob, row = n / H;     /* the buffer that begins first */
    const size_t sh[9] = { row / 16 * 8, n - row, n - 8, 4, 8, row - 8, row, n / 16 * 8, n - 4 };
    char chk[8] = "";
    int k;
    for (k = 0; k < (few == 1 ? 3 : 9); k++) run_shift(sh[k], up, chk);
    line(up ? "up" : "down", chk);
    chk[0] = 0;
    run_shift(n, up, chk);
    line(up ? "after" : "before", chk);
}

/* every column of q, H rows of C values, through the plan ph to the same place of r; 0 without memory */
static int columns(ffts_plan_t *ph, const unsigned char *q, unsigned char *r)
{
    unsigned char *c = malloc(8 * H), *d = malloc(8 * H);
    size_t i, j;
    if (!c || !d) return 0;
    for (i = 0; i < C; i++) {
        for (j = 0; j < H; j++) memcpy(c + 8 * j, q + 8 * (j * C + i), 8);
        ffts_execute(ph, c, d);
        for (j = 0; j < H; j++) memcpy(r + 8 * (j * C + i), d + 8 * j, 8);
    }
    free(c);
    free(d);
    return 1;
}

/* ref: the 2-D transform of x by 1-D plans, or the 1-D one from x to ref */
static int reference(void)
{
    ffts_plan_t *pw, *ph;
    const size_t ir = ib / H, or = ob / H;
    unsigned char *t;
    size_t j;
    int ok;
    if (one_d) {
        ffts_execute(p, x, ref);
        return 1;
    }
    pw = real ? ffts_init_1d_real(W, sign) : ffts_init_1d(W, sign);
    ph = ffts_init_1d(H, sign);
    t = malloc(8 * H * C);
    if (!pw || !ph || !t) return 0;
    if (real && sign > 0) {
        ok = columns(ph, x, t);
        for (j = 0; j < H; j++) ffts_execute(pw, t + j * ir, ref + j * or);
    } else {
        for (j = 0; j < H; j++) ffts_execute(pw, x + j * ir, t + j * or);
        ok = columns(ph, t, ref);
    }
    free(t);
    ffts_free(pw);
    ffts_free(ph);
    return ok;
}

/* the next number of the generator */
static uint32_t next(void)
{
    static uint32_t state = 1;
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

static void run_values(const char *name, int count, int special)
{
    char chk[8] = "";
    int t;
    for (t = 0; t < count; t++) {
        struct area a, b;
        /* every second time in a row j with j % 8 = 0, whose values a transform of 32 or 64 points multiplies by 1 - 0*i */
        const size_t j = t % 2 ? next() % H : next() % (H / 8) * 8, at = j * (ib / H / 4) + next() % (ib / H / 4);
        size_t i;
        for (i = 0; i < ib / 4; i++) {
            const uint32_t r = next();
            const float f = (float) ((int32_t) (r >> 8) - (1 << 23)) / (1 << 23);
            uint32_t u = (r >> 8 & 1) << 31;
            if (special) memcpy(&u, &f, 4);
            if (special && i == at) u = t % 8 < 6 ? (r & 0x80000000u) | 0x7f800000u : (r & 0x80000000u) | 0x7fc12345u;
            memcpy(x + 4 * i, &u, 4);
        }
        if (!reference()) stop("no memory");
        a = area(ib, 0, 4);
        b = area(ob, 0, 8);
        run(&a, a.b, &b, b.b, chk);
        area_free(&a);
        area_free(&b);
    }
    line(name, chk);
}

int main(int argc, char **argv)
{
    /* The complex path with batches needs 2^14 points if w >= h, else 2^17, and a buffer of the plan that takes its two
     * parts. The forward real one needs h * m >= 2^17, with m = w/2 + 1, and h <= 8 * m; the two parts then always fit.
     * The comments name what a shape is there for; w mod 16 is the size of the last batch of a complex transform, 0 a
     * full one. A forward real one has batches of 8, so m mod 8 is the size of its last one: 1 for a power of two w */
    static const size_t shape[][4] = {
        /* complex, through the whole buffer: small; one column too few for 2^14; a longer h below 2^17; 2^17, but the
         * two parts do not fit; small, passes of 3 and 5 for odd sizes and twice an odd size */
        { 16, 16, 1, 0 }, { 128, 127, 1, 0 }, { 512, 128, 1, 0 }, { 4096, 32, 1, 0 }, { 9, 10, 1, 0 }, { 45, 50, 1, 0 },
        /* complex, in batches: 2^14 exactly; two and seven columns left, h mod 8 = 7 and 4; twelve left; wide; 2^17
         * exactly, longer; longer, one left, the two parts just fit; passes of 3 and 5 as above, six left, h mod 8 = 7; with
         * 32 and 64 rows, but too wide for the next kind, by one column */
        { 128, 128, 0, 0 }, { 127, 130, 0, 0 }, { 100, 183, 1, 0 }, { 72, 300, 1, 0 }, { 16, 1024, 1, 0 }, { 512, 256, 1, 0 },
        { 4096, 33, 1, 0 }, { 135, 150, 1, 0 }, { 32, 3072, 2, 0 }, { 64, 3072, 2, 0 },
        /* complex, 32 or 64 rows, the columns four at a time, w mod 4 of them left: 0, 2, 1, 3 and 0 with 32 rows, 0, 3, 2, 1
         * and 0 with 64; the smallest widths have the rest alone. Rows of 128 values do not stand an output that begins in the
         * middle of them, all others up to 300 do. Then the widest, and those about the 512 columns from which on overlapping
         * buffers are transformed row by row: one less, exactly so many, more with a rest of one */
        { 32, 32, 0, 0 }, { 32, 2, 1, 0 }, { 32, 5, 1, 0 }, { 32, 7, 1, 0 }, { 32, 128, 1, 0 }, { 64, 64, 1, 0 }, { 64, 3, 0, 0 },
        { 64, 6, 1, 0 }, { 64, 9, 1, 0 }, { 64, 300, 1, 0 }, { 32, 3071, 2, 0 },
        { 32, 511, 3, 0 }, { 32, 512, 3, 0 }, { 64, 625, 3, 0 },
        /* real, through the whole buffer: small; one row too few for 2^17; h > 8 * m by one */
        { 128, 64, 1, 1 }, { 255, 1024, 2, 1 }, { 1033, 256, 2, 1 },
        /* real, forward in batches: just 2^17; wide, closer to it; h mod 8 = 7; h = 8 * m */
        { 256, 1024, 0, 1 }, { 16, 16384, 1, 1 }, { 511, 512, 1, 1 }, { 1032, 256, 2, 1 },
        /* real, w no power of two, through the whole buffer: small, w/2 = 3, 5 and 18, 7 and 22; less than 2^17 */
        { 5, 6, 1, 1 }, { 12, 10, 1, 1 }, { 9, 36, 0, 1 }, { 11, 14, 1, 1 }, { 21, 44, 1, 1 }, { 240, 1000, 2, 1 },
        /* the same, forward in batches: 5 columns in the last one, h mod 8 = 4; then 1, 2, 3, 4, 6, 7 and 8 */
        { 300, 1000, 1, 1 }, { 288, 960, 2, 1 }, { 300, 962, 2, 1 }, { 288, 964, 2, 1 }, { 300, 966, 2, 1 }, { 288, 1002, 2, 1 },
        { 288, 1004, 2, 1 }, { 288, 1006, 2, 1 },
        /* real, 32 or 64 rows, the columns four at a time, m mod 4 of them left: 1, 3 (alone), 2, 3 and 0 with 32 rows, 0, 1, 2
         * and 3 with 64; m = 2560, a multiple of 512 below the limit for these, 3073 and 3328, no multiples of 512 above it, and
         * 4097, the widest; m = 511, 512 and 513, as the last complex ones, the last with 64 rows */
        { 32, 32, 0, 1 }, { 32, 4, 1, 1 }, { 32, 10, 1, 1 }, { 32, 12, 1, 1 }, { 32, 14, 1, 1 }, { 64, 6, 0, 1 }, { 64, 64, 1, 1 },
        { 64, 34, 1, 1 }, { 64, 36, 1, 1 }, { 32, 5118, 2, 1 }, { 32, 6144, 2, 1 }, { 32, 6654, 2, 1 }, { 32, 8192, 2, 1 },
        { 64, 8192, 2, 1 }, { 32, 1020, 3, 1 }, { 32, 1022, 3, 1 }, { 64, 1024, 3, 1 },
        /* real, 32 rows, not that way: m = 3072, 3584 and 4096, multiples of 512, and 4098. The first two have less than 2^17
         * values, the others are forward in batches, one with full ones and one with two columns left */
        { 32, 6142, 2, 1 }, { 32, 7166, 2, 1 }, { 32, 8190, 2, 1 }, { 32, 8194, 2, 1 },
        /* 1-D: 12, 20, 24, 40, 60, 100, 180, 480; 1000, 2160, 3072, 15360 */
        { 3, 4, 0, 2 }, { 5, 4, 0, 2 }, { 3, 8, 0, 2 }, { 5, 8, 0, 2 }, { 15, 4, 0, 2 }, { 25, 4, 0, 2 }, { 45, 4, 0, 2 },
        { 15, 32, 0, 2 }, { 125, 8, 1, 2 }, { 135, 16, 1, 2 }, { 3, 1024, 1, 2 }, { 15, 1024, 1, 2 },
        /* 1-D, a < 2, the first step alone: 3, 5, 6, 9, 10; three transforms in it: 15, 18, 27, 30; more: 25, 50, 54, 75, 90,
         * 150; with passes after those in parts: 2187, 2250, 5625, 6561, 6750, and without: 2025 */
        { 1, 3, 0, 2 }, { 1, 5, 0, 2 }, { 1, 6, 0, 2 }, { 1, 9, 0, 2 }, { 1, 10, 0, 2 }, { 3, 5, 0, 2 }, { 3, 6, 0, 2 },
        { 3, 9, 0, 2 }, { 3, 10, 0, 2 }, { 5, 5, 0, 2 }, { 5, 10, 0, 2 }, { 9, 6, 0, 2 }, { 15, 5, 0, 2 }, { 9, 10, 0, 2 },
        { 15, 10, 0, 2 }, { 243, 9, 1, 2 }, { 225, 10, 1, 2 }, { 1125, 5, 1, 2 }, { 729, 9, 1, 2 }, { 675, 10, 1, 2 },
        { 405, 5, 1, 2 }
    };
    const char *part;
    size_t k, i;
    int a;

    page = (size_t) sysconf(_SC_PAGESIZE);
    for (k = 0; k < sizeof shape / sizeof *shape; k++) {
        H = shape[k][0];
        W = shape[k][1];
        few = (int) shape[k][2];
        real = shape[k][3] == 1;
        one_d = shape[k][3] == 2;
        four = !one_d && (H == 32 || H == 64);
        part = one_d ? "1d" : !four ? "other" : few == 2 ? "wide" : few == 3 ? "rows" : "narrow";
        for (a = 1; a < argc && strcmp(argv[a], part); a++) { }
        if (argc > 1 && a == argc) continue;
        C =real ? W / 2 + 1 : W;
        for (sign = -1; sign <= 1; sign += 2) {
            ib = real && sign < 0 ? 4 * H * W : 8 * H * C;
            ob = real && sign > 0 ? 4 * H * W : 8 * H * C;
            x = malloc(ib);
            ref = malloc(ob);
            if (!x || !ref) stop("no memory");
            for (i = 0; i < ib / 4; i++) {
                const float f = (float) ((int32_t) (next() >> 8) - (1 << 23)) / (1 << 23);
                memcpy(x + 4 * i, &f, 4);
            }
            seen = 0;
            p = one_d ? ffts_init_1d(H * W, sign) : real ? ffts_init_2d_real(H, W, sign) : ffts_init_2d(H, W, sign);
            if (!p || !seen || !reference()) {
                line("plan", p && !seen ? "N" : "P");
            } else {
                memcpy(ways, "....", sizeof ways);
                run_places();
                if (few != 2) {
                    run_shifts(1);
                    run_shifts(0);
                }
                if (!one_d) {
                    char name[16];
                    snprintf(name, sizeof name, "way=%s", ways);
                    line(name, "");
                }
                if (four && few < 2) {
                    run_values("special", 16, 1);
                    run_values("zeros", 2, 0);
                }
            }
            if (p) ffts_free(p);
            free(x);
            free(ref);
        }
    }
    printf("END nd_bufs lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
