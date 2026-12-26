/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* nd_bufs.c -- complex 2-D transforms for every relation of the two buffers, through the public API. The library under
 * test takes one of two paths: a large transform whose buffers have no byte in common writes the rows straight to the
 * output and then takes the columns in batches through two small parts of the plan's buffer; every other one goes
 * through the whole buffer of the plan. A wrong choice, or a wrong batch, shows only in some of these cases.
 *
 * The shapes h x w (h rows of w values, ffts_init_2d(h, w, sign)) lie on both sides of each condition, both signs. The
 * reference is the definition with 1-D plans of the library: every row, then every column, copied together, through
 * ffts_init_1d. It says which transforms a 2-D one consists of, and a 1-D transform gives the same bits at every
 * address, so the outputs must be equal word for word. A DFT would only bound the error; the 1-D transforms themselves
 * are tested elsewhere. One line per case:
 *     <h>x<w> <sign> <case> chk=<flags>
 *   s<b><p>   in and out apart, each in a mapping of its own: they start (p = <) 0, 4 or 8 bytes (b = 0-2) after an
 *             inaccessible page, or end (p = >) that many before one, with another offset for the output
 *   i<b><p>   in place, placed in the same way
 *   after     the output begins where the input ends; before: it ends where the input begins
 *   up, down  the output begins some bytes after or before the input and overlaps it in part: by all but 4 bytes, by
 *             all but one value, half a row, a row less one value and a row, by half, by one row, one value and 4 bytes
 * A large shape has fewer offsets and shifts. Flags: B an output word differs from the reference, I the input changed
 * (only where the buffers are apart), G a byte outside both buffers changed, M a byte behind a block that the library
 * allocated changed, P no plan, N no allocation was seen, "-" none.
 *
 * Link with -Wl,--wrap=aligned_alloc,--wrap=free: each aligned block of the library gets ZONE bytes behind it, which
 * must keep their value.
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
static size_t H, W, bytes;
static int sign, few;
static unsigned char *x, *ref;
static ffts_plan_t *p;

/* ------------------------------------------------------------------ the blocks of the library */
void *__real_aligned_alloc(size_t a, size_t n);
void __real_free(void *q);
static struct { unsigned char *q; size_t n; } block[BLOCKS];
static long seen;

static void *stop(const char *what)
{
    fprintf(stderr, "nd_bufs: %s\n", what);
    exit(2);
}
void *__wrap_aligned_alloc(size_t a, size_t n)
{
    unsigned char *q = __real_aligned_alloc(a, n + ZONE);
    int i;
    for (i = 0; i < BLOCKS && block[i].q; i++) { }
    if (!q || i == BLOCKS) return stop("no memory for a block");
    memset(q + n, FILL, ZONE);
    block[i].q = q;
    block[i].n = n;
    seen++;
    return q;
}
void __wrap_free(void *q)
{
    int i;
    for (i = 0; q && i < BLOCKS; i++) if (block[i].q == q) block[i].q = NULL;
    __real_free(q);
}

/* the n bytes at b have the value FILL */
static int filled(const unsigned char *b, size_t n) { return !n || (*b == FILL && !memcmp(b, b + 1, n - 1)); }

/* no zone has changed; one that has gets its value back for the next case */
static int blocks_ok(void)
{
    int i, ok = 1;
    for (i = 0; i < BLOCKS; i++) {
        if (block[i].q && !filled(block[i].q + block[i].n, ZONE)) {
            memset(block[i].q + block[i].n, FILL, ZONE);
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
    printf("%zux%zu %+d %s chk=%s\n", H, W, sign, name, *chk ? chk : "-");
    fflush(stdout);
}

static void flag(char *chk, char c)
{
    size_t n = strlen(chk);
    if (!strchr(chk, c)) { chk[n] = c; chk[n + 1] = 0; }
}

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

/* one execution from in to out, which lie in the areas a and b (the same one if they share it); input and output
 * begin at the same byte, overlap or have no byte in common */
static void run(struct area *a, unsigned char *in, struct area *b, unsigned char *out, char *chk)
{
    unsigned char *lo = in < out ? in : out, *hi = in < out ? out : in;
    memcpy(in, x, bytes);
    ffts_execute(p, in, out);
    if (memcmp(out, ref, bytes)) flag(chk, 'B');
    if (a != b || (size_t) (hi - lo) >= bytes) if (memcmp(in, x, bytes)) flag(chk, 'I');
    if (a != b) {
        if (!filled(a->map, (size_t) (in - a->map)) || !filled(in + bytes, (size_t) (a->map + a->len - in) - bytes)) flag(chk, 'G');
        lo = hi = out;
    }
    if (!filled(b->map, (size_t) (lo - b->map)) || !filled(hi + bytes, (size_t) (b->map + b->len - hi) - bytes)) flag(chk, 'G');
    if ((size_t) (hi - lo) > bytes && !filled(lo + bytes, (size_t) (hi - lo) - bytes)) flag(chk, 'G');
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
        if (few && k != 1 && k != 5) continue;
        a = area(bytes, end, 4 * (size_t) i);
        b = area(bytes, end, 4 * (size_t) ((i + 1 + end) % 3));
        run(&a, a.b, &b, b.b, chk);
        snprintf(name, sizeof name, "s%d%c", i, end ? '>' : '<');
        line(name, chk);
        if (!few || k == 1) {
            memset(a.map, FILL, a.len);
            chk[0] = 0;
            run(&a, a.b, &a, a.b, chk);
            name[0] = 'i';
            line(name, chk);
        }
        area_free(&a);
        area_free(&b);
    }
}

/* one execution whose output begins sh bytes after the input (up) or before it */
static void run_shift(size_t sh, int up, char *chk)
{
    struct area a = area(bytes + sh, sh & 8 ? 1 : 0, 8);
    run(&a, up ? a.b : a.b + sh, &a, up ? a.b + sh : a.b, chk);
    area_free(&a);
}

static void run_shifts(int up)
{
    const size_t row = 8 * W;
    const size_t sh[9] = { row / 16 * 8, bytes - row, bytes - 8, 4, 8, row - 8, row, bytes / 16 * 8, bytes - 4 };
    char chk[8] = "";
    int k;
    for (k = 0; k < (few ? 3 : 9); k++) run_shift(sh[k], up, chk);
    line(up ? "up" : "down", chk);
    chk[0] = 0;
    run_shift(bytes, up, chk);
    line(up ? "after" : "before", chk);
}

/* ref: the 2-D transform of x by 1-D plans */
static int reference(void)
{
    ffts_plan_t *pw = ffts_init_1d(W, sign), *ph = ffts_init_1d(H, sign);
    unsigned char *c = malloc(8 * H), *d = malloc(8 * H);
    size_t i, j;
    if (!pw || !ph || !c || !d) return 0;
    for (j = 0; j < H; j++) ffts_execute(pw, x + 8 * j * W, ref + 8 * j * W);
    for (i = 0; i < W; i++) {
        for (j = 0; j < H; j++) memcpy(c + 8 * j, ref + 8 * (j * W + i), 8);
        ffts_execute(ph, c, d);
        for (j = 0; j < H; j++) memcpy(ref + 8 * (j * W + i), d + 8 * j, 8);
    }
    free(c);
    free(d);
    ffts_free(pw);
    ffts_free(ph);
    return 1;
}

int main(void)
{
    /* The path with batches needs 2^14 points if w >= h, else 2^17, and a buffer of the plan that takes its two parts.
     * The comments name what a shape is there for; w mod 16 is the size of the last batch, 0 a full one */
    static const size_t shape[][3] = {
        /* through the whole buffer: small; one column too few for 2^14; a longer h below 2^17; 2^17, but the two
         * parts do not fit */
        { 64, 64, 1 }, { 128, 127, 1 }, { 512, 128, 1 }, { 4096, 32, 1 },
        /* in batches: 2^14 exactly; two and seven columns left, h mod 8 = 7 and 4; twelve left; wide; 2^17 exactly,
         * longer; longer, one left, the two parts just fit */
        { 128, 128, 0 }, { 127, 130, 0 }, { 100, 183, 1 }, { 64, 300, 1 }, { 16, 1024, 1 }, { 512, 256, 1 }, { 4096, 33, 1 }
    };
    uint32_t state = 1;
    size_t k, i;

    page = (size_t) sysconf(_SC_PAGESIZE);
    for (k = 0; k < sizeof shape / sizeof *shape; k++) {
        H = shape[k][0];
        W = shape[k][1];
        few = (int) shape[k][2];
        bytes = 8 * H * W;
        x = malloc(bytes);
        ref = malloc(bytes);
        if (!x || !ref) stop("no memory");
        for (sign = -1; sign <= 1; sign += 2) {
            for (i = 0; i < 2 * H * W; i++) {
                float f;
                state ^= state << 13; state ^= state >> 17; state ^= state << 5;
                f = (float) ((int32_t) (state >> 8) - (1 << 23)) / (1 << 23);
                memcpy(x + 4 * i, &f, 4);
            }
            seen = 0;
            p = ffts_init_2d(H, W, sign);
            if (!p || !seen || !reference()) { line("plan", p && !seen ? "N" : "P"); continue; }
            run_places();
            run_shifts(1);
            run_shifts(0);
            ffts_free(p);
        }
        free(x);
        free(ref);
    }
    printf("END nd_bufs lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
