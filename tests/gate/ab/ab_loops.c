/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* ab_loops.c -- the loop corpus of the gate's A/B identity stage (stage AB): the real 1-D pre- and post-processing
 * loops and the transposes of FFTS, each isolated through the library's internal header. Stages R and S7 run its part
 * tr on ARM32 builds, where the FPSCR takes the place of the FPCR.
 *
 * The stage links this program statically against several libraries, runs each with the same arguments and compares two
 * outputs byte for byte: the real loops of the library under test with those of its C model (its formulas in plain C,
 * with fmaf where it fuses), those of the gate's plain library with those of base, the real loops of the library under
 * test and of the model with those of plain on data without a rounding error, and the transposes of the library
 * under test with those of base. ab_hash.c reaches these loops only through whole transforms, whose other
 * passes mask most operand orders of NaNs and whose shapes miss some paths of the loops (a real transform of N = 4; a
 * transpose of an odd width with a height that is not a multiple of 8). Here each loop sees chosen inputs directly:
 *   real  ffts_init_1d_real(N, sign) with the inner complex transform (plans[0]->transform) replaced by a copy, so
 *         ffts_execute applies exactly the post-processing loop of the forward transform (sign -1) or the
 *         pre-processing loop of the inverse (sign +1) to the input. The forward transforms with N a multiple of 32 run
 *         a second time with an inner transform that has a split form ("The split transform" below).
 *   tab  the same with NaNs in the plan's table, for the loops whose operand order the source fixes, those of the
 *         library under test and of its C model (the compiler orders the factors of the generic C loops as it likes).
 *   dya   the same with tables and inputs of small multiples of 1/8, for which every operation of the generic C loops
 *         (two tables, A and B) and of the pair loops (one table) is exact. So both must give the same numbers,
 *         although they sum in another order.
 *   tr   ffts_transpose(in, out, w, h), a hidden function of the library called directly (link statically), each
 *         output word also checked against its definition out[i*h + j] = in[j*w + i].
 *   trs  ffts_transpose_a64(in, w + a, out, h + b, w, h), the same with a words between the input rows and b between
 *         the output rows, which must keep their value. Only a library that has this function runs it, no other one
 *         prints a line.
 *
 * Two kinds of plans. The generic C loops have two tables, A and B, of N/2 complex values each, and one more if N is no
 * power of two. The loops that compute the outputs k and N/2 - k together have one, A, of the values t[k] of their
 * P = (N/2 + 1)/2 pairs (rounded down), and B is NULL. The library under test splits it for P >= 8, in the first P & ~7
 * values, four re and then four im; the harness reads that off the values of the plan's own table.
 *
 * The split transform. The library under test has a loop of its own for the forward transforms whose inner transform is
 * ffts_static_transform_f_32f: it calls ffts_static_transform_f_split_32f in its place, whose output has four re and
 * then four im. ld --wrap puts copies in the place of both functions, one that keeps the layout and one that splits it.
 * The other libraries call the first one only, so the same lines compare. The library has this inner transform for the
 * powers of two N >= 256, and there the plan stays as it is. For the other multiples of 32 the harness puts it there, so
 * that the loop also runs with one, two and three iterations. With any other inner transform the library under test must
 * not call the split one.
 *
 * Build: the plan structure depends on the library's definitions, so compile with the C defines, include directories
 * (the library's include/ and src/) and C flags with which CMake compiles the library (in a CMake build:
 * CMakeFiles/ffts_static.dir/flags.make):
 *     cc -O2 -ffp-contract=off <C_DEFINES> <C_INCLUDES> <C_FLAGS> ab_loops.c <libffts.a> -lm -static \
 *        -Wl,--wrap=ffts_static_transform_f_32f,--wrap=ffts_static_transform_f_split_32f -o ab_loops
 * The parts tr and trs need no --wrap.
 *
 * Usage: ab_loops [-e] [-f 0|fzdn|rm]... [real] [tab] [dya] [tr] [trs]     (default: every mode, every part)
 *   -e  the parts real, tab and dya with the even sizes below in the place of the powers of two; not for base, whose
 *       tables are right for powers of two only
 *   -f  the FPCR modes, in the order given, as in ab_hash.c: 0 = IEEE, fzdn = flush-to-zero and default NaN, rm =
 *       RMode round towards minus infinity. The harness sets the mode before ffts_init_1d_real and before each
 *       ffts_execute or ffts_transpose and puts FPCR = 0 back after them. The library never sets the FPCR.
 *
 * Memory. Every buffer that a loop reads or writes lies in a mapping of its own next to a PROT_NONE page, so that a
 * read or write past that end faults (the process stops with exit status 139 and names the configuration on stderr),
 * and every other byte of the mapping holds 0xA5 and must keep it. The real part maps the user buffers (in and out;
 * in place, one buffer) and the plan's buf, A and B (A and B are copies of the plan's tables, buf is the harness's;
 * the plan's own pointers come back before ffts_free). The placements (field o=):
 *   real  "0", "4", "16": each user buffer starts that many bytes after its PROT_NONE page, buf, A and B right after
 *         theirs; "e": each user buffer ends at its PROT_NONE page, and buf, A and B end as close to theirs as the
 *         32-byte alignment that the library assumes for them allows (0, 8, 16 or 24 bytes before it, by N; for a
 *         power of two N >= 16, buf 24 and A and B 0).
 *   tr, trs  "0/0", "4/4", "8/12": in and out start that many bytes after their PROT_NONE pages; "e": both end at them.
 *
 * Output, one line per configuration:
 *     real <N> <sign> f=<mode> o=<placement> <pattern> <hash> nz=<-0 words> nan=<NaN words> chk=<flags>
 *     real_ip ...  (in place: ffts_execute(p, buf, buf); the same fields)
 *     real_ov ...  (o=up or down: the output 1 ... N + 2 floats after or before the input, every shift up to N = 64, a
 *                  choice of them above; most of these buffers overlap in part)
 *     sp, sp_ip, sp_ov ...  the same three with an inner transform that has a split form (sign -1, N a multiple of 32)
 *     tr <w>x<h> +0 f=<mode> o=<placement> words <hash> bad=<wrong output words> chk=<flags>
 *     trs ...  (in+<a>,out+<b> in the place of words; the hash takes the words between the output rows too)
 * hash: 128 bits of the raw bit patterns, as in ab_hash.c, over every execution of the line: real, the user output
 * (in place, the whole buffer) and then, of the generic C loops only, the plan's buf (N + 2 floats). The pair loops may
 * leave there what they like: of an inverse transform the user output is a copy of it. Every NaN of a pair loop of
 * N = 4 is hashed as one NaN: that size is scalar C, so the compiler orders its operands, and with them the choice between
 * two NaNs. dya: the user output, -0 as +0. tr, the output words. nz and nan count the
 * output words of the hash. chk flags: P plan NULL; G a byte outside the output buffer and outside buf changed; I the
 * input buffer changed (out of place), or a byte of its mapping; T a table (A, B) or a byte of its mapping changed;
 * F the FPCR differs after the call from the mode set; W (tr) an output word differs from its definition; A the inner
 * transform got an output that overlaps its input, which most complex transforms do not stand; S the split transform was
 * called for a plan whose transform is another function; "-" none.
 *
 * The line "PATH <lines> <N>..." on stderr counts the lines of the parts real, tab and dya whose inner transform wrote
 * straight to the user output of a forward transform (the real_ov and sp_ov lines left out), and names their sizes. The
 * line "SPLIT <lines> <N>..." does the same for the lines whose inner transform was the split one in every execution.
 *
 * The real corpus: N = 4, 8, 16, 32, 64, 128, 256, 512, 1024 and 4096, with -e the even N = 6 ... 70 that are no power of
 * two, 96, 254, 258, 480, 502, 1000 and 2046. N = 32, 64 and 96 have one, two and three iterations of two groups and
 * nothing else. In the library under test N = 4 is scalar code. The other sizes take P/8 times
 * two groups of four pairs, and then a group of four, one of two and a single pair, as the last three bits of P say: a
 * power of two has one of these alone (N = 8 the group of two, 16 that of four, the others P/8 = N/32 times two groups).
 * The sizes of -e have every P mod 8, below and above 8, and both odd and even N/2: only an even N/2 has a middle output.
 * Up to N = 256 its forward transform goes straight to an output that does not overlap the input. The generic C loops
 * are the same for every N. Both signs, the four placements, out of place and in place (one buffer of
 * N + 2 floats; a forward input leaves its last two words +0), with the input patterns
 *   uni     uniform [-1, 1)
 *   exact   {+-0, +-0.5, +-1, +-1.5, +-2} (exact cancellations, zero signs)
 *   sparse  95 % +-0 (random sign), 5 % uniform
 *   sub     random subnormals and +-0
 *   inf     +Inf, -Inf and +0 one word in 8 each, uniform otherwise
 *   nan     every word a NaN with its own payload, sign and quiet bit
 * and two NaN-pair sweeps, each line hashing many executions:
 *   groups    the outputs i and N/2 - i of either loop read the four input words G_i = {2i, 2i + 1, N - 2i, N - 2i + 1}
 *             (the forward's x[N] and x[N + 1] are copies of x[0] and x[1]), and the G_i are disjoint for
 *             i = 0 ... floor(N/4). Each of 18 executions puts two NaNs with their own payloads into every G_i at
 *             once, at one of its six pairs of positions, quiet/quiet, signalling/quiet or quiet/signalling, on a
 *             uniform background. Under FPCR.DN = 0 an addition of two NaNs, fused or not, returns one of them by
 *             operand position, so every addition of every output word meets two different NaNs in some execution,
 *             and a swap of its operands changes the output.
 *   allpairs  (N <= 64, with -e N <= 34, out of place) every pair of input words a pair of quiet NaNs, one execution each.
 * The tab corpus: the same N and signs, out of place at placement 0, one line each, hashing 32 executions:
 *   tables    every real or every imaginary word of the table, in every value or in every other one, a NaN, and the
 *             real or the imaginary words of the input in the first P complex values or in the last P of N/2 + 1, all
 *             quiet or all signalling, on a uniform background. So
 *             each product meets, in some execution, two NaN factors between which its instruction chooses by operand
 *             position, and an exchange of the factors changes the output under FPCR.DN = 0.
 * The dya corpus: the same N and signs, out of place at placement 0, one line each, hashing 32 executions:
 *   dyadic    t[k] random multiples of 1/8 in [-1, 1] for k = 1 ... P - 1 and t[0] its true value, the input random
 *             multiples of 1/8 in [-8, 8]. Of the generic C loops A[k] = 1/2 + t[k] and B[k] = 1/2 - t[k] in the
 *             forward transform, 1 + conj(t[k]) and 1 - conj(t[k]) in the inverse one, with t[N/2 - k] = conj(t[k]) and,
 *             for an even N/2, t[N/4] = -1/2 or -1: what the formulas of the two loops say about their tables.
 * The tr corpus: w, h = 1 ... 40 and 15 larger shapes, the four placements, the input words distinct tags.
 * The trs corpus: the same with (a, b) = (0, 9), (9, 0) and (1, 8), the words between the input rows tags too.
 *
 * Exit status: 0 the corpus ran (whatever the flags), 2 usage or out of memory, 139 a fault. The last line is
 *     END ab_loops lines=<lines printed> flagged=<lines with a chk flag>
 */
#if !defined(__aarch64__) && !(defined(__arm__) && !defined(__SOFTFP__))
#error "ab_loops.c sets the FPCR of AArch64 or the FPSCR of ARM32: build it for one of them"
#endif
#include <ffts.h>
#include "ffts_internal.h"
#include "ffts_transpose.h"
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* ---------------- FPCR, on ARM32 the control bits of FPSCR ---------------- */
#define FPCR_RM (1ull << 23)                /* RMode = 0b10, round towards minus infinity */
#define FPCR_FZ (1ull << 24)
#define FPCR_DN (1ull << 25)
static const char *const mode_names[3] = { "0", "fzdn", "rm" };
static const uint64_t mode_bits[3] = { 0, FPCR_FZ | FPCR_DN, FPCR_RM };
#if defined(__aarch64__)
static uint64_t fpcr_get(void) { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v) : : "memory"); return v; }
static void fpcr_put(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v) : "memory"); }
#else
/* FPSCR also holds the condition flags and the cumulative exception bits: they are cleared, and not compared */
static uint64_t fpcr_get(void)
{
    uint32_t v;
    __asm__ __volatile__("vmrs %0, fpscr" : "=r"(v) : : "memory");
    return v & 0x07FFFF00u;
}
static void fpcr_put(uint64_t v) { __asm__ __volatile__("vmsr fpscr, %0" : : "r"((uint32_t) v) : "memory"); }
#endif

/* ---------------- inputs ---------------- */
static uint64_t sm_state;
static uint64_t sm_next(void)
{
    uint64_t z = (sm_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void seed(const char *part, uint64_t a, uint64_t b, uint64_t c)
{
    uint64_t h = 0x243F6A8885A308D3ull;
    while (*part) h = (h ^ (unsigned char) *part++) * 0x100000001B3ull;
    h = (h ^ a) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    h = (h ^ b) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    h = (h ^ c) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    sm_state = h;
}
static float fbits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
/* uniform in [-1, 1), exact */
static float uni(void) { return (float) ((int64_t) (sm_next() >> 40) - (1 << 23)) / (float) (1 << 23); }
/* a NaN with the payload tag t (never zero), quiet or signalling, sign s */
static float nan_tag(uint32_t t, int quiet, int s)
{
    return fbits((s ? 0x80000000u : 0) | 0x7F800000u | (quiet ? 0x00400000u : 0) | 0x00100000u | (t & 0x000FFFFFu));
}
/* a NaN from 64 random bits: sign, quiet bit and a non-zero payload */
static float nan_word(uint64_t r)
{
    uint32_t pl = (uint32_t) (r & 0x3FFFFFu) | (uint32_t) ((r >> 62) & 1) << 22;
    if (!(pl & 0x3FFFFFu)) pl |= 1;
    return fbits((uint32_t) (r >> 63) << 31 | 0x7F800000u | pl);
}

#define NPAT 6
static const char *const pat_names[NPAT] = { "uni", "exact", "sparse", "sub", "inf", "nan" };
static float gen(int pat)
{
    uint64_t r = sm_next();
    switch (pat) {
    case 0: return uni();
    case 1: { static const float v[5] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f }; float x = v[(r >> 8) % 5];
              return (r & 1) ? -x : x; }
    case 2: if ((r >> 32) % 100 < 95) return (r & 1) ? -0.0f : 0.0f; return uni();
    case 3: return fbits((uint32_t) ((r >> 63) << 31) | (uint32_t) (r & 0x7FFFFF));
    case 4: switch ((r >> 32) & 7) { case 0: return fbits(0x7F800000u); case 1: return fbits(0xFF800000u);
                                     case 2: return 0.0f; default: return uni(); }
    default: return nan_word(r);
    }
}

/* ---------------- output hash (as ab_hash.c) ---------------- */
struct hash { uint64_t a, b; size_t nz, nn; };
static void hash_init(struct hash *h, size_t n)
{
    h->a = 0x6A09E667F3BCC909ull ^ n; h->b = 0xBB67AE8584CAA73Bull ^ (n << 1); h->nz = h->nn = 0;
}
static void hash_u32(struct hash *h, const void *p, size_t n)
{
    const unsigned char *c = p;
    uint64_t a = h->a, b = h->b;
    size_t i;
    for (i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, c + 4 * i, 4);
        if (u == 0x80000000u) h->nz++;
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) h->nn++;
        a ^= u; a *= 0x9E3779B97F4A7C15ull; a ^= a >> 32;
        b ^= u; b *= 0xD6E8FEB86659FD93ull; b ^= b >> 29;
    }
    h->a = a; h->b = b;
}
static uint64_t fmix64(uint64_t h)
{
    h ^= h >> 33; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 33; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 33;
    return h;
}

/* ---------------- guarded mappings ---------------- */
#define FILL 0xA5
static size_t PG;
static long nlines = 0, nflagged = 0;
static char cur[160];                       /* the configuration running, for the fault handler */
static size_t cur_len;

static void oom(void) { fprintf(stderr, "ab_loops: out of memory\n"); exit(2); }

static void on_fault(int sig)
{
    static const char m[] = "ab_loops: fault in ";
    ssize_t w;
    (void) sig;
    w = write(2, m, sizeof m - 1); w = write(2, cur, cur_len); w = write(2, "\n", 1); (void) w;
    _exit(139);
}

/* one buffer of `bytes` bytes in a mapping of its own: end = 0 puts it `gap` bytes after a PROT_NONE page, end = 1
 * `gap` bytes before one; at least 256 bytes of the mapping lie on its other side */
struct region { unsigned char *map, *lo, *hi, *p; size_t total, bytes; };
static void region_map(struct region *r, size_t bytes, int end, size_t gap)
{
    r->total = (bytes + gap + 256 + PG - 1) / PG * PG + PG;
    r->map = mmap(NULL, r->total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (r->map == MAP_FAILED) oom();
    if (!end) {
        if (mprotect(r->map, PG, PROT_NONE)) oom();
        r->lo = r->map + PG; r->hi = r->map + r->total; r->p = r->lo + gap;
    } else {
        if (mprotect(r->map + r->total - PG, PG, PROT_NONE)) oom();
        r->lo = r->map; r->hi = r->map + r->total - PG; r->p = r->hi - gap - bytes;
    }
    r->bytes = bytes;
    memset(r->lo, FILL, (size_t) (r->hi - r->lo));
}
static void region_unmap(struct region *r) { if (r->map) munmap(r->map, r->total); memset(r, 0, sizeof *r); }
static void region_fill(struct region *r) { memset(r->lo, FILL, (size_t) (r->hi - r->lo)); }
/* every byte in [lo, hi) holds FILL */
static unsigned char fill_page[4096];
static int filled(const unsigned char *lo, const unsigned char *hi)
{
    while (lo < hi) {
        size_t k = (size_t) (hi - lo) < sizeof fill_page ? (size_t) (hi - lo) : sizeof fill_page;
        if (memcmp(lo, fill_page, k)) return 0;
        lo += k;
    }
    return 1;
}
/* every byte of the mapping outside the buffer still holds FILL */
static int region_outside_ok(const struct region *r) { return filled(r->lo, r->p) && filled(r->p + r->bytes, r->hi); }

static void print_line(const char *head, const struct hash *h, const char *tail, unsigned flags)
{
    static const char fl[] = "PGITFWAS";
    char chk[9];
    int i, cl = 0;
    for (i = 0; fl[i]; i++) if (flags & (1u << i)) chk[cl++] = fl[i];
    if (cl) nflagged++; else chk[cl++] = '-';
    chk[cl] = 0;
    nlines++;
    printf("%s %016llx%016llx %s chk=%s\n", head, (unsigned long long) fmix64(h->a), (unsigned long long) fmix64(h->b),
           tail, chk);
}
enum { F_P = 1, F_G = 2, F_I = 4, F_T = 8, F_F = 16, F_W = 32, F_A = 64, F_S = 128 };

/* ===================================================================================================== real */
static size_t stub_floats;
static int stub_overlap;                    /* set by the stub: its output overlapped its input */
static const void *stub_out;                /* the output of its last call */
static void stub_copy(ffts_plan_t *p, const void *in, void *out)
{
    uintptr_t a = (uintptr_t) in, b = (uintptr_t) out;
    (void) p;
    if (a < b + stub_floats * 4 && b < a + stub_floats * 4) stub_overlap = 1;
    stub_out = out;
    memmove(out, in, stub_floats * 4);
}

/* what ld --wrap puts in the place of ffts_static_transform_f_32f and of ffts_static_transform_f_split_32f */
static int stub_split;                      /* set by the split one: it was called */
static int stub_foreign;                    /* set by it: for a plan whose transform is another function */
void __wrap_ffts_static_transform_f_32f(ffts_plan_t *p, const void *in, void *out);
void __wrap_ffts_static_transform_f_split_32f(ffts_plan_t *p, const void *in, void *out);
void __wrap_ffts_static_transform_f_32f(ffts_plan_t *p, const void *in, void *out) { stub_copy(p, in, out); }
void __wrap_ffts_static_transform_f_split_32f(ffts_plan_t *p, const void *in, void *out)
{
    unsigned char *b = out;
    size_t i, j;
    stub_split = 1;
    if (p->transform != __wrap_ffts_static_transform_f_32f) stub_foreign = 1;
    stub_copy(p, in, out);
    for (i = 0; i + 8 <= stub_floats; i += 8, b += 32) {
        uint32_t u[8], v[8];                /* words, not floats: a NaN keeps its bits */
        memcpy(u, b, 32);
        for (j = 0; j < 4; j++) { v[j] = u[2 * j]; v[4 + j] = u[2 * j + 1]; }
        memcpy(b, v, 32);
    }
}

#define NPLACE 4
static const char *const real_place[NPLACE] = { "0", "4", "16", "e" };

struct real {
    ffts_plan_t *p;
    int N, sign, mx, ip, pl;
    int sp;                                 /* the inner transform is the one with a split form */
    size_t nin, nout, nbuf;                 /* floats: user input, user output, the in-place buffer */
    struct region rin, rout, rbuf, ra, rb;
    float *x, *y, *A0, *B0;                 /* x, y: the user input and output buffers; A0, B0: the plan's tables */
    float *tA, *tB;                         /* what the loops see in A and B: A0 and B0, or the harness's own values */
    int np;                                 /* the pairs k < N/2 - k */
    int pairs;                              /* one table (B0 is NULL) */
    size_t split;                           /* so many of its values have the layout four re, four im */
    size_t nt;                              /* floats of a table */
    int direct;                             /* the inner transform wrote to the user output in every execution */
    int all_split;                          /* it was the split one in every execution */
};

/* the lines whose inner transform wrote straight to the user output, and those with the split one, by N */
#define MAXN 4096
static long direct_lines[MAXN + 1], split_lines[MAXN + 1];

/* the word of the real (w = 0) or imaginary part (w = 1) of t[k] in the table of a pair loop */
static size_t t_word(const struct real *r, size_t k, int w)
{
    return k < r->split ? k / 4 * 8 + (size_t) w * 4 + k % 4 : 2 * k + (size_t) w;
}

static void real_map(struct real *r)
{
    int end = r->pl == 3;
    size_t off = end ? 0 : (size_t) atoi(real_place[r->pl]), nb = (size_t) r->N + 2;
    size_t tgap = end ? (32 - r->nt * 4 % 32) % 32 : 0, bgap = end ? (32 - nb * 4 % 32) % 32 : 0;
    if (r->ip) {
        region_map(&r->rout, r->nbuf * 4, end, off);
        r->x = r->y = (float *) r->rout.p;
    } else {
        region_map(&r->rin, r->nin * 4, end, off);
        region_map(&r->rout, r->nout * 4, end, off);
        r->x = (float *) r->rin.p; r->y = (float *) r->rout.p;
    }
    region_map(&r->rbuf, nb * 4, end, bgap);
    region_map(&r->ra, r->nt * 4, end, tgap);
    memcpy(r->tA, r->A0, r->nt * 4);
    if (!r->pairs) {
        region_map(&r->rb, r->nt * 4, end, tgap);
        memcpy(r->tB, r->B0, r->nt * 4);
    }
    r->p->buf = r->rbuf.p; r->p->A = (float *) r->ra.p; r->p->B = (float *) r->rb.p;
}

static void real_unmap(struct real *r)
{
    r->p->buf = NULL; r->p->A = r->A0; r->p->B = r->B0;
    region_unmap(&r->rin); region_unmap(&r->rout); region_unmap(&r->rbuf); region_unmap(&r->ra); region_unmap(&r->rb);
}

/* one execution on the input words `input` (nin floats); value: hash the numbers of the user output only, -0 as +0 */
static void real_exec(struct real *r, const float *input, int value, struct hash *h, unsigned *flags)
{
    uint64_t got;
    size_t i;
    region_fill(&r->rout); region_fill(&r->rbuf);
    if (r->ip) {
        memset(r->x, 0, r->nbuf * 4);
    } else {
        region_fill(&r->rin);
    }
    memcpy(r->x, input, r->nin * 4);
    memcpy(r->ra.p, r->tA, r->nt * 4);
    if (!r->pairs) memcpy(r->rb.p, r->tB, r->nt * 4);
    stub_overlap = stub_split = stub_foreign = 0;
    fpcr_put(mode_bits[r->mx]);
    ffts_execute(r->p, r->x, r->y);
    got = fpcr_get();
    fpcr_put(0);
    if (stub_overlap) *flags |= F_A;
    if (stub_foreign) *flags |= F_S;
    if (r->sign > 0 || stub_out != r->y) r->direct = 0;
    if (!stub_split) r->all_split = 0;
    if (!region_outside_ok(&r->rout) || !region_outside_ok(&r->rbuf)) *flags |= F_G;
    if (!r->ip && (!region_outside_ok(&r->rin) || memcmp(r->x, input, r->nin * 4))) *flags |= F_I;
    if (!region_outside_ok(&r->ra) || memcmp(r->ra.p, r->tA, r->nt * 4)) *flags |= F_T;
    if (!r->pairs && (!region_outside_ok(&r->rb) || memcmp(r->rb.p, r->tB, r->nt * 4))) *flags |= F_T;
    if (got != mode_bits[r->mx]) *flags |= F_F;
    if (value) for (i = 0; i < r->nout; i++) if (r->y[i] == 0.0f) r->y[i] = 0.0f;
    if (r->pairs && r->N == 4) for (i = 0; i < r->nout; i++) if (r->y[i] != r->y[i]) r->y[i] = fbits(0x7FC00000u);
    hash_u32(h, r->y, r->ip ? r->nbuf : r->nout);
    if (!r->pairs && !value) hash_u32(h, r->rbuf.p, (size_t) r->N + 2);
}

/* a random multiple of 1/8 in [-m/8, m/8] */
static float eighths(int m) { return (float) ((int) (sm_next() % (uint64_t) (2 * m + 1)) - m) / 8; }

/* tables of small multiples of 1/8 (dya): one for a pair loop, the two that the same t[k] mean for the generic C */
static void real_dyadic(struct real *r)
{
    size_t k, w, M = (size_t) r->N / 2;
    float one = r->sign < 0 ? 0.5f : 1.0f;
    for (k = 0; k <= M / 2; k++) {
        float t[2];
        t[0] = eighths(8); t[1] = eighths(8);
        if (!k) { t[0] = 0.0f; t[1] = r->sign < 0 ? -0.5f : 1.0f; }
        if (2 * k == M) { t[0] = -one; t[1] = 0.0f; }
        if (r->pairs) {
            for (w = 0; w < 2 && 2 * k < M; w++) r->tA[t_word(r, k, (int) w)] = t[w];
        } else {
            float im = r->sign < 0 ? t[1] : -t[1];
            r->tA[2 * k] = one + t[0]; r->tA[2 * k + 1] = im;
            r->tB[2 * k] = one - t[0]; r->tB[2 * k + 1] = -im;
            if (k) {
                r->tA[2 * (M - k)] = one + t[0]; r->tA[2 * (M - k) + 1] = -im;
                r->tB[2 * (M - k)] = one - t[0]; r->tB[2 * (M - k) + 1] = im;
            }
        }
    }
}

static void real_line(struct real *r, const char *pat, int npat, float *input)
{
    char head[96], tail[64];
    struct hash h;
    unsigned flags = 0;
    int k, value = !strcmp(pat, "dyadic");
    r->direct = r->all_split = 1;
    snprintf(head, sizeof head, "%s%s %d %+d f=%s o=%s %s", r->sp ? "sp" : "real", r->ip ? "_ip" : "", r->N, r->sign,
             mode_names[r->mx], real_place[r->pl], pat);
    snprintf(cur, sizeof cur, "%s", head); cur_len = strlen(cur);
    real_map(r);
    hash_init(&h, (r->ip ? r->nbuf : r->nout) + (size_t) r->N + 2);
    for (k = 0; k < npat; k++) {
        size_t i;
        if (npat == 1) {                    /* an input pattern: the words depend on N, sign and pattern only */
            int px;
            for (px = 0; px < NPAT; px++) if (!strcmp(pat, pat_names[px])) break;
            seed("real", (uint64_t) r->N, (uint64_t) (r->sign + 2), (uint64_t) px);
            for (i = 0; i < r->nin; i++) input[i] = gen(px);
        } else if (!strcmp(pat, "groups")) {
            static const int pr[6][2] = { {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3} };
            int t = k % 6, q = k / 6, g;
            seed("real-groups", (uint64_t) r->N, (uint64_t) (r->sign + 2), (uint64_t) k);
            for (i = 0; i < r->nin; i++) input[i] = uni();
            for (g = 0; g <= r->N / 4; g++) {
                size_t G[4], a, b;
                G[0] = (size_t) (2 * g); G[1] = G[0] + 1; G[2] = (size_t) (r->N - 2 * g); G[3] = G[2] + 1;
                a = G[pr[t][0]]; b = G[pr[t][1]];
                if (a >= r->nin || b >= r->nin || a == b) continue;
                input[a] = nan_tag(0x10000u + (uint32_t) a, q != 1, (int) (a & 1));
                input[b] = nan_tag(0x20000u + (uint32_t) b, q != 2, (int) (b & 1));
            }
        } else if (!strcmp(pat, "tables")) {
            int half = k & 1, xw = k >> 1 & 1, step = 1 + (k >> 2 & 1), tw = k >> 3 & 1, quiet = k < 16, j;
            seed("real-tables", (uint64_t) r->N, (uint64_t) (r->sign + 2), (uint64_t) k);
            for (i = 0; i < r->nin; i++) input[i] = uni();
            for (j = 0; 2 * (size_t) j < r->nin; j++)
                if (half ? j > r->N / 2 - r->np : j < r->np)
                    input[2 * j + xw] = nan_tag(0x40000u + (uint32_t) j, quiet, j & 1);
            memcpy(r->tA, r->A0, r->nt * 4);
            for (j = 0; j < r->np; j += step)
                r->tA[t_word(r, (size_t) j, tw)] = nan_tag(0x50000u + (uint32_t) j, quiet, ~j & 1);
        } else if (value) {
            seed("real-dyadic", (uint64_t) r->N, (uint64_t) (r->sign + 2), (uint64_t) k);
            real_dyadic(r);
            for (i = 0; i < r->nin; i++) input[i] = eighths(64);
        } else {                          /* allpairs: execution k is the k-th pair (a, b), a < b */
            size_t a = 0, b, kk = (size_t) k;
            for (a = 0; a < r->nin; a++) { size_t c = r->nin - a - 1; if (kk < c) break; kk -= c; }
            b = a + 1 + kk;
            seed("real-allpairs", (uint64_t) r->N, (uint64_t) (r->sign + 2), 0);
            for (i = 0; i < r->nin; i++) input[i] = uni();
            input[a] = nan_tag(0x30000u + (uint32_t) a, 1, 0);
            input[b] = nan_tag(0x38000u + (uint32_t) b, 1, 1);
        }
        real_exec(r, input, value, &h, &flags);
    }
    real_unmap(r);
    if (r->direct) direct_lines[r->N]++;
    if (r->all_split) split_lines[r->N]++;
    snprintf(tail, sizeof tail, "nz=%zu nan=%zu", h.nz, h.nn);
    print_line(head, &h, tail, flags);
}

/* the shifts of a real_ov line: all up to N = 64, else the powers of two, their neighbours and those next to N */
static int shift_used(size_t N, size_t sh)
{
    return N <= 64 || !(sh & (sh - 1)) || !(sh & (sh + 1)) || !((sh - 1) & (sh - 2)) || sh + 4 >= N;
}

/* the output 1 ... N + 2 floats after (up) or before the input, in one buffer: one line, one execution a shift */
static void real_shift(struct real *r, int up, float *input)
{
    size_t N = (size_t) r->N, i, sh;
    struct hash h;
    unsigned flags = 0;
    char head[96], tail[64];
    snprintf(head, sizeof head, "%s_ov %d %+d f=%s o=%s uni", r->sp ? "sp" : "real", r->N, r->sign, mode_names[r->mx],
             up ? "up" : "down");
    snprintf(cur, sizeof cur, "%s", head); cur_len = strlen(cur);
    r->ip = 0; r->pl = 0;
    real_map(r);
    region_unmap(&r->rout);
    region_map(&r->rout, (2 * N + 4) * 4, 0, 4);
    seed("real-shift", N, (uint64_t) (r->sign + 2), 0);
    for (i = 0; i < r->nin; i++) input[i] = uni();
    hash_init(&h, N);
    for (sh = 1; sh <= N + 2; sh++) {
        float *b = (float *) (void *) r->rout.p;
        if (!shift_used(N, sh)) continue;
        region_fill(&r->rout);
        r->x = up ? b : b + sh;
        r->y = up ? b + sh : b;
        memcpy(r->x, input, r->nin * 4);
        memcpy(r->ra.p, r->tA, r->nt * 4);
        if (!r->pairs) memcpy(r->rb.p, r->tB, r->nt * 4);
        stub_overlap = stub_foreign = 0;
        fpcr_put(mode_bits[r->mx]);
        ffts_execute(r->p, r->x, r->y);
        fpcr_put(0);
        if (stub_overlap) flags |= F_A;
        if (stub_foreign) flags |= F_S;
        if (!region_outside_ok(&r->rout) || !region_outside_ok(&r->rbuf)) flags |= F_G;
        hash_u32(&h, r->y, r->nout);
    }
    real_unmap(r);
    snprintf(tail, sizeof tail, "nz=%zu nan=%zu", h.nz, h.nn);
    print_line(head, &h, tail, flags);
}

/* part: the pattern of the part tab or dya, NULL for the part real; even: the even sizes that are no power of two */
static void real_all(int mx, const char *part, int even)
{
    static const int pow2[] = { 4, 8, 16, 32, 64, 128, 256, 512, 1024, MAXN }, large[] = { 96, 254, 258, 480, 502, 1000, 2046 };
    int Ns[64];
    size_t a, count = 0;
    int s;
    if (even) {
        for (s = 6; s <= 70; s += 2) if (s & (s - 1)) Ns[count++] = s;
        for (a = 0; a < sizeof large / sizeof large[0]; a++) Ns[count++] = large[a];
    } else for (a = 0; a < sizeof pow2 / sizeof pow2[0]; a++) Ns[count++] = pow2[a];
    for (a = 0; a < count; a++) for (s = -1; s <= 1; s += 2) {
        struct real r;
        ffts_plan_t *inner;
        transform_func_t inner_transform;
        void *buf0;
        float *input;
        int px;
        memset(&r, 0, sizeof r);
        r.N = Ns[a]; r.sign = s; r.mx = mx;
        r.nin = s < 0 ? (size_t) r.N : (size_t) r.N + 2;
        r.nout = s < 0 ? (size_t) r.N + 2 : (size_t) r.N;
        r.nbuf = (size_t) r.N + 2;
        fpcr_put(mode_bits[mx]);
        r.p = ffts_init_1d_real((size_t) r.N, s);
        fpcr_put(0);
        if (!r.p) {
            char head[64];
            struct hash h;
            hash_init(&h, 0);
            snprintf(head, sizeof head, "real %d %+d f=%s o=* *", r.N, s, mode_names[mx]);
            print_line(head, &h, "nz=0 nan=0", F_P);
            continue;
        }
        inner = r.p->plans[0]; inner_transform = inner->transform; buf0 = r.p->buf;
        r.A0 = r.p->A; r.B0 = r.p->B;
        r.pairs = !r.B0;
        r.np = (r.N / 2 + 1) / 2;
        r.nt = (size_t) (r.pairs ? 2 * r.np : even ? r.N + 2 : r.N);
        /* the second word is im t[0] = -1/2 or 1, or, where the table is split, re t[1] = -sin(2 pi/N) or half of it */
        r.split = r.pairs && r.A0[1] != (s < 0 ? -0.5f : 1.0f) ? (size_t) r.np & ~(size_t) 7 : 0;
        stub_floats = (size_t) r.N;
        input = malloc(r.nbuf * 4);
        r.tA = malloc(r.nt * 4); r.tB = malloc(r.nt * 4);
        if (!input || !r.tA || !r.tB) oom();
        /* the inner transform replaced by a copy, then by the one with a split form. The powers of two N >= 256 have that
         * one already: it stays, so that the plan of the library decides */
        for (r.sp = 0; r.sp <= (s < 0 && r.N % 32 == 0); r.sp++) {
            inner->transform = !r.sp ? stub_copy : r.N >= 256 && !(r.N & (r.N - 1)) ? inner_transform : __wrap_ffts_static_transform_f_32f;
            if (part) real_line(&r, part, 32, input);
            else for (r.pl = 0; r.pl < NPLACE; r.pl++) for (r.ip = 0; r.ip <= 1; r.ip++) {
                for (px = 0; px < NPAT; px++) real_line(&r, pat_names[px], 1, input);
                real_line(&r, "groups", 18, input);
                if (r.N <= (even ? 34 : 64) && !r.ip) real_line(&r, "allpairs", (int) (r.nin * (r.nin - 1) / 2), input);
            }
            if (!part) { real_shift(&r, 1, input); real_shift(&r, 0, input); }
        }
        fflush(stdout);
        free(input); free(r.tA); free(r.tB);
        inner->transform = inner_transform; r.p->buf = buf0;
        ffts_free(r.p);
    }
}

/* ============================================================================================== tr and trs */
#if defined(__aarch64__)
/* weak: a null pointer with a library that does not have it */
void ffts_transpose_a64(const uint64_t *in, size_t in_stride, uint64_t *out, size_t out_stride, int w, int h)
    __attribute__((weak));
#define HAVE_STRIDES (ffts_transpose_a64 != NULL)
#else
#define ffts_transpose_a64(in, in_stride, out, out_stride, w, h) ((void) 0)
#define HAVE_STRIDES 0
#endif
static const char *const tr_place[NPLACE] = { "0/0", "4/4", "8/12", "e" };
static uint64_t tr_tag(size_t j, size_t i) { return 0x5A00000000000000ull | (uint64_t) j << 24 | (uint64_t) i; }
static uint64_t ld64(const unsigned char *p, size_t k) { uint64_t v; memcpy(&v, p + 8 * k, 8); return v; }

/* gap: the words between the rows of the input and of the output of ffts_transpose_a64, or NULL for ffts_transpose */
static void tr_line(int w, int h, const int *gap, int pl, int mx)
{
    static const size_t oin[3] = { 0, 4, 8 }, oout[3] = { 0, 4, 12 };
    const size_t is = (size_t) (w + (gap ? gap[0] : 0)), os = (size_t) (h + (gap ? gap[1] : 0));
    const size_t nin = ((size_t) h - 1) * is + (size_t) w, nout = ((size_t) w - 1) * os + (size_t) h;
    size_t i, j, bad = 0;
    struct region rin, rout;
    struct hash hh;
    unsigned flags = 0;
    uint64_t got;
    char head[96], tail[32], words[32] = "words";
    int end = pl == 3;
    if (gap) snprintf(words, sizeof words, "in+%d,out+%d", gap[0], gap[1]);
    snprintf(head, sizeof head, "%s %dx%d +0 f=%s o=%s %s", gap ? "trs" : "tr", w, h, mode_names[mx], tr_place[pl], words);
    snprintf(cur, sizeof cur, "%s", head); cur_len = strlen(cur);
    region_map(&rin, nin * 8, end, end ? 0 : oin[pl]);
    region_map(&rout, nout * 8, end, end ? 0 : oout[pl]);
    for (i = 0; i < nin; i++) {
        uint64_t v = tr_tag(i / is, i % is);
        memcpy(rin.p + 8 * i, &v, 8);
    }
    fpcr_put(mode_bits[mx]);
    if (gap) ffts_transpose_a64((uint64_t *) (void *) rin.p, is, (uint64_t *) (void *) rout.p, os, w, h);
    else ffts_transpose((uint64_t *) (void *) rin.p, (uint64_t *) (void *) rout.p, w, h);
    got = fpcr_get();
    fpcr_put(0);
    for (i = 0; i < (size_t) w; i++) {
        for (j = 0; j < (size_t) h; j++) if (ld64(rout.p, i * os + j) != tr_tag(j, i)) bad++;
        if (i + 1 < (size_t) w && !filled(rout.p + 8 * (i * os + (size_t) h), rout.p + 8 * (i + 1) * os)) flags |= F_G;
    }
    if (bad) flags |= F_W;
    if (!region_outside_ok(&rout)) flags |= F_G;
    if (!region_outside_ok(&rin)) flags |= F_I;
    for (i = 0; i < nin; i++) if (ld64(rin.p, i) != tr_tag(i / is, i % is)) { flags |= F_I; break; }
    if (got != mode_bits[mx]) flags |= F_F;
    hash_init(&hh, 2 * nout);
    hash_u32(&hh, rout.p, 2 * nout);
    region_unmap(&rin); region_unmap(&rout);
    snprintf(tail, sizeof tail, "bad=%zu", bad);
    print_line(head, &hh, tail, flags);
}

static void tr_all(int mx, const int *gap)
{
    static const int big[][2] = { {65, 128}, {128, 65}, {129, 64}, {33, 256}, {513, 9}, {9, 513}, {7, 300}, {300, 7},
                                  {1024, 16}, {16, 1024}, {257, 33}, {128, 128}, {17, 17}, {1, 1000}, {1000, 1} };
    int w, h, pl;
    size_t a;
    for (pl = 0; pl < NPLACE; pl++) {
        for (w = 1; w <= 40; w++) for (h = 1; h <= 40; h++) tr_line(w, h, gap, pl, mx);
        for (a = 0; a < sizeof big / sizeof big[0]; a++) tr_line(big[a][0], big[a][1], gap, pl, mx);
        fflush(stdout);
    }
}

static void trs_all(int mx)
{
    static const int gap[3][2] = { {0, 9}, {9, 0}, {1, 8} };
    int g;
    for (g = 0; g < 3; g++) tr_all(mx, gap[g]);
}

static int usage(void)
{
    fprintf(stderr, "usage: ab_loops [-e] [-f 0|fzdn|rm]... [real] [tab] [dya] [tr] [trs]\n");
    return 2;
}

int main(int argc, char **argv)
{
    int a, m, even = 0, nmodes = 0, mode_list[8], want_real = 0, want_tab = 0, want_dya = 0, want_tr = 0, want_trs = 0;
    long nd = 0, ns = 0;
    struct sigaction sa;
    for (a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-f")) {
            if (a + 1 >= argc) return usage();
            for (m = 0; m < 3; m++) if (!strcmp(argv[a + 1], mode_names[m])) break;
            if (m == 3 || nmodes == 8) return usage();
            mode_list[nmodes++] = m;
            a++;
        } else if (!strcmp(argv[a], "-e")) even = 1;
        else if (!strcmp(argv[a], "real")) want_real = 1;
        else if (!strcmp(argv[a], "tab")) want_tab = 1;
        else if (!strcmp(argv[a], "dya")) want_dya = 1;
        else if (!strcmp(argv[a], "tr")) want_tr = 1;
        else if (!strcmp(argv[a], "trs")) want_trs = 1;
        else return usage();
    }
    if (!nmodes) { nmodes = 3; mode_list[0] = 0; mode_list[1] = 1; mode_list[2] = 2; }
    if (!want_real && !want_tab && !want_dya && !want_tr && !want_trs) want_real = want_tab = want_dya = want_tr = want_trs = 1;
    PG = (size_t) sysconf(_SC_PAGESIZE);
    memset(fill_page, FILL, sizeof fill_page);
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_fault;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    fpcr_put(0);
    for (m = 0; m < nmodes; m++) {
        if (want_real) real_all(mode_list[m], NULL, even);
        if (want_tab) real_all(mode_list[m], "tables", even);
        if (want_dya) real_all(mode_list[m], "dyadic", even);
        if (want_tr) tr_all(mode_list[m], NULL);
        if (want_trs && HAVE_STRIDES) trs_all(mode_list[m]);
    }
    if (want_real || want_tab || want_dya) {
        for (a = 0; a <= MAXN; a++) { nd += direct_lines[a]; ns += split_lines[a]; }
        fprintf(stderr, "PATH %ld", nd);
        for (a = 0; a <= MAXN; a++) if (direct_lines[a]) fprintf(stderr, " %d", a);
        fprintf(stderr, "\nSPLIT %ld", ns);
        for (a = 0; a <= MAXN; a++) if (split_lines[a]) fprintf(stderr, " %d", a);
        fprintf(stderr, "\n");
    }
    printf("END ab_loops lines=%ld flagged=%ld\n", nlines, nflagged);
    return 0;
}
