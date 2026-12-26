/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* ab_hash.c -- the corpus of the gate's A/B identity stage (stage AB), through the FFTS public API; AArch64 only.
 *
 * The stage links this program against two builds of the library, base (a release tag) and cand (the work tree), runs
 * both with the same arguments and compares the two outputs byte for byte: they must be identical. It is a harness of
 * its own: new kinds or patterns in e2e/ffts_hash.c would change the pinned reference hash files of the gate.
 *
 * Standalone build, with any AArch64 C compiler (glibc or bionic), and the same comparison:
 *     cc -O2 -ffp-contract=off -I<ffts>/include ab_hash.c <libffts.a> -lm -o ab_hash
 *     ./ab_hash > base.txt   (linked against base)   ./ab_hash > cand.txt   (against cand)   cmp base.txt cand.txt
 *
 * For every (FPCR mode, kind, shape, sign) it creates one plan under that mode and executes it once per buffer offset
 * and input pattern (a sweep kind: many times, see below), and prints one line per buffer offset and pattern:
 *     <kind> <shape> <sign> f=<mode> o=<offset> <pattern> <hash> nz=<-0 words> nan=<NaN words> chk=<flags>
 * hash: 128 bits (32 hex digits) of the raw bit patterns of every output word, so zero signs and NaN payloads count.
 * Each of its two 64-bit lanes takes one word per step through a bijection of the lane's state, so two outputs that
 * differ in one word always hash differently; other differences collide with a probability of about 2^-128.
 * chk flags: P plan NULL, G a guard word before or after the output changed, I the input changed (out of place),
 * F the FPCR differs after an execution from the mode the harness set; "-" none. The stage's verdict is the comparison
 * of the two outputs, not these flags (the end-to-end stage S6 gates them).
 *
 * Options (before the kinds):
 *   -f 0|fzdn|rm  the FPCR modes, in the order given (default 0, fzdn, rm): 0 = IEEE (FZ = DN = 0, round to nearest),
 *                 fzdn = flush-to-zero and default NaN, rm = RMode round towards minus infinity. The harness sets the
 *                 mode before ffts_init_* and before each ffts_execute and puts FPCR = 0 back after them; the inputs
 *                 are generated under FPCR = 0. The library never sets the FPCR.
 *   -o <bytes>    the buffer offsets, in the order given (default 16, 4): in and out start that many bytes after a
 *                 64-byte boundary, a multiple of 4 from 0 to 60. 16 is 16-byte (and not 32-byte) aligned, 4 only
 *                 4-byte aligned.
 *   -m <points>   only the shapes with at most that many points (default: every shape)
 *   -l <points>   the shapes with at least that many points run only the patterns p0, p2, p5, s1, n0 and n1 under
 *                 FPCR = 0, and p0, p5 and s1 under fzdn and rm (default 65536; 0: every pattern at every size). This
 *                 keeps the corpus short under qemu, which emulates the fzdn and rm modes without the host's FPU.
 * Kinds (default: every kind; the shapes of the out-of-place kinds are those of e2e/ffts_hash.c):
 *   c1d        complex 1-D, N = 2^1 ... 2^20         bluestein  complex 1-D, 20 sizes 7 ... 10007
 *   c2d        complex 2-D, 14 shapes                c3d        complex 3-D, 4 shapes
 *   r1d        real 1-D, N = 2^3 ... 2^20            r2d        real 2-D, 6 shapes
 *   c1d_small_ip, bluestein_ip, r1d_ip, c2d_ip
 *              in place (ffts_execute(p, buf, buf)): c1d for N = 2 ... 16, and the shapes of bluestein, r1d and c2d,
 *              with the inputs of the out-of-place kind. The real buffer holds max(in, out) floats.
 *   c1d_pairs  complex 1-D, N = 2^5 ... 2^9, and r1d_pairs, real 1-D, N = 2^6 ... 2^8: the NaN-pair sweeps (below),
 *              under FPCR = 0 only: every output word of a sweep is a NaN, so fzdn would make them all the default NaN,
 *              and rm propagates NaNs as FPCR = 0 does
 * Not in the corpus: in place for pow2 N >= 32 (unsupported: a leaf pass reads input it has already overwritten),
 * real transforms of rank 3 or more (they write past the output buffer), and the kinds of e2e/ffts_hash.c for sizes that
 * base computes with another method or not at all: mixed..., r1d_even... and r2d_even.
 *
 * Input patterns of the ordinary kinds: the seven patterns and the seven special-value patterns of e2e/ffts_hash.c,
 * and two NaN-payload patterns:
 *   p0 uniform [-1,1)   p1 narrow exponents +-[1,2)   p2 exact small {+-0, +-0.5, +-1, +-1.5, +-2} (exact
 *   cancellations, signed zeros)   p3 sparse: 95 % +-0 (random sign), 5 % uniform   p4 impulse: +0 background, one
 *   random element = 1   p5 impulse at 0 on a -0 background, element = (1, -1)   p6 wide: +-2^[-20,20]
 *   s0 uniform x 2^-120 (near and below the smallest normal)   s1 random subnormals   s2 a quiet NaN with a payload in
 *   a uniform background   s3 a signalling NaN likewise   s4 two quiet NaNs with different payloads   s5 +Inf and -Inf
 *   s6 uniform x 2^126 (overflow to Inf, then NaN)
 *   n0 every word a NaN with its own payload, sign and quiet bit   n1 uniform, 1 word in 16 a NaN like those of n0
 * The inputs depend on the kind (an in-place kind takes those of its out-of-place kind), shape, sign, pattern, buffer
 * offset and mode.
 *
 * The NaN-pair sweeps. Under FPCR.DN = 0 an operation on two NaNs returns one of them, chosen by operand position, so
 * an operand swap changes the result only where both operands are NaNs with different payloads and the result is not
 * masked by another NaN further on. A sweep line covers one plan executed on every input that has exactly two NaN
 * elements on a uniform background: for every bit b of the element index (the complex index of complex input, the
 * float index of real input) and every element i whose bit b is 0, NaNs at i and at i + 2^b, quiet, with four
 * different payloads (the real and imaginary words of the two complex elements). The two elements first meet in the
 * operations of one butterfly level and nothing else is a NaN, so an operand swap in such an operation (one that adds
 * data of the two inputs, or the real and imaginary parts of one) shows unless a later operation masks it. The pattern
 * field of a sweep line is "pairs"; its hash covers the outputs of all executions in order, nz and nan their totals.
 *
 * Exit status: 0 the corpus ran (whatever the flags), 2 usage or out of memory. The last line is
 *     END ab_hash lines=<lines printed> flagged=<lines with a chk flag>
 */
#if !defined(__aarch64__)
#error "ab_hash.c sets the AArch64 FPCR: build it for AArch64"
#endif
#include <ffts.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NPAT 16
#define GUARD_FLOATS 64                     /* 256 bytes of guard before and after the output */
#define GUARD_WORD 0xA5C3E1F7u

static const char *const pat_names[NPAT] = { "p0", "p1", "p2", "p3", "p4", "p5", "p6",
                                             "s0", "s1", "s2", "s3", "s4", "s5", "s6", "n0", "n1" };
/* the patterns of the shapes with at least large_points points: p0 p2 p5 s1 n0 n1 under FPCR = 0, p0 p5 s1 under the
 * other modes */
#define LARGE_PATS0 ((1u << 0) | (1u << 2) | (1u << 5) | (1u << 8) | (1u << 14) | (1u << 15))
#define LARGE_PATS ((1u << 0) | (1u << 5) | (1u << 8))
#define SWEEP_KEY 0x80                      /* the pattern value of a sweep in the input key */

/* ---------------- FPCR ---------------- */
#define FPCR_RM (1ull << 23)                /* RMode = 0b10, round towards minus infinity */
#define FPCR_FZ (1ull << 24)
#define FPCR_DN (1ull << 25)
static const char *const mode_names[3] = { "0", "fzdn", "rm" };
static const uint64_t mode_bits[3] = { 0, FPCR_FZ | FPCR_DN, FPCR_RM };
static uint64_t fpcr_get(void) { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v) : : "memory"); return v; }
static void fpcr_put(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v) : "memory"); }

/* ---------------- inputs ---------------- */
static uint64_t sm_state;
static uint64_t sm_next(void)
{
    uint64_t z = (sm_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static uint64_t key_hash(const char *s, uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = 0x243F6A8885A308D3ull;
    while (*s) h = (h ^ (unsigned char) *s++) * 0x100000001B3ull;
    h = (h ^ a) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    h = (h ^ b) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    h = (h ^ c) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    h = (h ^ d) * 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    return h;
}
static float fbits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t ubits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float uni(void) { return (float) ((int64_t) (sm_next() >> 40) - (1 << 23)) / (float) (1 << 23); } /* [-1,1) exact */
/* a NaN from 64 random bits: sign, quiet bit and a non-zero payload */
static float nan_word(uint64_t r)
{
    uint32_t pl = (uint32_t) (r & 0x3FFFFFu) | (uint32_t) ((r >> 62) & 1) << 22;
    if (!(pl & 0x3FFFFFu)) pl |= 1;
    return fbits((uint32_t) (r >> 63) << 31 | 0x7F800000u | pl);
}

/* pattern pat at input position i; pos and pos2 are two positions drawn from the input key */
static float gen(int pat, size_t i, size_t pos, size_t pos2)
{
    uint64_t r;
    switch (pat) {
    case 0: return uni();
    case 1: r = sm_next(); return fbits((uint32_t) ((r >> 63) << 31) | (127u << 23) | (uint32_t) (r & 0x7FFFFF));
    case 2: { static const float v[5] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f }; r = sm_next();
              float x = v[(r >> 8) % 5]; return (r & 1) ? -x : x; }
    case 3: r = sm_next(); if ((r >> 32) % 100 < 95) return (r & 1) ? -0.0f : 0.0f; return uni();
    case 4: return i == pos ? 1.0f : 0.0f;
    case 5: if (i == 0) return 1.0f; if (i == 1) return -1.0f; return -0.0f;
    case 6: { r = sm_next(); int e = (int) ((r >> 32) % 41) - 20;
              return fbits((uint32_t) ((r >> 63) << 31) | (uint32_t) (127 + e) << 23 | (uint32_t) (r & 0x7FFFFF)); }
    case 7: return uni() * 0x1p-120f;
    case 8: r = sm_next(); return fbits((uint32_t) ((r >> 63) << 31) | (uint32_t) (r & 0x7FFFFF));
    case 9: { float x = uni(); return i == pos ? fbits(0x7FC12345u) : x; }
    case 10: { float x = uni(); return i == pos ? fbits(0x7F812345u) : x; }
    case 11: { float x = uni(); return i == pos ? fbits(0x7FC11111u) : i == pos2 ? fbits(0xFFC22222u) : x; }
    case 12: { float x = uni(); return i == pos ? fbits(0x7F800000u) : i == pos2 ? fbits(0xFF800000u) : x; }
    case 13: return uni() * 0x1p126f;
    case 14: return nan_word(sm_next());
    case 15: r = sm_next(); if (((r >> 32) & 15) == 0) return nan_word(sm_next()); return uni();
    }
    return 0.0f;
}

/* ---------------- output hash ---------------- */
/* two 64-bit lanes; per word, each lane state x becomes g(x ^ word) with g a bijection (an odd multiplier, then an
 * xorshift); the final mix (fmix64) is a bijection too */
struct hash { uint64_t a, b; size_t nz, nn; };
static void hash_init(struct hash *h, size_t n)
{
    h->a = 0x6A09E667F3BCC909ull ^ n; h->b = 0xBB67AE8584CAA73Bull ^ (n << 1); h->nz = h->nn = 0;
}
static void hash_words(struct hash *h, const float *o, size_t n)
{
    uint64_t a = h->a, b = h->b;
    size_t i;
    for (i = 0; i < n; i++) {
        uint32_t u = ubits(o[i]);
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

/* ---------------- kinds ---------------- */
enum { SH_C1D, SH_C1D_SMALL, SH_BLUE, SH_C2D, SH_C3D, SH_R1D, SH_R2D, SH_C1D_PAIRS, SH_R1D_PAIRS };
struct kind { const char *name, *seed; int shapes, real, inplace, sweep; };
#define NKINDS 12
static const struct kind kinds[NKINDS] = {
    { "c1d", "c1d", SH_C1D, 0, 0, 0 },                 { "bluestein", "bluestein", SH_BLUE, 0, 0, 0 },
    { "c2d", "c2d", SH_C2D, 0, 0, 0 },                 { "c3d", "c3d", SH_C3D, 0, 0, 0 },
    { "r1d", "r1d", SH_R1D, 1, 0, 0 },                 { "r2d", "r2d", SH_R2D, 1, 0, 0 },
    { "c1d_small_ip", "c1d", SH_C1D_SMALL, 0, 1, 0 },  { "bluestein_ip", "bluestein", SH_BLUE, 0, 1, 0 },
    { "r1d_ip", "r1d", SH_R1D, 1, 1, 0 },              { "c2d_ip", "c2d", SH_C2D, 0, 1, 0 },
    { "c1d_pairs", "c1d_pairs", SH_C1D_PAIRS, 0, 0, 1 }, { "r1d_pairs", "r1d_pairs", SH_R1D_PAIRS, 1, 0, 1 },
};

static int nmodes = 0, mode_list[8], noffs = 0;
static size_t off_list[16], max_points = 0, large_points = 65536;
static long nlines = 0, nflagged = 0;

static void *amalloc(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) p = NULL;
    if (!p) { fprintf(stderr, "ab_hash: out of memory\n"); exit(2); }
    return p;
}

static ffts_plan_t *plan(int real, int rank, size_t *Ns, int sign)
{
    if (!real) return rank == 1 ? ffts_init_1d(Ns[0], sign) : rank == 2 ? ffts_init_2d(Ns[0], Ns[1], sign)
                                : ffts_init_nd(rank, Ns, sign);
    return rank == 1 ? ffts_init_1d_real(Ns[0], sign) : ffts_init_2d_real(Ns[0], Ns[1], sign);
}

/* the buffers and sizes of one shape */
struct run {
    const struct kind *k;
    ffts_plan_t *p;
    int sign, mx;
    size_t total, nin, nout, nbuf, rows, half_last, lead, gend;
    float *ibase, *in, *in_copy, *obase, *out;
};

/* one execution of the plan on r->in (copied to the output buffer first in place): the output hashed into h, the
 * flags of the checks added to *flags (a bit mask: 1 G, 2 I, 4 F) */
static void execute(struct run *r, struct hash *h, unsigned *flags)
{
    size_t i;
    uint64_t got;
    memcpy(r->in_copy, r->in, r->nin * 4);
    for (i = 0; i < r->lead + r->gend + GUARD_FLOATS; i++) r->obase[i] = fbits(GUARD_WORD);
    if (r->k->inplace) memcpy(r->out, r->in, r->nin * 4);
    fpcr_put(mode_bits[r->mx]);
    if (r->k->inplace) ffts_execute(r->p, r->out, r->out);
    else ffts_execute(r->p, r->in, r->out);
    got = fpcr_get();
    fpcr_put(0);
    for (i = 0; i < r->lead; i++) if (ubits(r->obase[i]) != GUARD_WORD) *flags |= 1;
    for (i = r->gend; i < r->gend + GUARD_FLOATS; i++) if (ubits(r->out[i]) != GUARD_WORD) *flags |= 1;
    if (!r->k->inplace && memcmp(r->in, r->in_copy, r->nin * 4)) *flags |= 2;
    if (got != mode_bits[r->mx]) *flags |= 4;
    hash_words(h, r->out, r->nout);
}

static void print_line(const struct run *r, const char *shape, size_t off, const char *pat, const struct hash *h,
                       unsigned flags)
{
    char chk[8];
    int cl = 0;
    if (flags & 1) chk[cl++] = 'G';
    if (flags & 2) chk[cl++] = 'I';
    if (flags & 4) chk[cl++] = 'F';
    if (cl) nflagged++; else chk[cl++] = '-';
    chk[cl] = 0;
    nlines++;
    printf("%s %s %+d f=%s o=%zu %s %016llx%016llx nz=%zu nan=%zu chk=%s\n", r->k->name, shape, r->sign,
           mode_names[r->mx], off, pat, (unsigned long long) fmix64(h->a), (unsigned long long) fmix64(h->b), h->nz,
           h->nn, chk);
}

/* the input key of one shape, pattern, buffer offset and mode */
static void seed(const struct run *r, const size_t *Ns, unsigned pat, size_t off)
{
    sm_state = key_hash(r->k->seed, r->total, (uint64_t) (r->sign + 2), (uint64_t) pat | (uint64_t) off << 8 |
                        (uint64_t) r->mx << 16, Ns[0]);
}

/* complex-to-real input: the imaginary parts of DC and Nyquist in every row are zero */
static void c2r_zero(const struct run *r)
{
    size_t i;
    if (!r->k->real || r->sign < 0) return;
    for (i = 0; i < r->rows; i++) {
        r->in[2 * (i * r->half_last) + 1] = 0.0f;
        r->in[2 * (i * r->half_last + r->half_last - 1) + 1] = 0.0f;
    }
}

static void run_patterns(struct run *r, const char *shape, const size_t *Ns, size_t off)
{
    int pat;
    size_t i;
    for (pat = 0; pat < NPAT; pat++) {
        struct hash h;
        unsigned flags = 0;
        size_t pos, pos2;
        if (large_points && r->total >= large_points && !((r->mx ? LARGE_PATS : LARGE_PATS0) & (1u << pat))) continue;
        seed(r, Ns, (unsigned) pat, off);
        pos = (size_t) (sm_next() % r->nin);
        pos2 = (size_t) (sm_next() % r->nin);
        if (pos2 == pos) pos2 = (pos + 1) % r->nin;
        for (i = 0; i < r->nin; i++) r->in[i] = gen(pat, i, pos, pos2);
        c2r_zero(r);
        hash_init(&h, r->nout);
        execute(r, &h, &flags);
        print_line(r, shape, off, pat_names[pat], &h, flags);
    }
}

static void run_sweep(struct run *r, const char *shape, const size_t *Ns, size_t off)
{
    int cplx = !(r->k->real && r->sign < 0);
    size_t nel = cplx ? r->nin / 2 : r->nin, b, i, j, w = cplx ? 2 : 1;
    float *bg = amalloc(r->nin * 4);
    uint32_t nan[4];
    struct hash h;
    unsigned flags = 0;
    seed(r, Ns, SWEEP_KEY, off);
    for (i = 0; i < r->nin; i++) bg[i] = uni();
    for (j = 0; j < 4; j++) {                     /* quiet NaNs, four different payloads */
        size_t q;
        nan[j] = ubits(nan_word(sm_next())) | 0x00400000u;
        for (q = 0; q < j; q++) if ((nan[q] & 0x003FFFFFu) == (nan[j] & 0x003FFFFFu)) { nan[j] ^= 1; q = (size_t) -1; }
    }
    hash_init(&h, r->nout);
    for (b = 0; ((size_t) 1 << b) < nel; b++) {
        for (i = 0; i < nel; i++) {
            size_t i2 = i | (size_t) 1 << b;
            if (i2 == i || i2 >= nel) continue;
            memcpy(r->in, bg, r->nin * 4);
            c2r_zero(r);
            for (j = 0; j < w; j++) { r->in[w * i + j] = fbits(nan[j]); r->in[w * i2 + j] = fbits(nan[2 + j]); }
            execute(r, &h, &flags);
        }
    }
    print_line(r, shape, off, "pairs", &h, flags);
    free(bg);
}

static void run_shape(int kx, int rank, size_t *Ns, int sign, int mx)
{
    struct run r;
    size_t d, oi;
    char shape[64];
    int sl = 0;
    memset(&r, 0, sizeof r);
    r.k = &kinds[kx]; r.sign = sign; r.mx = mx; r.total = 1;
    for (d = 0; d < (size_t) rank; d++) {
        r.total *= Ns[d];
        sl += snprintf(shape + sl, sizeof shape - (size_t) sl, d ? "x%zu" : "%zu", Ns[d]);
    }
    if (max_points && r.total > max_points) return;
    r.half_last = Ns[rank - 1] / 2 + 1;
    r.rows = r.total / Ns[rank - 1];
    if (!r.k->real) r.nin = r.nout = 2 * r.total;
    else if (sign < 0) { r.nin = r.total; r.nout = 2 * r.rows * r.half_last; }
    else { r.nin = 2 * r.rows * r.half_last; r.nout = r.total; }
    r.nbuf = r.nin > r.nout ? r.nin : r.nout;
    r.gend = r.k->inplace ? r.nbuf : r.nout;      /* in place, the buffer ends at max(in, out) */
    r.ibase = amalloc(r.nin * 4 + 64);
    r.in_copy = amalloc(r.nin * 4);
    r.obase = amalloc((r.nbuf + 2 * GUARD_FLOATS) * 4 + 64);

    fpcr_put(mode_bits[mx]);
    r.p = plan(r.k->real, rank, Ns, sign);
    fpcr_put(0);
    for (oi = 0; oi < (size_t) noffs; oi++) {
        size_t off = off_list[oi];
        r.in = (float *) ((char *) r.ibase + off);
        r.lead = GUARD_FLOATS + off / 4;
        r.out = r.obase + r.lead;
        if (!r.p) {
            nlines++; nflagged++;
            printf("%s %s %+d f=%s o=%zu * plan-NULL nz=0 nan=0 chk=P\n", r.k->name, shape, sign, mode_names[mx], off);
        } else if (r.k->sweep) run_sweep(&r, shape, Ns, off);
        else run_patterns(&r, shape, Ns, off);
    }
    fflush(stdout);
    if (r.p) ffts_free(r.p);
    free(r.ibase); free(r.in_copy); free(r.obase);
}

static int usage(void)
{
    int k;
    fprintf(stderr, "usage: ab_hash [-f 0|fzdn|rm]... [-o <bytes>]... [-m <points>] [-l <points>] [kind ...]\nkinds:");
    for (k = 0; k < NKINDS; k++) fprintf(stderr, " %s", kinds[k].name);
    fprintf(stderr, "\n");
    return 2;
}

static int parse_size(const char *s, long lo, long hi, long *v)
{
    char *end;
    *v = strtol(s, &end, 10);
    return !*s || *end || *v < lo || *v > hi;
}

int main(int argc, char **argv)
{
    /* sizes of Bluestein's algorithm: the base takes it for 2^a * 3^b * 5^c too, which have another one now */
    static const size_t bs[] = { 7, 11, 13, 14, 21, 22, 28, 31, 42, 98, 127, 129, 245, 490, 770, 1023, 1025, 3762, 4097, 10007 };
    static const size_t d2[][2] = { {8,8}, {8,32}, {32,8}, {16,64}, {64,16}, {64,64}, {128,32}, {32,256}, {256,256},
                                    {512,64}, {16,1024}, {56,16}, {16,56}, {88,56} };
    static const size_t d3[][3] = { {8,8,8}, {8,16,32}, {32,16,8}, {16,16,64} };
    static const size_t r2[][2] = { {8,8}, {16,32}, {32,16}, {64,64}, {8,256}, {256,64} };
    int a, i, k, m, s, want[NKINDS], any = 0;
    long v;
    size_t Ns[3];
    for (a = 1; a < argc && argv[a][0] == '-'; a++) {
        if (a + 1 >= argc) return usage();
        if (!strcmp(argv[a], "-f")) {
            for (m = 0; m < 3; m++) if (!strcmp(argv[a + 1], mode_names[m])) break;
            if (m == 3 || nmodes == 8) return usage();
            mode_list[nmodes++] = m;
        } else if (!strcmp(argv[a], "-o")) {
            if (parse_size(argv[a + 1], 0, 60, &v) || v % 4 || noffs == 16) return usage();
            off_list[noffs++] = (size_t) v;
        } else if (!strcmp(argv[a], "-m")) {
            if (parse_size(argv[a + 1], 1, 1L << 30, &v)) return usage();
            max_points = (size_t) v;
        } else if (!strcmp(argv[a], "-l")) {
            if (parse_size(argv[a + 1], 0, 1L << 30, &v)) return usage();
            large_points = (size_t) v;
        } else return usage();
        a++;
    }
    if (!nmodes) { nmodes = 3; mode_list[0] = 0; mode_list[1] = 1; mode_list[2] = 2; }
    if (!noffs) { noffs = 2; off_list[0] = 16; off_list[1] = 4; }
    for (k = 0; k < NKINDS; k++) want[k] = 0;
    for (i = a; i < argc; i++) {
        for (k = 0; k < NKINDS; k++) if (!strcmp(argv[i], kinds[k].name)) break;
        if (k == NKINDS) return usage();
        want[k] = 1; any = 1;
    }
    fpcr_put(0);
    for (m = 0; m < nmodes; m++) {
        int mx = mode_list[m];
        for (k = 0; k < NKINDS; k++) {
            if ((any && !want[k]) || (kinds[k].sweep && mx != 0)) continue;
            for (s = -1; s <= 1; s += 2) {
                switch (kinds[k].shapes) {
                case SH_C1D: case SH_C1D_SMALL:
                    for (i = 1; i <= (kinds[k].shapes == SH_C1D ? 20 : 4); i++) { Ns[0] = (size_t) 1 << i; run_shape(k, 1, Ns, s, mx); }
                    break;
                case SH_BLUE:
                    for (i = 0; i < (int) (sizeof bs / sizeof bs[0]); i++) { Ns[0] = bs[i]; run_shape(k, 1, Ns, s, mx); }
                    break;
                case SH_C2D:
                    for (i = 0; i < (int) (sizeof d2 / sizeof d2[0]); i++) { Ns[0] = d2[i][0]; Ns[1] = d2[i][1]; run_shape(k, 2, Ns, s, mx); }
                    break;
                case SH_C3D:
                    for (i = 0; i < (int) (sizeof d3 / sizeof d3[0]); i++) {
                        Ns[0] = d3[i][0]; Ns[1] = d3[i][1]; Ns[2] = d3[i][2]; run_shape(k, 3, Ns, s, mx);
                    }
                    break;
                case SH_R1D:
                    for (i = 3; i <= 20; i++) { Ns[0] = (size_t) 1 << i; run_shape(k, 1, Ns, s, mx); }
                    break;
                case SH_R2D:
                    for (i = 0; i < (int) (sizeof r2 / sizeof r2[0]); i++) { Ns[0] = r2[i][0]; Ns[1] = r2[i][1]; run_shape(k, 2, Ns, s, mx); }
                    break;
                case SH_C1D_PAIRS:
                    for (i = 5; i <= 9; i++) { Ns[0] = (size_t) 1 << i; run_shape(k, 1, Ns, s, mx); }
                    break;
                case SH_R1D_PAIRS:
                    for (i = 6; i <= 8; i++) { Ns[0] = (size_t) 1 << i; run_shape(k, 1, Ns, s, mx); }
                    break;
                }
            }
        }
    }
    printf("END ab_hash lines=%ld flagged=%ld\n", nlines, nflagged);
    return 0;
}
