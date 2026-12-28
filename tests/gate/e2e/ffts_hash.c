/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* ffts_hash.c -- end-to-end hash harness of the gate (stage S6) for the FFTS public API.
 *
 * One source, built for ARM32 (qemu-arm), AArch64 (qemu-aarch64 -cpu cortex-a53) and x86-64 (native).
 * For every (kind, shape, sign, pattern) it fills the input from its own PRNG (splitmix64, seeded from the run key),
 * runs ffts_execute through the public API, and prints one line. The runs of one shape and sign share a plan, so a plan
 * that a transform changes gives wrong hashes in the runs that follow:
 *     <kind> <shape> <sign> <pattern> <hash64> nz=<-0 words> nan=<NaN words> chk=<flags>
 * hash64 = own 64-bit multiply/xorshift hash of every output word (bit patterns, so +0/-0 and NaN payloads count).
 * chk flags (any letter = a defect of that build; "-" = clean):
 *     P plan NULL, G guard words before/after the output overwritten, I input modified (out of place only),
 *     R a second execute of the same plan on the same input gave different bits (state leak, e.g. a kernel writing plan
 *       state); above 4096 points for the first pattern only, because the emulated transforms dominate the run time,
 *     F (only with -f) the floating-point control register differs after the run from the value the harness set
 * The PRNG, the hash, the seven input patterns, the kinds c1d ... c1d_ip and the checks are those of the hash files the
 * gate's reference digests were first taken from; changing any of them changes every hash and is reference drift.
 *
 * Kinds (one line per run; 7 patterns x 2 signs per shape unless noted):
 *     c1d        complex 1-D, N = 2^5 ... 2^20           c1d_small  complex 1-D, N = 2, 4, 8, 16
 *     bluestein  complex 1-D, 38 sizes 7 ... 10007 that are not of the form 2^a * 3^b * 5^c
 *     c2d        complex 2-D, 16 shapes; the sizes that are not a power of two are those of Bluestein's algorithm too
 *     c3d        complex 3-D, 4 shapes                    r1d        real 1-D, N = 2^3 ... 2^20
 *     r2d        real 2-D, 6 shapes (faults in b22d839 on x86 and on ARM32: not run there)
 *     c1d_ip     complex 1-D in place, N = 2^5 ... 2^12, patterns 0-2 only (unsupported upstream: wrong results)
 *     c1d_small_ip, bluestein_ip, r1d_ip, c2d_ip
 *                in place (ffts_execute(p, buf, buf)) with the shapes, patterns and inputs of c1d_small, bluestein,
 *                r1d and c2d: the input of each run is seeded from the out-of-place kind's name, so a correct
 *                in-place transform prints the out-of-place hash. The real buffer holds max(in, out) floats.
 *     mixed      complex 1-D, 59 sizes 3 ... 26244 of the form 2^a * 3^b * 5^c, b + c >= 1: 28 with a >= 2, 31 with
 *                a < 2, which have a path of their own
 *     mixed_2d   complex 2-D, 6 shapes with such sizes, a >= 3
 *     mixed_ip, mixed_2d_ip   the same in place
 *                (b22d839 takes Bluestein's algorithm for these sizes, so the gate links the references with
 *                scaffold/mixed_model.c)
 *     r1d_even   real 1-D, 40 even sizes 6 ... 15360 that are no power of two     r1d_even_ip  the same in place
 *     r2d_even   real 2-D, 12 shapes whose last size is such a size (not run where r2d is not)
 *                (b22d839 has no such transforms: the references have those of scaffold/real_model.c)
 *
 * Options (before the kinds; default: every kind):
 *     -e         error mode: for pattern 0 of every out-of-place run, the error against a double-precision DFT
 *                computed here (radix-2 FFT for powers of two, direct O(N^2) DFT otherwise; above 256 points per
 *                non-pow2 axis the factors 3 and 5 are split off first, and an axis of more than 5000 points without
 *                them is skipped, as is the inverse real 2-D transform), appended to the line as
 *                    err=<relRMS> max=<max|err|/peak> f=<formula ratio or -> r=<relative ratio>
 *                relRMS = ||y - Y||_2 / ||Y||_2; max|err|/peak = max_k |y_k - Y_k| / max_k |Y_k| with the complex
 *                modulus for complex outputs and the absolute value for real outputs. A complex transform of fewer than
 *                512 points runs on further inputs of the pattern, 512 values or more in all, and the norms and the
 *                maxima are those of all of them: with one input of a few values the error is mostly chance.
 *                Numeric error bound: complex transforms whose every dimension is a power of two or a size of the
 *                kind mixed (1-D, 2-D, 3-D; N = the product of the dimensions) are gated by the formula
 *                    f = (relRMS / 2^-24) / (1.0 + 0.15 * log2 N) <= 1;
 *                all other runs with a reference (Bluestein, also in one dimension only, real 1-D and 2-D) by
 *                both relative metrics, r = max(relRMS, max|err|/peak) / 1e-6 <= 1. A run over its bound is marked
 *                ERR-FAIL and counts as a defect. c1d_ip is reported only ("(in-place, info)"); the other in-place
 *                kinds are not measured (they are gated by hash equality with their out-of-place kind).
 *     -o <bytes> place in and out (and the re-execute buffer) <bytes> after a 64-byte boundary; a multiple of 4,
 *                0 ... 60 (default 0). The guard words follow the output wherever it starts.
 *     -f 0|fzdn|rm  set the floating-point control register in the harness before the first plan (never in the
 *                library): 0 = IEEE (FZ = DN = 0, round to nearest), fzdn = flush-to-zero and default NaN, rm = IEEE
 *                with RMode = RM (round toward minus infinity).
 *                AArch64 FPCR, AArch32 FPSCR control bits; refused on other architectures. Adds the F check.
 *     -m <points> leave out the transforms of more than that many points (default: none). The output then has a line
 *                "LIMIT ffts_hash <points>", which makes cmp_hash.py leave them out of the other file too.
 *     -z         canonicalise NaNs before hashing: every NaN word is hashed as 0x7fc00000 (nan= still counts them)
 *     -s         special-value patterns instead of patterns 0-6, printed as s0-s6 (no error mode):
 *                s0 uniform x 2^-120 (results near and below the smallest normal), s1 random subnormals,
 *                s2 a quiet NaN with payload in a uniform background, s3 a signalling NaN likewise, s4 two quiet
 *                NaNs with different payloads, s5 +Inf and -Inf, s6 uniform x 2^126 (overflow to Inf, then NaN)
 * Exit status: 0 no defect, 1 a defect (a chk flag or ERR-FAIL), 2 usage. The last line is
 *     END ffts_hash defects=<n>
 * Input patterns: 0 uniform [-1,1)  1 narrow exponents +-[1,2)  2 exact small {+-0,+-0.5,+-1,+-1.5,+-2} (exact
 *     cancellations -> signed zeros)  3 sparse: 95 % +-0 (random sign), 5 % uniform  4 impulse: +0 background,
 *     one random element = 1  5 impulse at 0 on a -0 background, element = (1,-1)  6 wide: +-2^[-20,20]
 * Planted defects for the gate's negative controls (compile-time only; never in a normal build):
 *     -DFFTS_HASH_PLANT_STOP=<n>  stop cleanly (exit 0) after n runs
 *     -DFFTS_HASH_PLANT_ERROR     the error mode sees every output word multiplied by (1 + 2^-19)
 */
#include <ffts.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NPAT 7
#define GUARD_FLOATS 64           /* 256 bytes of guard before and after the output */
#define GUARD_WORD 0xA5C3E1F7u
#define EPS24 5.9604644775390625e-08   /* 2^-24 */
#define REL_BOUND 1e-6
#define ERR_POINTS 512                 /* the values of a complex transform over which the error is taken, at least */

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
static float uni(void) { return (float) ((int64_t) (sm_next() >> 40) - (1 << 23)) / (float) (1 << 23); } /* [-1,1) exact */
static float fbits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t ubits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float gen_value(int pat, size_t i, size_t pos_impulse)
{
    uint64_t r;
    switch (pat) {
    case 0: return uni();
    case 1: r = sm_next(); return fbits((uint32_t) ((r >> 63) << 31) | (127u << 23) | (uint32_t) (r & 0x7FFFFF));
    case 2: { static const float v[5] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f }; r = sm_next();
              float x = v[(r >> 8) % 5]; return (r & 1) ? -x : x; }
    case 3: r = sm_next(); if ((r >> 32) % 100 < 95) return (r & 1) ? -0.0f : 0.0f; return uni();
    case 4: return i == pos_impulse ? 1.0f : 0.0f;
    case 5: if (i == 0) return 1.0f; if (i == 1) return -1.0f; return -0.0f;
    case 6: { r = sm_next(); int e = (int) ((r >> 32) % 41) - 20;
              return fbits((uint32_t) ((r >> 63) << 31) | (uint32_t) (127 + e) << 23 | (uint32_t) (r & 0x7FFFFF)); }
    }
    return 0.0f;
}

/* special-value patterns (-s); pos/pos2 are two input positions drawn from the run key */
static float gen_special(int pat, size_t i, size_t pos, size_t pos2)
{
    uint64_t r;
    switch (pat) {
    case 0: return uni() * 0x1p-120f;
    case 1: r = sm_next(); return fbits((uint32_t) ((r >> 63) << 31) | (uint32_t) (r & 0x7FFFFF));
    case 2: { float x = uni(); return i == pos ? fbits(0x7FC12345u) : x; }
    case 3: { float x = uni(); return i == pos ? fbits(0x7F812345u) : x; }
    case 4: { float x = uni(); return i == pos ? fbits(0x7FC11111u) : i == pos2 ? fbits(0xFFC22222u) : x; }
    case 5: { float x = uni(); return i == pos ? fbits(0x7F800000u) : i == pos2 ? fbits(0xFF800000u) : x; }
    case 6: return uni() * 0x1p126f;
    }
    return 0.0f;
}

static void *amalloc(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) return NULL;
    return p;
}

/* ---------------- floating-point control register (-f) ---------------- */
static int fp_set = 0;
static uint64_t fp_want;
#if defined(__aarch64__)
static uint64_t fp_get(void) { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v)); return v; }
static int fp_put(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v)); return 0; }
#define FP_RM (1ull << 23)
#define FP_FZ (1ull << 24)
#define FP_DN (1ull << 25)
#define FP_MASK (~0ull)
#elif defined(__arm__) && (defined(__ARM_FP) || defined(__VFP_FP__)) && !defined(__SOFTFP__)
/* FPSCR also holds the condition flags and the cumulative exception bits; only the control bits are compared */
static uint64_t fp_get(void) { uint32_t v; __asm__ __volatile__("vmrs %0, fpscr" : "=r"(v)); return v; }
static int fp_put(uint64_t v)
{
    uint32_t cur, w;
    __asm__ __volatile__("vmrs %0, fpscr" : "=r"(cur));
    w = (cur & ~0x07FFFF00u) | (uint32_t) v;
    __asm__ __volatile__("vmsr fpscr, %0" : : "r"(w));
    return 0;
}
#define FP_RM (1ull << 23)
#define FP_FZ (1ull << 24)
#define FP_DN (1ull << 25)
#define FP_MASK 0x07FFFF00ull
#else
static uint64_t fp_get(void) { return 0; }
static int fp_put(uint64_t v) { (void) v; return -1; }
#define FP_RM 0
#define FP_FZ 0
#define FP_DN 0
#define FP_MASK 0
#endif

/* ---------------- double-precision reference (independent of FFTS) ---------------- */
static int is_pow2(size_t n) { return n && !(n & (n - 1)); }
/* 2^a * 3^b * 5^c: a size without Bluestein's algorithm */
static int is_direct(size_t n)
{
    if (!n) return 0;
    while (n % 3 == 0) n /= 3;
    while (n % 5 == 0) n /= 5;
    return is_pow2(n);
}
/* in-place complex transform of x[0..n) with stride 1, sign s, unnormalised */
static int dft1(double *x, size_t n, int s)
{
    size_t i, j, k, m;
    if (is_pow2(n)) {
        for (i = 1, j = 0; i < n; i++) {           /* bit reversal */
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { double t;
                t = x[2*i]; x[2*i] = x[2*j]; x[2*j] = t; t = x[2*i+1]; x[2*i+1] = x[2*j+1]; x[2*j+1] = t; }
        }
        for (m = 2; m <= n; m <<= 1) {
            for (k = 0; k < m / 2; k++) {
                double a = s * 2.0 * M_PI * (double) k / (double) m, wr = cos(a), wi = sin(a);
                for (i = k; i < n; i += m) {
                    size_t q = i + m / 2;
                    double tr = x[2*q] * wr - x[2*q+1] * wi, ti = x[2*q] * wi + x[2*q+1] * wr;
                    x[2*q] = x[2*i] - tr; x[2*q+1] = x[2*i+1] - ti; x[2*i] += tr; x[2*i+1] += ti;
                }
            }
        }
        return 0;
    }
    if (n > 256 && (n % 3 == 0 || n % 5 == 0)) {   /* X[k] = sum over r < q of w^(r*k) * Y[r][k mod m], n = q * m */
        const size_t q = n % 3 == 0 ? 3 : 5;
        double *y = malloc(2 * n * sizeof(double));
        m = n / q;
        for (j = 0; j < q; j++) {
            for (k = 0; k < m; k++) { y[2*(j*m+k)] = x[2*(j+q*k)]; y[2*(j*m+k)+1] = x[2*(j+q*k)+1]; }
            if (dft1(y + 2*j*m, m, s)) { free(y); return -1; }
        }
        for (k = 0; k < n; k++) {
            double re = 0, im = 0;
            for (j = 0; j < q; j++) {
                const double a = s * 2.0 * M_PI * (double) (j * k % n) / (double) n, *v = y + 2 * (j*m + k % m);
                re += v[0] * cos(a) - v[1] * sin(a); im += v[0] * sin(a) + v[1] * cos(a);
            }
            x[2*k] = re; x[2*k+1] = im;
        }
        free(y);
        return 0;
    }
    if (n > 5000) return -1;                       /* the sum below would take too long */
    {
        double *y = calloc(2 * n, sizeof(double)), *c = malloc(n * sizeof(double)), *sn = malloc(n * sizeof(double));
        for (k = 0; k < n; k++) { double a = s * 2.0 * M_PI * (double) k / (double) n; c[k] = cos(a); sn[k] = sin(a); }
        for (k = 0; k < n; k++) {
            double re = 0, im = 0; size_t idx = 0;
            for (j = 0; j < n; j++) {
                re += x[2*j] * c[idx] - x[2*j+1] * sn[idx]; im += x[2*j] * sn[idx] + x[2*j+1] * c[idx];
                idx += k; if (idx >= n) idx -= n;
            }
            y[2*k] = re; y[2*k+1] = im;
        }
        memcpy(x, y, 2 * n * sizeof(double)); free(y); free(c); free(sn);
        return 0;
    }
}
/* complex N-D transform, row-major (last dimension contiguous) */
static int dftnd(double *x, int rank, const size_t *Ns, int s)
{
    size_t total = 1, d, i, j, k;
    for (d = 0; d < (size_t) rank; d++) total *= Ns[d];
    for (d = 0; d < (size_t) rank; d++) {
        size_t n = Ns[d], stride = 1, outer;
        for (k = d + 1; k < (size_t) rank; k++) stride *= Ns[k];
        outer = total / (n * stride);
        double *line = malloc(2 * n * sizeof(double));
        for (i = 0; i < outer; i++)
            for (j = 0; j < stride; j++) {
                double *base = x + 2 * (i * n * stride + j);
                for (k = 0; k < n; k++) { line[2*k] = base[2*k*stride]; line[2*k+1] = base[2*k*stride+1]; }
                if (dft1(line, n, s)) { free(line); return -1; }
                for (k = 0; k < n; k++) { base[2*k*stride] = line[2*k]; base[2*k*stride+1] = line[2*k+1]; }
            }
        free(line);
    }
    return 0;
}

/* ---------------- error accumulation ---------------- */
struct errsum { double num, den, emax2, pmax2; };
#ifdef FFTS_HASH_PLANT_ERROR
#define OUTV(v) ((double) (v) * (1.0 + 0x1p-19))
#else
#define OUTV(v) ((double) (v))
#endif
/* one output element: y (re, im) against the reference (xr, xi); im = 0 for real outputs. The sums are formed in the
 * order of the original error mode (word by word for complex outputs, per element for the real forward transform),
 * so that its relRMS values are reproduced exactly. */
static void err_add(struct errsum *s, int per_word, double yr, double yi, double xr, double xi)
{
    double er = yr - xr, ei = yi - xi, e2 = er * er + ei * ei, p2 = xr * xr + xi * xi;
    if (per_word) { s->num += er * er; s->num += ei * ei; s->den += xr * xr; s->den += xi * xi; }
    else { s->num += e2; s->den += p2; }
    if (s->emax2 == s->emax2 && !(e2 <= s->emax2)) s->emax2 = e2;   /* a NaN error sticks */
    if (p2 > s->pmax2) s->pmax2 = p2;
}

/* ---------------- one run ---------------- */
#define NKINDS 19
static const char *kinds[NKINDS] = { "c1d", "c1d_small", "bluestein", "c2d", "c3d", "r1d", "r2d", "c1d_ip",
                                     "c1d_small_ip", "bluestein_ip", "r1d_ip", "c2d_ip",
                                     "mixed", "mixed_2d", "mixed_ip", "mixed_2d_ip", "r1d_even", "r2d_even", "r1d_even_ip" };
/* the out-of-place kind whose shapes, inputs and semantics an in-place kind repeats (itself for the others) */
static const int base_kind[NKINDS] = { 0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 5, 3, 12, 13, 12, 13, 16, 17, 16 };
static const int in_place[NKINDS] = { 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1 };
/* the kinds that the error mode measures: those out of place, and c1d_ip for information */
static int measured(int kx) { return !in_place[kx] || base_kind[kx] == kx; }
static int errmode = 0, special = 0, canon = 0, nfail = 0;
static size_t offset = 0, max_points = 0;
static long nruns = 0;
static double worst_err[NKINDS], worst_max[NKINDS], worst_f[NKINDS], worst_r[NKINDS];

static uint64_t hash_words(const float *o, size_t n, size_t *nz, size_t *nn)
{
    uint64_t h = 0x6A09E667F3BCC909ull ^ n;
    size_t i;
    *nz = *nn = 0;
    for (i = 0; i < n; i++) {
        uint32_t u = ubits(o[i]);
        if (u == 0x80000000u) (*nz)++;
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) { (*nn)++; if (canon) u = 0x7FC00000u; }
        h ^= u; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 32;
    }
    h ^= h >> 33; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 33;
    return h;
}

static void worst(double *w, double v) { if (w[0] == w[0] && !(v <= w[0])) w[0] = v; }   /* a NaN sticks */

/* kind index kx; rank/Ns shape; sign; input pattern */
static void run(int kx, int rank, size_t *Ns, int sign, int pat)
{
    const char *kind = kinds[kx];
    int bk = base_kind[kx];
    int real = (bk == 5 || bk == 6 || bk == 16 || bk == 17), inplace = in_place[kx];
    /* c1d_ip keeps its own seed (its hashes predate the other in-place kinds); those repeat their base kind's input */
    const char *seed_name = kinds[bk];
    size_t total = 1, half_last, nin, nout, i, d, gstart, lead = GUARD_FLOATS + offset / 4;
    char shape[64], patname[8]; int sl = 0;
    static ffts_plan_t *p;                     /* the plan of the last run, used again for the same shape and sign */
    static int prank, psign, preal;
    static size_t pNs[3];
    for (d = 0; d < (size_t) rank; d++) total *= Ns[d];
    if (max_points && total > max_points) return;
    total = 1;
    for (d = 0; d < (size_t) rank; d++) { total *= Ns[d]; sl += snprintf(shape + sl, sizeof shape - sl, d ? "x%zu" : "%zu", Ns[d]); }
    if (special) snprintf(patname, sizeof patname, "s%d", pat); else snprintf(patname, sizeof patname, "%d", pat);
    half_last = Ns[rank - 1] / 2 + 1;
    /* float counts */
    if (!real) nin = nout = 2 * total;
    else {
        size_t cplx = total / Ns[rank - 1] * half_last;
        if (sign < 0) { nin = total; nout = 2 * cplx; } else { nin = 2 * cplx; nout = total; }
    }
    sm_state = key_hash(seed_name, total, (uint64_t) (sign + 2), (uint64_t) (special ? 0x100 + pat : pat), Ns[0]);
    size_t pos = (size_t) (sm_next() % nin), pos2 = 0;
    if (special) { pos2 = (size_t) (sm_next() % nin); if (pos2 == pos) pos2 = (pos + 1) % nin; }
    float *ibase = amalloc(nin * 4 + 64), *in_copy = amalloc(nin * 4 + 64), *in = (float *) ((char *) ibase + offset);
    size_t obytes = (nout > nin ? nout : nin) * 4;
    float *obase = amalloc(obytes + 2 * GUARD_FLOATS * 4 + 64), *out = obase + lead;
    float *o2base = amalloc(obytes + 64), *out2 = (float *) ((char *) o2base + offset);
    for (i = 0; i < nin; i++) in[i] = special ? gen_special(pat, i, pos, pos2) : gen_value(pat, i, pos);
    if (real && sign > 0) {                    /* complex-to-real input: zero imag of DC and Nyquist in every row */
        size_t rows = total / Ns[rank - 1];
        for (i = 0; i < rows; i++) { in[2 * (i * half_last) + 1] = 0.0f; in[2 * (i * half_last + half_last - 1) + 1] = 0.0f; }
    }
    memcpy(in_copy, in, nin * 4);
    for (i = 0; i < lead; i++) { obase[i] = fbits(GUARD_WORD); }
    for (i = 0; i < obytes / 4 + GUARD_FLOATS; i++) out[i] = fbits(GUARD_WORD);

    if (p && (prank != rank || psign != sign || preal != real || memcmp(pNs, Ns, rank * sizeof *Ns))) { ffts_free(p); p = NULL; }
    prank = rank; psign = sign; preal = real; memcpy(pNs, Ns, rank * sizeof *Ns);
    if (p) { /* the same plan */ }
    else if (!real) p = rank == 1 ? ffts_init_1d(Ns[0], sign) : rank == 2 ? ffts_init_2d(Ns[0], Ns[1], sign) : ffts_init_nd(rank, Ns, sign);
    else p = rank == 1 ? ffts_init_1d_real(Ns[0], sign) : ffts_init_2d_real(Ns[0], Ns[1], sign);
    char chk[8]; int cl = 0;
    nruns++;
    if (!p) {
        printf("%s %s %+d %s plan-NULL nz=0 nan=0 chk=P\n", kind, shape, sign, patname);
        nfail++;
        free(ibase); free(in_copy); free(obase); free(o2base);
        fflush(stdout); return;
    }
    if (inplace) { memcpy(out, in, nin * 4); ffts_execute(p, out, out); }
    else ffts_execute(p, in, out);
    for (i = 0; i < lead; i++) if (ubits(obase[i]) != GUARD_WORD) break;
    int gbad = i != lead;
    gstart = inplace ? obytes / 4 : nout;      /* in place, the buffer itself ends at max(in, out) */
    for (i = gstart; i < gstart + GUARD_FLOATS; i++) if (ubits(out[i]) != GUARD_WORD) { gbad = 1; break; }
    if (gbad) chk[cl++] = 'G';
    if (!inplace && memcmp(in, in_copy, nin * 4)) chk[cl++] = 'I';
    /* rerun: same plan, fresh output buffer */
    if (total > 4096 && pat) memcpy(out2, out, nout * 4);
    else if (inplace) { memcpy(out2, in_copy, nin * 4); ffts_execute(p, out2, out2); }
    else { memcpy(in, in_copy, nin * 4); ffts_execute(p, in, out2); }
    if (memcmp(out, out2, nout * 4)) chk[cl++] = 'R';
    if (fp_set && (fp_get() & FP_MASK) != fp_want) chk[cl++] = 'F';
    if (!cl) chk[cl++] = '-';
    chk[cl] = 0;
    size_t nz, nn;
    uint64_t h = hash_words(out, nout, &nz, &nn);
    printf("%s %s %+d %s %016llx nz=%zu nan=%zu chk=%s", kind, shape, sign, patname, (unsigned long long) h, nz, nn, chk);
    if (chk[0] != '-') nfail++;

    if (errmode && !special && pat == 0 && measured(kx)) {
        /* double reference on the same input */
        size_t ctot = total;
        double *x = calloc(2 * ctot, sizeof(double));
        int ok = 0, formula = !real;
        struct errsum es = { 0, 0, 0, 0 };
        for (d = 0; d < (size_t) rank; d++) formula = formula && is_direct(Ns[d]);
        if (!real) {
            /* the error of a few values is mostly chance: more inputs of the same pattern until there are ERR_POINTS */
            const size_t inputs = inplace ? 1 : (ctot + ERR_POINTS - 1) / ctot;
            const float *y = out;
            size_t j;
            for (j = 0, ok = 1; ok && j < inputs; j++) {
                if (j) {
                    for (i = 0; i < nin; i++) in[i] = gen_value(pat, i, pos);
                    ffts_execute(p, in, out2);
                    y = out2;
                }
                for (i = 0; i < 2 * ctot; i++) x[i] = j ? in[i] : in_copy[i];
                ok = dftnd(x, rank, Ns, sign) == 0;
                if (ok) for (i = 0; i < ctot; i++) err_add(&es, 1, OUTV(y[2*i]), OUTV(y[2*i+1]), x[2*i], x[2*i+1]);
            }
        } else if (sign < 0) {
            for (i = 0; i < ctot; i++) x[2*i] = in_copy[i];
            ok = dftnd(x, rank, Ns, sign) == 0;
            size_t rows = total / Ns[rank - 1], last = Ns[rank - 1];
            if (ok) for (i = 0; i < rows; i++) for (d = 0; d < half_last; d++)
                err_add(&es, 0, OUTV(out[2*(i*half_last+d)]), OUTV(out[2*(i*half_last+d)+1]), x[2*(i*last+d)], x[2*(i*last+d)+1]);
        } else if (rank == 1) {                 /* 1-D complex-to-real: rebuild the Hermitian spectrum */
            size_t n = Ns[0];
            for (d = 0; d < half_last; d++) { x[2*d] = in_copy[2*d]; x[2*d+1] = in_copy[2*d+1]; }
            for (d = 1; d < n / 2; d++) { x[2*(n-d)] = in_copy[2*d]; x[2*(n-d)+1] = -in_copy[2*d+1]; }
            ok = dft1(x, n, +1) == 0;
            if (ok) for (i = 0; i < n; i++) err_add(&es, 1, OUTV(out[i]), 0.0, x[2*i], 0.0);
        }
        if (ok && es.den > 0) {
            double rel = sqrt(es.num / es.den), mx = sqrt(es.emax2 / es.pmax2);
            double r = (mx > rel || mx != mx ? mx : rel) / REL_BOUND, f = -1.0, gate;
            if (formula) f = rel / EPS24 / (1.0 + 0.15 * log2((double) total));
            gate = formula ? f : r;
            worst(&worst_err[kx], rel); worst(&worst_max[kx], mx); worst(&worst_r[kx], r);
            if (formula) worst(&worst_f[kx], f);
            int bad = !(gate <= 1.0);             /* a NaN error counts as a failure */
            printf(" err=%.3e max=%.3e", rel, mx);
            if (formula) printf(" f=%.3f", f); else printf(" f=-");
            printf(" r=%.3f", r);
            if (bad) printf(inplace ? " (in-place, info)" : " ERR-FAIL");
            if (bad && !inplace) nfail++;
        } else printf(" err=-");
        free(x);
    }
    printf("\n");
    fflush(stdout);
    free(ibase); free(in_copy); free(obase); free(o2base);
#ifdef FFTS_HASH_PLANT_STOP
    if (nruns >= FFTS_HASH_PLANT_STOP) { printf("END ffts_hash defects=0\n"); fflush(stdout); exit(0); }
#endif
}

static int want(int argc, char **argv, int first, const char *k)
{
    int i, any = 0;
    for (i = first; i < argc; i++) { any = 1; if (!strcmp(argv[i], k)) return 1; }
    return !any;
}

static int usage(void)
{
    fprintf(stderr, "usage: ffts_hash [-e] [-o <bytes>] [-f 0|fzdn|rm] [-m <points>] [-z] [-s] [kind ...]\n"
                    "kinds: c1d c1d_small bluestein c2d c3d r1d r2d c1d_ip c1d_small_ip bluestein_ip r1d_ip c2d_ip\n"
                    "       mixed mixed_2d mixed_ip mixed_2d_ip r1d_even r2d_even r1d_even_ip\n");
    return 2;
}

int main(int argc, char **argv)
{
    int a = 1, s, pat, i, k;
    size_t Ns[3];
    /* primes, and products with a prime factor above 5, odd, even and one multiple of 4. The second row and 129, 1025, 4097
     * and 10007 are there for the transforms inside the algorithm: on AArch64 they have 9 * 2^k (143, 145, 259, 1031),
     * 5 * 2^k (37, 39, 41, 67, 157, 161, 311, 641, 10007) or 3 * 2^k values (767, 769, 1301), and at 17, 129, 257, 1025 and 4097
     * half the power of two of the other builds. 41, 145, 161, 641 and 769 are the last sizes for their length, 42 and 770 are
     * behind such a one, and 21 and 331 would take another length if a limit were lower (e2e/chirp.c) */
    static const size_t bs[] = { 7, 11, 13, 14, 21, 22, 28, 31, 42, 98, 127, 129, 245, 490, 770, 1023, 1025, 3762, 4097, 10007,
                                 17, 37, 39, 41, 67, 143, 145, 157, 161, 257, 259, 311, 331, 641, 767, 769, 1031, 1301 };
    static const size_t d2[][2] = { {8,8}, {8,32}, {32,8}, {16,64}, {64,16}, {64,64}, {128,32}, {32,256}, {256,256},
                                    {512,64}, {16,1024}, {56,16}, {16,56}, {88,56}, {136,16}, {8,152} };
    /* one factor 3 or 5 after 4, 8, 16, 32 points and more; 5 then 3; a factor more than once; both sides of 2048 points,
     * the length up to which src/ffts_mixed.c does its passes part by part: all passes in parts (1920, 1536), the last
     * one not (2160, 3000, 15360), none (3072, 5120 after the transforms of 1024).
     * Then the sizes that are odd or twice an odd number: the first step alone, one transform of 3, 5, 6, 9 or 10 points;
     * three of them; more, 5, 9, 15, 25 and so on, and one pass or more after it, up to 2048 points (81 = 9 * 3 * 3, 150 =
     * 10 * 5 * 3, 625 = 5 * 5 * 5 * 5, 2025); larger ones with an even (2187, 5625, 6561) and an odd number of passes in
     * parts and with one pass after them or two (6561, 6750) */
    static const size_t mx[] = { 12, 20, 24, 36, 40, 48, 60, 80, 96, 100, 120, 160, 180, 240, 300, 480, 500, 900, 960, 1000,
                                 1536, 1920, 2160, 3000, 3072, 5120, 15360, 26244,
                                 3, 5, 6, 9, 10, 15, 18, 27, 30, 25, 45, 50, 54, 75, 81, 90, 125, 150, 243, 270, 486, 625, 750,
                                 2025, 2187, 2250, 3125, 4374, 5625, 6561, 6750 };
    /* the last two shapes: more than 2^14 values, and a size of Bluestein's algorithm. b22d839 stops on ARM32 where a size is
     * no multiple of 8, so the sizes with a < 2 are in 2-D in the kind r2d_even, in c2d_dft.c and in nd_bufs.c */
    static const size_t m2[][2] = { {24,16}, {16,40}, {40,24}, {96,48}, {160,192}, {24,56} };
    static const size_t d3[][3] = { {8,8,8}, {8,16,32}, {32,16,8}, {16,16,64} };
    static const size_t r2[][2] = { {8,8}, {16,32}, {32,16}, {64,64}, {8,256}, {256,64} };
    /* the complex half has N/2 values: 3^b * 5^c or twice that (6, 10, 12, 18, 20, 30, 36, 90, 100, 1250, 4500);
     * 2^a * 3^b * 5^c with a >= 2 (24, 40, 48, 96, 480, 960, 1000, 1920, 3000, 15360); a size of Bluestein's algorithm, odd
     * (14, 22, 26, 34, 42, 62, 66, 98, 194, 254, 258, 502, 1246, 1534, 2046) or even (28, 44, 56, 92). The number of its
     * pairs, (N/2 + 1) / 2, has every remainder modulo 8 up to N = 30. On AArch64 the transforms up to N = 256 go straight to
     * the output, the others through a buffer */
    static const size_t re[] = { 6, 10, 12, 14, 18, 20, 22, 24, 26, 28, 30, 34, 36, 40, 42, 44, 48, 56, 62, 66, 90, 92, 96, 98,
                                 100, 194, 254, 258, 480, 502, 960, 1000, 1246, 1250, 1920, 2046, 3000, 4500, 15360, 1534 };
    static const size_t e2[][2] = { {5,6}, {3,14}, {16,10}, {9,20}, {24,36}, {64,96}, {7,6}, {16,22}, {11,28}, {24,42},
                                    {37,66}, {129,28} };
    for (; a < argc && argv[a][0] == '-'; a++) {
        if (!strcmp(argv[a], "-e")) errmode = 1;
        else if (!strcmp(argv[a], "-z")) canon = 1;
        else if (!strcmp(argv[a], "-s")) special = 1;
        else if (!strcmp(argv[a], "-o") && a + 1 < argc) {
            char *end; long v = strtol(argv[++a], &end, 10);
            if (*end || v < 0 || v > 60 || v % 4) return usage();
            offset = (size_t) v;
        } else if (!strcmp(argv[a], "-m") && a + 1 < argc) {
            char *end; long v = strtol(argv[++a], &end, 10);
            if (*end || v < 1) return usage();
            max_points = (size_t) v;
        } else if (!strcmp(argv[a], "-f") && a + 1 < argc) {
            a++;
            if (!strcmp(argv[a], "0")) fp_want = 0;
            else if (!strcmp(argv[a], "fzdn")) fp_want = FP_FZ | FP_DN;
            else if (!strcmp(argv[a], "rm")) fp_want = FP_RM;
            else return usage();
            if (fp_put(fp_want)) { fprintf(stderr, "ffts_hash: -f is not supported on this architecture\n"); return 2; }
            if ((fp_get() & FP_MASK) != fp_want) { fprintf(stderr, "ffts_hash: the control register did not take the value\n"); return 2; }
            fp_set = 1;
        } else return usage();
    }
    for (i = a; i < argc; i++) {
        for (k = 0; k < NKINDS; k++) if (!strcmp(argv[i], kinds[k])) break;
        if (k == NKINDS) return usage();
    }
    if (max_points) printf("LIMIT ffts_hash %zu\n", max_points);
    for (s = -1; s <= 1; s += 2) {
        for (k = 0; k < NKINDS; k++) {
            if (!want(argc, argv, a, kinds[k])) continue;
            switch (base_kind[k]) {
            case 0: for (i = 5; i <= 20; i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = (size_t) 1 << i; run(k, 1, Ns, s, pat); } break;
            case 1: for (i = 1; i <= 4; i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = (size_t) 1 << i; run(k, 1, Ns, s, pat); } break;
            case 2: for (i = 0; i < (int) (sizeof bs / sizeof bs[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = bs[i]; run(k, 1, Ns, s, pat); } break;
            case 3: for (i = 0; i < (int) (sizeof d2 / sizeof d2[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = d2[i][0]; Ns[1] = d2[i][1]; run(k, 2, Ns, s, pat); } break;
            case 4: for (i = 0; i < 4; i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = d3[i][0]; Ns[1] = d3[i][1]; Ns[2] = d3[i][2]; run(k, 3, Ns, s, pat); } break;
            case 5: for (i = 3; i <= 20; i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = (size_t) 1 << i; run(k, 1, Ns, s, pat); } break;
            case 6: for (i = 0; i < 6; i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = r2[i][0]; Ns[1] = r2[i][1]; run(k, 2, Ns, s, pat); } break;
            case 7: for (i = 5; i <= 12; i++) for (pat = 0; pat < 3; pat++) { Ns[0] = (size_t) 1 << i; run(k, 1, Ns, s, pat); } break;
            case 12: for (i = 0; i < (int) (sizeof mx / sizeof mx[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = mx[i]; run(k, 1, Ns, s, pat); } break;
            case 13: for (i = 0; i < (int) (sizeof m2 / sizeof m2[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = m2[i][0]; Ns[1] = m2[i][1]; run(k, 2, Ns, s, pat); } break;
            case 16: for (i = 0; i < (int) (sizeof re / sizeof re[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = re[i]; run(k, 1, Ns, s, pat); } break;
            case 17: for (i = 0; i < (int) (sizeof e2 / sizeof e2[0]); i++) for (pat = 0; pat < NPAT; pat++) { Ns[0] = e2[i][0]; Ns[1] = e2[i][1]; run(k, 2, Ns, s, pat); } break;
            }
        }
    }
    if (errmode) {
        printf("ERRSUMMARY");
        for (k = 0; k < NKINDS; k++)
            if (measured(k) && want(argc, argv, a, kinds[k])) {
                printf(" %s=%.3e/%.3e/", kinds[k], worst_err[k], worst_max[k]);
                if (worst_f[k] > 0) printf("%.3f", worst_f[k]); else printf("-");
                printf("/%.3f", worst_r[k]);
            }
        printf("\n");
    }
    printf("END ffts_hash defects=%d\n", nfail);
    return nfail ? 1 : 0;
}
