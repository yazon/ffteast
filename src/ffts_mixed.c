/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

#include "ffts_mixed.h"

#include "ffts_internal.h"
#include "ffts_trig.h"
#include "macros.h"

#include <string.h>

/* Complex transforms of N = P * M values, P = 2^a and M = 3^b * 5^c > 1, decimation in time. For P >= 4:
 *
 * 1. The input, P rows of M values, is transposed into p->buf: M sequences of P values.
 * 2. Each sequence goes through the power-of-two transform p->plans[0] to its place in the output. The digits of its
 *    number are reversed there (p->is).
 * 3. One pass per factor, in place in the output. A pass with the factor R joins R transforms of L values, which are
 *    neighbours, to one of R * L: twiddles, then a butterfly. L is a multiple of 4, so the vectors hold 4 neighbouring
 *    outputs and need no shuffles.
 *
 * For P = 1 and 2 the length L of a pass is never a multiple of 4, and the first ones are shorter than a vector:
 *
 * 1. The first step does the transforms of P points and the first pass, for N = 9, 27, 81, ... the first two: transforms of
 *    3, 5, 6, 9 or 10 points. The vectors hold one value of 4 such transforms, so that their length does not matter. They
 *    read the input where it is and write to p->buf, each to its place there (p->is).
 * 2. The other passes have L >= 5 and are not in place, so that the last vector may start at L - 4. They go from one
 *    half of p->buf to the other, the last one to the output.
 *
 * All of the input is read before the first write to the output, so the two may overlap in any way.
 *
 * The plan: p->i0 factors 5, then p->n_luts factors 3, p->i1 of them in the first step for P < 4. p->ws has the twiddles
 * of all passes, one after the other: for each 4 outputs the factors of the inputs 1 ... R - 1, each as 4 real and 4
 * imaginary parts. */

/* Between two passes the values are kept split, so that only the first pass reads and only the last one writes interleaved
 * values: as 4 real and 4 imaginary parts for P >= 4, and as all real and then all imaginary parts of each transform for
 * P < 4. With 0 every pass does both. */
#ifndef FFTS_MIXED_SPLIT
#define FFTS_MIXED_SPLIT 1
#endif

/* The passes whose results have at most this many values are done part by part, while a part is in the first cache: for
 * P >= 4 each part right after its transforms, for P < 4 after the whole first step. */
#ifndef FFTS_MIXED_PART
#define FFTS_MIXED_PART 2048
#endif

/* Whether Bluestein's algorithm takes transforms of this file (ffts_mixed_chirp_size). Only the AArch64 NEON build does.
 * With 0 it always takes a power of two. */
#ifndef FFTS_MIXED_CHIRP
#if defined(HAVE_NEON) && defined(__aarch64__)
#define FFTS_MIXED_CHIRP 1
#else
#define FFTS_MIXED_CHIRP 0
#endif
#endif

/* a + b * c and a - b * c: fused on AArch64, named here so that no result depends on the compiler */
#if defined(HAVE_NEON) && defined(__aarch64__)
#define V4SF_MLA(a, b, c) vfmaq_f32(a, b, c)
#define V4SF_MLS(a, b, c) vfmsq_f32(a, b, c)
#else
#define V4SF_MLA(a, b, c) V4SF_ADD(a, V4SF_MUL(b, c))
#define V4SF_MLS(a, b, c) V4SF_SUB(a, V4SF_MUL(b, c))
#endif

/* loads and stores at any address of a float */
#if !defined(HAVE_NEON) && HAVE_SSE
#define V4SF_LDU _mm_loadu_ps
#define V4SF_STU _mm_storeu_ps
#else
#define V4SF_LDU V4SF_LD
#define V4SF_STU V4SF_ST
#endif

/* four complex values */
typedef struct {
    V4SF re, im;
} ffts_mixed_cpx;

#define FFTS_X4(x) { x, x, x, x }

/* sin(2*pi/3), sin(2*pi/5) and sin(4*pi/5) with the sign of the transform; cosines */
static const FFTS_ALIGN(16) float ffts_mixed_sin3[2][4] = {
    FFTS_X4(-0.866025403784438647f), FFTS_X4(0.866025403784438647f)
};
static const FFTS_ALIGN(16) float ffts_mixed_sin5_1[2][4] = {
    FFTS_X4(-0.951056516295153572f), FFTS_X4(0.951056516295153572f)
};
static const FFTS_ALIGN(16) float ffts_mixed_sin5_2[2][4] = {
    FFTS_X4(-0.587785252292473129f), FFTS_X4(0.587785252292473129f)
};
static const FFTS_ALIGN(16) float ffts_mixed_half[4]   = FFTS_X4(0.5f);
static const FFTS_ALIGN(16) float ffts_mixed_cos5_1[4] = FFTS_X4(0.309016994374947424f);
static const FFTS_ALIGN(16) float ffts_mixed_cos5_2[4] = FFTS_X4(-0.809016994374947424f);

static FFTS_ALWAYS_INLINE ffts_mixed_cpx
ffts_mixed_load(const float *p, int split)
{
    ffts_mixed_cpx z;

    if (split) {
        z.re = V4SF_LDU(p);
        z.im = V4SF_LDU(p + 4);
    } else {
#if defined(HAVE_NEON)
        V4SF2 t = V4SF2_LD(p);
        z.re = t.val[0];
        z.im = t.val[1];
#elif HAVE_SSE
        V4SF t0 = V4SF_LDU(p);
        V4SF t1 = V4SF_LDU(p + 4);
        z.re = _mm_shuffle_ps(t0, t1, _MM_SHUFFLE(2,0,2,0));
        z.im = _mm_shuffle_ps(t0, t1, _MM_SHUFFLE(3,1,3,1));
#else
        z.re = V4SF_LIT4(p[6], p[4], p[2], p[0]);
        z.im = V4SF_LIT4(p[7], p[5], p[3], p[1]);
#endif
    }

    return z;
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_store(float *p, V4SF re, V4SF im, int split)
{
    if (split) {
        V4SF_STU(p, re);
        V4SF_STU(p + 4, im);
    } else {
#if defined(HAVE_NEON)
        V4SF2 t;
        t.val[0] = re;
        t.val[1] = im;
        V4SF2_ST(p, t);
#elif HAVE_SSE
        V4SF_STU(p, _mm_unpacklo_ps(re, im));
        V4SF_STU(p + 4, _mm_unpackhi_ps(re, im));
#else
        p[0] = re.r.r1;
        p[1] = im.r.r1;
        p[2] = re.r.i1;
        p[3] = im.r.i1;
        p[4] = re.r.r2;
        p[5] = im.r.r2;
        p[6] = re.r.i2;
        p[7] = im.r.i2;
#endif
    }
}

/* a times the twiddles at w */
static FFTS_ALWAYS_INLINE ffts_mixed_cpx
ffts_mixed_mul(ffts_mixed_cpx a, const float *w)
{
    V4SF re = V4SF_LD(w);
    V4SF im = V4SF_LD(w + 4);
    ffts_mixed_cpx z;

    z.re = V4SF_MLS(V4SF_MUL(a.re, re), a.im, im);
    z.im = V4SF_MLA(V4SF_MUL(a.re, im), a.im, re);
    return z;
}

/* the transform of 3 points, s = +-sin(2*pi/3) */
static FFTS_ALWAYS_INLINE void
ffts_mixed_butterfly3(ffts_mixed_cpx *a, ffts_mixed_cpx *b, ffts_mixed_cpx *c, V4SF half, V4SF s)
{
    V4SF pr = V4SF_ADD(b->re, c->re);
    V4SF pi = V4SF_ADD(b->im, c->im);
    V4SF dr = V4SF_SUB(b->re, c->re);
    V4SF di = V4SF_SUB(b->im, c->im);
    V4SF mr = V4SF_MLS(a->re, pr, half);
    V4SF mi = V4SF_MLS(a->im, pi, half);

    a->re = V4SF_ADD(a->re, pr);
    a->im = V4SF_ADD(a->im, pi);
    b->re = V4SF_MLS(mr, di, s);
    b->im = V4SF_MLA(mi, dr, s);
    c->re = V4SF_MLA(mr, di, s);
    c->im = V4SF_MLS(mi, dr, s);
}

/* the transform of 5 points, c1, c2 = cos(2*pi/5), cos(4*pi/5) and s1, s2 = +-sin(2*pi/5), +-sin(4*pi/5) */
static FFTS_ALWAYS_INLINE void
ffts_mixed_butterfly5(ffts_mixed_cpx *a, ffts_mixed_cpx *b, ffts_mixed_cpx *c, ffts_mixed_cpx *d, ffts_mixed_cpx *e,
                      V4SF c1, V4SF c2, V4SF s1, V4SF s2)
{
    /* sums and differences of the inputs 1 and 4, 2 and 3 */
    V4SF pr1 = V4SF_ADD(b->re, e->re);
    V4SF pi1 = V4SF_ADD(b->im, e->im);
    V4SF dr1 = V4SF_SUB(b->re, e->re);
    V4SF di1 = V4SF_SUB(b->im, e->im);
    V4SF pr2 = V4SF_ADD(c->re, d->re);
    V4SF pi2 = V4SF_ADD(c->im, d->im);
    V4SF dr2 = V4SF_SUB(c->re, d->re);
    V4SF di2 = V4SF_SUB(c->im, d->im);

    /* the parts that the outputs 1 and 4, 2 and 3 share */
    V4SF mr1 = V4SF_MLA(V4SF_MLA(a->re, pr1, c1), pr2, c2);
    V4SF mi1 = V4SF_MLA(V4SF_MLA(a->im, pi1, c1), pi2, c2);
    V4SF mr2 = V4SF_MLA(V4SF_MLA(a->re, pr1, c2), pr2, c1);
    V4SF mi2 = V4SF_MLA(V4SF_MLA(a->im, pi1, c2), pi2, c1);
    V4SF nr1 = V4SF_MLA(V4SF_MUL(dr1, s1), dr2, s2);
    V4SF ni1 = V4SF_MLA(V4SF_MUL(di1, s1), di2, s2);
    V4SF nr2 = V4SF_MLS(V4SF_MUL(dr1, s2), dr2, s1);
    V4SF ni2 = V4SF_MLS(V4SF_MUL(di1, s2), di2, s1);

    a->re = V4SF_ADD(a->re, V4SF_ADD(pr1, pr2));
    a->im = V4SF_ADD(a->im, V4SF_ADD(pi1, pi2));
    b->re = V4SF_SUB(mr1, ni1);
    b->im = V4SF_ADD(mi1, nr1);
    c->re = V4SF_SUB(mr2, ni2);
    c->im = V4SF_ADD(mi2, nr2);
    d->re = V4SF_ADD(mr2, ni2);
    d->im = V4SF_SUB(mi2, nr2);
    e->re = V4SF_ADD(mr1, ni1);
    e->im = V4SF_SUB(mi1, nr1);
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_pass3(float *out, const float *ws, size_t L, size_t blocks, int inv, int split_in, int split_out)
{
    const V4SF half = V4SF_LD(ffts_mixed_half);
    const V4SF s = V4SF_LD(ffts_mixed_sin3[inv]);

    for (; blocks; blocks--, out += 6 * L) {
        const float *w = ws;
        float *p0 = out;
        float *p1 = out + 2 * L;
        float *p2 = out + 4 * L;
        size_t i;

        for (i = L; i; i -= 4) {
            ffts_mixed_cpx a = ffts_mixed_load(p0, split_in);
            ffts_mixed_cpx b = ffts_mixed_mul(ffts_mixed_load(p1, split_in), w);
            ffts_mixed_cpx c = ffts_mixed_mul(ffts_mixed_load(p2, split_in), w + 8);

            ffts_mixed_butterfly3(&a, &b, &c, half, s);

            ffts_mixed_store(p0, a.re, a.im, split_out);
            ffts_mixed_store(p1, b.re, b.im, split_out);
            ffts_mixed_store(p2, c.re, c.im, split_out);

            w += 16;
            p0 += 8;
            p1 += 8;
            p2 += 8;
        }
    }
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_pass5(float *out, const float *ws, size_t L, size_t blocks, int inv, int split_in, int split_out)
{
    const V4SF c1 = V4SF_LD(ffts_mixed_cos5_1);
    const V4SF c2 = V4SF_LD(ffts_mixed_cos5_2);
    const V4SF s1 = V4SF_LD(ffts_mixed_sin5_1[inv]);
    const V4SF s2 = V4SF_LD(ffts_mixed_sin5_2[inv]);

    for (; blocks; blocks--, out += 10 * L) {
        const float *w = ws;
        float *p0 = out;
        float *p1 = out + 2 * L;
        float *p2 = out + 4 * L;
        float *p3 = out + 6 * L;
        float *p4 = out + 8 * L;
        size_t i;

        for (i = L; i; i -= 4) {
            ffts_mixed_cpx a = ffts_mixed_load(p0, split_in);
            ffts_mixed_cpx b = ffts_mixed_mul(ffts_mixed_load(p1, split_in), w);
            ffts_mixed_cpx c = ffts_mixed_mul(ffts_mixed_load(p2, split_in), w + 8);
            ffts_mixed_cpx d = ffts_mixed_mul(ffts_mixed_load(p3, split_in), w + 16);
            ffts_mixed_cpx e = ffts_mixed_mul(ffts_mixed_load(p4, split_in), w + 24);

            ffts_mixed_butterfly5(&a, &b, &c, &d, &e, c1, c2, s1, s2);

            ffts_mixed_store(p0, a.re, a.im, split_out);
            ffts_mixed_store(p1, b.re, b.im, split_out);
            ffts_mixed_store(p2, c.re, c.im, split_out);
            ffts_mixed_store(p3, d.re, d.im, split_out);
            ffts_mixed_store(p4, e.re, e.im, split_out);

            w += 32;
            p0 += 8;
            p1 += 8;
            p2 += 8;
            p3 += 8;
            p4 += 8;
        }
    }
}

/* one function for each kind of loads and stores that occurs */
#define FFTS_MIXED_PASS(R, name, split_in, split_out) \
static void \
ffts_mixed_pass##R##_##name(float *out, const float *ws, size_t L, size_t blocks, int inv) \
{ \
    ffts_mixed_pass##R(out, ws, L, blocks, inv, split_in, split_out); \
}

/* DEFINE is FFTS_MIXED_PASS or FFTS_MIXED_STEP, fn the pass or step in the names that it makes */
#if FFTS_MIXED_SPLIT
#define FFTS_MIXED_KINDS(DEFINE, R) \
DEFINE(R, only, 0, 0) \
DEFINE(R, first, 0, 1) \
DEFINE(R, middle, 1, 1) \
DEFINE(R, last, 1, 0)
#define FFTS_MIXED_NAMES(fn, R) \
    { ffts_mixed_##fn##R##_middle, ffts_mixed_##fn##R##_last, ffts_mixed_##fn##R##_first, ffts_mixed_##fn##R##_only }
#else
#define FFTS_MIXED_KINDS(DEFINE, R) \
DEFINE(R, only, 0, 0)
#define FFTS_MIXED_NAMES(fn, R) \
    { ffts_mixed_##fn##R##_only, ffts_mixed_##fn##R##_only, ffts_mixed_##fn##R##_only, ffts_mixed_##fn##R##_only }
#endif

typedef void (*ffts_mixed_pass_t)(float *out, const float *ws, size_t L, size_t blocks, int inv);

/* the functions of a factor, by 2 * (first pass) + (last pass) */
FFTS_MIXED_KINDS(FFTS_MIXED_PASS, 3)
static const ffts_mixed_pass_t ffts_mixed_passes3[4] = FFTS_MIXED_NAMES(pass, 3);

FFTS_MIXED_KINDS(FFTS_MIXED_PASS, 5)
static const ffts_mixed_pass_t ffts_mixed_passes5[4] = FFTS_MIXED_NAMES(pass, 5);

/* the factor of pass k */
static FFTS_INLINE size_t
ffts_mixed_factor(const ffts_plan_t *p, size_t k)
{
    return k < p->i0 ? 5 : 3;
}

/* the length L of the pass p->i1, the first one that is not a part of the first step */
static FFTS_INLINE size_t
ffts_mixed_length(const ffts_plan_t *p)
{
    size_t k, L = p->N & (~p->N + 1);

    for (k = 0; k < p->i1; k++)
        L *= ffts_mixed_factor(p, k);

    return L;
}

/* the floats of the twiddles of a pass, and of the first step for P < 4: at most 4 values, each of them in all lanes */
#define FFTS_MIXED_PASS_WS(L, R) (8 * ((R) - 1) * (((L) + 3) / 4))
#define FFTS_MIXED_FIRST_WS 32

/* the passes from ... to - 1 on n values, a multiple of the length of their results */
static void
ffts_mixed_run(const ffts_plan_t *p, float *out, size_t n, size_t from, size_t to, int inv)
{
    const size_t passes = p->i0 + p->n_luts;
    const float *w = (const float*) p->ws;
    size_t k, L = p->plans[0]->N;

    for (k = 0; k < to; k++) {
        const size_t R = ffts_mixed_factor(p, k);

        if (k >= from) {
            const int kind = 2 * (k == 0) + (k + 1 == passes);
            const ffts_mixed_pass_t pass = (R == 5) ? ffts_mixed_passes5[kind] : ffts_mixed_passes3[kind];

            pass(out, w, L, n / (R * L), inv);
        }

        w += 2 * L * (R - 1);
        L *= R;
    }
}

/* out[i][j] = in[j][i] for P rows of M values; buf is aligned, in need not be, and M is odd */
static void
ffts_mixed_gather(const float *in, float *buf, size_t P, size_t M)
{
    size_t i, j;

#if defined(HAVE_NEON) && defined(__aarch64__)
    /* moves 8 rows at a time */
    if (P >= 8) {
        ffts_transpose_a64((const uint64_t*) in, M, (uint64_t*) buf, P, (int) M, (int) P);
        return;
    }
#endif

    for (j = 0; j < P; j += 4) {
        const float *in0 = in + 2 * M * j;
        const float *in1 = in0 + 2 * M;
        const float *in2 = in1 + 2 * M;
        const float *in3 = in2 + 2 * M;
        float *o = buf + 2 * j;

        for (i = 0; i < M - 1; i += 2) {
            V4SF r0 = V4SF_LDU(in0 + 2 * i);
            V4SF r1 = V4SF_LDU(in1 + 2 * i);
            V4SF r2 = V4SF_LDU(in2 + 2 * i);
            V4SF r3 = V4SF_LDU(in3 + 2 * i);

            V4SF_ST(o,             V4SF_UNPACK_LO(r0, r1));
            V4SF_ST(o + 4,         V4SF_UNPACK_LO(r2, r3));
            V4SF_ST(o + 2 * P,     V4SF_UNPACK_HI(r0, r1));
            V4SF_ST(o + 2 * P + 4, V4SF_UNPACK_HI(r2, r3));
            o += 4 * P;
        }

        /* the last column */
        o[0] = in0[2 * i + 0];
        o[1] = in0[2 * i + 1];
        o[2] = in1[2 * i + 0];
        o[3] = in1[2 * i + 1];
        o[4] = in2[2 * i + 0];
        o[5] = in2[2 * i + 1];
        o[6] = in3[2 * i + 0];
        o[7] = in3[2 * i + 1];
    }
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_transform(ffts_plan_t *p, const float *in, float *out, int inv)
{
    ffts_plan_t *plan = p->plans[0];
    float *buf = (float*) p->buf;
    const size_t N = p->N, P = plan->N;
    const size_t passes = p->i0 + p->n_luts;
    const ptrdiff_t *is = p->is;
    size_t i, j, k = 0, part = P;

    ffts_mixed_gather(in, buf, P, N / P);

    while (k < passes && part * ffts_mixed_factor(p, k) <= FFTS_MIXED_PART) {
        part *= ffts_mixed_factor(p, k++);
    }

    for (i = 0; i < N; i += part) {
        for (j = 0; j < part; j += P) {
            float *dst = out + 2 * (i + j);

#if !defined(HAVE_NEON) && HAVE_SSE
            /* the power-of-two transforms need an aligned output: it goes through the end of the buffer */
            if ((uintptr_t) out % 16) {
                plan->transform(plan, buf + *is++, buf + 2 * N);
                memcpy(dst, buf + 2 * N, 2 * P * sizeof(float));
                continue;
            }
#endif
            plan->transform(plan, buf + *is++, dst);
        }

        ffts_mixed_run(p, out + 2 * i, part, 0, k, inv);
    }

    ffts_mixed_run(p, out, N, k, passes, inv);
}

/* From here on P < 4.
 *
 * The start of the vector for the outputs i, i + 1, ... of L >= 4. The last one starts at L - 4 and repeats up to 3 results
 * of the one before: the same values, because a pass does not write what it reads. */
#define FFTS_MIXED_AT(i, L) ((i) + 4 <= (L) ? (i) : (L) - 4)

/* four complex values, the first one with the index k, of a sequence of n values at p: interleaved, or all real parts and
 * then all imaginary parts */
static FFTS_ALWAYS_INLINE ffts_mixed_cpx
ffts_mixed_get(const float *p, size_t k, size_t n, int split)
{
    ffts_mixed_cpx z;

    if (!split)
        return ffts_mixed_load(p + 2 * k, 0);

    z.re = V4SF_LDU(p + k);
    z.im = V4SF_LDU(p + n + k);
    return z;
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_put(float *p, size_t k, size_t n, ffts_mixed_cpx z, int split)
{
    if (split) {
        V4SF_STU(p + k, z.re);
        V4SF_STU(p + n + k, z.im);
    } else {
        ffts_mixed_store(p + 2 * k, z.re, z.im, 0);
    }
}

/* one complex value to each of the four places p + is[0 ... 3] */
static FFTS_ALWAYS_INLINE void
ffts_mixed_scatter(float *p, const ptrdiff_t *is, ffts_mixed_cpx z)
{
#if defined(HAVE_NEON)
    V4SF2 t = vzipq_f32(z.re, z.im);
    vst1_f32(p + is[0], vget_low_f32(t.val[0]));
    vst1_f32(p + is[1], vget_high_f32(t.val[0]));
    vst1_f32(p + is[2], vget_low_f32(t.val[1]));
    vst1_f32(p + is[3], vget_high_f32(t.val[1]));
#elif HAVE_SSE
    V4SF t0 = _mm_unpacklo_ps(z.re, z.im);
    V4SF t1 = _mm_unpackhi_ps(z.re, z.im);
    _mm_storel_pi((__m64*) (p + is[0]), t0);
    _mm_storeh_pi((__m64*) (p + is[1]), t0);
    _mm_storel_pi((__m64*) (p + is[2]), t1);
    _mm_storeh_pi((__m64*) (p + is[3]), t1);
#else
    p[is[0] + 0] = z.re.r.r1;
    p[is[0] + 1] = z.im.r.r1;
    p[is[1] + 0] = z.re.r.i1;
    p[is[1] + 1] = z.im.r.i1;
    p[is[2] + 0] = z.re.r.r2;
    p[is[2] + 1] = z.im.r.r2;
    p[is[3] + 0] = z.re.r.i2;
    p[is[3] + 1] = z.im.r.i2;
#endif
}

/* one complex value in all lanes, and the first lane to p */
static FFTS_ALWAYS_INLINE ffts_mixed_cpx
ffts_mixed_load1(const float *p)
{
    ffts_mixed_cpx z;

#if defined(HAVE_NEON)
    z.re = vld1q_dup_f32(p);
    z.im = vld1q_dup_f32(p + 1);
#elif HAVE_SSE
    z.re = _mm_load1_ps(p);
    z.im = _mm_load1_ps(p + 1);
#else
    z.re = V4SF_LIT4(p[0], p[0], p[0], p[0]);
    z.im = V4SF_LIT4(p[1], p[1], p[1], p[1]);
#endif

    return z;
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_store1(float *p, ffts_mixed_cpx z)
{
#if defined(HAVE_NEON)
    vst1_f32(p, vzip_f32(vget_low_f32(z.re), vget_low_f32(z.im)).val[0]);
#elif HAVE_SSE
    _mm_storel_pi((__m64*) p, _mm_unpacklo_ps(z.re, z.im));
#else
    p[0] = z.re.r.r1;
    p[1] = z.im.r.r1;
#endif
}

/* The first step for P < 4: S transforms of L * R points, L = 1, 2 or 3, each one of the input values s, s + S, s + 2*S,
 * ... to its place in buf. The vectors hold one value of 4 transforms, S >= 4, or of a single one, S = 1, whose place is
 * buf. For each transform: R transforms of L points, twiddles (none for the output 0) and L butterflies of R points. */
static FFTS_ALWAYS_INLINE void
ffts_mixed_first(const float *in, float *buf, const ptrdiff_t *is, const float *ws, size_t S, size_t L, size_t R, int inv)
{
    const V4SF half = V4SF_LD(ffts_mixed_half);
    const V4SF s3 = V4SF_LD(ffts_mixed_sin3[inv]);
    const V4SF c1 = V4SF_LD(ffts_mixed_cos5_1);
    const V4SF c2 = V4SF_LD(ffts_mixed_cos5_2);
    const V4SF s1 = V4SF_LD(ffts_mixed_sin5_1[inv]);
    const V4SF s2 = V4SF_LD(ffts_mixed_sin5_2[inv]);
    size_t s;

    for (s = 0; s < S; s += 4) {
        const size_t at = (S == 1) ? 0 : FFTS_MIXED_AT(s, S);
        const float *w = ws;
        ffts_mixed_cpx z[10];
        size_t i, r;

        for (i = 0; i < L * R; i++)
            z[i] = (S == 1) ? ffts_mixed_load1(in + 2 * i) : ffts_mixed_load(in + 2 * (at + S * i), 0);

        /* output i of transform r goes to z[i * R + r] */
        for (r = 0; r < R && L == 2; r++) {
            ffts_mixed_cpx a = z[r];
            ffts_mixed_cpx b = z[R + r];

            z[r].re = V4SF_ADD(a.re, b.re);
            z[r].im = V4SF_ADD(a.im, b.im);
            z[R + r].re = V4SF_SUB(a.re, b.re);
            z[R + r].im = V4SF_SUB(a.im, b.im);
        }

        for (r = 0; r < R && L == 3; r++)
            ffts_mixed_butterfly3(&z[r], &z[R + r], &z[2 * R + r], half, s3);

        for (i = 0; i < L; i++) {
            ffts_mixed_cpx *v = z + i * R;

            for (r = 1; r < R && i; r++, w += 8)
                v[r] = ffts_mixed_mul(v[r], w);

            if (R == 5)
                ffts_mixed_butterfly5(v, v + 1, v + 2, v + 3, v + 4, c1, c2, s1, s2);
            else
                ffts_mixed_butterfly3(v, v + 1, v + 2, half, s3);

            for (r = 0; r < R; r++) {
                if (S == 1)
                    ffts_mixed_store1(buf + 2 * (r * L + i), v[r]);
                else
                    ffts_mixed_scatter(buf + 2 * (r * L + i), is + at, v[r]);
            }
        }
    }
}

#define FFTS_MIXED_FIRST(L, R) \
static void \
ffts_mixed_first##L##_##R(const float *in, float *buf, const ptrdiff_t *is, const float *ws, size_t S, int inv) \
{ \
    if (S == 1) \
        ffts_mixed_first(in, buf, is, ws, 1, L, R, inv); \
    else \
        ffts_mixed_first(in, buf, is, ws, S, L, R, inv); \
}

FFTS_MIXED_FIRST(1, 3)
FFTS_MIXED_FIRST(1, 5)
FFTS_MIXED_FIRST(2, 3)
FFTS_MIXED_FIRST(3, 3)
FFTS_MIXED_FIRST(2, 5)

/* the passes, from in to out, which do not overlap */
static FFTS_ALWAYS_INLINE void
ffts_mixed_step3(const float *in, float *out, const float *ws, size_t L, size_t blocks, int inv, int split_in,
                 int split_out)
{
    const V4SF half = V4SF_LD(ffts_mixed_half);
    const V4SF s = V4SF_LD(ffts_mixed_sin3[inv]);
    const size_t n = 3 * L;

    for (; blocks; blocks--, in += 2 * n, out += 2 * n) {
        const float *w = ws;
        size_t i;

        for (i = 0; i < L; i += 4, w += 16) {
            const size_t k = FFTS_MIXED_AT(i, L);
            ffts_mixed_cpx a = ffts_mixed_get(in, k, L, split_in);
            ffts_mixed_cpx b = ffts_mixed_mul(ffts_mixed_get(in + 2 * L, k, L, split_in), w);
            ffts_mixed_cpx c = ffts_mixed_mul(ffts_mixed_get(in + 4 * L, k, L, split_in), w + 8);

            ffts_mixed_butterfly3(&a, &b, &c, half, s);

            ffts_mixed_put(out, k, n, a, split_out);
            ffts_mixed_put(out, k + L, n, b, split_out);
            ffts_mixed_put(out, k + 2 * L, n, c, split_out);
        }
    }
}

static FFTS_ALWAYS_INLINE void
ffts_mixed_step5(const float *in, float *out, const float *ws, size_t L, size_t blocks, int inv, int split_in,
                 int split_out)
{
    const V4SF c1 = V4SF_LD(ffts_mixed_cos5_1);
    const V4SF c2 = V4SF_LD(ffts_mixed_cos5_2);
    const V4SF s1 = V4SF_LD(ffts_mixed_sin5_1[inv]);
    const V4SF s2 = V4SF_LD(ffts_mixed_sin5_2[inv]);
    const size_t n = 5 * L;

    for (; blocks; blocks--, in += 2 * n, out += 2 * n) {
        const float *w = ws;
        size_t i;

        for (i = 0; i < L; i += 4, w += 32) {
            const size_t k = FFTS_MIXED_AT(i, L);
            ffts_mixed_cpx a = ffts_mixed_get(in, k, L, split_in);
            ffts_mixed_cpx b = ffts_mixed_mul(ffts_mixed_get(in + 2 * L, k, L, split_in), w);
            ffts_mixed_cpx c = ffts_mixed_mul(ffts_mixed_get(in + 4 * L, k, L, split_in), w + 8);
            ffts_mixed_cpx d = ffts_mixed_mul(ffts_mixed_get(in + 6 * L, k, L, split_in), w + 16);
            ffts_mixed_cpx e = ffts_mixed_mul(ffts_mixed_get(in + 8 * L, k, L, split_in), w + 24);

            ffts_mixed_butterfly5(&a, &b, &c, &d, &e, c1, c2, s1, s2);

            ffts_mixed_put(out, k, n, a, split_out);
            ffts_mixed_put(out, k + L, n, b, split_out);
            ffts_mixed_put(out, k + 2 * L, n, c, split_out);
            ffts_mixed_put(out, k + 3 * L, n, d, split_out);
            ffts_mixed_put(out, k + 4 * L, n, e, split_out);
        }
    }
}

#define FFTS_MIXED_STEP(R, name, split_in, split_out) \
static void \
ffts_mixed_step##R##_##name(const float *in, float *out, const float *ws, size_t L, size_t blocks, int inv) \
{ \
    ffts_mixed_step##R(in, out, ws, L, blocks, inv, split_in, split_out); \
}

typedef void (*ffts_mixed_step_t)(const float *in, float *out, const float *ws, size_t L, size_t blocks, int inv);

/* the functions of a factor, by 2 * (first pass) + (last pass) */
FFTS_MIXED_KINDS(FFTS_MIXED_STEP, 3)
static const ffts_mixed_step_t ffts_mixed_steps3[4] = FFTS_MIXED_NAMES(step, 3);

FFTS_MIXED_KINDS(FFTS_MIXED_STEP, 5)
static const ffts_mixed_step_t ffts_mixed_steps5[4] = FFTS_MIXED_NAMES(step, 5);

/* The passes from ... to - 1 on n values, a multiple of the length of their results, from a. The last one of the plan
 * writes to out, the others to b and to a in turn. */
static void
ffts_mixed_run_steps(const ffts_plan_t *p, float *a, float *b, float *out, size_t n, size_t from, size_t to, int inv)
{
    const size_t passes = p->i0 + p->n_luts;
    const float *w = (const float*) p->ws + FFTS_MIXED_FIRST_WS;
    size_t k, L = ffts_mixed_length(p);

    for (k = p->i1; k < to; k++) {
        const size_t R = ffts_mixed_factor(p, k);

        if (k >= from) {
            const int kind = 2 * (k == p->i1) + (k + 1 == passes);
            const ffts_mixed_step_t step = (R == 5) ? ffts_mixed_steps5[kind] : ffts_mixed_steps3[kind];
            float *t = b;

            step(a, (kind & 1) ? out : b, w, L, n / (R * L), inv);
            b = a;
            a = t;
        }

        w += FFTS_MIXED_PASS_WS(L, R);
        L *= R;
    }
}

static void
ffts_mixed_transform_short(ffts_plan_t *p, const float *in, float *out, int inv)
{
    const size_t N = p->N, first = ffts_mixed_length(p);
    const size_t passes = p->i0 + p->n_luts;
    const float *ws = (const float*) p->ws;
    float *a = (float*) p->buf, *b = a + 2 * N;
    float pad[2 * 4 * 10];
    size_t i, S = N / first, k = p->i1, part = first;

    if (S == 1) {
        /* the first step is all */
        a = out;
    } else if (S == 3) {
        /* a fourth transform, of zeros; its results go behind the N values */
        for (i = 0; i < first; i++) {
            memcpy(pad + 8 * i, in + 6 * i, 6 * sizeof(float));
            pad[8 * i + 6] = pad[8 * i + 7] = 0.0f;
        }

        in = pad;
        S = 4;
    }

    switch (first) {
    case 3:
        ffts_mixed_first1_3(in, a, p->is, ws, S, inv);
        break;
    case 5:
        ffts_mixed_first1_5(in, a, p->is, ws, S, inv);
        break;
    case 6:
        ffts_mixed_first2_3(in, a, p->is, ws, S, inv);
        break;
    case 9:
        ffts_mixed_first3_3(in, a, p->is, ws, S, inv);
        break;
    default:
        ffts_mixed_first2_5(in, a, p->is, ws, S, inv);
        break;
    }

    while (k < passes && part * ffts_mixed_factor(p, k) <= FFTS_MIXED_PART) {
        part *= ffts_mixed_factor(p, k++);
    }

    for (i = 0; i < N; i += part) {
        ffts_mixed_run_steps(p, a + 2 * i, b + 2 * i, out + 2 * i, part, p->i1, k, inv);
    }

    if ((k - p->i1) % 2) {
        ffts_mixed_run_steps(p, b, a, out, N, k, passes, inv);
    } else {
        ffts_mixed_run_steps(p, a, b, out, N, k, passes, inv);
    }
}

static void
ffts_mixed_transform_short_f_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_mixed_transform_short(p, (const float*) in, (float*) out, 0);
}

static void
ffts_mixed_transform_short_i_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_mixed_transform_short(p, (const float*) in, (float*) out, 1);
}

static void
ffts_mixed_transform_f_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_mixed_transform(p, (const float*) in, (float*) out, 0);
}

static void
ffts_mixed_transform_i_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_mixed_transform(p, (const float*) in, (float*) out, 1);
}

static void
ffts_mixed_free(ffts_plan_t *p)
{
    if (p->ws)
        ffts_aligned_free(p->ws);

    if (p->buf)
        ffts_aligned_free(p->buf);

    if (p->is)
        free(p->is);

    if (p->plans[0])
        ffts_free(p->plans[0]);

    free(p);
}

int
ffts_mixed_supports(size_t N)
{
    /* 0 or a power of two */
    if (!(N & (N - 1)))
        return 0;

    while (N % 2 == 0)
        N /= 2;

    while (N % 3 == 0)
        N /= 3;

    while (N % 5 == 0)
        N /= 5;

    return N == 1;
}

#if FFTS_MIXED_CHIRP
/* The lengths other than powers of two that Bluestein's algorithm takes, in 16ths of the next power of two and with the
 * smallest one of each kind: 9 * 2^k, 5 * 2^k and 3 * 2^k. These have one pass of 5 or one or two of 3 after the transforms
 * of 2^k points. Any other length has more passes, or it is so close to the power of two that the passes cost more than
 * the shorter length saves. In short transforms the passes weigh more, so below its smallest length no kind is quicker than
 * the power of two. All are multiples of 16, so that the parts of the plan's buffer stay aligned. */
static const struct {
    size_t sixteenths, min;
} ffts_mixed_chirp_sizes[3] = {
    {  9,  288 },
    { 10,   80 },
    { 12, 1536 }
};
#endif

size_t
ffts_mixed_chirp_size(size_t N)
{
#if FFTS_MIXED_CHIRP
    /* The convolution takes the chirp at the distances -(N - 1) ... N - 1, which are 2*N-1 values. With M = 2*N-2 the first
     * and the last one fall on the same place. The chirp is even, so they are equal, and nothing is lost. */
    const size_t n = 2 * N - 2;
    const size_t P = ffts_next_power_of_2(n - 1);
    size_t i;

    /* the shortest one comes first; for P < 16 all are 0 */
    for (i = 0; i < 3; i++) {
        const size_t M = P / 16 * ffts_mixed_chirp_sizes[i].sixteenths;

        if (M >= n && M >= ffts_mixed_chirp_sizes[i].min)
            return M;
    }

    return P;
#else
    /* one value more, as ever, so that the results stay the same */
    return ffts_next_power_of_2(2 * N - 1);
#endif
}

/* the factors of the inputs 1 ... R - 1 of a pass, for the outputs i, i + step, i + 2*step, i + 3*step */
static void
ffts_mixed_twiddles(float *w, size_t i, size_t step, size_t L, size_t R, int sign)
{
    size_t j, r;

    for (r = 1; r < R; r++, w += 8) {
        for (j = 0; j < 4; j++) {
            float z[2];

            ffts_cexp_32f((i + j * step) * r, L * R, z);
            w[j + 0] = z[0];
            w[j + 4] = (sign < 0) ? -z[1] : z[1];
        }
    }
}

ffts_plan_t*
ffts_mixed_init(size_t N, int sign)
{
    size_t P, M, L, S, i, k, passes, places, room;
    ffts_plan_t *p;
    float *w;

    FFTS_ASSUME(N > 2);

    p = (ffts_plan_t*) calloc(1, sizeof(*p) + sizeof(*p->plans));
    if (!p)
        return NULL;

    p->destroy = ffts_mixed_free;
    p->N = N;
    p->rank = 1;
    p->plans = (ffts_plan_t**) &p[1];

    /* N = P * M and the factors of M */
    P = N & (~N + 1);
    M = N / P;

    for (i = M; i % 5 == 0; i /= 5)
        p->i0++;

    for (; i % 3 == 0; i /= 3)
        p->n_luts++;

    passes = p->i0 + p->n_luts;

    if (P < 4) {
        /* the first step takes factors until the next pass has L >= 4 */
        for (L = P; L < 4 && p->i1 < passes; p->i1++)
            L *= ffts_mixed_factor(p, p->i1);

        p->transform = (sign < 0) ? ffts_mixed_transform_short_f_32f : ffts_mixed_transform_short_i_32f;
    } else {
        L = P;
        p->transform = (sign < 0) ? ffts_mixed_transform_f_32f : ffts_mixed_transform_i_32f;

        p->plans[0] = ffts_init_1d(P, sign);
        if (!p->plans[0])
            goto cleanup;
    }

    /* the transforms of the first step and the places for their results, in p->buf for P < 4 at least 4 */
    S = N / L;
    places = (S < 4) ? 4 : S;

    room = N;
    if (P < 4) {
        room = L * places;

        /* a second buffer, if there are two passes or more after the first step */
        if (p->i1 + 1 < passes)
            room += N;
    }
#if !defined(HAVE_NEON) && HAVE_SSE
    /* for one transform of P values */
    if (P >= 4)
        room += P;
#endif

    p->buf = ffts_aligned_malloc(2 * room * sizeof(float));
    if (!p->buf)
        goto cleanup;

    room = (P < 4) ? FFTS_MIXED_FIRST_WS : 0;
    for (k = p->i1, i = L; k < passes; i *= ffts_mixed_factor(p, k++))
        room += FFTS_MIXED_PASS_WS(i, ffts_mixed_factor(p, k));

    p->ws = ffts_aligned_malloc(room * sizeof(float));
    if (!p->ws)
        goto cleanup;

    p->is = (ptrdiff_t*) malloc(places * sizeof(*p->is));
    if (!p->is)
        goto cleanup;

    /* the sequence for each place in the output: the digits of the place, that of the last pass first */
    for (i = 0; i < S; i++) {
        size_t rest = i, size = S, step = 1, seq = 0;

        for (k = passes; k-- > p->i1; ) {
            const size_t R = ffts_mixed_factor(p, k);

            size /= R;
            seq += rest / size * step;
            rest %= size;
            step *= R;
        }

        /* the first step for P < 4 needs the place for each sequence */
        if (P < 4)
            p->is[seq] = 2 * L * i;
        else
            p->is[i] = 2 * P * seq;
    }

    for (; i < places; i++)
        p->is[i] = 2 * L * i;

    w = (float*) p->ws;
    if (P < 4) {
        const size_t R = ffts_mixed_factor(p, p->i1 - 1);

        for (i = 1; i < L / R; i++)
            ffts_mixed_twiddles(w + 8 * (R - 1) * (i - 1), i, 0, L / R, R, sign);

        w += FFTS_MIXED_FIRST_WS;
    }

    for (k = p->i1; k < passes; k++) {
        const size_t R = ffts_mixed_factor(p, k);

        for (i = 0; i < L; i += 4, w += 8 * (R - 1))
            ffts_mixed_twiddles(w, FFTS_MIXED_AT(i, L), 1, L, R, sign);

        L *= R;
    }

    return p;

cleanup:
    ffts_mixed_free(p);
    return NULL;
}
