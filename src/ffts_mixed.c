/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

#include "ffts_mixed.h"

#include "ffts_internal.h"
#include "ffts_trig.h"
#include "macros.h"

#include <string.h>

/* Complex transforms of N = P * M values, P = 2^a >= 4 and M = 3^b * 5^c > 1, decimation in time:
 *
 * 1. The input, P rows of M values, is transposed into p->buf: M sequences of P values.
 * 2. Each sequence goes through the power-of-two transform p->plans[0] to its place in the output. The digits of its
 *    number are reversed there (p->is).
 * 3. One pass per factor, in place in the output. A pass with the factor R joins R transforms of L values, which are
 *    neighbours, to one of R * L: twiddles, then a butterfly. L is a multiple of 4, so the vectors hold 4 neighbouring
 *    outputs and need no shuffles.
 *
 * All of the input is read before the first write to the output, so the two may overlap in any way.
 *
 * The plan: p->i0 factors 5, then p->n_luts factors 3. p->ws has the twiddles of all passes, one after the other: for
 * each 4 outputs the factors of the inputs 1 ... R - 1, each as 4 real and 4 imaginary parts. */

/* Between two passes the values are kept as 4 real and 4 imaginary parts, so that only the first pass reads and only the
 * last one writes interleaved values. With 0 every pass does both. */
#ifndef FFTS_MIXED_SPLIT
#define FFTS_MIXED_SPLIT 1
#endif

/* The passes whose results have at most this many values are done part by part, each part right after its transforms,
 * while it is in the first cache. */
#ifndef FFTS_MIXED_PART
#define FFTS_MIXED_PART 2048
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

            /* sums and differences of the inputs 1 and 4, 2 and 3 */
            V4SF pr1 = V4SF_ADD(b.re, e.re);
            V4SF pi1 = V4SF_ADD(b.im, e.im);
            V4SF dr1 = V4SF_SUB(b.re, e.re);
            V4SF di1 = V4SF_SUB(b.im, e.im);
            V4SF pr2 = V4SF_ADD(c.re, d.re);
            V4SF pi2 = V4SF_ADD(c.im, d.im);
            V4SF dr2 = V4SF_SUB(c.re, d.re);
            V4SF di2 = V4SF_SUB(c.im, d.im);

            /* the parts that the outputs 1 and 4, 2 and 3 share */
            V4SF mr1 = V4SF_MLA(V4SF_MLA(a.re, pr1, c1), pr2, c2);
            V4SF mi1 = V4SF_MLA(V4SF_MLA(a.im, pi1, c1), pi2, c2);
            V4SF mr2 = V4SF_MLA(V4SF_MLA(a.re, pr1, c2), pr2, c1);
            V4SF mi2 = V4SF_MLA(V4SF_MLA(a.im, pi1, c2), pi2, c1);
            V4SF nr1 = V4SF_MLA(V4SF_MUL(dr1, s1), dr2, s2);
            V4SF ni1 = V4SF_MLA(V4SF_MUL(di1, s1), di2, s2);
            V4SF nr2 = V4SF_MLS(V4SF_MUL(dr1, s2), dr2, s1);
            V4SF ni2 = V4SF_MLS(V4SF_MUL(di1, s2), di2, s1);

            ffts_mixed_store(p0, V4SF_ADD(a.re, V4SF_ADD(pr1, pr2)), V4SF_ADD(a.im, V4SF_ADD(pi1, pi2)), split_out);
            ffts_mixed_store(p1, V4SF_SUB(mr1, ni1), V4SF_ADD(mi1, nr1), split_out);
            ffts_mixed_store(p2, V4SF_SUB(mr2, ni2), V4SF_ADD(mi2, nr2), split_out);
            ffts_mixed_store(p3, V4SF_ADD(mr2, ni2), V4SF_SUB(mi2, nr2), split_out);
            ffts_mixed_store(p4, V4SF_ADD(mr1, ni1), V4SF_SUB(mi1, nr1), split_out);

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

#if FFTS_MIXED_SPLIT
#define FFTS_MIXED_PASSES(R) \
FFTS_MIXED_PASS(R, only, 0, 0) \
FFTS_MIXED_PASS(R, first, 0, 1) \
FFTS_MIXED_PASS(R, middle, 1, 1) \
FFTS_MIXED_PASS(R, last, 1, 0)
#define FFTS_MIXED_NAMES(R) \
    { ffts_mixed_pass##R##_middle, ffts_mixed_pass##R##_last, ffts_mixed_pass##R##_first, ffts_mixed_pass##R##_only }
#else
#define FFTS_MIXED_PASSES(R) \
FFTS_MIXED_PASS(R, only, 0, 0)
#define FFTS_MIXED_NAMES(R) \
    { ffts_mixed_pass##R##_only, ffts_mixed_pass##R##_only, ffts_mixed_pass##R##_only, ffts_mixed_pass##R##_only }
#endif

typedef void (*ffts_mixed_pass_t)(float *out, const float *ws, size_t L, size_t blocks, int inv);

/* the functions of a factor, by 2 * (first pass) + (last pass) */
FFTS_MIXED_PASSES(3)
static const ffts_mixed_pass_t ffts_mixed_passes3[4] = FFTS_MIXED_NAMES(3);

FFTS_MIXED_PASSES(5)
static const ffts_mixed_pass_t ffts_mixed_passes5[4] = FFTS_MIXED_NAMES(5);

/* the factor of pass k */
static FFTS_INLINE size_t
ffts_mixed_factor(const ffts_plan_t *p, size_t k)
{
    return k < p->i0 ? 5 : 3;
}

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
    /* not a multiple of 4, or a power of two */
    if (!N || N % 4 || !(N & (N - 1)))
        return 0;

    while (N % 2 == 0)
        N /= 2;

    while (N % 3 == 0)
        N /= 3;

    while (N % 5 == 0)
        N /= 5;

    return N == 1;
}

ffts_plan_t*
ffts_mixed_init(size_t N, int sign)
{
    size_t P, M, L, i, k, r, passes, room;
    ffts_plan_t *p;
    float *w;

    FFTS_ASSUME(N > 4);

    p = (ffts_plan_t*) calloc(1, sizeof(*p) + sizeof(*p->plans));
    if (!p)
        return NULL;

    p->destroy = ffts_mixed_free;
    p->N = N;
    p->rank = 1;
    p->plans = (ffts_plan_t**) &p[1];

    if (sign < 0)
        p->transform = ffts_mixed_transform_f_32f;
    else
        p->transform = ffts_mixed_transform_i_32f;

    /* N = P * M and the factors of M */
    P = N & (~N + 1);
    M = N / P;

    for (i = M; i % 5 == 0; i /= 5)
        p->i0++;

    for (; i % 3 == 0; i /= 3)
        p->n_luts++;

    passes = p->i0 + p->n_luts;

    p->plans[0] = ffts_init_1d(P, sign);
    if (!p->plans[0])
        goto cleanup;

    room = N;
#if !defined(HAVE_NEON) && HAVE_SSE
    /* for one transform of P values */
    room += P;
#endif

    p->buf = ffts_aligned_malloc(2 * room * sizeof(float));
    if (!p->buf)
        goto cleanup;

    /* the passes need L * (R - 1) twiddles each, together N - P */
    p->ws = ffts_aligned_malloc(2 * (N - P) * sizeof(float));
    if (!p->ws)
        goto cleanup;

    p->is = (ptrdiff_t*) malloc(M * sizeof(*p->is));
    if (!p->is)
        goto cleanup;

    /* the sequence for each place in the output: the digits of the place, that of the last pass first */
    for (i = 0; i < M; i++) {
        size_t rest = i, size = M, step = 1, seq = 0;

        for (k = passes; k--; ) {
            const size_t R = ffts_mixed_factor(p, k);

            size /= R;
            seq += rest / size * step;
            rest %= size;
            step *= R;
        }

        p->is[i] = 2 * P * seq;
    }

    w = (float*) p->ws;
    L = P;
    for (k = 0; k < passes; k++) {
        const size_t R = ffts_mixed_factor(p, k);

        for (i = 0; i < L; i += 4) {
            for (r = 1; r < R; r++, w += 8) {
                size_t j;

                for (j = 0; j < 4; j++) {
                    float z[2];

                    ffts_cexp_32f((i + j) * r, L * R, z);
                    w[j + 0] = z[0];
                    w[j + 4] = (sign < 0) ? -z[1] : z[1];
                }
            }
        }

        L *= R;
    }

    return p;

cleanup:
    ffts_mixed_free(p);
    return NULL;
}
